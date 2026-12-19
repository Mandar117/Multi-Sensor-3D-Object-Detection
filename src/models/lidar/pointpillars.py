"""
PointPillars: Fast Encoders for Object Detection from Point Clouds
Lang et al., 2019 - https://arxiv.org/abs/1812.05784

Architecture:
1. Pillar Feature Network (PFN): encode point clusters in each pillar
2. Scatter to BEV pseudo-image
3. 2D CNN backbone + FPN neck
4. Single-shot detection head
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple

from src.utils.bev_utils import DEFAULT_BEV_CONFIG, get_bev_shape
from src.utils.box_utils import NUM_ANCHORS_PER_CELL


# Detection config
DETECTION_CLASSES = [
    'car', 'truck', 'bus', 'trailer', 'construction_vehicle',
    'pedestrian', 'motorcycle', 'bicycle', 'traffic_cone', 'barrier'
]
NUM_CLASSES = len(DETECTION_CLASSES)


class PillarFeatureNet(nn.Module):
    """
    Encode each pillar (vertical column of points) into a fixed-size feature vector.
    Points are augmented with relative position within the pillar + pillar center.
    """
    
    def __init__(
        self,
        in_channels: int = 4,       # x, y, z, intensity
        feat_channels: int = 64,
        max_points: int = 32,
    ):
        super().__init__()
        # Input: x, y, z, intensity + xc, yc, zc (center of pillar) + xp, yp (relative to pillar)
        # = 4 + 3 + 2 = 9
        augmented_in = in_channels + 5  # + xc,yc,zc,xp,yp
        
        self.net = nn.Sequential(
            nn.Linear(augmented_in, feat_channels, bias=False),
            nn.BatchNorm1d(feat_channels),
            nn.ReLU(inplace=True),
            nn.Linear(feat_channels, feat_channels, bias=False),
            nn.BatchNorm1d(feat_channels),
            nn.ReLU(inplace=True),
        )
        self.feat_channels = feat_channels

    def forward(
        self,
        pillars: torch.Tensor,      # (P, max_pts, C)
        num_points: torch.Tensor,   # (P,)
        pillar_centers: torch.Tensor,  # (P, 2) - (x_center, y_center) in world coords
    ) -> torch.Tensor:
        """
        Returns:
            pillar_features: (P, feat_channels)
        """
        P, max_pts, C = pillars.shape
        
        # Compute mean position of points in each pillar
        # Mask out zero-padding
        mask = torch.arange(max_pts, device=pillars.device).unsqueeze(0) < num_points.unsqueeze(1)
        mask_float = mask.unsqueeze(-1).float()
        
        mean = (pillars * mask_float).sum(dim=1) / num_points.unsqueeze(1).float().clamp(min=1)
        # mean: (P, C)
        
        # Augment: append distance from pillar center and from point mean
        centers_3d = torch.cat([pillar_centers, torch.zeros(P, 1, device=pillars.device)], dim=1)  # (P, 3)
        
        # Relative to mean
        rel_to_mean = pillars - mean.unsqueeze(1)  # (P, max_pts, C)
        
        # Relative to pillar center (x, y only)
        rel_to_center = pillars[:, :, :2] - pillar_centers.unsqueeze(1)  # (P, max_pts, 2)
        
        augmented = torch.cat([pillars, rel_to_mean[:, :, :3], rel_to_center], dim=-1)  # (P, max_pts, C+5)
        
        # Apply mask
        augmented = augmented * mask_float
        
        # Reshape for BatchNorm
        P, N, D = augmented.shape
        x = augmented.view(P * N, D)
        x = self.net(x)
        x = x.view(P, N, self.feat_channels)
        
        # Max pooling over points dimension
        x = x * mask_float  # zero out padded
        x = x.max(dim=1)[0]  # (P, feat_channels)
        
        return x


class BEVScatter(nn.Module):
    """Scatter pillar features back to 2D BEV grid."""
    
    def __init__(self, feat_channels: int, bev_h: int, bev_w: int):
        super().__init__()
        self.feat_channels = feat_channels
        self.bev_h = bev_h
        self.bev_w = bev_w

    def forward(
        self,
        pillar_features: torch.Tensor,  # (P, C)
        coords: torch.Tensor,           # (P, 4) - (batch_idx, z, y, x)
        batch_size: int,
    ) -> torch.Tensor:
        """Returns (B, C, H, W) BEV feature map."""
        bev = torch.zeros(
            (batch_size, self.feat_channels, self.bev_h, self.bev_w),
            dtype=pillar_features.dtype,
            device=pillar_features.device
        )
        
        batch_idx = coords[:, 0].long()
        y_idx = coords[:, 2].long().clamp(0, self.bev_h - 1)
        x_idx = coords[:, 3].long().clamp(0, self.bev_w - 1)
        
        bev[batch_idx, :, y_idx, x_idx] = pillar_features
        return bev


# BackboneFPN's net spatial downsampling factor: block1 applies stride=2 to the input
# pseudo-image, and up1 (kernel=1, stride=1) keeps that resolution rather than restoring
# it -- all three pyramid levels get upsampled back to *this* resolution (input/2), not
# to the original input resolution. This is the standard PointPillars backbone behavior
# (the detection head runs at input/2), but anchors must be generated at that same
# resolution -- see build_anchor_tensor() in scripts/common_train.py -- or predictions
# and anchors mismatch in shape.
BACKBONE_STRIDE = 2


class BackboneFPN(nn.Module):
    """
    Simple 2D backbone with Feature Pyramid Network for multi-scale detection.
    Based on PointPillars paper's second stage.
    """
    
    def __init__(self, in_channels: int = 64, out_channels: int = 256):
        super().__init__()
        
        # Three scales of downsampling
        self.block1 = self._make_block(in_channels, 64, stride=2, n=4)
        self.block2 = self._make_block(64, 128, stride=2, n=6)
        self.block3 = self._make_block(128, 256, stride=2, n=6)
        
        # Upsample back
        self.up1 = nn.ConvTranspose2d(64, out_channels // 3, 1, 1)
        self.up2 = nn.ConvTranspose2d(128, out_channels // 3, 2, 2)
        self.up3 = nn.ConvTranspose2d(256, out_channels // 3, 4, 4)
        
        self.out_channels = (out_channels // 3) * 3

    def _make_block(self, in_ch, out_ch, stride, n):
        layers = [
            nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        ]
        for _ in range(n - 1):
            layers += [
                nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
            ]
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.block1(x)   # /2
        x2 = self.block2(x1)  # /4
        x3 = self.block3(x2)  # /8
        
        u1 = self.up1(x1)
        u2 = self.up2(x2)
        u3 = self.up3(x3)
        
        # Align sizes
        min_h = min(u1.shape[2], u2.shape[2], u3.shape[2])
        min_w = min(u1.shape[3], u2.shape[3], u3.shape[3])
        u1 = u1[:, :, :min_h, :min_w]
        u2 = u2[:, :, :min_h, :min_w]
        u3 = u3[:, :, :min_h, :min_w]
        
        return torch.cat([u1, u2, u3], dim=1)


class AnchorHead(nn.Module):
    """
    Anchor-based 3D detection head.
    Predicts class scores + 3D box regression per anchor.
    
    Box regression: (dx, dy, dz, dw, dl, dh, sin(dyaw), cos(dyaw))

    num_anchors_per_cell must equal box_utils.NUM_ANCHORS_PER_CELL (one anchor template
    per class+rotation combo in ANCHOR_CONFIGS, currently 19) -- NOT a generic small
    per-cell count -- since generate_anchors() produces exactly that many anchors per cell.
    """

    def __init__(
        self,
        in_channels: int,
        num_classes: int = NUM_CLASSES,
        num_anchors_per_cell: int = NUM_ANCHORS_PER_CELL,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.num_anchors = num_anchors_per_cell
        
        # Classification branch
        self.cls_head = nn.Conv2d(
            in_channels,
            num_anchors_per_cell * num_classes,
            1
        )
        
        # Box regression branch: dx,dy,dz,dw,dl,dh,sin,cos = 8 values
        self.box_head = nn.Conv2d(
            in_channels,
            num_anchors_per_cell * 8,
            1
        )
        
        # Direction classification (forward/backward)
        self.dir_head = nn.Conv2d(
            in_channels,
            num_anchors_per_cell * 2,  # binary
            1
        )
        
        self._init_weights()

    def _init_weights(self):
        import math
        # Focal loss init: bias toward negative
        bias_init = float(-math.log((1 - 0.01) / 0.01))
        nn.init.constant_(self.cls_head.bias, bias_init)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        B, C, H, W = x.shape
        
        cls = self.cls_head(x)  # (B, A*NC, H, W)
        box = self.box_head(x)  # (B, A*8, H, W)
        
        # Reshape: (B, H, W, A, *)
        cls = cls.permute(0, 2, 3, 1).contiguous()
        cls = cls.view(B, H, W, self.num_anchors, self.num_classes)
        
        box = box.permute(0, 2, 3, 1).contiguous()
        box = box.view(B, H, W, self.num_anchors, 8)
        
        return {'cls_logits': cls, 'box_preds': box}


def lidar_points_to_bev(
    points_list: List[torch.Tensor],
    pfn: 'PillarFeatureNet',
    scatter: 'BEVScatter',
    bev_config: dict,
    max_points_per_pillar: int,
    max_pillars: int,
    device: torch.device,
) -> torch.Tensor:
    """
    Shared LiDAR -> BEV pipeline (voxelize -> PFN encode -> scatter), used by both
    PointPillars (LiDAR-only) and the fusion models so the pipeline isn't duplicated.

    Returns: (B, feat_channels, H, W) BEV pseudo-image.
    """
    from src.utils.bev_utils import voxelize_points

    points_list = [p.to(device) for p in points_list]
    batch_size = len(points_list)

    all_voxels, all_coords, all_num_pts = [], [], []
    for i, pts in enumerate(points_list):
        voxels, coords, num_pts = voxelize_points(
            pts,
            voxel_size=bev_config['voxel_size'],
            point_cloud_range=(
                bev_config['x_range'][0], bev_config['y_range'][0], bev_config['z_range'][0],
                bev_config['x_range'][1], bev_config['y_range'][1], bev_config['z_range'][1],
            ),
            max_points_per_voxel=max_points_per_pillar,
            max_voxels=max_pillars,
        )
        batch_col = torch.full((coords.shape[0], 1), i, dtype=torch.int32)
        all_voxels.append(voxels)
        all_coords.append(torch.cat([batch_col, coords], dim=1))
        all_num_pts.append(num_pts)

    voxels = torch.cat(all_voxels, dim=0).to(device)
    coords = torch.cat(all_coords, dim=0).to(device)
    num_pts = torch.cat(all_num_pts, dim=0).to(device)

    x_min, y_min = bev_config['x_range'][0], bev_config['y_range'][0]
    dx, dy = bev_config['voxel_size'][0], bev_config['voxel_size'][1]

    pillar_x = x_min + (coords[:, 3].float() + 0.5) * dx
    pillar_y = y_min + (coords[:, 2].float() + 0.5) * dy
    pillar_centers = torch.stack([pillar_x, pillar_y], dim=1)

    pillar_features = pfn(voxels, num_pts, pillar_centers)
    return scatter(pillar_features, coords, batch_size)


class PointPillars(nn.Module):
    """
    Complete PointPillars pipeline:
    Point Cloud -> Pillars -> PFN -> BEV scatter -> Backbone -> Detection Head
    """
    
    def __init__(
        self,
        bev_config: dict = None,
        pillar_feat_channels: int = 64,
        backbone_out_channels: int = 384,
        num_classes: int = NUM_CLASSES,
        max_points_per_pillar: int = 32,
        max_pillars: int = 16000,
    ):
        super().__init__()
        self.bev_config = bev_config or DEFAULT_BEV_CONFIG
        self.max_points_per_pillar = max_points_per_pillar
        self.max_pillars = max_pillars
        
        bev_h, bev_w = get_bev_shape(self.bev_config)
        
        self.pfn = PillarFeatureNet(
            in_channels=4,
            feat_channels=pillar_feat_channels,
            max_points=max_points_per_pillar,
        )
        
        self.scatter = BEVScatter(pillar_feat_channels, bev_h, bev_w)
        
        self.backbone = BackboneFPN(
            in_channels=pillar_feat_channels,
            out_channels=backbone_out_channels,
        )
        
        self.head = AnchorHead(
            in_channels=self.backbone.out_channels,
            num_classes=num_classes,
        )
        
        self.bev_h = bev_h
        self.bev_w = bev_w

    def forward(self, batch: Dict) -> Dict[str, torch.Tensor]:
        points_list = batch['points']
        device = next(self.parameters()).device

        bev = lidar_points_to_bev(
            points_list, self.pfn, self.scatter, self.bev_config,
            self.max_points_per_pillar, self.max_pillars, device,
        )  # (B, C, H, W)

        # Backbone + FPN
        feats = self.backbone(bev)  # (B, C', H', W')

        # Detection head
        preds = self.head(feats)

        return preds
