"""
Lift-Splat-Shoot style multi-camera 3D detection.
Philion & Fidler, 2020 - https://arxiv.org/abs/2008.05711

Lifts 2D image features into 3D using a predicted per-pixel depth distribution,
then splats (scatter-sums) them into the *same* BEV grid used by the LiDAR branch
(src/models/lidar/pointpillars.py), so camera and LiDAR BEV features are spatially
aligned and can be concatenated directly for fusion.

Simplifications vs. the original paper, stated honestly rather than hidden:
- Voxel pooling here is a plain scatter-add (`index_add_`) over a flattened BEV
  index, not the paper's "cumsum trick" (which trades a sort+cumsum for lower peak
  memory on large-scale deployments). Simpler to implement correctly; acceptable
  memory at this project's BEV/image resolution.
- Depth is a categorical distribution over fixed bins, supervised only implicitly
  through the downstream detection loss (no separate depth-supervision signal from
  projected LiDAR, which this project doesn't build out).
"""

import torch
import torch.nn as nn
import torchvision
from typing import Tuple

from src.utils.bev_utils import DEFAULT_BEV_CONFIG, get_bev_shape


class ImageBackbone(nn.Module):
    """ResNet-18 truncated after layer3 (stride 16), ImageNet-pretrained."""

    def __init__(self, pretrained: bool = True):
        super().__init__()
        weights = torchvision.models.ResNet18_Weights.DEFAULT if pretrained else None
        resnet = torchvision.models.resnet18(weights=weights)
        self.stem = nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu, resnet.maxpool)
        self.layer1 = resnet.layer1
        self.layer2 = resnet.layer2
        self.layer3 = resnet.layer3
        self.out_channels = 256  # resnet18 layer3 output channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        return x  # (B*N, 256, H/16, W/16)


class DepthContextHead(nn.Module):
    """Predicts a per-pixel depth distribution (D bins) and a C-channel context feature."""

    def __init__(self, in_channels: int, num_depth_bins: int, context_channels: int):
        super().__init__()
        self.num_depth_bins = num_depth_bins
        self.context_channels = context_channels
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, num_depth_bins + context_channels, 1),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        out = self.net(x)
        depth_logits = out[:, :self.num_depth_bins]
        context = out[:, self.num_depth_bins:]
        depth_probs = depth_logits.softmax(dim=1)
        return depth_probs, context


def make_frustum(feat_h: int, feat_w: int, image_size: Tuple[int, int], depth_bins: torch.Tensor) -> torch.Tensor:
    """Fixed (D, Hf, Wf, 3) frustum of (u, v, depth) points in original-image pixel coords."""
    img_h, img_w = image_size

    ys = (torch.arange(feat_h, dtype=torch.float32) + 0.5) * (img_h / feat_h)
    xs = (torch.arange(feat_w, dtype=torch.float32) + 0.5) * (img_w / feat_w)

    d_grid, y_grid, x_grid = torch.meshgrid(depth_bins, ys, xs, indexing='ij')  # (D, Hf, Wf)
    return torch.stack([x_grid, y_grid, d_grid], dim=-1)  # (D, Hf, Wf, 3) = (u, v, depth)


class LiftSplatEncoder(nn.Module):
    """Multi-camera images -> BEV pseudo-image, aligned to the LiDAR branch's BEV grid."""

    def __init__(
        self,
        bev_config: dict = None,
        image_size: Tuple[int, int] = (448, 800),
        num_depth_bins: int = 24,
        depth_range: Tuple[float, float] = (2.0, 50.0),
        context_channels: int = 32,
        pretrained_backbone: bool = True,
    ):
        super().__init__()
        self.bev_config = bev_config or DEFAULT_BEV_CONFIG
        self.image_size = image_size
        self.context_channels = context_channels

        self.backbone = ImageBackbone(pretrained=pretrained_backbone)
        self.head = DepthContextHead(self.backbone.out_channels, num_depth_bins, context_channels)

        self.register_buffer('depth_bins', torch.linspace(depth_range[0], depth_range[1], num_depth_bins))
        self.bev_h, self.bev_w = get_bev_shape(self.bev_config)
        self._frustum = None  # built lazily once feature-map size is known

    def _get_frustum(self, feat_h: int, feat_w: int, device) -> torch.Tensor:
        if self._frustum is None or self._frustum.shape[1] != feat_h or self._frustum.shape[2] != feat_w:
            self._frustum = make_frustum(feat_h, feat_w, self.image_size, self.depth_bins.detach().cpu()).to(device)
        return self._frustum

    def forward(
        self,
        images: torch.Tensor,       # (B, N_cam, 3, H, W)
        intrinsics: torch.Tensor,   # (B, N_cam, 3, 3)
        extrinsics: torch.Tensor,   # (B, N_cam, 4, 4) camera-to-ego
    ) -> torch.Tensor:
        B, N, C, H, W = images.shape
        device = images.device

        feats = self.backbone(images.reshape(B * N, C, H, W))   # (B*N, 256, Hf, Wf)
        depth_probs, context = self.head(feats)                  # (B*N, D, Hf, Wf), (B*N, Cc, Hf, Wf)

        D, Hf, Wf = depth_probs.shape[1], depth_probs.shape[2], depth_probs.shape[3]

        # Outer product: context feature at each depth bin, weighted by that bin's probability.
        lifted = depth_probs.unsqueeze(1) * context.unsqueeze(2)          # (B*N, Cc, D, Hf, Wf)
        lifted_flat = lifted.permute(0, 2, 3, 4, 1).reshape(B * N, D * Hf * Wf, self.context_channels)

        frustum = self._get_frustum(Hf, Wf, device)                       # (D, Hf, Wf, 3) = (u, v, depth)
        pts_img = torch.stack([
            frustum[..., 0] * frustum[..., 2],   # u * depth
            frustum[..., 1] * frustum[..., 2],   # v * depth
            frustum[..., 2],                     # depth
        ], dim=-1).reshape(-1, 3)                                         # (D*Hf*Wf, 3)

        K_inv = torch.inverse(intrinsics.reshape(B * N, 3, 3))            # (B*N, 3, 3)
        cam_xyz = torch.einsum('bij,pj->bpi', K_inv, pts_img)             # (B*N, P, 3)
        cam_xyz_h = torch.cat([cam_xyz, torch.ones_like(cam_xyz[..., :1])], dim=-1)  # (B*N, P, 4)

        E = extrinsics.reshape(B * N, 4, 4)                                # camera-to-ego
        ego_xyz = torch.einsum('bij,bpj->bpi', E, cam_xyz_h)[..., :3]      # (B*N, P, 3)

        cfg = self.bev_config
        x_min, y_min = cfg['x_range'][0], cfg['y_range'][0]
        dx, dy = cfg['voxel_size'][0], cfg['voxel_size'][1]

        xi = ((ego_xyz[..., 0] - x_min) / dx).long()
        yi = ((ego_xyz[..., 1] - y_min) / dy).long()
        valid = (xi >= 0) & (xi < self.bev_w) & (yi >= 0) & (yi < self.bev_h)

        bev = torch.zeros(B, self.context_channels, self.bev_h, self.bev_w, device=device, dtype=lifted.dtype)

        for b in range(B):
            batch_bev_flat = torch.zeros(
                self.context_channels, self.bev_h * self.bev_w, device=device, dtype=lifted.dtype
            )
            for n in range(N):
                idx = b * N + n
                v = valid[idx]
                if v.sum() == 0:
                    continue
                flat_idx = yi[idx][v] * self.bev_w + xi[idx][v]
                batch_bev_flat.index_add_(1, flat_idx, lifted_flat[idx][v].t())
            bev[b] = batch_bev_flat.view(self.context_channels, self.bev_h, self.bev_w)

        return bev  # (B, context_channels, bev_h, bev_w)


class CameraDetector(nn.Module):
    """Standalone camera-only 3D detector: LiftSplatEncoder + the shared BackboneFPN/AnchorHead."""

    def __init__(
        self,
        bev_config: dict = None,
        image_size: Tuple[int, int] = (448, 800),
        num_depth_bins: int = 24,
        context_channels: int = 32,
        backbone_out_channels: int = 384,
        pretrained_backbone: bool = True,
        freeze_image_backbone: bool = True,
    ):
        super().__init__()
        from src.models.lidar.pointpillars import BackboneFPN, AnchorHead, NUM_CLASSES

        self.encoder = LiftSplatEncoder(
            bev_config, image_size, num_depth_bins, (2.0, 50.0), context_channels, pretrained_backbone
        )
        if freeze_image_backbone:
            for p in self.encoder.backbone.parameters():
                p.requires_grad_(False)

        self.backbone = BackboneFPN(in_channels=context_channels, out_channels=backbone_out_channels)
        self.head = AnchorHead(in_channels=self.backbone.out_channels, num_classes=NUM_CLASSES)

    def forward(self, batch: dict) -> dict:
        device = next(self.parameters()).device
        bev = self.encoder(
            batch['images'].to(device), batch['intrinsics'].to(device), batch['extrinsics'].to(device)
        )
        feats = self.backbone(bev)
        return self.head(feats)
