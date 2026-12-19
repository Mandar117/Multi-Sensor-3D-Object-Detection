"""
Feature-level camera-LiDAR fusion.

Both branches produce a BEV pseudo-image on the *same* grid (same x/y range and
voxel size): the LiDAR branch's PillarFeatureNet+BEVScatter, and the camera
branch's LiftSplatEncoder. They're concatenated channel-wise before the shared
BackboneFPN + AnchorHead, so the detection head sees one fused representation
rather than being trained/ensembled after the fact (contrast with late_fusion.py).
"""

import torch
import torch.nn as nn
from typing import Tuple

from src.utils.bev_utils import DEFAULT_BEV_CONFIG, get_bev_shape
from src.models.lidar.pointpillars import (
    PillarFeatureNet, BEVScatter, BackboneFPN, AnchorHead, NUM_CLASSES, lidar_points_to_bev,
)
from src.models.camera.lift_splat import LiftSplatEncoder


class FeatureFusionDetector(nn.Module):
    def __init__(
        self,
        bev_config: dict = None,
        pillar_feat_channels: int = 64,
        context_channels: int = 32,
        backbone_out_channels: int = 384,
        max_points_per_pillar: int = 32,
        max_pillars: int = 16000,
        image_size: Tuple[int, int] = (448, 800),
        num_depth_bins: int = 24,
        pretrained_backbone: bool = True,
        freeze_image_backbone: bool = True,
    ):
        super().__init__()
        self.bev_config = bev_config or DEFAULT_BEV_CONFIG
        self.max_points_per_pillar = max_points_per_pillar
        self.max_pillars = max_pillars

        bev_h, bev_w = get_bev_shape(self.bev_config)

        # LiDAR branch
        self.pfn = PillarFeatureNet(in_channels=4, feat_channels=pillar_feat_channels, max_points=max_points_per_pillar)
        self.scatter = BEVScatter(pillar_feat_channels, bev_h, bev_w)

        # Camera branch
        self.camera_encoder = LiftSplatEncoder(
            self.bev_config, image_size, num_depth_bins, (2.0, 50.0), context_channels, pretrained_backbone
        )
        if freeze_image_backbone:
            for p in self.camera_encoder.backbone.parameters():
                p.requires_grad_(False)

        fused_channels = pillar_feat_channels + context_channels
        self.backbone = BackboneFPN(in_channels=fused_channels, out_channels=backbone_out_channels)
        self.head = AnchorHead(in_channels=self.backbone.out_channels, num_classes=NUM_CLASSES)

    def forward(self, batch: dict) -> dict:
        device = next(self.parameters()).device

        lidar_bev = lidar_points_to_bev(
            batch['points'], self.pfn, self.scatter, self.bev_config,
            self.max_points_per_pillar, self.max_pillars, device,
        )  # (B, pillar_feat_channels, H, W)

        camera_bev = self.camera_encoder(
            batch['images'].to(device), batch['intrinsics'].to(device), batch['extrinsics'].to(device)
        )  # (B, context_channels, H, W)

        fused = torch.cat([lidar_bev, camera_bev], dim=1)
        feats = self.backbone(fused)
        return self.head(feats)
