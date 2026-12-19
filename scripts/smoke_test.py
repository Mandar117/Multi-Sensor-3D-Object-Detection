"""
Fast correctness check before committing real training time: loads a couple of mini
samples for each modality, runs one forward+backward step through each model, and
checks that the anchor/prediction shapes line up. Catches integration bugs (like the
AnchorHead/generate_anchors anchor-count mismatch found during this build) in seconds
instead of discovering them mid-training.

Usage:
    python scripts/smoke_test.py --data_root /path/to/nuscenes
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import torch
from torch.utils.data import DataLoader

from src.data.nuscenes_dataset import NuScenesDataset, collate_fn
from src.losses.detection_losses import PointPillarsLoss
from scripts.common_train import build_anchor_tensor, run_nms_and_decode


def check_model(name, model_builder, use_camera, use_lidar, data_root, version, device, image_size):
    print(f"\n{'='*20} {name} {'='*20}")
    ds = NuScenesDataset(data_root, version, 'train', use_camera=use_camera, use_lidar=use_lidar, image_size=image_size)
    loader = DataLoader(ds, batch_size=2, shuffle=False, num_workers=0, collate_fn=collate_fn)
    batch = next(iter(loader))

    model = model_builder().to(device)
    anchors, anchor_class_ids = build_anchor_tensor(device)
    loss_fn = PointPillarsLoss()

    preds = model(batch)
    print(f"  cls_logits shape: {preds['cls_logits'].shape}")
    print(f"  box_preds shape:  {preds['box_preds'].shape}")
    print(f"  anchors shape:    {anchors.shape}")

    losses = loss_fn(preds, batch, anchors, anchor_class_ids)
    losses['total_loss'].backward()
    print(f"  loss: {losses}")

    results = run_nms_and_decode(preds, anchors.view(-1, 7))
    print(f"  decoded detections per sample: {[len(r['boxes']) for r in results]}")
    print(f"  {name}: OK")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_root', type=str, required=True)
    parser.add_argument('--version', type=str, default='v1.0-mini')
    parser.add_argument('--image_h', type=int, default=448)
    parser.add_argument('--image_w', type=int, default=800)
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    image_size = (args.image_h, args.image_w)

    from src.models.lidar.pointpillars import PointPillars
    from src.models.camera.lift_splat import CameraDetector
    from src.models.fusion.feature_fusion import FeatureFusionDetector

    check_model('LiDAR', lambda: PointPillars(), False, True, args.data_root, args.version, device, image_size)
    check_model('Camera', lambda: CameraDetector(image_size=image_size), True, False, args.data_root, args.version, device, image_size)
    check_model('Fusion', lambda: FeatureFusionDetector(image_size=image_size), True, True, args.data_root, args.version, device, image_size)

    print("\nAll smoke tests passed.")


if __name__ == '__main__':
    main()
