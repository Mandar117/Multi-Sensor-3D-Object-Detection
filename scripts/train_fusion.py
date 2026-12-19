"""
Training script for the feature-level camera-LiDAR fusion detector on nuScenes.

Usage:
    python scripts/train_fusion.py --data_root /path/to/nuscenes --version v1.0-mini
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import torch

from src.models.fusion.feature_fusion import FeatureFusionDetector
from scripts.common_train import run_training


def parse_args():
    parser = argparse.ArgumentParser(description='Train feature-level fusion detector on nuScenes')
    parser.add_argument('--data_root', type=str, required=True)
    parser.add_argument('--version', type=str, default='v1.0-mini')
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--batch_size', type=int, default=2, help='Both branches run per sample: heaviest VRAM footprint of the three')
    parser.add_argument('--lr', type=float, default=2e-4)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--eval_every', type=int, default=5)
    parser.add_argument('--output_dir', type=str, default='experiments/fusion')
    parser.add_argument('--use_wandb', action='store_true')
    parser.add_argument('--project', type=str, default='nuscenes-3d-detection')
    parser.add_argument('--run_name', type=str, default='feature_fusion')
    parser.add_argument('--resume', type=str, default=None)
    parser.add_argument('--image_h', type=int, default=448)
    parser.add_argument('--image_w', type=int, default=800)
    parser.add_argument('--freeze_image_backbone', action='store_true', default=True)
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    image_size = (args.image_h, args.image_w)
    model = FeatureFusionDetector(image_size=image_size, freeze_image_backbone=args.freeze_image_backbone).to(device)
    run_training(model, args, device, use_camera=True, use_lidar=True, run_tag='fusion', image_size=image_size)


if __name__ == '__main__':
    main()
