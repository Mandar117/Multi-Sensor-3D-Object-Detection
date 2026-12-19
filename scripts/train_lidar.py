"""
Training script for PointPillars LiDAR baseline on nuScenes.

Usage:
    python scripts/train_lidar.py --data_root /path/to/nuscenes --version v1.0-mini
    python scripts/train_lidar.py --data_root /path/to/nuscenes --version v1.0-trainval --epochs 20
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import torch

from src.models.lidar.pointpillars import PointPillars
from scripts.common_train import run_training


def parse_args():
    parser = argparse.ArgumentParser(description='Train PointPillars on nuScenes')
    parser.add_argument('--data_root', type=str, required=True, help='Path to nuScenes data')
    parser.add_argument('--version', type=str, default='v1.0-mini')
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--batch_size', type=int, default=4)
    parser.add_argument('--lr', type=float, default=2e-4)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--eval_every', type=int, default=5)
    parser.add_argument('--output_dir', type=str, default='experiments/pointpillars')
    parser.add_argument('--use_wandb', action='store_true')
    parser.add_argument('--project', type=str, default='nuscenes-3d-detection')
    parser.add_argument('--run_name', type=str, default='pointpillars_baseline')
    parser.add_argument('--resume', type=str, default=None, help='Checkpoint path to resume')
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    model = PointPillars().to(device)
    run_training(model, args, device, use_camera=False, use_lidar=True, run_tag='lidar')


if __name__ == '__main__':
    main()
