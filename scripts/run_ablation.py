"""
Ablation + failure-mode report: evaluates the trained LiDAR-only, camera-only, and
feature-fusion checkpoints on the same val split, plus late-fusion of the two
single-modality checkpoints' outputs, plus a "missing sensor" robustness check
(feed the fusion model a zeroed-out camera or LiDAR branch) to see how gracefully
it degrades versus failing outright.

Usage:
    python scripts/run_ablation.py --data_root /path/to/nuscenes --version v1.0-mini \
        --lidar_ckpt experiments/pointpillars/best_model.pth \
        --camera_ckpt experiments/camera/best_model.pth \
        --fusion_ckpt experiments/fusion/best_model.pth \
        --out results/ablation_summary.md
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import numpy as np
import torch
from torch.utils.data import DataLoader

from src.data.nuscenes_dataset import NuScenesDataset, collate_fn
from src.eval.metrics import NuScenesMetrics
from src.models.lidar.pointpillars import PointPillars
from src.models.camera.lift_splat import CameraDetector
from src.models.fusion.feature_fusion import FeatureFusionDetector
from src.models.fusion.late_fusion import late_fuse_detections
from scripts.common_train import build_anchor_tensor, run_nms_and_decode


def parse_args():
    parser = argparse.ArgumentParser(description='Run the modality ablation + missing-sensor robustness check')
    parser.add_argument('--data_root', type=str, required=True)
    parser.add_argument('--version', type=str, default='v1.0-mini')
    parser.add_argument('--lidar_ckpt', type=str, default=None)
    parser.add_argument('--camera_ckpt', type=str, default=None)
    parser.add_argument('--fusion_ckpt', type=str, default=None)
    parser.add_argument('--batch_size', type=int, default=2)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--image_h', type=int, default=448)
    parser.add_argument('--image_w', type=int, default=800)
    parser.add_argument('--out', type=str, default='results/ablation_summary.md')
    return parser.parse_args()


def load_model(ckpt_path, builder, device):
    model = builder().to(device)
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt['model'])
    model.eval()
    return model


@torch.no_grad()
def eval_single(model, loader, anchors, device, zero_camera=False, zero_lidar=False):
    metrics = NuScenesMetrics()
    for batch in loader:
        if zero_camera and 'images' in batch:
            batch = dict(batch)
            batch['images'] = torch.zeros_like(batch['images'])
        if zero_lidar and 'points' in batch:
            batch = dict(batch)
            batch['points'] = [torch.zeros(1, 4) for _ in batch['points']]

        preds = model(batch)
        results = run_nms_and_decode(preds, anchors.view(-1, 7))

        for res, gt_b, gt_l in zip(results, batch['gt_boxes'], batch['gt_labels']):
            pred_np = res['boxes'].numpy()
            if pred_np.shape[0] > 0 and pred_np.shape[1] == 7:
                pred_np = np.concatenate([pred_np, np.zeros((len(pred_np), 2))], axis=1)
            metrics.update([pred_np], [res['scores'].numpy()], [res['labels'].numpy()], [gt_b.numpy()], [gt_l.numpy()])
    return metrics.get_summary()


@torch.no_grad()
def eval_late_fusion(lidar_model, camera_model, lidar_loader, camera_loader, anchors, device):
    """Late-fuse per-sample outputs of two independently-run single-modality models."""
    metrics = NuScenesMetrics()
    for lidar_batch, camera_batch in zip(lidar_loader, camera_loader):
        lidar_preds = lidar_model(lidar_batch)
        camera_preds = camera_model(camera_batch)
        lidar_results = run_nms_and_decode(lidar_preds, anchors.view(-1, 7))
        camera_results = run_nms_and_decode(camera_preds, anchors.view(-1, 7))

        for l_res, c_res, gt_b, gt_l in zip(lidar_results, camera_results, lidar_batch['gt_boxes'], lidar_batch['gt_labels']):
            l_det = {'boxes': l_res['boxes'].numpy(), 'scores': l_res['scores'].numpy(), 'labels': l_res['labels'].numpy()}
            c_det = {'boxes': c_res['boxes'].numpy(), 'scores': c_res['scores'].numpy(), 'labels': c_res['labels'].numpy()}
            fused = late_fuse_detections(l_det, c_det)

            pred_np = fused['boxes']
            if pred_np.shape[0] > 0 and pred_np.shape[1] == 7:
                pred_np = np.concatenate([pred_np, np.zeros((len(pred_np), 2))], axis=1)
            metrics.update([pred_np], [fused['scores']], [fused['labels']], [gt_b.numpy()], [gt_l.numpy()])
    return metrics.get_summary()


def fmt_row(name, summary):
    if summary is None:
        return f"| {name} | N/A | N/A | not run |"
    return f"| {name} | {summary['mAP']:.4f} | {summary['NDS']:.4f} | mATE={summary['mATE']:.2f} mASE={summary['mASE']:.2f} mAOE={summary['mAOE']:.2f} |"


def main():
    args = parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    image_size = (args.image_h, args.image_w)
    anchors, _ = build_anchor_tensor(device)

    rows = []

    lidar_model = camera_model = fusion_model = None

    if args.lidar_ckpt:
        lidar_model = load_model(args.lidar_ckpt, lambda: PointPillars(), device)
        lidar_ds = NuScenesDataset(args.data_root, args.version, 'val', use_camera=False, use_lidar=True, image_size=image_size)
        lidar_loader = DataLoader(lidar_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers, collate_fn=collate_fn)
        rows.append(('LiDAR-only (PointPillars)', eval_single(lidar_model, lidar_loader, anchors, device)))

    if args.camera_ckpt:
        camera_model = load_model(args.camera_ckpt, lambda: CameraDetector(image_size=image_size), device)
        camera_ds = NuScenesDataset(args.data_root, args.version, 'val', use_camera=True, use_lidar=False, image_size=image_size)
        camera_loader = DataLoader(camera_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers, collate_fn=collate_fn)
        rows.append(('Camera-only (Lift-Splat)', eval_single(camera_model, camera_loader, anchors, device)))

    if args.lidar_ckpt and args.camera_ckpt:
        lidar_ds2 = NuScenesDataset(args.data_root, args.version, 'val', use_camera=False, use_lidar=True, image_size=image_size)
        camera_ds2 = NuScenesDataset(args.data_root, args.version, 'val', use_camera=True, use_lidar=False, image_size=image_size)
        lidar_loader2 = DataLoader(lidar_ds2, batch_size=args.batch_size, shuffle=False, num_workers=0, collate_fn=collate_fn)
        camera_loader2 = DataLoader(camera_ds2, batch_size=args.batch_size, shuffle=False, num_workers=0, collate_fn=collate_fn)
        rows.append(('Late Fusion (post-hoc merge)', eval_late_fusion(lidar_model, camera_model, lidar_loader2, camera_loader2, anchors, device)))

    if args.fusion_ckpt:
        fusion_model = load_model(args.fusion_ckpt, lambda: FeatureFusionDetector(image_size=image_size), device)
        fusion_ds = NuScenesDataset(args.data_root, args.version, 'val', use_camera=True, use_lidar=True, image_size=image_size)
        fusion_loader = DataLoader(fusion_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers, collate_fn=collate_fn)
        rows.append(('Feature Fusion', eval_single(fusion_model, fusion_loader, anchors, device)))

        # Missing-sensor robustness: same fusion model, one branch zeroed at inference time.
        rows.append(('Feature Fusion (camera dropped out)', eval_single(fusion_model, fusion_loader, anchors, device, zero_camera=True)))
        rows.append(('Feature Fusion (LiDAR dropped out)', eval_single(fusion_model, fusion_loader, anchors, device, zero_lidar=True)))

    lines = [
        "# Ablation Results\n",
        "| Model | mAP | NDS | TP errors |",
        "|---|---|---|---|",
    ]
    for name, summary in rows:
        lines.append(fmt_row(name, summary))
    lines.append("\n*NDS here excludes the attribute-error term (mAAE); this project has no "
                 "attribute-classification head; see src/eval/metrics.py docstring.*")

    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    with open(args.out, 'w') as f:
        f.write('\n'.join(lines) + '\n')

    print('\n'.join(lines))
    print(f"\nSaved to {args.out}")


if __name__ == '__main__':
    main()
