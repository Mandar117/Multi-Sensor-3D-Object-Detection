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
import torch.optim as optim
from torch.utils.data import DataLoader
from pathlib import Path
import wandb
import numpy as np
from tqdm import tqdm

from src.data.nuscenes_dataset import NuScenesDataset, collate_fn
from src.models.lidar.pointpillars import PointPillars
from src.losses.detection_losses import PointPillarsLoss
from src.utils.bev_utils import DEFAULT_BEV_CONFIG, get_bev_shape
from src.utils.box_utils import generate_anchors, nms_3d, decode_boxes, DETECTION_CLASSES, ANCHOR_CONFIGS
from src.eval.metrics import NuScenesMetrics


def parse_args():
    parser = argparse.ArgumentParser(description='Train PointPillars on nuScenes')
    parser.add_argument('--data_root', type=str, required=True, help='Path to nuScenes data')
    parser.add_argument('--version', type=str, default='v1.0-mini')
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--batch_size', type=int, default=4)
    parser.add_argument('--lr', type=float, default=2e-4)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--output_dir', type=str, default='experiments/pointpillars')
    parser.add_argument('--use_wandb', action='store_true')
    parser.add_argument('--project', type=str, default='nuscenes-3d-detection')
    parser.add_argument('--run_name', type=str, default='pointpillars_baseline')
    parser.add_argument('--resume', type=str, default=None, help='Checkpoint path to resume')
    return parser.parse_args()


def build_anchor_tensor(device, bev_config=None):
    """Build flat anchor tensor for training."""
    cfg = bev_config or DEFAULT_BEV_CONFIG
    H, W = get_bev_shape(cfg)
    anchors, anchor_class_ids = generate_anchors(H, W, cfg, device=device)
    return anchors, anchor_class_ids


def run_nms_and_decode(preds, anchors):
    """
    Post-process model predictions: decode boxes + NMS.
    
    Returns list of dicts with 'boxes', 'scores', 'labels' per sample.
    """
    from src.utils.box_utils import decode_boxes, nms_3d
    import torch.nn.functional as F
    
    B, H, W, A, NC = preds['cls_logits'].shape
    anchors_flat = anchors.view(-1, 7)
    
    results = []
    
    for b in range(B):
        cls_scores = torch.sigmoid(preds['cls_logits'][b]).view(-1, NC)  # (H*W*A, NC)
        box_preds = preds['box_preds'][b].view(-1, 8)
        
        decoded_boxes = decode_boxes(box_preds, anchors_flat)  # (H*W*A, 7)
        
        # Get max class score per anchor
        max_scores, pred_labels = cls_scores.max(dim=-1)  # (H*W*A,)
        
        # Pre-filter low-score boxes
        score_mask = max_scores > 0.05
        if score_mask.sum() == 0:
            results.append({
                'boxes': torch.zeros(0, 7),
                'scores': torch.zeros(0),
                'labels': torch.zeros(0, dtype=torch.long),
            })
            continue
        
        filtered_boxes = decoded_boxes[score_mask]
        filtered_scores = max_scores[score_mask]
        filtered_labels = pred_labels[score_mask]
        
        # Per-class NMS
        keep_all = []
        for cls_idx in range(NC):
            cls_mask = filtered_labels == cls_idx
            if cls_mask.sum() == 0:
                continue
            cls_boxes = filtered_boxes[cls_mask]
            cls_scores_c = filtered_scores[cls_mask]
            keep = nms_3d(cls_boxes, cls_scores_c, iou_threshold=0.1)
            
            # Map back to filtered indices
            cls_indices = torch.where(cls_mask)[0]
            keep_all.extend(cls_indices[keep].cpu().tolist())
        
        if len(keep_all) == 0:
            results.append({
                'boxes': torch.zeros(0, 7),
                'scores': torch.zeros(0),
                'labels': torch.zeros(0, dtype=torch.long),
            })
        else:
            keep_tensor = torch.tensor(keep_all, dtype=torch.long)
            results.append({
                'boxes': filtered_boxes[keep_tensor].detach().cpu(),
                'scores': filtered_scores[keep_tensor].detach().cpu(),
                'labels': filtered_labels[keep_tensor].detach().cpu(),
            })
    
    return results


def train_epoch(model, loader, optimizer, loss_fn, anchors, anchor_class_ids, device, epoch, use_wandb=False):
    model.train()
    total_losses = {'total_loss': 0, 'cls_loss': 0, 'loc_loss': 0}
    
    pbar = tqdm(loader, desc=f'Epoch {epoch}')
    for batch in pbar:
        optimizer.zero_grad()
        
        preds = model(batch)
        losses = loss_fn(preds, batch, anchors, anchor_class_ids)
        
        losses['total_loss'].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
        optimizer.step()
        
        for k, v in losses.items():
            total_losses[k] = total_losses.get(k, 0) + v.item()
        
        pbar.set_postfix({k: f'{v:.4f}' for k, v in losses.items()})
    
    avg_losses = {k: v / len(loader) for k, v in total_losses.items()}
    
    if use_wandb:
        wandb.log({f'train/{k}': v for k, v in avg_losses.items()}, step=epoch)
    
    return avg_losses


@torch.no_grad()
def eval_epoch(model, loader, anchors, device, epoch, use_wandb=False):
    model.eval()
    metrics = NuScenesMetrics()
    
    for batch in tqdm(loader, desc='Evaluating'):
        preds = model(batch)
        results = run_nms_and_decode(preds, anchors.view(-1, 7) if anchors.dim() > 2 else anchors)
        
        # Collect GT
        for i, (res, gt_b, gt_l) in enumerate(zip(results, batch['gt_boxes'], batch['gt_labels'])):
            # Pad to 9D if needed
            pred_boxes_np = res['boxes'].numpy()
            if pred_boxes_np.shape[0] > 0 and pred_boxes_np.shape[1] == 7:
                # Append zeros for velocity
                pred_boxes_np = np.concatenate([pred_boxes_np, np.zeros((len(pred_boxes_np), 2))], axis=1)
            
            gt_np = gt_b.numpy()
            
            metrics.update(
                [pred_boxes_np],
                [res['scores'].numpy()],
                [res['labels'].numpy()],
                [gt_np],
                [gt_l.numpy()],
            )
    
    summary = metrics.get_summary()
    metrics.print_summary()
    
    if use_wandb:
        wandb.log({f'eval/{k}': v for k, v in summary.items()}, step=epoch)
    
    return summary


def main():
    args = parse_args()
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Init W&B
    if args.use_wandb:
        wandb.init(
            project=args.project,
            name=args.run_name,
            config=vars(args),
            tags=['lidar', 'pointpillars', 'baseline'],
        )
    
    # Output dir
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    
    # Dataset
    print("Loading datasets...")
    train_ds = NuScenesDataset(
        data_root=args.data_root,
        version=args.version,
        split='train',
        use_camera=False,
        use_lidar=True,
    )
    val_ds = NuScenesDataset(
        data_root=args.data_root,
        version=args.version,
        split='val',
        use_camera=False,
        use_lidar=True,
    )
    
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size,
        shuffle=True, num_workers=args.workers,
        collate_fn=collate_fn, pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size,
        shuffle=False, num_workers=args.workers,
        collate_fn=collate_fn,
    )
    
    # Model
    model = PointPillars().to(device)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Loss and optimizer
    loss_fn = PointPillarsLoss()
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.lr,
        steps_per_epoch=len(train_loader),
        epochs=args.epochs,
    )
    
    # Build anchor tensor
    anchors, anchor_class_ids = build_anchor_tensor(device)
    
    # Resume
    start_epoch = 0
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt['model'])
        optimizer.load_state_dict(ckpt['optimizer'])
        start_epoch = ckpt['epoch'] + 1
        print(f"Resumed from epoch {start_epoch}")
    
    # Training loop
    best_nds = 0.0
    
    for epoch in range(start_epoch, args.epochs):
        print(f"\n{'='*60}")
        print(f"Epoch {epoch + 1}/{args.epochs}")
        
        train_losses = train_epoch(
            model, train_loader, optimizer, loss_fn,
            anchors, anchor_class_ids, device, epoch, args.use_wandb
        )
        
        scheduler.step()
        
        print(f"Train losses: {train_losses}")
        
        # Eval every 5 epochs
        if (epoch + 1) % 5 == 0 or epoch == args.epochs - 1:
            eval_summary = eval_epoch(model, val_loader, anchors, device, epoch, args.use_wandb)
            
            nds = eval_summary.get('NDS', 0)
            if nds > best_nds:
                best_nds = nds
                torch.save({
                    'epoch': epoch,
                    'model': model.state_dict(),
                    'optimizer': optimizer.state_dict(),
                    'nds': nds,
                    'summary': eval_summary,
                }, out_dir / 'best_model.pth')
                print(f"New best NDS: {nds:.4f} -> saved checkpoint")
        
        # Save periodic checkpoint
        if (epoch + 1) % 10 == 0:
            torch.save({
                'epoch': epoch,
                'model': model.state_dict(),
                'optimizer': optimizer.state_dict(),
            }, out_dir / f'epoch_{epoch}.pth')
    
    print(f"\nTraining complete. Best NDS: {best_nds:.4f}")
    if args.use_wandb:
        wandb.finish()


if __name__ == '__main__':
    main()
