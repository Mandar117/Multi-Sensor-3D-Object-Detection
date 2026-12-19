"""
Shared train/eval loop used by train_lidar.py, train_camera.py, and train_fusion.py,
so the three modality variants run the exact same training/eval/checkpointing code
and only differ in which model class + dataset flags (use_lidar/use_camera) they pass in.
This is what makes the ablation table (scripts/run_ablation.py) an apples-to-apples
comparison instead of three separately-drifted training scripts.
"""

import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from pathlib import Path
import wandb
from tqdm import tqdm

from src.data.nuscenes_dataset import NuScenesDataset, collate_fn
from src.losses.detection_losses import PointPillarsLoss
from src.utils.bev_utils import DEFAULT_BEV_CONFIG, get_bev_shape
from src.utils.box_utils import generate_anchors, nms_3d, decode_boxes
from src.eval.metrics import NuScenesMetrics


def build_anchor_tensor(device, bev_config=None):
    """
    Anchors must be generated at the detection head's actual output resolution
    (input BEV grid / BACKBONE_STRIDE), not the raw BEV pseudo-image resolution --
    see the BACKBONE_STRIDE comment in src/models/lidar/pointpillars.py.
    """
    from src.models.lidar.pointpillars import BACKBONE_STRIDE

    cfg = bev_config or DEFAULT_BEV_CONFIG
    H, W = get_bev_shape(cfg)
    H_out, W_out = H // BACKBONE_STRIDE, W // BACKBONE_STRIDE

    anchor_cfg = dict(cfg)
    anchor_cfg['voxel_size'] = (
        cfg['voxel_size'][0] * BACKBONE_STRIDE,
        cfg['voxel_size'][1] * BACKBONE_STRIDE,
        cfg['voxel_size'][2],
    )
    return generate_anchors(H_out, W_out, anchor_cfg, device=device)


def run_nms_and_decode(preds, anchors):
    """Decode box regression + per-class NMS. Returns list of dicts per sample."""
    B, H, W, A, NC = preds['cls_logits'].shape
    anchors_flat = anchors.view(-1, 7)

    results = []
    for b in range(B):
        cls_scores = torch.sigmoid(preds['cls_logits'][b]).view(-1, NC)
        box_preds = preds['box_preds'][b].view(-1, 8)
        decoded_boxes = decode_boxes(box_preds, anchors_flat)

        max_scores, pred_labels = cls_scores.max(dim=-1)
        score_mask = max_scores > 0.05
        if score_mask.sum() == 0:
            results.append({'boxes': torch.zeros(0, 7), 'scores': torch.zeros(0), 'labels': torch.zeros(0, dtype=torch.long)})
            continue

        filtered_boxes = decoded_boxes[score_mask]
        filtered_scores = max_scores[score_mask]
        filtered_labels = pred_labels[score_mask]

        keep_all = []
        for cls_idx in range(NC):
            cls_mask = filtered_labels == cls_idx
            if cls_mask.sum() == 0:
                continue
            keep = nms_3d(filtered_boxes[cls_mask], filtered_scores[cls_mask], iou_threshold=0.1)
            cls_indices = torch.where(cls_mask)[0]
            keep_all.extend(cls_indices[keep].cpu().tolist())

        if len(keep_all) == 0:
            results.append({'boxes': torch.zeros(0, 7), 'scores': torch.zeros(0), 'labels': torch.zeros(0, dtype=torch.long)})
        else:
            keep_tensor = torch.tensor(keep_all, dtype=torch.long)
            results.append({
                'boxes': filtered_boxes[keep_tensor].detach().cpu(),
                'scores': filtered_scores[keep_tensor].detach().cpu(),
                'labels': filtered_labels[keep_tensor].detach().cpu(),
            })
    return results


def train_epoch(model, loader, optimizer, loss_fn, anchors, anchor_class_ids, device, epoch, use_wandb=False, wandb_prefix='train'):
    model.train()
    total_losses = {}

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
        wandb.log({f'{wandb_prefix}/{k}': v for k, v in avg_losses.items()}, step=epoch)
    return avg_losses


@torch.no_grad()
def eval_epoch(model, loader, anchors, device, epoch, use_wandb=False, wandb_prefix='eval'):
    model.eval()
    metrics = NuScenesMetrics()

    for batch in tqdm(loader, desc='Evaluating'):
        preds = model(batch)
        results = run_nms_and_decode(preds, anchors.view(-1, 7) if anchors.dim() > 2 else anchors)

        for res, gt_b, gt_l in zip(results, batch['gt_boxes'], batch['gt_labels']):
            pred_boxes_np = res['boxes'].numpy()
            if pred_boxes_np.shape[0] > 0 and pred_boxes_np.shape[1] == 7:
                pred_boxes_np = np.concatenate([pred_boxes_np, np.zeros((len(pred_boxes_np), 2))], axis=1)

            metrics.update(
                [pred_boxes_np], [res['scores'].numpy()], [res['labels'].numpy()],
                [gt_b.numpy()], [gt_l.numpy()],
            )

    summary = metrics.get_summary()
    metrics.print_summary()
    if use_wandb:
        wandb.log({f'{wandb_prefix}/{k}': v for k, v in summary.items()}, step=epoch)
    return summary


def build_dataloaders(data_root, version, batch_size, workers, use_camera, use_lidar, image_size=(448, 800)):
    train_ds = NuScenesDataset(
        data_root=data_root, version=version, split='train',
        use_camera=use_camera, use_lidar=use_lidar, image_size=image_size,
    )
    val_ds = NuScenesDataset(
        data_root=data_root, version=version, split='val',
        use_camera=use_camera, use_lidar=use_lidar, image_size=image_size,
    )
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=workers,
        collate_fn=collate_fn, pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, num_workers=workers,
        collate_fn=collate_fn,
    )
    return train_loader, val_loader


def run_training(
    model, args, device, use_camera, use_lidar,
    run_tag: str, image_size=(448, 800),
):
    """Shared driver: dataloaders -> optimizer/scheduler -> epoch loop -> checkpointing."""
    if args.use_wandb:
        wandb.init(project=args.project, name=args.run_name, config=vars(args), tags=[run_tag, 'baseline'])

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading datasets...")
    train_loader, val_loader = build_dataloaders(
        args.data_root, args.version, args.batch_size, args.workers, use_camera, use_lidar, image_size
    )

    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,} "
          f"({sum(p.numel() for p in model.parameters() if p.requires_grad):,} trainable)")

    loss_fn = PointPillarsLoss()
    optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr, weight_decay=0.01)
    scheduler = optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.lr, steps_per_epoch=max(len(train_loader), 1), epochs=args.epochs,
    )

    anchors, anchor_class_ids = build_anchor_tensor(device)

    start_epoch = 0
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt['model'])
        optimizer.load_state_dict(ckpt['optimizer'])
        start_epoch = ckpt['epoch'] + 1
        print(f"Resumed from epoch {start_epoch}")

    best_nds = 0.0
    last_summary = {}

    for epoch in range(start_epoch, args.epochs):
        print(f"\n{'='*60}\nEpoch {epoch + 1}/{args.epochs} [{run_tag}]")

        train_losses = train_epoch(model, train_loader, optimizer, loss_fn, anchors, anchor_class_ids, device, epoch, args.use_wandb)
        scheduler.step()
        print(f"Train losses: {train_losses}")

        if (epoch + 1) % args.eval_every == 0 or epoch == args.epochs - 1:
            last_summary = eval_epoch(model, val_loader, anchors, device, epoch, args.use_wandb)
            nds = last_summary.get('NDS', 0)
            if nds > best_nds:
                best_nds = nds
                torch.save({'epoch': epoch, 'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                            'nds': nds, 'summary': last_summary}, out_dir / 'best_model.pth')
                print(f"New best NDS: {nds:.4f} -> saved checkpoint")

        if (epoch + 1) % 10 == 0:
            torch.save({'epoch': epoch, 'model': model.state_dict(), 'optimizer': optimizer.state_dict()},
                        out_dir / f'epoch_{epoch}.pth')

    print(f"\nTraining complete [{run_tag}]. Best NDS: {best_nds:.4f}")
    if args.use_wandb:
        wandb.finish()
    return best_nds, last_summary
