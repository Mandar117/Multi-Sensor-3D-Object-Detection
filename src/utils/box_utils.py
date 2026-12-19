"""
3D NMS and Anchor Generation for BEV detection.

Key operations:
- Anchor generation on BEV grid for each class
- IoU computation in BEV (rotated boxes)
- 3D NMS using BEV IoU + height overlap
"""

import torch
import numpy as np
from typing import List, Tuple, Dict


# Per-class anchor sizes (w, l, h) and z-center, from nuScenes stats
ANCHOR_CONFIGS = {
    'car':                   {'size': [1.97, 4.63, 1.74], 'z': -0.9, 'rotations': [0, 1.5708]},
    'truck':                 {'size': [2.51, 6.93, 2.84], 'z': -0.6, 'rotations': [0, 1.5708]},
    'bus':                   {'size': [2.94, 11.19, 3.47], 'z': -0.35, 'rotations': [0, 1.5708]},
    'trailer':               {'size': [2.85, 12.29, 3.89], 'z': -0.20, 'rotations': [0, 1.5708]},
    'construction_vehicle':  {'size': [2.64, 6.37, 3.19], 'z': -0.35, 'rotations': [0, 1.5708]},
    'pedestrian':            {'size': [0.67, 0.73, 1.77], 'z': -0.93, 'rotations': [0, 1.5708]},
    'motorcycle':            {'size': [0.76, 2.11, 1.46], 'z': -1.18, 'rotations': [0, 1.5708]},
    'bicycle':               {'size': [0.60, 1.76, 1.28], 'z': -1.18, 'rotations': [0, 1.5708]},
    'traffic_cone':          {'size': [0.41, 0.41, 1.07], 'z': -1.28, 'rotations': [0]},
    'barrier':               {'size': [2.53, 0.50, 0.98], 'z': -1.33, 'rotations': [0, 1.5708]},
}

DETECTION_CLASSES = list(ANCHOR_CONFIGS.keys())

# generate_anchors() below produces exactly one anchor template per (class, rotation)
# combination in ANCHOR_CONFIGS -- NOT a fixed 2-per-cell generic grid. The detection
# head's num_anchors_per_cell must match this exactly, or box_preds/anchors shapes
# mismatch at the very first training step. See AnchorHead in pointpillars.py.
NUM_ANCHORS_PER_CELL = sum(len(cfg['rotations']) for cfg in ANCHOR_CONFIGS.values())


def generate_anchors(
    bev_h: int,
    bev_w: int,
    bev_config: dict,
    device: str = 'cpu',
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Generate all anchors on the BEV grid.
    
    Returns:
        anchors: (H, W, num_anchors, 7) tensor [x,y,z,w,l,h,yaw]
        anchor_class_ids: (num_anchors,) tensor
    """
    x_min, x_max = bev_config['x_range']
    y_min, y_max = bev_config['y_range']
    dx, dy = bev_config['voxel_size'][0], bev_config['voxel_size'][1]
    
    # BEV grid centers
    xs = torch.arange(bev_w, dtype=torch.float32) * dx + x_min + dx / 2
    ys = torch.arange(bev_h, dtype=torch.float32) * dy + y_min + dy / 2
    
    ys_grid, xs_grid = torch.meshgrid(ys, xs, indexing='ij')  # (H, W)
    
    all_anchors = []
    all_class_ids = []
    
    for class_idx, (class_name, cfg) in enumerate(ANCHOR_CONFIGS.items()):
        w, l, h = cfg['size']
        z = cfg['z']
        for rot in cfg['rotations']:
            # Build anchor tensor: (H, W, 7)
            anchor = torch.zeros(bev_h, bev_w, 7, dtype=torch.float32)
            anchor[:, :, 0] = xs_grid
            anchor[:, :, 1] = ys_grid
            anchor[:, :, 2] = z
            anchor[:, :, 3] = w
            anchor[:, :, 4] = l
            anchor[:, :, 5] = h
            anchor[:, :, 6] = rot
            
            all_anchors.append(anchor)
            all_class_ids.append(class_idx)
    
    anchors = torch.stack(all_anchors, dim=2)  # (H, W, num_anchors, 7)
    class_ids = torch.tensor(all_class_ids, dtype=torch.long)
    
    return anchors.to(device), class_ids.to(device)

def bev_iou_rotated(boxes1: torch.Tensor, boxes2: torch.Tensor) -> torch.Tensor:

    """
    Approximate IoU for rotated BEV boxes.
    Uses axis-aligned bounding box as approximation (fast but imprecise for rotated boxes).
    For production, use a proper rotated IoU kernel.
    
    Args:
        boxes1: (N, 7) [x,y,z,w,l,h,yaw]
        boxes2: (M, 7) [x,y,z,w,l,h,yaw]
    
    Returns:
        iou: (N, M)
    """

    # Move to CPU for memory-efficient computation
    boxes1 = boxes1.cpu()
    boxes2 = boxes2.cpu()
    
    def get_aabb(boxes):
        cx, cy = boxes[:, 0], boxes[:, 1]
        w, l = boxes[:, 3], boxes[:, 4]
        half = torch.max(w, l) / 2
        return torch.stack([cx - half, cy - half, cx + half, cy + half], dim=1)
    
    aabb1 = get_aabb(boxes1)
    aabb2 = get_aabb(boxes2)
    
    x1 = torch.max(aabb1[:, 0].unsqueeze(1), aabb2[:, 0].unsqueeze(0))
    y1 = torch.max(aabb1[:, 1].unsqueeze(1), aabb2[:, 1].unsqueeze(0))
    x2 = torch.min(aabb1[:, 2].unsqueeze(1), aabb2[:, 2].unsqueeze(0))
    y2 = torch.min(aabb1[:, 3].unsqueeze(1), aabb2[:, 3].unsqueeze(0))
    
    inter_w = (x2 - x1).clamp(min=0)
    inter_h = (y2 - y1).clamp(min=0)
    inter = inter_w * inter_h
    
    area1 = (aabb1[:, 2] - aabb1[:, 0]) * (aabb1[:, 3] - aabb1[:, 1])
    area2 = (aabb2[:, 2] - aabb2[:, 0]) * (aabb2[:, 3] - aabb2[:, 1])
    
    union = area1.unsqueeze(1) + area2.unsqueeze(0) - inter
    iou = inter / (union + 1e-6)
    
    return iou

def iou_3d(boxes1: torch.Tensor, boxes2: torch.Tensor) -> torch.Tensor:
    """
    3D IoU = BEV IoU * height IoU.
    
    Args:
        boxes1: (N, 7) [x,y,z,w,l,h,yaw]
        boxes2: (M, 7) [x,y,z,w,l,h,yaw]
    """
    # bev_iou_rotated runs on CPU internally (see its docstring); bring the result back
    # to boxes1's device before combining with the height term computed below.
    bev_iou = bev_iou_rotated(boxes1, boxes2).to(boxes1.device)  # (N, M)

    # Height overlap
    z1_bot = boxes1[:, 2] - boxes1[:, 5] / 2
    z1_top = boxes1[:, 2] + boxes1[:, 5] / 2
    z2_bot = boxes2[:, 2] - boxes2[:, 5] / 2
    z2_top = boxes2[:, 2] + boxes2[:, 5] / 2
    
    inter_z_bot = torch.max(z1_bot.unsqueeze(1), z2_bot.unsqueeze(0))
    inter_z_top = torch.min(z1_top.unsqueeze(1), z2_top.unsqueeze(0))
    inter_h = (inter_z_top - inter_z_bot).clamp(min=0)
    
    h1 = boxes1[:, 5].unsqueeze(1)
    h2 = boxes2[:, 5].unsqueeze(0)
    union_h = h1 + h2 - inter_h
    
    height_iou = inter_h / (union_h + 1e-6)
    
    return bev_iou * height_iou


def nms_3d(
    boxes: torch.Tensor,
    scores: torch.Tensor,
    iou_threshold: float = 0.1,
    max_boxes: int = 500,
) -> torch.Tensor:
    """
    3D Non-Maximum Suppression.
    
    Args:
        boxes: (N, 7) [x,y,z,w,l,h,yaw]
        scores: (N,)
        iou_threshold: IoU above which to suppress
        max_boxes: max kept boxes
    
    Returns:
        keep: (K,) indices of kept boxes
    """
    if boxes.numel() == 0:
        return torch.empty(0, dtype=torch.long)
    
    scores_sorted, order = scores.sort(descending=True)
    boxes = boxes[order]
    
    keep = []
    suppressed = torch.zeros(len(boxes), dtype=torch.bool, device=boxes.device)
    
    for i in range(len(boxes)):
        if suppressed[i]:
            continue
        keep.append(order[i].item())
        if len(keep) >= max_boxes:
            break
        
        if i + 1 >= len(boxes):
            break
        
        # Compute IoU with remaining boxes
        rest = boxes[i + 1:]
        iou = iou_3d(boxes[i:i+1], rest)[0]  # (len(rest),)
        
        suppress_mask = iou > iou_threshold
        suppressed[i + 1:][suppress_mask] = True
    
    return torch.tensor(keep, dtype=torch.long, device=boxes.device)


def decode_boxes(
    box_preds: torch.Tensor,
    anchors: torch.Tensor,
) -> torch.Tensor:
    """
    Decode box regression predictions relative to anchors.
    Inverse of the encoding in encode_boxes.
    
    Args:
        box_preds: (..., 8) [dx,dy,dz,dlog_w,dlog_l,dlog_h,sin_da,cos_da]
        anchors: (..., 7) [x,y,z,w,l,h,yaw]
    
    Returns:
        decoded: (..., 7) [x,y,z,w,l,h,yaw]
    """
    diagonal = torch.sqrt(anchors[..., 3]**2 + anchors[..., 4]**2)  # sqrt(w^2 + l^2)
    
    x = box_preds[..., 0] * diagonal + anchors[..., 0]
    y = box_preds[..., 1] * diagonal + anchors[..., 1]
    z = box_preds[..., 2] * anchors[..., 5] + anchors[..., 2]
    w = torch.exp(box_preds[..., 3]) * anchors[..., 3]
    l = torch.exp(box_preds[..., 4]) * anchors[..., 4]
    h = torch.exp(box_preds[..., 5]) * anchors[..., 5]
    yaw = torch.atan2(box_preds[..., 6], box_preds[..., 7]) + anchors[..., 6]
    
    return torch.stack([x, y, z, w, l, h, yaw], dim=-1)


def encode_boxes(
    gt_boxes: torch.Tensor,
    anchors: torch.Tensor,
) -> torch.Tensor:
    """
    Encode GT boxes relative to anchors.
    
    Args:
        gt_boxes: (..., 7) [x,y,z,w,l,h,yaw]
        anchors: (..., 7)
    
    Returns:
        encoded: (..., 8) [dx,dy,dz,dlog_w,dlog_l,dlog_h,sin_da,cos_da]
    """
    diagonal = torch.sqrt(anchors[..., 3]**2 + anchors[..., 4]**2)
    
    dx = (gt_boxes[..., 0] - anchors[..., 0]) / diagonal
    dy = (gt_boxes[..., 1] - anchors[..., 1]) / diagonal
    dz = (gt_boxes[..., 2] - anchors[..., 2]) / anchors[..., 5]
    dw = torch.log(gt_boxes[..., 3] / anchors[..., 3])
    dl = torch.log(gt_boxes[..., 4] / anchors[..., 4])
    dh = torch.log(gt_boxes[..., 5] / anchors[..., 5])
    
    da = gt_boxes[..., 6] - anchors[..., 6]
    sin_da = torch.sin(da)
    cos_da = torch.cos(da)
    
    return torch.stack([dx, dy, dz, dw, dl, dh, sin_da, cos_da], dim=-1)
