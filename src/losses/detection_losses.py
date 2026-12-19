"""
Detection Losses for 3D Object Detection.

- Focal Loss for classification (handles class imbalance)
- Smooth L1 / SIoU for box regression
- Direction classification loss
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple


class FocalLoss(nn.Module):
    """
    Focal Loss: FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)
    Lin et al., 2017 - https://arxiv.org/abs/1708.02002
    """
    
    def __init__(self, alpha: float = 0.25, gamma: float = 2.0, reduction: str = 'sum'):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred: (N,) logits
            target: (N,) binary {0, 1}
        """
        pred_sigmoid = torch.sigmoid(pred)
        p_t = torch.where(target == 1, pred_sigmoid, 1 - pred_sigmoid)
        alpha_t = torch.where(target == 1, torch.full_like(p_t, self.alpha), torch.full_like(p_t, 1 - self.alpha))
        
        focal_weight = alpha_t * (1 - p_t).pow(self.gamma)
        bce_loss = F.binary_cross_entropy_with_logits(pred, target.float(), reduction='none')
        loss = focal_weight * bce_loss
        
        if self.reduction == 'sum':
            return loss.sum()
        elif self.reduction == 'mean':
            return loss.mean()
        return loss


class SmoothL1Loss(nn.Module):
    """Smooth L1 loss with optional beta parameter."""
    
    def __init__(self, beta: float = 1.0 / 9.0):
        super().__init__()
        self.beta = beta

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        diff = torch.abs(pred - target)
        loss = torch.where(
            diff < self.beta,
            0.5 * diff ** 2 / self.beta,
            diff - 0.5 * self.beta
        )
        return loss.mean()


class PointPillarsLoss(nn.Module):
    """
    Combined loss for PointPillars training.
    
    L = alpha * L_cls + beta * L_loc + gamma * L_dir
    """
    
    def __init__(
        self,
        cls_weight: float = 1.0,
        loc_weight: float = 2.0,
        dir_weight: float = 0.2,
        pos_iou_thresh: float = 0.6,
        neg_iou_thresh: float = 0.45,
    ):
        super().__init__()
        self.cls_loss = FocalLoss()
        self.loc_loss = SmoothL1Loss()
        self.dir_loss = nn.CrossEntropyLoss()
        
        self.cls_weight = cls_weight
        self.loc_weight = loc_weight
        self.dir_weight = dir_weight
        self.pos_iou_thresh = pos_iou_thresh
        self.neg_iou_thresh = neg_iou_thresh

    def assign_targets(
        self,
        anchors: torch.Tensor,        # (H*W*A, 7)
        gt_boxes: torch.Tensor,       # (M, 7)
        gt_labels: torch.Tensor,      # (M,)
        anchor_class_ids: torch.Tensor,  # (A,) per anchor type
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Assign GT boxes to anchors using IoU matching.
        
        Returns:
            labels: (H*W*A,) -1=ignore, 0=background, 1=foreground
            box_targets: (H*W*A, 8) encoded box targets (valid only for positives)
            cls_targets: (H*W*A,) class index for each anchor
        """
        from src.utils.box_utils import bev_iou_rotated, encode_boxes
        
        num_anchors = anchors.shape[0]
        labels = torch.full((num_anchors,), -1, dtype=torch.long, device=anchors.device)
        cls_targets = torch.zeros(num_anchors, dtype=torch.long, device=anchors.device)
        box_targets = torch.zeros(num_anchors, 8, device=anchors.device)
        
        if len(gt_boxes) == 0:
            labels[:] = 0
            return labels, box_targets, cls_targets
        
        # Compute IoU between all anchors and all GT boxes.
        # bev_iou_rotated intentionally runs on CPU (see box_utils.py); move the result
        # back to anchors' device before using it to index the (possibly CUDA) label tensors.
        iou = bev_iou_rotated(anchors, gt_boxes).to(anchors.device)  # (num_anchors, M)

        max_iou, best_gt_idx = iou.max(dim=1)
        
        # Positive anchors: IoU > pos_thresh
        labels[max_iou >= self.pos_iou_thresh] = 1
        
        # Ensure each GT box has at least one positive anchor
        best_anchor_per_gt = iou.argmax(dim=0)  # (M,)
        labels[best_anchor_per_gt] = 1
        
        # Negative anchors: IoU < neg_thresh
        labels[(max_iou < self.neg_iou_thresh) & (labels != 1)] = 0
        
        # Encode box targets for positives
        pos_mask = labels == 1
        if pos_mask.sum() > 0:
            pos_anchors = anchors[pos_mask]
            pos_gt = gt_boxes[best_gt_idx[pos_mask]]
            box_targets[pos_mask] = encode_boxes(pos_gt, pos_anchors)
            cls_targets[pos_mask] = gt_labels[best_gt_idx[pos_mask]]
        
        return labels, box_targets, cls_targets

    def forward(
        self,
        preds: Dict[str, torch.Tensor],
        batch: Dict,
        anchors: torch.Tensor,
        anchor_class_ids: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        Compute detection losses over a batch.
        
        Args:
            preds: {'cls_logits': (B,H,W,A,NC), 'box_preds': (B,H,W,A,8)}
            batch: contains 'gt_boxes' and 'gt_labels'
            anchors: (H,W,A,7) anchor tensor
            anchor_class_ids: (A,) per anchor type class id
        """
        B = preds['cls_logits'].shape[0]
        H, W, A, NC = preds['cls_logits'].shape[1:]
        
        # Flatten spatial dims
        cls_logits = preds['cls_logits'].view(B, H * W * A, NC)
        box_preds = preds['box_preds'].view(B, H * W * A, 8)
        
        # Flatten anchors
        anchors_flat = anchors.view(-1, 7)  # (H*W*A, 7)
        
        total_cls_loss = torch.tensor(0., device=cls_logits.device)
        total_loc_loss = torch.tensor(0., device=cls_logits.device)
        num_pos = 0
        
        for b in range(B):
            gt_boxes = batch['gt_boxes'][b].to(cls_logits.device)
            gt_labels = batch['gt_labels'][b].to(cls_logits.device)
            
            labels, box_targets, cls_targets = self.assign_targets(
                anchors_flat, gt_boxes, gt_labels, anchor_class_ids
            )
            
            # Classification loss (all non-ignored anchors)
            valid_mask = labels >= 0
            pos_mask = labels == 1
            
            # One-hot cls targets for valid anchors
            valid_cls_logits = cls_logits[b][valid_mask]  # (V, NC)
            valid_labels = (labels[valid_mask] == 1).long()  # binary: is foreground?
            
            # Multi-class focal loss: for each positive, which class?
            if pos_mask.sum() > 0:
                pos_cls_logits = cls_logits[b][pos_mask]  # (P, NC)
                pos_cls_targets = cls_targets[pos_mask]   # (P,)
                
                # One-hot encode
                one_hot = torch.zeros_like(pos_cls_logits)
                one_hot.scatter_(1, pos_cls_targets.unsqueeze(1), 1.0)
                
                total_cls_loss += self.cls_loss(pos_cls_logits.view(-1), one_hot.view(-1))
                
                # Box regression loss
                pos_box_preds = box_preds[b][pos_mask]       # (P, 8)
                pos_box_targets = box_targets[pos_mask]      # (P, 8)
                total_loc_loss += self.loc_loss(pos_box_preds, pos_box_targets)
                num_pos += pos_mask.sum().item()
            
            # Background classification
            neg_mask = labels == 0
            if neg_mask.sum() > 0:
                neg_cls_logits = cls_logits[b][neg_mask]  # (Neg, NC)
                total_cls_loss += self.cls_loss(neg_cls_logits.view(-1), torch.zeros(neg_cls_logits.numel(), device=neg_cls_logits.device))
        
        normalizer = max(num_pos, 1)
        losses = {
            'cls_loss': self.cls_weight * total_cls_loss / normalizer,
            'loc_loss': self.loc_weight * total_loc_loss / normalizer,
        }
        losses['total_loss'] = sum(losses.values())
        
        return losses
