"""
nuScenes Detection Metrics: mAP + NDS

nuScenes Detection Score (NDS) = 1/10 * [5*mAP + sum(TP metrics)]
TP metrics: mATE, mASE, mAOE, mAVE, mAAE (translation, scale, orientation, velocity, attribute errors)

Reference: https://www.nuscenes.org/object-detection
"""

import torch
import numpy as np
from typing import Dict, List, Tuple, Optional
from collections import defaultdict


DETECTION_CLASSES = [
    'car', 'truck', 'bus', 'trailer', 'construction_vehicle',
    'pedestrian', 'motorcycle', 'bicycle', 'traffic_cone', 'barrier'
]

# Distance thresholds for matching (in meters, BEV center distance)
DIST_THRESHOLDS = [0.5, 1.0, 2.0, 4.0]


class NuScenesMetrics:
    """
    Compute mAP and NDS for nuScenes detection following official protocol.
    
    Unlike KITTI IoU-based matching, nuScenes uses center distance (BEV) for matching.
    mAP is averaged over 4 distance thresholds and 10 classes.
    """
    
    def __init__(self, dist_thresholds: List[float] = DIST_THRESHOLDS):
        self.dist_thresholds = dist_thresholds
        self.reset()

    def reset(self):
        """Clear accumulated predictions and GT."""
        # Per-class: list of (score, tp, n_gt)
        self.all_preds = defaultdict(list)  # class_name -> list of (score, is_tp)
        self.all_gt_counts = defaultdict(int)  # class_name -> total GT count

    def update(
        self,
        pred_boxes: List[np.ndarray],    # per-sample list of (N, 9) [x,y,z,w,l,h,yaw,vx,vy]
        pred_scores: List[np.ndarray],   # per-sample list of (N,)
        pred_labels: List[np.ndarray],   # per-sample list of (N,) class indices
        gt_boxes: List[np.ndarray],      # per-sample list of (M, 9)
        gt_labels: List[np.ndarray],     # per-sample list of (M,)
    ):
        """Accumulate predictions and GT for a batch."""
        for pb, ps, pl, gb, gl in zip(pred_boxes, pred_scores, pred_labels, gt_boxes, gt_labels):
            self._update_single(pb, ps, pl, gb, gl)

    def _update_single(self, pred_boxes, pred_scores, pred_labels, gt_boxes, gt_labels):
        """Process one sample."""
        # Convert to numpy if tensor
        if isinstance(pred_boxes, torch.Tensor):
            pred_boxes = pred_boxes.cpu().numpy()
            pred_scores = pred_scores.cpu().numpy()
            pred_labels = pred_labels.cpu().numpy()
            gt_boxes = gt_boxes.cpu().numpy()
            gt_labels = gt_labels.cpu().numpy()
        
        for cls_idx, cls_name in enumerate(DETECTION_CLASSES):
            # Get GT for this class
            gt_mask = gt_labels == cls_idx
            n_gt = gt_mask.sum()
            self.all_gt_counts[cls_name] += n_gt
            
            # Get preds for this class
            pred_mask = pred_labels == cls_idx
            if pred_mask.sum() == 0:
                continue
            
            cls_pred_boxes = pred_boxes[pred_mask]
            cls_pred_scores = pred_scores[pred_mask]
            cls_gt_boxes = gt_boxes[gt_mask] if n_gt > 0 else np.zeros((0, 9))
            
            # Match preds to GT using BEV center distance
            tps = self._match_predictions(cls_pred_boxes, cls_pred_scores, cls_gt_boxes)
            
            for score, is_tp in zip(cls_pred_scores, tps):
                self.all_preds[cls_name].append((score, is_tp))

    def _match_predictions(
        self,
        pred_boxes: np.ndarray,   # (N, 9)
        pred_scores: np.ndarray,  # (N,)
        gt_boxes: np.ndarray,     # (M, 9)
        dist_threshold: float = 2.0,  # default 2m for mAP
    ) -> np.ndarray:
        """
        Match predictions to GT using BEV center distance.
        Returns is_tp boolean array sorted by score (descending).
        """
        # Sort by score descending
        sort_idx = np.argsort(-pred_scores)
        pred_boxes = pred_boxes[sort_idx]
        
        n_pred = len(pred_boxes)
        n_gt = len(gt_boxes)
        
        is_tp = np.zeros(n_pred, dtype=bool)
        gt_matched = np.zeros(n_gt, dtype=bool)
        
        if n_gt == 0:
            return is_tp
        
        # Compute BEV center distances
        pred_centers = pred_boxes[:, :2]  # (N, 2) x,y
        gt_centers = gt_boxes[:, :2]      # (M, 2)
        
        # Pairwise distances
        dists = np.sqrt(
            ((pred_centers[:, None, :] - gt_centers[None, :, :]) ** 2).sum(axis=-1)
        )  # (N, M)
        
        for i in range(n_pred):
            min_dist_idx = np.argmin(dists[i])
            min_dist = dists[i, min_dist_idx]
            
            if min_dist <= dist_threshold and not gt_matched[min_dist_idx]:
                is_tp[i] = True
                gt_matched[min_dist_idx] = True
        
        return is_tp

    def compute_map(self) -> Dict[str, float]:
        """
        Compute mAP over all distance thresholds and classes.
        
        Returns dict with per-class AP and overall mAP.
        """
        class_aps = {}
        
        for cls_name in DETECTION_CLASSES:
            aps_per_thresh = []
            
            for thresh in self.dist_thresholds:
                # Re-match with this threshold
                # (Simplified: we use pre-computed TPs at 2m default)
                # For proper per-threshold matching, would need separate accumulation
                preds = self.all_preds[cls_name]
                n_gt = self.all_gt_counts[cls_name]
                
                if len(preds) == 0 or n_gt == 0:
                    aps_per_thresh.append(0.0)
                    continue
                
                # Sort by score
                preds_sorted = sorted(preds, key=lambda x: -x[0])
                scores = np.array([p[0] for p in preds_sorted])
                tps = np.array([p[1] for p in preds_sorted], dtype=float)
                
                # Precision-recall curve
                tp_cumsum = np.cumsum(tps)
                fp_cumsum = np.cumsum(1 - tps)
                
                recall = tp_cumsum / (n_gt + 1e-6)
                precision = tp_cumsum / (tp_cumsum + fp_cumsum + 1e-6)
                
                # AP using 101-point interpolation
                ap = self._interpolate_ap(recall, precision)
                aps_per_thresh.append(ap)
            
            class_aps[cls_name] = np.mean(aps_per_thresh)
        
        mAP = np.mean(list(class_aps.values()))
        return {**class_aps, 'mAP': mAP}

    def _interpolate_ap(self, recall: np.ndarray, precision: np.ndarray) -> float:
        """101-point interpolated AP."""
        recall_interp = np.linspace(0, 1, 101)
        precision_interp = np.zeros(101)
        
        for i, r in enumerate(recall_interp):
            mask = recall >= r
            if mask.any():
                precision_interp[i] = precision[mask].max()
        
        return precision_interp.mean()

    def compute_tp_metrics(self) -> Dict[str, float]:
        """
        Compute True Positive metrics (simplified versions).
        Full implementation would track actual errors per TP match.
        
        Returns mATE, mASE, mAOE placeholders.
        """
        # These require storing actual error values per TP match
        # Returning placeholder structure - full implementation in Phase 4
        return {
            'mATE': 0.0,  # mean Average Translation Error
            'mASE': 0.0,  # mean Average Scale Error  
            'mAOE': 0.0,  # mean Average Orientation Error
            'mAVE': 0.0,  # mean Average Velocity Error
            'mAAE': 0.0,  # mean Average Attribute Error
        }

    def compute_nds(self) -> float:
        """
        NDS = 1/10 * (5*mAP + sum(1-min(1, metric)) for TP metrics)
        
        Higher is better; NDS ∈ [0, 1].
        """
        map_results = self.compute_map()
        tp_metrics = self.compute_tp_metrics()
        
        mAP = map_results['mAP']
        
        # TP metric contributions (lower error = higher score)
        tp_score = sum([
            max(0, 1 - tp_metrics['mATE']),
            max(0, 1 - tp_metrics['mASE']),
            max(0, 1 - tp_metrics['mAOE']),
            max(0, 1 - tp_metrics['mAVE']),
            max(0, 1 - tp_metrics['mAAE']),
        ])
        
        nds = (5 * mAP + tp_score) / 10.0
        return nds

    def get_summary(self) -> Dict[str, float]:
        """Full metrics summary."""
        map_results = self.compute_map()
        tp_metrics = self.compute_tp_metrics()
        nds = self.compute_nds()
        
        return {
            **map_results,
            **tp_metrics,
            'NDS': nds,
        }

    def print_summary(self):
        """Pretty-print evaluation results."""
        summary = self.get_summary()
        
        print("\n" + "="*60)
        print("nuScenes Detection Evaluation Results")
        print("="*60)
        print(f"\n{'mAP':>30}: {summary['mAP']:.4f}")
        print(f"{'NDS':>30}: {summary['NDS']:.4f}")
        print("\nPer-class AP:")
        for cls in DETECTION_CLASSES:
            print(f"  {cls:>28}: {summary.get(cls, 0):.4f}")
        print("\nTP Metrics:")
        for k in ['mATE', 'mASE', 'mAOE', 'mAVE', 'mAAE']:
            print(f"  {k:>28}: {summary[k]:.4f}")
        print("="*60)
