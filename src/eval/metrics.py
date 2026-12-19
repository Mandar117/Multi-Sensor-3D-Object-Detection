"""
nuScenes Detection Metrics: mAP + NDS

nuScenes Detection Score (NDS) = 1/10 * [5*mAP + sum(TP metrics)]
TP metrics: mATE, mASE, mAOE, mAVE, mAAE (translation, scale, orientation, velocity, attribute errors)

Reference: https://www.nuscenes.org/object-detection

Note: this is a simplified, from-scratch reimplementation of the spirit of the official
nuScenes eval protocol (same distance-threshold matching + TP-error formula), not a
bit-exact port of nuscenes-devkit's own evaluator. Known simplifications, stated honestly:
  - AAE (attribute error) is not computed: this model has no attribute-classification head,
    so mAAE is left out of the TP-metric average entirely rather than faked as 0.0 (which
    would silently award full credit for an attribute prediction that doesn't exist).
  - ASE (scale error) uses axis-aligned dimension IoU (ignoring yaw alignment nuance),
    which matches the official formula's intent (boxes aligned at the same center/orientation).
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

# Distance threshold used specifically for TP error metrics (official nuScenes convention)
TP_MATCH_DIST_THRESHOLD = 2.0


def _to_numpy(x):
    return x.cpu().numpy() if isinstance(x, torch.Tensor) else np.asarray(x)


class NuScenesMetrics:
    """
    Compute mAP and NDS for nuScenes detection following official protocol.

    Unlike KITTI IoU-based matching, nuScenes uses center distance (BEV) for matching.
    mAP is averaged over 4 distance thresholds and 10 classes. Matching is redone
    independently at each threshold (not reused from a single fixed-threshold pass),
    since a prediction that's a TP at 4m may not be a TP at 0.5m.
    """

    def __init__(self, dist_thresholds: List[float] = DIST_THRESHOLDS):
        self.dist_thresholds = dist_thresholds
        self.reset()

    def reset(self):
        """Clear accumulated raw per-sample predictions and GT."""
        # Raw per-sample data, kept so matching can be redone at every threshold at
        # compute time instead of being baked in at update() time with one threshold.
        self.samples: List[Dict[str, np.ndarray]] = []

    def update(
        self,
        pred_boxes: List[np.ndarray],    # per-sample list of (N, 9) [x,y,z,w,l,h,yaw,vx,vy]
        pred_scores: List[np.ndarray],   # per-sample list of (N,)
        pred_labels: List[np.ndarray],   # per-sample list of (N,) class indices
        gt_boxes: List[np.ndarray],      # per-sample list of (M, 9)
        gt_labels: List[np.ndarray],     # per-sample list of (M,)
    ):
        """Accumulate raw predictions and GT for a batch (matching happens lazily)."""
        for pb, ps, pl, gb, gl in zip(pred_boxes, pred_scores, pred_labels, gt_boxes, gt_labels):
            self.samples.append({
                'pred_boxes': _to_numpy(pb),
                'pred_scores': _to_numpy(ps),
                'pred_labels': _to_numpy(pl),
                'gt_boxes': _to_numpy(gb),
                'gt_labels': _to_numpy(gl),
            })

    @staticmethod
    def _match_at_threshold(
        pred_boxes: np.ndarray,
        pred_scores: np.ndarray,
        gt_boxes: np.ndarray,
        dist_threshold: float,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Greedy match predictions (highest score first) to GT by BEV center distance.

        Returns:
            is_tp: (N,) bool, aligned to the *original* (unsorted) pred order
            matched_gt_idx: (N,) int, GT index each pred matched to (-1 if none),
                            aligned to the original pred order
        """
        n_pred = len(pred_boxes)
        n_gt = len(gt_boxes)

        is_tp = np.zeros(n_pred, dtype=bool)
        matched_gt_idx = np.full(n_pred, -1, dtype=np.int64)

        if n_pred == 0 or n_gt == 0:
            return is_tp, matched_gt_idx

        sort_idx = np.argsort(-pred_scores)

        pred_centers = pred_boxes[sort_idx, :2]
        gt_centers = gt_boxes[:, :2]
        dists = np.sqrt(((pred_centers[:, None, :] - gt_centers[None, :, :]) ** 2).sum(axis=-1))

        gt_matched = np.zeros(n_gt, dtype=bool)
        for row, orig_i in enumerate(sort_idx):
            j = int(np.argmin(dists[row]))
            if dists[row, j] <= dist_threshold and not gt_matched[j]:
                is_tp[orig_i] = True
                matched_gt_idx[orig_i] = j
                gt_matched[j] = True

        return is_tp, matched_gt_idx

    def compute_map(self) -> Dict[str, float]:
        """Compute mAP: independently matched at each of the 4 distance thresholds."""
        class_aps = {}

        for cls_name, cls_idx in zip(DETECTION_CLASSES, range(len(DETECTION_CLASSES))):
            aps_per_thresh = []

            for thresh in self.dist_thresholds:
                scores_all, tps_all, n_gt_total = [], [], 0

                for s in self.samples:
                    gt_mask = s['gt_labels'] == cls_idx
                    n_gt_total += int(gt_mask.sum())

                    pred_mask = s['pred_labels'] == cls_idx
                    if pred_mask.sum() == 0:
                        continue

                    cls_pred_boxes = s['pred_boxes'][pred_mask]
                    cls_pred_scores = s['pred_scores'][pred_mask]
                    cls_gt_boxes = s['gt_boxes'][gt_mask] if gt_mask.sum() > 0 else np.zeros((0, 9))

                    is_tp, _ = self._match_at_threshold(cls_pred_boxes, cls_pred_scores, cls_gt_boxes, thresh)
                    scores_all.append(cls_pred_scores)
                    tps_all.append(is_tp)

                if n_gt_total == 0 or len(scores_all) == 0:
                    aps_per_thresh.append(0.0)
                    continue

                scores_all = np.concatenate(scores_all)
                tps_all = np.concatenate(tps_all).astype(float)

                order = np.argsort(-scores_all)
                tps_sorted = tps_all[order]

                tp_cumsum = np.cumsum(tps_sorted)
                fp_cumsum = np.cumsum(1 - tps_sorted)

                recall = tp_cumsum / (n_gt_total + 1e-6)
                precision = tp_cumsum / (tp_cumsum + fp_cumsum + 1e-6)

                aps_per_thresh.append(self._interpolate_ap(recall, precision))

            class_aps[cls_name] = float(np.mean(aps_per_thresh))

        mAP = float(np.mean(list(class_aps.values())))
        return {**class_aps, 'mAP': mAP}

    def _interpolate_ap(self, recall: np.ndarray, precision: np.ndarray) -> float:
        """101-point interpolated AP."""
        recall_interp = np.linspace(0, 1, 101)
        precision_interp = np.zeros(101)

        for i, r in enumerate(recall_interp):
            mask = recall >= r
            if mask.any():
                precision_interp[i] = precision[mask].max()

        return float(precision_interp.mean())

    def compute_tp_metrics(self) -> Dict[str, float]:
        """
        Real TP error metrics, computed from matches at TP_MATCH_DIST_THRESHOLD (2m),
        the official nuScenes convention for TP-metric computation (separate from the
        4-threshold mAP matching above).

        mAAE is intentionally omitted (see module docstring): no attribute head exists.
        """
        per_class_errors = defaultdict(lambda: {'ate': [], 'ase': [], 'aoe': [], 'ave': []})

        for cls_idx, cls_name in enumerate(DETECTION_CLASSES):
            for s in self.samples:
                gt_mask = s['gt_labels'] == cls_idx
                pred_mask = s['pred_labels'] == cls_idx
                if pred_mask.sum() == 0 or gt_mask.sum() == 0:
                    continue

                cls_pred_boxes = s['pred_boxes'][pred_mask]
                cls_pred_scores = s['pred_scores'][pred_mask]
                cls_gt_boxes = s['gt_boxes'][gt_mask]

                is_tp, matched_gt_idx = self._match_at_threshold(
                    cls_pred_boxes, cls_pred_scores, cls_gt_boxes, TP_MATCH_DIST_THRESHOLD
                )

                for i in np.where(is_tp)[0]:
                    pred = cls_pred_boxes[i]
                    gt = cls_gt_boxes[matched_gt_idx[i]]
                    per_class_errors[cls_name]['ate'].append(self._translation_error(pred, gt))
                    per_class_errors[cls_name]['ase'].append(self._scale_error(pred, gt))
                    per_class_errors[cls_name]['aoe'].append(self._orientation_error(pred, gt))
                    per_class_errors[cls_name]['ave'].append(self._velocity_error(pred, gt))

        def class_mean(metric: str) -> List[float]:
            means = []
            for cls_name in DETECTION_CLASSES:
                vals = per_class_errors[cls_name][metric]
                if len(vals) > 0:
                    means.append(float(np.mean(vals)))
            return means

        def safe_overall_mean(metric: str) -> float:
            means = class_mean(metric)
            return float(np.mean(means)) if means else 1.0  # no matches anywhere -> worst-case error

        return {
            'mATE': safe_overall_mean('ate'),
            'mASE': safe_overall_mean('ase'),
            'mAOE': safe_overall_mean('aoe'),
            'mAVE': safe_overall_mean('ave'),
        }

    @staticmethod
    def _translation_error(pred: np.ndarray, gt: np.ndarray) -> float:
        """Euclidean BEV center distance (meters)."""
        return float(np.linalg.norm(pred[:2] - gt[:2]))

    @staticmethod
    def _scale_error(pred: np.ndarray, gt: np.ndarray) -> float:
        """1 - 3D IoU of the two boxes aligned at the same center and orientation."""
        pw, pl, ph = pred[3], pred[4], pred[5]
        gw, gl, gh = gt[3], gt[4], gt[5]
        inter_vol = min(pw, gw) * min(pl, gl) * min(ph, gh)
        union_vol = pw * pl * ph + gw * gl * gh - inter_vol
        iou = inter_vol / (union_vol + 1e-6)
        return float(1.0 - iou)

    @staticmethod
    def _orientation_error(pred: np.ndarray, gt: np.ndarray) -> float:
        """Smallest angle (radians, in [0, pi]) between predicted and GT yaw."""
        diff = pred[6] - gt[6]
        diff = (diff + np.pi) % (2 * np.pi) - np.pi
        return float(abs(diff))

    @staticmethod
    def _velocity_error(pred: np.ndarray, gt: np.ndarray) -> float:
        """L2 norm of velocity error (m/s); 0 if either box has no velocity (e.g. statics)."""
        if pred.shape[0] < 9 or gt.shape[0] < 9:
            return 0.0
        return float(np.linalg.norm(pred[7:9] - gt[7:9]))

    def compute_nds(self) -> float:
        """
        NDS = 1/10 * (5*mAP + sum(1-min(1, metric)) for the 4 modeled TP metrics).

        mAAE is excluded (no attribute head) rather than faked, so this NDS is computed
        over 5*mAP + 4 TP terms instead of the official 5*mAP + 5 TP terms — reported
        honestly as 'NDS (4-metric, no attribute head)' wherever this number is surfaced.
        """
        map_results = self.compute_map()
        tp_metrics = self.compute_tp_metrics()

        mAP = map_results['mAP']

        tp_score = sum([
            max(0.0, 1 - min(1.0, tp_metrics['mATE'])),
            max(0.0, 1 - min(1.0, tp_metrics['mASE'])),
            max(0.0, 1 - min(1.0, tp_metrics['mAOE'])),
            max(0.0, 1 - min(1.0, tp_metrics['mAVE'])),
        ])

        # Normalize by 9 (5 for mAP weight + 4 modeled TP terms) to keep NDS in [0, 1]
        # even with mAAE excluded.
        nds = (5 * mAP + tp_score) / 9.0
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
        print(f"{'NDS (no attribute head)':>30}: {summary['NDS']:.4f}")
        print("\nPer-class AP:")
        for cls in DETECTION_CLASSES:
            print(f"  {cls:>28}: {summary.get(cls, 0):.4f}")
        print("\nTP Metrics (matched at 2m):")
        for k in ['mATE', 'mASE', 'mAOE', 'mAVE']:
            print(f"  {k:>28}: {summary[k]:.4f}")
        print("="*60)
