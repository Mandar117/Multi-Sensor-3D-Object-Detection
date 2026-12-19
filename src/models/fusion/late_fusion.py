"""
Late fusion: merge already-decoded detections from two independently-trained
detectors (LiDAR-only, camera-only) post-hoc. No joint training — this is pure
post-processing, which is why it's the "start simple" fusion option in
configs/default.yaml before the trainable FeatureFusionDetector.

Per class, LiDAR and camera detections are greedily matched by BEV center
distance; a matched pair is merged into one box (score-weighted average of the
two centers/sizes, taking the higher score), and unmatched boxes from either
side are kept as-is. This rewards agreement between modalities without
requiring either one to be correct alone.
"""

import numpy as np
from typing import Dict


def late_fuse_detections(
    lidar_det: Dict[str, np.ndarray],    # {'boxes': (N,7+), 'scores': (N,), 'labels': (N,)}
    camera_det: Dict[str, np.ndarray],   # same shape, from the camera-only model
    dist_threshold: float = 2.0,
) -> Dict[str, np.ndarray]:
    """Merge one sample's LiDAR and camera detections into a single fused set."""
    l_boxes, l_scores, l_labels = lidar_det['boxes'], lidar_det['scores'], lidar_det['labels']
    c_boxes, c_scores, c_labels = camera_det['boxes'], camera_det['scores'], camera_det['labels']

    n_l, n_c = len(l_boxes), len(c_boxes)
    l_used = np.zeros(n_l, dtype=bool)
    c_used = np.zeros(n_c, dtype=bool)

    fused_boxes, fused_scores, fused_labels = [], [], []

    # Greedy match within each class, highest-confidence LiDAR detection first.
    for cls in np.unique(np.concatenate([l_labels, c_labels]) if (n_l + n_c) > 0 else np.array([])):
        l_idx = np.where(l_labels == cls)[0]
        c_idx = np.where(c_labels == cls)[0]
        if len(l_idx) == 0 or len(c_idx) == 0:
            continue

        l_order = l_idx[np.argsort(-l_scores[l_idx])]
        for li in l_order:
            if l_used[li]:
                continue
            l_center = l_boxes[li, :2]
            c_candidates = [ci for ci in c_idx if not c_used[ci]]
            if not c_candidates:
                continue
            dists = np.array([np.linalg.norm(l_center - c_boxes[ci, :2]) for ci in c_candidates])
            best = int(np.argmin(dists))
            if dists[best] > dist_threshold:
                continue

            ci = c_candidates[best]
            l_used[li], c_used[ci] = True, True

            w_l, w_c = l_scores[li], c_scores[ci]
            total_w = w_l + w_c + 1e-6
            merged = (l_boxes[li] * w_l + c_boxes[ci] * w_c) / total_w

            fused_boxes.append(merged)
            fused_scores.append(max(w_l, w_c))
            fused_labels.append(cls)

    # Unmatched detections from either modality pass through unchanged.
    for li in np.where(~l_used)[0]:
        fused_boxes.append(l_boxes[li])
        fused_scores.append(l_scores[li])
        fused_labels.append(l_labels[li])
    for ci in np.where(~c_used)[0]:
        fused_boxes.append(c_boxes[ci])
        fused_scores.append(c_scores[ci])
        fused_labels.append(c_labels[ci])

    if not fused_boxes:
        box_dim = l_boxes.shape[1] if n_l > 0 else (c_boxes.shape[1] if n_c > 0 else 7)
        return {
            'boxes': np.zeros((0, box_dim), dtype=np.float32),
            'scores': np.zeros(0, dtype=np.float32),
            'labels': np.zeros(0, dtype=np.int64),
        }

    return {
        'boxes': np.stack(fused_boxes).astype(np.float32),
        'scores': np.array(fused_scores, dtype=np.float32),
        'labels': np.array(fused_labels, dtype=np.int64),
    }
