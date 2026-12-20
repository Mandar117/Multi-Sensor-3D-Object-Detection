# Ablation Results

| Model | mAP | NDS | TP errors |
|---|---|---|---|
| LiDAR-only (PointPillars) | 0.0061 | 0.0954 | mATE=1.29 mASE=0.60 mAOE=1.34 |
| Camera-only (Lift-Splat) | 0.0037 | 0.0936 | mATE=1.33 mASE=0.54 mAOE=1.50 |
| Late Fusion (post-hoc merge) | 0.0048 | 0.0990 | mATE=1.32 mASE=0.56 mAOE=1.45 |
| Feature Fusion | 0.0058 | 0.0957 | mATE=1.20 mASE=0.60 mAOE=1.21 |
| Feature Fusion (camera dropped out) | 0.0048 | 0.1001 | mATE=1.18 mASE=0.58 mAOE=1.44 |
| Feature Fusion (LiDAR dropped out) | 0.0013 | 0.1210 | mATE=1.34 mASE=0.56 mAOE=1.12 |

*NDS here excludes the attribute-error term (mAAE); this project has no attribute-classification head; see src/eval/metrics.py docstring.*
