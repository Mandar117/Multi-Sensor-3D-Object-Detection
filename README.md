# Multi-Sensor 3D Object Detection on nuScenes

3D object detection pipeline using camera, LiDAR (PointPillars), and sensor fusion on the nuScenes autonomous driving dataset. Evaluates single-modality baselines against fusion approaches using official mAP and NDS metrics.

---

## What This Project Builds

**Three detection models, compared head-to-head:**

- **Camera baseline** — monocular 3D detection using BEV feature lifting
- **LiDAR baseline** — PointPillars with pillar feature encoding and BEV scatter
- **Fusion model** — late fusion and feature-level camera-LiDAR fusion

**Core implementations from scratch:**

- Bird's Eye View (BEV) voxelization and pseudo-image generation
- Pillar Feature Network (PFN) for LiDAR encoding
- Anchor-based 3D box prediction with per-class anchor priors
- 3D NMS using BEV IoU + height overlap filtering
- nuScenes mAP (4 distance thresholds × 10 classes) and NDS evaluation

**Analysis:**

- Ablation study across all modality combinations
- Failure mode analysis (occlusion, long-range, rare classes, missing sensor)
- BEV output visualizations with GT and predicted boxes overlaid

---

## Dataset

[nuScenes](https://nuscenes.org/nuscenes) — 1000 driving scenes with synchronized camera (×6), LiDAR, and radar. 10 detection classes. Start with the mini split (~4GB) or full trainval (~300GB).

---

## Stack

- PyTorch, nuScenes devkit
- Weights & Biases for experiment tracking
- Standalone training pipeline (no ROS2 required)

---

## Project Structure

```
├── src/
│   ├── data/           # nuScenes dataset, BEV projection
│   ├── models/
│   │   ├── lidar/      # PointPillars
│   │   ├── camera/     # Camera 3D detection
│   │   └── fusion/     # Late + feature-level fusion
│   ├── losses/         # Focal loss, Smooth L1
│   ├── utils/          # Anchors, 3D NMS, BEV visualization
│   └── eval/           # mAP, NDS metrics
├── configs/            # Model and training configs
├── scripts/            # Train, evaluate, visualize
└── notebooks/          # Ablation analysis, failure case study
```

---

## Ablation Results

| Model | mAP | NDS | Notes |
|---|---|---|---|
| Camera-only | — | — | In progress |
| LiDAR-only (PointPillars) | — | — | In progress |
| Late Fusion | — | — | In progress |
| Feature Fusion | — | — | In progress |

*Table will be populated as experiments complete.*

---

## Setup

```bash
git clone <repo>
cd nuscenes-3d-detection
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# Download nuScenes data at nuscenes.org, then:
# Set data.root in configs/default.yaml
```

## Training

```bash
# LiDAR baseline
python scripts/train_lidar.py --data_root /path/to/nuscenes --version v1.0-mini

# Camera baseline
python scripts/train_camera.py --data_root /path/to/nuscenes

# Fusion
python scripts/train_fusion.py --data_root /path/to/nuscenes
```

---

## Status

- [x] Data pipeline + nuScenes loader
- [x] BEV voxelization + visualization
- [x] PointPillars (LiDAR baseline)
- [x] Anchor generation, 3D NMS, mAP/NDS metrics
- [ ] Camera baseline
- [ ] Fusion models
- [ ] Ablation study + failure analysis
