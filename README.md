# Multi-Sensor 3D Object Detection on nuScenes

3D object detection pipeline using camera, LiDAR (PointPillars), and sensor fusion on the nuScenes autonomous driving dataset. Evaluates single-modality baselines against fusion approaches using official mAP and NDS metrics.

---

## What This Project Builds

**Three detection models, compared head-to-head:**

- **Camera baseline**: monocular 3D detection using BEV feature lifting
- **LiDAR baseline**: PointPillars with pillar feature encoding and BEV scatter
- **Fusion model**: late fusion and feature-level camera-LiDAR fusion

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

[nuScenes](https://nuscenes.org/nuscenes): 1000 driving scenes with synchronized camera (×6), LiDAR, and radar. 10 detection classes. Start with the mini split (~4GB) or full trainval (~300GB).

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

Run `scripts/run_ablation.py` after training checkpoints exist to regenerate this table
(it also includes a missing-sensor robustness check: evaluating the fusion model with
one branch zeroed out). See `results/ablation_summary.md` for the latest run.

| Model | mAP | NDS | Notes |
|---|---|---|---|
| Camera-only (Lift-Splat) | N/A | N/A | In progress |
| LiDAR-only (PointPillars) | N/A | N/A | In progress |
| Late Fusion (post-hoc merge) | N/A | N/A | In progress |
| Feature Fusion | N/A | N/A | In progress |
| Feature Fusion (camera dropped out) | N/A | N/A | In progress |
| Feature Fusion (LiDAR dropped out) | N/A | N/A | In progress |

*NDS excludes the attribute-error term (mAAE) since this project has no attribute-classification
head; see `src/eval/metrics.py` docstring for why that's reported honestly instead of faked.*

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

# Camera baseline (Lift-Splat style: ResNet-18 -> per-pixel depth distribution -> BEV)
python scripts/train_camera.py --data_root /path/to/nuscenes --version v1.0-mini

# Feature-level fusion (LiDAR + camera BEV features concatenated before the shared head)
python scripts/train_fusion.py --data_root /path/to/nuscenes --version v1.0-mini
```

## Evaluation / Ablation

```bash
python scripts/run_ablation.py --data_root /path/to/nuscenes --version v1.0-mini \
    --lidar_ckpt experiments/pointpillars/best_model.pth \
    --camera_ckpt experiments/camera/best_model.pth \
    --fusion_ckpt experiments/fusion/best_model.pth
```

## Demo Video

```bash
python scripts/make_demo_video.py --data_root /path/to/nuscenes --version v1.0-mini \
    --model lidar --checkpoint experiments/pointpillars/best_model.pth \
    --scene_idx 0 --out results/demo/lidar_demo.mp4
```

Renders BEV (GT boxes green, predicted boxes red) side-by-side with the front camera
feed (predicted 3D boxes reprojected onto it) for one full scene.

---

## Status

- [x] Data pipeline + nuScenes loader
- [x] BEV voxelization + visualization
- [x] PointPillars (LiDAR baseline)
- [x] Anchor generation, 3D NMS, mAP/NDS metrics (real per-threshold matching + real TP error metrics)
- [x] Camera baseline (Lift-Splat style)
- [x] Fusion models (feature-level + late fusion)
- [x] Demo video renderer (BEV + camera reprojection)
- [ ] Trained checkpoints + populated ablation table (training in progress)
- [ ] Failure-mode analysis writeup (occlusion / long-range / rare classes, using the ablation script's missing-sensor results)
