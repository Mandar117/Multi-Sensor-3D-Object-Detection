"""
Render a demo video for one nuScenes scene: BEV view (GT boxes in green, predicted
boxes in red) side-by-side with the front camera image (predicted 3D boxes reprojected
onto it). This is the main artifact for the portfolio demo video.

Usage:
    python scripts/make_demo_video.py --data_root /path/to/nuscenes --version v1.0-mini \
        --model lidar --checkpoint experiments/pointpillars/best_model.pth \
        --scene_idx 0 --out results/demo/lidar_demo.mp4
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import numpy as np
import torch
import cv2

from src.data.nuscenes_dataset import NuScenesDataset
from src.utils.bev_utils import DEFAULT_BEV_CONFIG, points_to_bev, visualize_bev, get_bev_shape
from scripts.common_train import build_anchor_tensor, run_nms_and_decode


def parse_args():
    parser = argparse.ArgumentParser(description='Render a BEV + camera demo video for one nuScenes scene')
    parser.add_argument('--data_root', type=str, required=True)
    parser.add_argument('--version', type=str, default='v1.0-mini')
    parser.add_argument('--model', type=str, choices=['lidar', 'camera', 'fusion'], default='lidar')
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--scene_idx', type=int, default=0, help='Index into nusc.scene for the mini split')
    parser.add_argument('--camera_name', type=str, default='CAM_FRONT')
    parser.add_argument('--out', type=str, default='results/demo/demo.mp4')
    parser.add_argument('--fps', type=int, default=4, help='nuScenes keyframes are ~2Hz; 4 plays back at 2x real time')
    parser.add_argument('--score_thresh', type=float, default=0.3)
    parser.add_argument('--image_h', type=int, default=448)
    parser.add_argument('--image_w', type=int, default=800)
    return parser.parse_args()


def build_model(name, image_size, device):
    if name == 'lidar':
        from src.models.lidar.pointpillars import PointPillars
        return PointPillars().to(device)
    elif name == 'camera':
        from src.models.camera.lift_splat import CameraDetector
        return CameraDetector(image_size=image_size).to(device)
    elif name == 'fusion':
        from src.models.fusion.feature_fusion import FeatureFusionDetector
        return FeatureFusionDetector(image_size=image_size).to(device)
    raise ValueError(name)


def get_scene_sample_tokens(nusc, scene_idx):
    scene = nusc.scene[scene_idx]
    tokens = []
    sample_token = scene['first_sample_token']
    while sample_token:
        tokens.append(sample_token)
        sample_token = nusc.get('sample', sample_token)['next']
    return tokens, scene['name']


def boxes_to_corners_3d(boxes: np.ndarray) -> np.ndarray:
    """boxes: (N, 7+) [x,y,z,w,l,h,yaw,...] in ego frame -> (N, 8, 3) corners in ego frame."""
    corners_out = []
    for box in boxes:
        cx, cy, cz, w, l, h, yaw = box[:7]
        x_corners = np.array([w, w, -w, -w, w, w, -w, -w]) / 2
        y_corners = np.array([l, -l, -l, l, l, -l, -l, l]) / 2
        z_corners = np.array([-h, -h, -h, -h, h, h, h, h]) / 2
        R = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
        corners = R @ np.stack([x_corners, y_corners, z_corners], axis=0)
        corners += np.array([[cx], [cy], [cz]])
        corners_out.append(corners.T)  # (8, 3)
    return np.array(corners_out) if corners_out else np.zeros((0, 8, 3))


def draw_boxes_on_image(img: np.ndarray, boxes: np.ndarray, extrinsic: np.ndarray, intrinsic: np.ndarray, color) -> np.ndarray:
    """Project ego-frame 3D boxes onto the camera image (extrinsic = camera-to-ego)."""
    if len(boxes) == 0:
        return img
    ego_to_cam = np.linalg.inv(extrinsic)  # (4,4)
    corners = boxes_to_corners_3d(boxes)  # (N, 8, 3)

    edges = [(0,1),(1,2),(2,3),(3,0),(4,5),(5,6),(6,7),(7,4),(0,4),(1,5),(2,6),(3,7)]

    for box_corners in corners:
        corners_h = np.concatenate([box_corners, np.ones((8, 1))], axis=1)  # (8,4)
        cam_pts = (ego_to_cam @ corners_h.T).T[:, :3]  # (8,3)
        if np.any(cam_pts[:, 2] <= 0.1):
            continue  # behind or too close to the camera; skip to avoid a garbled projection
        pix = (intrinsic @ cam_pts.T).T
        pix = pix[:, :2] / pix[:, 2:3]
        pix = pix.astype(int)
        for i, j in edges:
            cv2.line(img, tuple(pix[i]), tuple(pix[j]), color, 2)
    return img


def main():
    args = parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    image_size = (args.image_h, args.image_w)

    use_camera = args.model in ('camera', 'fusion')
    use_lidar = args.model in ('lidar', 'fusion')

    ds = NuScenesDataset(
        data_root=args.data_root, version=args.version, split='val',
        use_camera=use_camera, use_lidar=use_lidar, image_size=image_size,
    )

    model = build_model(args.model, image_size, device)
    ckpt = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt['model'])
    model.eval()
    print(f"Loaded {args.model} checkpoint from epoch {ckpt.get('epoch', '?')} (NDS {ckpt.get('nds', float('nan')):.4f})")

    anchors, _ = build_anchor_tensor(device)

    sample_tokens, scene_name = get_scene_sample_tokens(ds.nusc, args.scene_idx)
    print(f"Rendering scene '{scene_name}' ({len(sample_tokens)} frames) with model={args.model}")

    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    writer = None

    for i, token in enumerate(sample_tokens):
        sample = ds.nusc.get('sample', token)
        gt_boxes_np, gt_labels_np = ds._load_gt_boxes(sample)

        batch = {'gt_boxes': [torch.tensor(gt_boxes_np, dtype=torch.float32)],
                  'gt_labels': [torch.tensor(gt_labels_np, dtype=torch.long)]}

        bev_points = None
        if use_lidar:
            points_np = ds._load_lidar(sample)
            bev_points = points_np
            batch['points'] = [torch.tensor(points_np, dtype=torch.float32)]

        cam_extrinsic, cam_intrinsic, cam_img_bgr = None, None, None
        if use_camera:
            images, intrinsics, extrinsics = ds._load_cameras(sample)
            batch['images'] = images.unsqueeze(0)
            batch['intrinsics'] = intrinsics.unsqueeze(0)
            batch['extrinsics'] = extrinsics.unsqueeze(0)
            cam_idx = ds.camera_names.index(args.camera_name)
            cam_extrinsic = extrinsics[cam_idx].numpy()
            cam_intrinsic = intrinsics[cam_idx].numpy()

        # Always load the raw front camera image for display, independent of model input.
        cam_data = ds.nusc.get('sample_data', sample['data'][args.camera_name])
        cam_img_bgr = cv2.imread(os.path.join(args.data_root, cam_data['filename']))
        if not use_camera:
            cs = ds.nusc.get('calibrated_sensor', cam_data['calibrated_sensor_token'])
            from pyquaternion import Quaternion
            cam_intrinsic = np.array(cs['camera_intrinsic'])
            R = Quaternion(cs['rotation']).rotation_matrix
            cam_extrinsic = np.eye(4)
            cam_extrinsic[:3, :3] = R
            cam_extrinsic[:3, 3] = np.array(cs['translation'])

        with torch.no_grad():
            preds = model(batch)
            results = run_nms_and_decode(preds, anchors.view(-1, 7))[0]

        keep = results['scores'] > args.score_thresh
        pred_boxes = results['boxes'][keep].numpy()
        pred_scores = results['scores'][keep].numpy()

        # --- BEV panel ---
        # The BEV backdrop is always rendered from LiDAR points for visual context, even for
        # the camera-only model (which never sees these points as model input).
        vis_points = bev_points if bev_points is not None else ds._load_lidar(sample)
        bev_map = points_to_bev(vis_points, cfg=DEFAULT_BEV_CONFIG)
        bev_img = visualize_bev(bev_map, boxes=gt_boxes_np, pred_boxes=pred_boxes, cfg=DEFAULT_BEV_CONFIG, scale=2.0)
        bev_img_bgr = cv2.cvtColor(bev_img, cv2.COLOR_RGB2BGR)

        # --- Camera panel ---
        cam_img_bgr = draw_boxes_on_image(cam_img_bgr, gt_boxes_np, cam_extrinsic, cam_intrinsic, (0, 255, 0))
        cam_img_bgr = draw_boxes_on_image(cam_img_bgr, pred_boxes, cam_extrinsic, cam_intrinsic, (50, 50, 255))

        # Resize camera panel to match BEV panel height, then stitch side by side
        bev_h = bev_img_bgr.shape[0]
        scale = bev_h / cam_img_bgr.shape[0]
        cam_resized = cv2.resize(cam_img_bgr, (int(cam_img_bgr.shape[1] * scale), bev_h))

        frame = np.concatenate([bev_img_bgr, cam_resized], axis=1)
        cv2.putText(frame, f"{args.model} | scene {scene_name} | frame {i+1}/{len(sample_tokens)} | "
                            f"GT green, pred red (score>{args.score_thresh})",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        if writer is None:
            h, w = frame.shape[:2]
            writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*'mp4v'), args.fps, (w, h))
        writer.write(frame)
        print(f"  frame {i+1}/{len(sample_tokens)}: {len(pred_boxes)} preds, {len(gt_boxes_np)} GT")

    if writer is not None:
        writer.release()
    print(f"Saved demo video to {args.out}")


if __name__ == '__main__':
    main()
