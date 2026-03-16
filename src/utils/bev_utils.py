"""
Bird's Eye View (BEV) utilities for LiDAR point clouds.
Converts raw point clouds to BEV pseudo-images for 2D CNN processing.
"""

import numpy as np
import torch
import torch.nn.functional as F
from typing import Tuple, Optional


# Default BEV config (can be overridden)
DEFAULT_BEV_CONFIG = {
    'x_range': (-50.0, 50.0),
    'y_range': (-50.0, 50.0),
    'z_range': (-3.0, 5.0),
    'voxel_size': (0.2, 0.2, 8.0),  # x, y, z resolution
}


def get_bev_shape(cfg: dict = None) -> Tuple[int, int]:
    """Return (H, W) of BEV grid."""
    cfg = cfg or DEFAULT_BEV_CONFIG
    W = int((cfg['x_range'][1] - cfg['x_range'][0]) / cfg['voxel_size'][0])
    H = int((cfg['y_range'][1] - cfg['y_range'][0]) / cfg['voxel_size'][1])
    return H, W


def points_to_bev(
    points: np.ndarray,
    cfg: dict = None,
    n_height_bins: int = 4,
    normalize_intensity: bool = True,
) -> np.ndarray:
    """
    Convert LiDAR point cloud to BEV height-map representation.
    
    Args:
        points: (N, 4) array [x, y, z, intensity]
        cfg: BEV config dict
        n_height_bins: number of height slices
        normalize_intensity: whether to normalize intensity channel
    
    Returns:
        bev: (C, H, W) float32 array
             C = n_height_bins + 2 (density + intensity)
    """
    cfg = cfg or DEFAULT_BEV_CONFIG
    H, W = get_bev_shape(cfg)
    
    x_min, x_max = cfg['x_range']
    y_min, y_max = cfg['y_range']
    z_min, z_max = cfg['z_range']
    dx, dy = cfg['voxel_size'][0], cfg['voxel_size'][1]
    
    # Filter to range
    mask = (
        (points[:, 0] >= x_min) & (points[:, 0] < x_max) &
        (points[:, 1] >= y_min) & (points[:, 1] < y_max) &
        (points[:, 2] >= z_min) & (points[:, 2] < z_max)
    )
    pts = points[mask]
    
    if len(pts) == 0:
        return np.zeros((n_height_bins + 2, H, W), dtype=np.float32)
    
    # Discretize to BEV grid
    # Note: BEV image convention - x is forward (row direction), y is left (col direction)
    xi = ((pts[:, 0] - x_min) / dx).astype(np.int32).clip(0, W - 1)
    yi = ((pts[:, 1] - y_min) / dy).astype(np.int32).clip(0, H - 1)
    
    # Height bins
    z_norm = (pts[:, 2] - z_min) / (z_max - z_min)
    z_bin = (z_norm * n_height_bins).astype(np.int32).clip(0, n_height_bins - 1)
    
    bev = np.zeros((n_height_bins + 2, H, W), dtype=np.float32)
    
    # Height channels: max height in each bin
    for b in range(n_height_bins):
        bin_mask = z_bin == b
        if bin_mask.sum() > 0:
            bin_pts = pts[bin_mask]
            bin_xi = xi[bin_mask]
            bin_yi = yi[bin_mask]
            # Max height per cell
            np.maximum.at(bev[b], (bin_yi, bin_xi), (bin_pts[:, 2] - z_min) / (z_max - z_min))
    
    # Density channel (log of point count per cell)
    density = np.zeros((H, W), dtype=np.float32)
    np.add.at(density, (yi, xi), 1.0)
    bev[n_height_bins] = np.log1p(density)
    
    # Max intensity channel
    np.maximum.at(bev[n_height_bins + 1], (yi, xi), pts[:, 3] / 255.0 if normalize_intensity else pts[:, 3])
    
    return bev


def voxelize_points(
    points: torch.Tensor,
    voxel_size: Tuple[float, float, float] = (0.2, 0.2, 8.0),
    point_cloud_range: Tuple[float, ...] = (-50, -50, -3, 50, 50, 5),
    max_points_per_voxel: int = 32,
    max_voxels: int = 16000,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Voxelize point cloud for PointPillars (pillars = flat voxels in z).
    
    Returns:
        voxels: (num_voxels, max_pts, 4) - point features per voxel
        coords: (num_voxels, 3) - voxel grid coordinates (z, y, x)
        num_points: (num_voxels,) - actual points per voxel
    """
    pts = points.cpu().numpy() if isinstance(points, torch.Tensor) else points
    
    x_min, y_min, z_min, x_max, y_max, z_max = point_cloud_range
    dx, dy, dz = voxel_size
    
    # Filter
    mask = (
        (pts[:, 0] >= x_min) & (pts[:, 0] < x_max) &
        (pts[:, 1] >= y_min) & (pts[:, 1] < y_max) &
        (pts[:, 2] >= z_min) & (pts[:, 2] < z_max)
    )
    pts = pts[mask]
    
    if len(pts) == 0:
        return (
            torch.zeros((1, max_points_per_voxel, pts.shape[1]), dtype=torch.float32),
            torch.zeros((1, 3), dtype=torch.int32),
            torch.zeros(1, dtype=torch.int32)
        )
    
    # Compute voxel indices
    coords_float = (pts[:, :3] - np.array([x_min, y_min, z_min])) / np.array([dx, dy, dz])
    coords_int = coords_float.astype(np.int32)
    
    grid_x = int((x_max - x_min) / dx)
    grid_y = int((y_max - y_min) / dy)
    grid_z = int((z_max - z_min) / dz)
    
    coords_int[:, 0] = np.clip(coords_int[:, 0], 0, grid_x - 1)
    coords_int[:, 1] = np.clip(coords_int[:, 1], 0, grid_y - 1)
    coords_int[:, 2] = np.clip(coords_int[:, 2], 0, grid_z - 1)
    
    # Unique voxels
    voxel_hash = coords_int[:, 0] + coords_int[:, 1] * grid_x + coords_int[:, 2] * grid_x * grid_y
    unique_hash, inverse = np.unique(voxel_hash, return_inverse=True)
    
    num_voxels = min(len(unique_hash), max_voxels)
    ndim = pts.shape[1]
    
    voxels = np.zeros((num_voxels, max_points_per_voxel, ndim), dtype=np.float32)
    num_points = np.zeros(num_voxels, dtype=np.int32)
    voxel_coords = np.zeros((num_voxels, 3), dtype=np.int32)
    
    for i, h in enumerate(unique_hash[:num_voxels]):
        pt_indices = np.where(voxel_hash == h)[0]
        n = min(len(pt_indices), max_points_per_voxel)
        voxels[i, :n] = pts[pt_indices[:n]]
        num_points[i] = n
        
        idx = pt_indices[0]
        # Store as (z, y, x) for indexing
        voxel_coords[i] = [coords_int[idx, 2], coords_int[idx, 1], coords_int[idx, 0]]
    
    return (
        torch.tensor(voxels, dtype=torch.float32),
        torch.tensor(voxel_coords, dtype=torch.int32),
        torch.tensor(num_points, dtype=torch.int32)
    )


def boxes_to_bev_corners(boxes: torch.Tensor) -> torch.Tensor:
    """
    Convert 3D boxes to BEV corner representation.
    
    Args:
        boxes: (N, 7+) tensor [x, y, z, w, l, h, yaw, ...]
    
    Returns:
        corners: (N, 4, 2) BEV corners [x, y]
    """
    x, y = boxes[:, 0], boxes[:, 1]
    w, l = boxes[:, 3], boxes[:, 4]
    yaw = boxes[:, 6]
    
    cos_a = torch.cos(yaw)
    sin_a = torch.sin(yaw)
    
    # 4 corners relative to center (before rotation)
    # (w is along x-axis, l is along y-axis)
    corners_x = torch.stack([w/2, w/2, -w/2, -w/2], dim=1)
    corners_y = torch.stack([l/2, -l/2, -l/2, l/2], dim=1)
    
    # Rotate
    rot_x = cos_a.unsqueeze(1) * corners_x - sin_a.unsqueeze(1) * corners_y
    rot_y = sin_a.unsqueeze(1) * corners_x + cos_a.unsqueeze(1) * corners_y
    
    # Translate
    corners_bev_x = rot_x + x.unsqueeze(1)
    corners_bev_y = rot_y + y.unsqueeze(1)
    
    return torch.stack([corners_bev_x, corners_bev_y], dim=2)  # (N, 4, 2)


def visualize_bev(
    bev_map: np.ndarray,
    boxes: Optional[np.ndarray] = None,
    pred_boxes: Optional[np.ndarray] = None,
    cfg: dict = None,
    scale: float = 2.0,
) -> np.ndarray:
    """
    Render BEV map with optional GT (green) and pred (red) boxes.
    
    Args:
        bev_map: (C, H, W)
        boxes: (N, 7+) GT boxes in world coords
        pred_boxes: (M, 7+) predicted boxes
        scale: upscale factor for visibility
    
    Returns:
        img: (H*scale, W*scale, 3) uint8 RGB image
    """
    cfg = cfg or DEFAULT_BEV_CONFIG - {
    'x_range': (-50.0, 50.0),
    'y_range': (-50.0, 50.0),
    'z_range': (-3.0, 5.0),
    'voxel_size': (0.4, 0.4, 8.0),  # changed from 0.2 to 0.4
    }
    
    # Create RGB image from density channel
    density = bev_map[-2]  # density channel
    intensity = bev_map[-1]  # intensity channel
    
    # Normalize
    d_norm = np.clip(density / (density.max() + 1e-6), 0, 1)
    i_norm = np.clip(intensity, 0, 1)
    
    img = np.zeros((H, W, 3), dtype=np.float32)
    img[:, :, 0] = d_norm  # R: density
    img[:, :, 1] = i_norm  # G: intensity
    img[:, :, 2] = d_norm * 0.5  # B: density dimmed
    
    img = (img * 255).astype(np.uint8)
    
    # Scale up
    if scale != 1.0:
        new_h, new_w = int(H * scale), int(W * scale)
        img = np.asarray(img, dtype=np.uint8)
        import cv2
        img = cv2.resize(img, (new_w, new_h))
    
    # Draw boxes (requires opencv)
    try:
        import cv2
        x_min, x_max = cfg['x_range']
        y_min, y_max = cfg['y_range']
        
        def world_to_pixel(x, y):
            """Convert world coords to pixel coords."""
            px = int((x - x_min) / (x_max - x_min) * W * scale)
            py = int((y - y_min) / (y_max - y_min) * H * scale)
            return px, py
        
        for box_set, color in [(boxes, (0, 255, 0)), (pred_boxes, (255, 50, 50))]:
            if box_set is None:
                continue
            for box in box_set:
                cx, cy, cz, bw, bl, bh, yaw = box[:7]
                
                # Compute 4 corners
                cos_a, sin_a = np.cos(yaw), np.sin(yaw)
                corners = np.array([
                    [bw/2, bl/2], [bw/2, -bl/2],
                    [-bw/2, -bl/2], [-bw/2, bl/2]
                ])
                rot = np.array([[cos_a, -sin_a], [sin_a, cos_a]])
                corners = (rot @ corners.T).T + np.array([cx, cy])
                
                pts = np.array([world_to_pixel(c[0], c[1]) for c in corners])
                cv2.polylines(img, [pts.reshape(-1, 1, 2)], True, color, 2)
    except Exception:
        pass
    
    return img
