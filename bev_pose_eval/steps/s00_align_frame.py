"""Step 0.0 — Ground-plane frame alignment.

Fits a plane to the point cloud using RANSAC, then rotates and translates the
entire scene so that:
  * Z is perpendicular to the ground (pointing upward, toward the cameras).
  * X, Y are parallel to the ground.
  * The origin sits at the centroid of the ground-plane inlier points.

Outputs
-------
output_dir/aligned_pointcloud.ply
    The full point cloud in the aligned frame.
output_dir/aligned_poses.txt
    Camera poses transformed into the aligned frame.
output_dir/alignment_transform.json
    The rotation matrix R_align and origin used for the transform, plus
    diagnostic statistics.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from bev_pose_eval.config import Config
from bev_pose_eval.core.camera import quat_to_R, R_to_quat, camera_center
from bev_pose_eval.io.colmap import read_poses_txt, build_intrinsics, write_poses_txt
from bev_pose_eval.io.ply import load_ply, save_ply


# ---------------------------------------------------------------------------
# RANSAC plane fitting
# ---------------------------------------------------------------------------

def _plane_distances(pts: np.ndarray, normal: np.ndarray, d: float) -> np.ndarray:
    """Unsigned point-to-plane distances for the plane n·x + d = 0."""
    return np.abs(pts @ normal + d)


def _fit_plane_svd(pts: np.ndarray):
    """Fit a plane to *pts* using SVD.  Returns (normal, d) where n·x + d = 0."""
    centroid = pts.mean(axis=0)
    centered = pts - centroid
    _, _, Vt = np.linalg.svd(centered, full_matrices=False)
    normal = Vt[-1]                     # smallest singular value → plane normal
    normal = normal / np.linalg.norm(normal)
    d = -float(normal @ centroid)
    return normal, d


def _ransac_plane(
    pts: np.ndarray,
    threshold: float,
    n_iter: int,
    min_inliers: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """RANSAC plane fit.

    Returns
    -------
    normal : (3,) float ndarray
        Unit normal of the best plane found (not yet oriented).
    inlier_mask : (N,) bool ndarray
        Mask over *pts* selecting inliers.
    """
    n = len(pts)
    best_mask = np.zeros(n, dtype=bool)
    best_count = 0

    for _ in range(n_iter):
        idx = rng.choice(n, size=3, replace=False)
        sample = pts[idx]
        # Degenerate — collinear sample
        v1 = sample[1] - sample[0]
        v2 = sample[2] - sample[0]
        normal = np.cross(v1, v2)
        norm_len = np.linalg.norm(normal)
        if norm_len < 1e-10:
            continue
        normal = normal / norm_len
        d = -float(normal @ sample[0])

        dists = _plane_distances(pts, normal, d)
        mask = dists < threshold
        count = int(mask.sum())
        if count > best_count:
            best_count = count
            best_mask = mask
            if count == n:
                break

    if best_count < min_inliers:
        raise RuntimeError(
            f"RANSAC failed: only {best_count} inliers (need {min_inliers}). "
            "Try increasing ransac_iterations or ransac_distance_threshold."
        )

    # SVD-refine on all inliers
    inliers = pts[best_mask]
    normal, _ = _fit_plane_svd(inliers)
    return normal, best_mask


# ---------------------------------------------------------------------------
# Rotation helpers
# ---------------------------------------------------------------------------

def _rotation_from_to(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Build a rotation matrix R such that R @ a = b (both unit vectors)."""
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    v = np.cross(a, b)
    c = float(np.dot(a, b))
    if abs(c + 1.0) < 1e-10:
        # 180-degree rotation — pick an arbitrary perpendicular axis
        perp = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        axis = np.cross(a, perp)
        axis /= np.linalg.norm(axis)
        # Rodrigues: R = I*cos(pi) + (1-cos(pi))*axis*axis^T + sin(pi)*[axis]x
        #           = -I + 2*axis*axis^T
        return -np.eye(3) + 2.0 * np.outer(axis, axis)

    s = np.linalg.norm(v)
    kmat = np.array([
        [ 0.0,  -v[2],  v[1]],
        [ v[2],  0.0,  -v[0]],
        [-v[1],  v[0],  0.0 ],
    ])
    return np.eye(3) + kmat + kmat @ kmat * ((1.0 - c) / (s * s))


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def run_step00(cfg: Config) -> None:
    """Align the world frame to the ground plane."""
    print("=== Step 0.0: Ground-plane frame alignment ===")

    # ------------------------------------------------------------------ #
    # 1. Load point cloud
    # ------------------------------------------------------------------ #
    print(f"  Loading point cloud: {cfg.ply_path}")
    pts_full, colors = load_ply(cfg.ply_path, downsample_factor=1)
    print(f"  Loaded {len(pts_full):,} points")

    # ------------------------------------------------------------------ #
    # 2. RANSAC on a downsampled subset
    # ------------------------------------------------------------------ #
    ds = cfg.s00.ply_downsample
    pts_rs = pts_full[::ds]
    print(f"  RANSAC on {len(pts_rs):,} points (downsample={ds}) …")

    rng = np.random.default_rng(42)
    normal, inlier_mask_rs = _ransac_plane(
        pts_rs,
        threshold=cfg.s00.ransac_distance_threshold,
        n_iter=cfg.s00.ransac_iterations,
        min_inliers=cfg.s00.min_ground_inliers,
        rng=rng,
    )

    inlier_count = int(inlier_mask_rs.sum())
    inlier_pct = 100.0 * inlier_count / len(pts_rs)
    print(f"  Ground-plane inliers: {inlier_count:,} / {len(pts_rs):,} ({inlier_pct:.1f}%)")

    # ------------------------------------------------------------------ #
    # 3. Orient normal toward cameras (should point upward, toward cameras)
    # ------------------------------------------------------------------ #
    poses = read_poses_txt(cfg.poses_file)
    cam_centers = []
    for p in poses.values():
        R = quat_to_R(p["qw"], p["qx"], p["qy"], p["qz"])
        t = np.array([p["tx"], p["ty"], p["tz"]])
        cam_centers.append(camera_center(R, t))
    avg_cam_center = np.mean(cam_centers, axis=0)

    ground_centroid = pts_rs[inlier_mask_rs].mean(axis=0)
    if np.dot(normal, avg_cam_center - ground_centroid) < 0:
        normal = -normal

    # ------------------------------------------------------------------ #
    # 4. Compute tilt angle and alignment rotation
    # ------------------------------------------------------------------ #
    z_up = np.array([0.0, 0.0, 1.0])
    tilt_deg = float(np.degrees(np.arccos(np.clip(np.dot(normal, z_up), -1, 1))))
    print(f"  Ground plane tilt from vertical: {tilt_deg:.3f}°")

    R_align = _rotation_from_to(normal, z_up)
    origin = ground_centroid.copy()

    # Verify: after alignment the normal should be [0,0,1]
    aligned_normal = R_align @ normal
    assert np.allclose(aligned_normal, z_up, atol=1e-6), (
        f"Alignment check failed: aligned normal = {aligned_normal}"
    )

    # ------------------------------------------------------------------ #
    # 5. Transform full point cloud
    # ------------------------------------------------------------------ #
    print("  Transforming point cloud …")
    pts_aligned = (R_align @ (pts_full - origin).T).T

    # ------------------------------------------------------------------ #
    # 6. Transform poses
    # ------------------------------------------------------------------ #
    # Original:  x_cam = R_old @ x_world + t_old
    # New frame: x_world_new = R_align @ (x_world_old - origin)
    #            => x_world_old = R_align.T @ x_world_new + origin
    # => x_cam = R_old @ (R_align.T @ x_world_new + origin) + t_old
    #          = (R_old @ R_align.T) @ x_world_new + (R_old @ origin + t_old)
    # => R_new = R_old @ R_align.T
    # => t_new = R_old @ origin + t_old
    new_poses: dict = {}
    for cam_id, p in poses.items():
        R_old = quat_to_R(p["qw"], p["qx"], p["qy"], p["qz"])
        t_old = np.array([p["tx"], p["ty"], p["tz"]])
        R_new = R_old @ R_align.T
        t_new = R_old @ origin + t_old
        qw, qx, qy, qz = R_to_quat(R_new)
        new_poses[cam_id] = dict(
            name=p["name"],
            qw=qw, qx=qx, qy=qy, qz=qz,
            tx=float(t_new[0]), ty=float(t_new[1]), tz=float(t_new[2]),
        )

    # ------------------------------------------------------------------ #
    # 7. Save outputs
    # ------------------------------------------------------------------ #
    out_ply = cfg.output_dir / "aligned_pointcloud.ply"
    out_poses = cfg.output_dir / "aligned_poses.txt"
    out_json = cfg.output_dir / "alignment_transform.json"

    print(f"  Saving aligned point cloud → {out_ply}")
    save_ply(out_ply, pts_aligned, colors)

    print(f"  Saving aligned poses → {out_poses}")
    write_poses_txt(out_poses, new_poses)

    transform_info = {
        "R_align": R_align.tolist(),
        "origin": origin.tolist(),
        "inlier_count": inlier_count,
        "total_ransac_points": len(pts_rs),
        "tilt_deg": tilt_deg,
        "ground_normal_before_align": normal.tolist(),
        "ransac_distance_threshold": cfg.s00.ransac_distance_threshold,
    }
    print(f"  Saving alignment transform → {out_json}")
    with open(out_json, "w") as fj:
        json.dump(transform_info, fj, indent=2)

    # ------------------------------------------------------------------ #
    # 8. Done
    # ------------------------------------------------------------------ #
    print()
    print("  Done.")
    print("  Downstream steps (1–4b) will automatically use the aligned point")
    print("  cloud and poses — no config.yaml changes are needed.")
    print("  Re-run step 1 to refresh correspondences in the new frame.")
    print()
