"""Step 0.1 — Image undistortion.

Uses the calibrated camera intrinsics to produce undistorted (rectified) images
for all cameras listed in the poses file.  The new camera matrix is computed
with ``cv2.getOptimalNewCameraMatrix`` using ``alpha=cfg.s01.alpha``:

  alpha=0  — crop to valid pixels (no black borders)
  alpha=1  — keep all pixels (black borders visible)

Outputs
-------
output_dir/undistorted/<image_name>
    One undistorted image per camera, cropped to the valid-pixel ROI.
output_dir/undistorted_cameras.json
    Per-camera metadata:
      K_new    : 3×3 camera matrix before crop
      K_cropped: 3×3 camera matrix adjusted for the crop offset
      roi      : [x, y, w, h] crop rectangle (valid pixel region)
      width    : image width after crop
      height   : image height after crop
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

from bev_pose_eval.config import Config
from bev_pose_eval.core.camera import make_K, make_dist
from bev_pose_eval.io.colmap import read_poses_txt, build_intrinsics


def run_step01(cfg: Config) -> None:
    """Undistort all camera images and write them to output_dir/undistorted/."""
    print("=== Step 0.1: Image undistortion ===")

    # ------------------------------------------------------------------ #
    # 1. Load poses (prefer aligned poses if they exist)
    # ------------------------------------------------------------------ #
    aligned_poses_path = cfg.output_dir / "aligned_poses.txt"
    if aligned_poses_path.exists():
        poses_path = aligned_poses_path
        print(f"  Using aligned poses: {poses_path}")
    else:
        poses_path = cfg.poses_file
        print(f"  Using poses: {poses_path}")

    poses = read_poses_txt(poses_path)

    # ------------------------------------------------------------------ #
    # 2. Load intrinsics
    # ------------------------------------------------------------------ #
    intrinsics = build_intrinsics(
        colmap_cameras_path=cfg.colmap_cameras,
        manual_table=cfg.camera_intrinsics,
        poses=poses,
    )

    # ------------------------------------------------------------------ #
    # 3. Prepare output directory
    # ------------------------------------------------------------------ #
    out_dir = cfg.output_dir / "undistorted"
    out_dir.mkdir(parents=True, exist_ok=True)

    alpha = float(cfg.s01.alpha)

    cameras_meta: dict = {}

    # ------------------------------------------------------------------ #
    # 4. Undistort each camera image
    # ------------------------------------------------------------------ #
    for cam_id, pose in sorted(poses.items()):
        img_name = pose["name"]
        img_path = cfg.images_dir / img_name

        if not img_path.exists():
            print(f"  [WARN] Image not found, skipping: {img_path}", file=sys.stderr)
            continue

        if cam_id not in intrinsics:
            print(f"  [WARN] No intrinsics for camera {cam_id}, skipping.",
                  file=sys.stderr)
            continue

        intr = intrinsics[cam_id]
        K = make_K(intr)
        dist = make_dist(intr)
        w_orig = int(intr["w"])
        h_orig = int(intr["h"])

        img = cv2.imread(str(img_path))
        if img is None:
            print(f"  [WARN] Could not read image: {img_path}", file=sys.stderr)
            continue

        # Use image dimensions from the file if intrinsics width/height are 0
        if w_orig == 0 or h_orig == 0:
            h_orig, w_orig = img.shape[:2]

        K_new, roi = cv2.getOptimalNewCameraMatrix(
            K, dist, (w_orig, h_orig), alpha=alpha, newImgSize=(w_orig, h_orig)
        )

        undistorted = cv2.undistort(img, K, dist, newCameraMatrix=K_new)

        # Crop to the valid-pixel ROI
        x, y, w_crop, h_crop = roi
        undistorted = undistorted[y:y + h_crop, x:x + w_crop]

        # Adjust principal point for the crop offset
        K_cropped = K_new.copy()
        K_cropped[0, 2] -= x
        K_cropped[1, 2] -= y

        out_path = out_dir / img_name
        cv2.imwrite(str(out_path), undistorted)

        cameras_meta[str(cam_id)] = {
            "K_new": K_new.tolist(),
            "K_cropped": K_cropped.tolist(),
            "roi": list(roi),
            "width": w_crop,
            "height": h_crop,
        }

        print(f"  cam {cam_id} ({img_name}): "
              f"{w_orig}×{h_orig} → {w_crop}×{h_crop}  →  {out_path}")

    # ------------------------------------------------------------------ #
    # 5. Save metadata JSON
    # ------------------------------------------------------------------ #
    meta_path = cfg.output_dir / "undistorted_cameras.json"
    with open(meta_path, "w") as fj:
        json.dump(cameras_meta, fj, indent=2)
    print(f"  Saved camera metadata → {meta_path}")

    n = len(cameras_meta)
    print(f"\n  Done. {n} image(s) written to {out_dir}")
    print(f"  To use undistorted images in downstream steps, update config.yaml with:")
    print(f"    images_dir: {out_dir}")
    print()
