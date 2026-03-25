"""Step 4 — Project cone positions onto the aligned BEV image.

Iterates over every cone collected in correspondences.json, transforms each
cone's 3D world position into aligned BEV pixel coordinates using the
BevTransform saved by step 3, and draws colour-coded circles on copies of
drone_bev_aligned.png — one composite image and one image per camera.

Outputs (all in output_dir/)
----------------------------
  cones_on_bev.png            — all cameras on one image
  cones_on_bev_camXXX.png     — per-camera image (XXX = camera id)
  projected_cones.json        — world coords, BEV pixel coords, camera ids
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from bev_pose_eval.config import Config
from bev_pose_eval.core.bev import BevTransform, color_for_camera


def _draw_cone(img: np.ndarray, px: int, py: int, radius: int,
               thickness: int, color: Tuple[int, int, int], label: str) -> None:
    """Draw an unfilled circle with a label."""
    cv2.circle(img, (px, py), radius, color, thickness)
    cv2.putText(img, label, (px + radius + 4, py + 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)


def _add_legend(img: np.ndarray,
                cam_ids: List[int],
                panel_w: int = 180) -> np.ndarray:
    """Append a colour legend panel on the right."""
    h = img.shape[0]
    panel = np.full((h, panel_w, 3), 40, dtype=np.uint8)
    cv2.putText(panel, "Cameras", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
    y = 60
    for cid in sorted(cam_ids):
        c = color_for_camera(cid)
        cv2.circle(panel, (20, y), 8, c, -1)
        cv2.putText(panel, f"Cam {cid}", (36, y + 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (240, 240, 240), 1)
        y += 28
    return np.hstack([img, panel])


def run_step4(cfg: Config) -> None:
    # ------------------------------------------------------------------ inputs
    corr_file  = cfg.output_dir / "correspondences.json"
    xform_file = cfg.output_dir / "bev_transform.json"
    bev_img    = cfg.output_dir / "drone_bev_aligned.png"

    for f in (corr_file, xform_file, bev_img):
        if not f.exists():
            print(f"ERROR: Required file missing: {f}")
            sys.exit(1)

    print("\n" + "=" * 60)
    print("Step 4 — Project Cones onto BEV")
    print("=" * 60)

    with open(corr_file) as fh:
        data = json.load(fh)

    bev_transform = BevTransform.load(xform_file)
    base = cv2.imread(str(bev_img))
    if base is None:
        print(f"ERROR: Cannot load {bev_img}")
        sys.exit(1)

    r = cfg.s4.marker_radius
    t = cfg.s4.marker_thickness

    # ------------------------------------------------------------------ project
    projected: List[Dict[str, Any]] = []
    per_cam: Dict[int, np.ndarray] = {}
    composite = base.copy()

    cones = data["cones"]
    all_cam_ids: List[int] = []

    for cone in cones:
        cid      = cone["cone_id"]
        wx, wy   = cone["coords_3d"][0], cone["coords_3d"][1]
        cam_ids  = [int(k) for k in cone.get("observations", {}).keys()]

        px, py = bev_transform.world_to_aligned_bev(wx, wy)
        ix, iy = int(round(px)), int(round(py))
        h, w   = composite.shape[:2]

        entry: Dict[str, Any] = {
            "cone_id":    cid,
            "world_xy":   [wx, wy],
            "bev_pixel":  [ix, iy],
            "camera_ids": cam_ids,
            "in_frame":   0 <= ix < w and 0 <= iy < h,
        }
        projected.append(entry)

        if not entry["in_frame"]:
            print(f"  Cone {cid} outside BEV bounds ({ix}, {iy}) — skipped")
            continue

        # Draw on composite (average colour of all cameras)
        composites_colors = [color_for_camera(c) for c in cam_ids] if cam_ids else [(200, 200, 200)]
        avg_color = tuple(map(int, np.mean(composites_colors, axis=0)))
        _draw_cone(composite, ix, iy, r, t, avg_color, str(cid))

        # Draw on per-camera images
        for cam_id in cam_ids:
            if cam_id not in per_cam:
                per_cam[cam_id] = base.copy()
            color = color_for_camera(cam_id)
            _draw_cone(per_cam[cam_id], ix, iy, r, t, color, str(cid))
            if cam_id not in all_cam_ids:
                all_cam_ids.append(cam_id)

    print(f"  Projected {len(projected)} cones; "
          f"{sum(e['in_frame'] for e in projected)} in frame")

    # ------------------------------------------------------------------ save
    composite_with_legend = _add_legend(composite, all_cam_ids)
    out_composite = cfg.output_dir / "cones_on_bev.png"
    cv2.imwrite(str(out_composite), composite_with_legend)
    print(f"  Saved composite → {out_composite}")

    for cam_id, img in per_cam.items():
        path = cfg.output_dir / f"cones_on_bev_cam{cam_id:03d}.png"
        cv2.imwrite(str(path), _add_legend(img, [cam_id]))
        print(f"  Saved cam {cam_id} → {path}")

    out_json = cfg.output_dir / "projected_cones.json"
    with open(out_json, "w") as fh:
        json.dump({"projected_cones": projected}, fh, indent=2)
    print(f"  Saved JSON → {out_json}")
