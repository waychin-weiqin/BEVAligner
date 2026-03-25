"""Refit the BEV perspective transform (M_persp) from step-4b cone clicks.

Instead of relying on 4 manually selected track-corner points (step 3), this
tool uses the large pool of per-cone BEV pixel clicks collected during step 4b
to fit a more accurate homography using RANSAC.

Algorithm
---------
  1. For every ``bev_pixel`` in ``clicked_cone_tips.json`` find the closest
     known cone (by Euclidean distance to its expected aligned-BEV position
     computed from the *current* bev_transform).  Clicks matched within
     ``--match-threshold`` pixels are accepted.

  2. The matched aligned-BEV pixel is un-rotated back to the pre-rotation
     rectified space (reversing the optional 90° CCW applied in BevTransform).

  3. Multiple clicks that land on the same cone (from different cameras) are
     median-pooled, giving one robust correspondence per cone.

  4. ``cv2.findHomography(ortho_coords, pre_rotation_coords, RANSAC)`` fits
     ``M_persp_new`` from the pooled correspondences.

  5. ``bev_transform.json`` is updated in-place.  Before/after reprojection
     error and RANSAC inlier counts are printed.

Note
----
  After updating ``bev_transform.json`` the file ``drone_bev_aligned.png`` is
  stale (it was warped with the old M_persp).  Re-run step 3 or pass
  ``--rewarp DRONE_IMG`` to re-generate the aligned BEV image.

Usage
-----
    bev-refit-bev --config config.yaml
    bev-refit-bev --config config.yaml --dry-run
    bev-refit-bev --config config.yaml --rewarp assets/drone_ortho.jpg
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Local imports
# ---------------------------------------------------------------------------
_HERE = Path(__file__).resolve().parent.parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from bev_pose_eval.config import load_config
from bev_pose_eval.core.bev import BevTransform


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _aligned_to_pre_rotation(
    bx: float,
    by: float,
    pre_rotation_size: Tuple[int, int],
    rotate_ccw_90: bool,
) -> Tuple[float, float]:
    """Invert the optional CCW-90° rotation to recover the pre-rotation pixel.

    ``world_to_aligned_bev`` applies::

        (ax, ay)  →  (ay, pre_w - 1 - ax)     # if rotate_ccw_90

    Inverse (solve for ax, ay)::

        bx = ay   ⟹  ay = bx
        by = pre_w - 1 - ax  ⟹  ax = pre_w - 1 - by

    Parameters
    ----------
    bx, by         aligned-BEV pixel from drone_bev_aligned.png
    pre_rotation_size  (width, height) before the rotation
    rotate_ccw_90  whether the 90° CCW rotation was applied
    """
    if rotate_ccw_90:
        pre_w = pre_rotation_size[0]
        return pre_w - 1 - by, bx
    return bx, by


def _reproj_errors(
    ortho_pts: np.ndarray,   # (N, 2)
    dst_pts:   np.ndarray,   # (N, 2)  pre-rotation
    M:         np.ndarray,   # 3×3
) -> np.ndarray:
    """Return per-point reprojection error (px) for M mapping ortho → pre-rot."""
    n = len(ortho_pts)
    src_h = np.hstack([ortho_pts, np.ones((n, 1), dtype=np.float64)])  # (N,3)
    proj = (M @ src_h.T).T                                              # (N,3)
    proj = proj[:, :2] / proj[:, 2:3]                                  # (N,2)
    return np.linalg.norm(proj - dst_pts, axis=1)


# ---------------------------------------------------------------------------
# Core routine
# ---------------------------------------------------------------------------

def refit_bev_transform(
    bev_transform_path: Path,
    clicked_cone_tips_path: Path,
    correspondences_path: Path,
    output_path: Optional[Path] = None,
    match_threshold: float = 50.0,
    ransac_threshold: float = 3.0,
    rewarp_drone_img: Optional[Path] = None,
    dry_run: bool = False,
) -> None:
    """Refit M_persp and (optionally) update bev_transform.json."""

    # ------------------------------------------------------------------
    # Load inputs
    # ------------------------------------------------------------------
    bev_transform = BevTransform.load(bev_transform_path)
    ortho = bev_transform.ortho_params

    with open(correspondences_path) as f:
        corr_data = json.load(f)
    cones: List[Dict] = corr_data["cones"]

    with open(clicked_cone_tips_path) as f:
        tips_data = json.load(f)
    all_clicks: List[Dict] = tips_data["clicked_cone_tips"]

    print(f"\n  Loaded {len(cones)} cones from correspondences.json")
    print(f"  Loaded {len(all_clicks)} BEV-pixel clicks from clicked_cone_tips.json")

    # ------------------------------------------------------------------
    # Pre-compute expected aligned-BEV positions (using current M_persp)
    # ------------------------------------------------------------------
    expected: Dict[int, Tuple[float, float]] = {}   # cone_id → (bx, by)
    for cone in cones:
        cid = cone["cone_id"]
        cx, cy = cone["coords_3d"][0], cone["coords_3d"][1]
        bx, by = bev_transform.world_to_aligned_bev(cx, cy)
        expected[cid] = (bx, by)

    cone_ids   = np.array(list(expected.keys()))
    exp_coords = np.array(list(expected.values()), dtype=np.float64)  # (N,2)

    # ------------------------------------------------------------------
    # Match each click to the nearest expected cone position
    # ------------------------------------------------------------------
    # Accumulate pre-rotation dst per cone: cone_id → list of (px, py)
    pre_rot_per_cone: Dict[int, List[Tuple[float, float]]] = {}
    n_rejected = 0

    for entry in all_clicks:
        bx_click, by_click = float(entry["bev_pixel"][0]), float(entry["bev_pixel"][1])
        click_pt = np.array([bx_click, by_click], dtype=np.float64)

        dists = np.linalg.norm(exp_coords - click_pt, axis=1)
        nearest_idx = int(np.argmin(dists))
        nearest_dist = float(dists[nearest_idx])

        if nearest_dist > match_threshold:
            n_rejected += 1
            continue

        cid = int(cone_ids[nearest_idx])
        cone_cx, cone_cy = None, None
        for cone in cones:
            if cone["cone_id"] == cid:
                cone_cx, cone_cy = cone["coords_3d"][0], cone["coords_3d"][1]
                break

        ax, ay = _aligned_to_pre_rotation(
            bx_click, by_click,
            bev_transform.pre_rotation_size,
            bev_transform.rotate_ccw_90,
        )
        pre_rot_per_cone.setdefault(cid, []).append((ax, ay))

    print(f"\n  Matched {len(pre_rot_per_cone)} unique cones "
          f"(rejected {n_rejected} clicks > {match_threshold:.0f} px from nearest hint)")

    if len(pre_rot_per_cone) < 4:
        print("  ERROR: Need ≥ 4 matched cones to fit a homography.  "
              "Check match_threshold or run step 4b first.")
        sys.exit(1)

    # ------------------------------------------------------------------
    # Build correspondence arrays (one entry per cone, median-pooled)
    # ------------------------------------------------------------------
    cone_ids_matched = sorted(pre_rot_per_cone.keys())
    world_xy: Dict[int, Tuple[float, float]] = {
        cone["cone_id"]: (cone["coords_3d"][0], cone["coords_3d"][1])
        for cone in cones
    }

    src_pts: List[Tuple[float, float]] = []  # ortho pixel
    dst_pts: List[Tuple[float, float]] = []  # pre-rotation pixel (median)

    for cid in cone_ids_matched:
        cx, cy = world_xy[cid]
        ox, oy = ortho.world_to_bev(cx, cy)
        pre_rots = np.array(pre_rot_per_cone[cid], dtype=np.float64)
        med_ax = float(np.median(pre_rots[:, 0]))
        med_ay = float(np.median(pre_rots[:, 1]))
        src_pts.append((ox, oy))
        dst_pts.append((med_ax, med_ay))

    src = np.array(src_pts, dtype=np.float64)
    dst = np.array(dst_pts, dtype=np.float64)

    n_pts = len(src)
    print(f"  {n_pts} cones used for RANSAC homography fit")

    # ------------------------------------------------------------------
    # Reprojection error BEFORE refitting
    # ------------------------------------------------------------------
    old_errs = _reproj_errors(src, dst, bev_transform.perspective_M)
    print(f"\n  Reprojection error BEFORE refit:")
    print(f"    mean  = {old_errs.mean():.2f} px")
    print(f"    median= {np.median(old_errs):.2f} px")
    print(f"    max   = {old_errs.max():.2f} px")

    # ------------------------------------------------------------------
    # Fit new M_persp with RANSAC
    # ------------------------------------------------------------------
    M_new, mask = cv2.findHomography(src, dst, cv2.RANSAC, ransac_threshold)
    if M_new is None:
        print("  ERROR: findHomography failed (degenerate configuration?).")
        sys.exit(1)

    inliers = int(mask.ravel().sum())
    print(f"\n  RANSAC: {inliers}/{n_pts} inliers "
          f"(threshold = {ransac_threshold:.1f} px)")

    # Reprojection error AFTER refitting (inliers only)
    new_errs = _reproj_errors(src, dst, M_new)
    inlier_mask = mask.ravel().astype(bool)
    print(f"\n  Reprojection error AFTER refit (all {n_pts} points):")
    print(f"    mean  = {new_errs.mean():.2f} px")
    print(f"    median= {np.median(new_errs):.2f} px")
    print(f"    max   = {new_errs.max():.2f} px")
    if inliers < n_pts:
        print(f"  Reprojection error AFTER refit ({inliers} inliers only):")
        print(f"    mean  = {new_errs[inlier_mask].mean():.2f} px")
        print(f"    median= {np.median(new_errs[inlier_mask]):.2f} px")
        print(f"    max   = {new_errs[inlier_mask].max():.2f} px")

    if dry_run:
        print("\n  [dry-run] bev_transform.json NOT updated.")
        return

    # ------------------------------------------------------------------
    # Save updated bev_transform.json
    # ------------------------------------------------------------------
    out_path = output_path or bev_transform_path
    bev_transform.perspective_M = M_new
    bev_transform.save(out_path)
    print(f"\n  Saved updated bev_transform.json → {out_path}")

    # ------------------------------------------------------------------
    # Optionally re-warp drone_bev_aligned.png
    # ------------------------------------------------------------------
    if rewarp_drone_img is not None:
        _rewarp_aligned_bev(
            drone_img_path=rewarp_drone_img,
            bev_transform=bev_transform,
            out_dir=out_path.parent,
        )


def _rewarp_aligned_bev(
    drone_img_path: Path,
    bev_transform: BevTransform,
    out_dir: Path,
) -> None:
    """Re-warp the raw drone ortho-image with the updated M_persp and save."""
    drone = cv2.imread(str(drone_img_path))
    if drone is None:
        print(f"  WARNING: Cannot load drone image {drone_img_path} — skipping rewarp.")
        return

    pre_w, pre_h = bev_transform.pre_rotation_size
    warped = cv2.warpPerspective(
        drone, bev_transform.perspective_M, (pre_w, pre_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )

    if bev_transform.rotate_ccw_90:
        final = cv2.rotate(warped, cv2.ROTATE_90_COUNTERCLOCKWISE)
    else:
        final = warped

    dest = out_dir / "drone_bev_aligned.png"
    cv2.imwrite(str(dest), final)
    print(f"  Re-warped aligned BEV → {dest}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(
        description="Refit BEV perspective transform (M_persp) from step-4b cone clicks."
    )
    ap.add_argument("--config", required=True, help="Path to config.yaml")
    ap.add_argument(
        "--match-threshold", type=float, default=50.0,
        help="Max distance (px) from expected cone BEV position to accept a click match "
             "(default: 50).",
    )
    ap.add_argument(
        "--ransac-threshold", type=float, default=3.0,
        help="RANSAC reprojection-error threshold in pixels (default: 3.0).",
    )
    ap.add_argument(
        "--rewarp", metavar="DRONE_IMG", default=None,
        help="Path to the original drone ortho-photo.  When supplied, "
             "drone_bev_aligned.png is re-generated with the updated transform.",
    )
    ap.add_argument(
        "--dry-run", action="store_true",
        help="Print statistics without writing any files.",
    )
    args = ap.parse_args()

    cfg = load_config(Path(args.config))

    bev_transform_path      = cfg.output_dir / "bev_transform.json"
    clicked_cone_tips_path  = cfg.output_dir / "clicked_cone_tips.json"
    correspondences_path    = cfg.output_dir / "correspondences.json"

    for p in (bev_transform_path, clicked_cone_tips_path, correspondences_path):
        if not p.exists():
            print(f"ERROR: Required file not found: {p}")
            sys.exit(1)

    print("=" * 60)
    print("Refit BEV perspective transform from step-4b cone clicks")
    print("=" * 60)

    refit_bev_transform(
        bev_transform_path=bev_transform_path,
        clicked_cone_tips_path=clicked_cone_tips_path,
        correspondences_path=correspondences_path,
        match_threshold=args.match_threshold,
        ransac_threshold=args.ransac_threshold,
        rewarp_drone_img=Path(args.rewarp) if args.rewarp else None,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
