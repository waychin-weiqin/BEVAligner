"""Step 4b — Image-to-BEV cone projection via direct correspondence homography.

For every camera the user establishes 2D–2D correspondences between the
undistorted camera image and the aligned drone BEV by clicking:

  1. A cone tip in the **left panel** (undistorted camera image).
  2. The same cone tip in the **right panel** (drone BEV image).

This constitutes one correspondence pair.  After collecting ≥ 4 pairs a
homography H is fitted with RANSAC, mapping undistorted image pixels directly
to BEV pixels.  This is geometrically exact for any planar surface (cone tips
of uniform height lie on a plane Z = h_cone).  No camera model or pose
assumption is required for the projection; they are only used to render
yellow hint circles in the image panel.

Controls (displayed in window title bar)
----------------------------------------
  Left-click in IMAGE panel  — place image point (pending, awaiting BEV click)
  Left-click in BEV panel    — complete pair (only active after an image click)
  Right-click  /  U          — undo: cancel pending point, or remove last pair
  Enter  /  Space            — confirm; fit H from pairs and move to next camera
  Esc    /  Q                — skip this camera entirely

Outputs (all in output_dir/)
----------------------------
  clicked_cone_tips.json
      Per-camera list of pairs.  Each entry:
        cam_id, img_pixel [u,v], bev_pixel [bx,by], pair_index
      Also includes per-camera homography H and RANSAC stats when ≥ 4 pairs.
  clicked_cones_on_bev.png
      Drone BEV with all clicked cone tip positions overlaid.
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
from bev_pose_eval.core.camera import make_K, make_dist, pose_from_dict
from bev_pose_eval.io.colmap import read_poses_txt, build_intrinsics


# ---------------------------------------------------------------------------
# Image-hint helper  (camera-model projection for yellow guide circles)
# ---------------------------------------------------------------------------

def _compute_image_hints(
    cam_id: int,
    intrinsics: Dict,
    pose: Dict,
    cones: List[Dict],
) -> Tuple[np.ndarray, List[Tuple[float, float, int]]]:
    """Undistort the camera and project known cone 3-D positions into it.

    Returns
    -------
    K_new : 3×3 matrix for ``cv2.undistort(..., newCameraMatrix=K_new)``
    hints : list of (u, v, cone_id) for cones visible inside the image
    """
    K    = make_K(intrinsics)
    dist = make_dist(intrinsics)
    R, t = pose_from_dict(pose)
    img_w = int(intrinsics["w"])
    img_h = int(intrinsics["h"])

    K_new, _ = cv2.getOptimalNewCameraMatrix(
        K, dist, (img_w, img_h), alpha=1.0)
    zeros_dist = np.zeros(4, dtype=np.float64)
    rvec, _ = cv2.Rodrigues(R)

    hints: List[Tuple[float, float, int]] = []
    for cone in cones:
        wx, wy, wz = cone["coords_3d"]
        pts3d = np.array([[wx, wy, wz]], dtype=np.float64)
        pts_cam = (R @ pts3d.T).T + t
        if pts_cam[0, 2] <= 0:
            continue
        p2d, _ = cv2.projectPoints(pts3d, rvec, t.reshape(3, 1),
                                   K_new, zeros_dist)
        u, v = float(p2d[0, 0, 0]), float(p2d[0, 0, 1])
        m = 20
        if m <= u < img_w - m and m <= v < img_h - m:
            hints.append((u, v, cone["cone_id"]))

    return K_new, hints


# ---------------------------------------------------------------------------
# Interactive side-by-side correspondence window
# ---------------------------------------------------------------------------

_YELLOW  = (60, 200, 255)   # image hint circles
_CYAN    = (255, 200, 60)   # BEV hint circles
_GREEN   = (0, 220, 50)     # confirmed image clicks
_ORANGE  = (50, 180, 255)   # confirmed BEV clicks
_PENDING = (0, 120, 255)    # image point waiting for its BEV pair


class _ConeCorrespondenceClicker:
    """Side-by-side window: user clicks IMAGE then BEV for each cone.

    Left panel  = undistorted camera image  (yellow hint circles).
    Right panel = drone BEV image           (cyan hint circles).

    Mode cycles:
      IMAGE  →  left-click left panel  →  BEV
      BEV    →  left-click right panel →  IMAGE  (pair complete)
    """

    def __init__(
        self,
        img:           np.ndarray,
        bev_img:       np.ndarray,
        cam_id:        int,
        img_hints:     List[Tuple[float, float, int]],
        bev_hints:     List[Tuple[float, float, int]],
        display_scale: float,
    ) -> None:
        self.cam_id = cam_id
        self._ds    = display_scale

        self._img_orig  = img       # full-resolution — used by crop popup
        self._bev_orig  = bev_img   # full-resolution — used by crop popup

        self._img_base = cv2.resize(img, (0, 0), fx=display_scale,
                                    fy=display_scale)
        ih, iw = self._img_base.shape[:2]

        bh_orig, bw_orig = bev_img.shape[:2]
        bev_scale = ih / bh_orig
        self._bev_base  = cv2.resize(bev_img, (0, 0),
                                     fx=bev_scale, fy=bev_scale)
        self._bev_scale = bev_scale

        self._img_panel_w = iw
        self._sep_w       = 4
        self._panel_h     = ih

        self.img_pts: List[Tuple[float, float]] = []
        self.bev_pts: List[Tuple[float, float]] = []
        self._pending: Optional[Tuple[float, float]] = None
        self._mode = "image"

        # Coarse click recorded by callback; processed in run() to avoid
        # re-entrancy while _precision_crop_click is running its own waitKey.
        self._coarse_click: Optional[Tuple[str, float, float]] = None

        self._img_hints = img_hints
        self._bev_hints = bev_hints
        self._win_name: str = ""

    # -- canvas ----------------------------------------------------------------

    def _make_canvas(self) -> np.ndarray:
        left  = self._img_base.copy()
        right = self._bev_base.copy()
        ds = self._ds
        bs = self._bev_scale

        for u, v, cid in self._img_hints:
            sx, sy = int(round(u * ds)), int(round(v * ds))
            cv2.circle(left, (sx, sy), 8, _YELLOW, 2)
            cv2.putText(left, str(cid), (sx + 6, sy - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, _YELLOW, 1,
                        cv2.LINE_AA)

        for bx, by, cid in self._bev_hints:
            sx, sy = int(round(bx * bs)), int(round(by * bs))
            cv2.circle(right, (sx, sy), 8, _CYAN, 2)
            cv2.putText(right, str(cid), (sx + 6, sy - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, _CYAN, 1,
                        cv2.LINE_AA)

        for i, ((iu, iv), (bx, by)) in enumerate(
                zip(self.img_pts, self.bev_pts), start=1):
            ix, iy   = int(round(iu * ds)), int(round(iv * ds))
            bsx, bsy = int(round(bx * bs)), int(round(by * bs))
            cv2.circle(left, (ix, iy), 7, _GREEN, -1)
            cv2.putText(left, str(i), (ix + 9, iy + 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, _GREEN, 1,
                        cv2.LINE_AA)
            cv2.circle(right, (bsx, bsy), 7, _ORANGE, -1)
            cv2.putText(right, str(i), (bsx + 9, bsy + 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, _ORANGE, 1,
                        cv2.LINE_AA)

        if self._pending is not None:
            iu, iv = self._pending
            ix, iy = int(round(iu * ds)), int(round(iv * ds))
            idx = len(self.img_pts) + 1
            cv2.circle(left, (ix, iy), 7, _PENDING, -1)
            cv2.putText(left, f"{idx}\u2192", (ix + 9, iy + 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, _PENDING, 1,
                        cv2.LINE_AA)

        if self._mode == "image":
            _overlay(left,  "\u25ba CLICK HERE (image)",  (10, 28), active=True)
            _overlay(right, "  then click BEV",          (10, 28), active=False)
        else:
            _overlay(left,  "  image \u2713",              (10, 28), active=False)
            _overlay(right, "\u25ba CLICK HERE (BEV)",    (10, 28), active=True)

        cv2.putText(left, f"Pairs: {len(self.img_pts)}",
                    (10, self._panel_h - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1,
                    cv2.LINE_AA)

        sep = np.full((self._panel_h, self._sep_w, 3), 60, dtype=np.uint8)
        return np.hstack([left, sep, right])

    # -- mouse -----------------------------------------------------------------

    def _mouse_cb(self, event: int, x: int, y: int,
                  flags: int, param: Any) -> None:
        left_w    = self._img_panel_w
        bev_start = left_w + self._sep_w

        if event == cv2.EVENT_LBUTTONDOWN:
            if x < left_w and self._mode == "image" and self._coarse_click is None:
                self._coarse_click = ("image", x / self._ds, y / self._ds)
            elif x >= bev_start and self._mode == "bev" and self._coarse_click is None:
                bx = (x - bev_start) / self._bev_scale
                self._coarse_click = ("bev", bx, y / self._bev_scale)
        elif event == cv2.EVENT_RBUTTONDOWN:
            self._undo()
            cv2.imshow(self._win_name, self._make_canvas())

    # -- undo ------------------------------------------------------------------

    def _undo(self) -> None:
        if self._pending is not None:
            self._pending = None
            self._mode = "image"
        elif self.img_pts:
            self.img_pts.pop()
            self.bev_pts.pop()

    # -- run -------------------------------------------------------------------

    def run(self) -> Tuple[
        Optional[List[Tuple[float, float]]],
        Optional[List[Tuple[float, float]]],
    ]:
        """Open the window.  Returns (img_pts, bev_pts) or (None, None) if skipped."""
        n_hints = len(self._img_hints)
        self._win_name = (
            f"Cam {self.cam_id} [{n_hints} hint(s)] | "
            "L-click IMAGE then BEV | R/U=undo | Enter=confirm | Esc/Q=skip"
        )
        cv2.namedWindow(self._win_name, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(self._win_name, self._mouse_cb)
        cv2.imshow(self._win_name, self._make_canvas())

        skipped = False
        while True:
            key = cv2.waitKey(20) & 0xFF

            # Process a coarse click recorded by the mouse callback.
            # Done here (outside the callback) so _precision_crop_click can
            # run its own waitKey loop without risking re-entrant callbacks.
            if self._coarse_click is not None:
                panel, cx, cy = self._coarse_click
                self._coarse_click = None
                if panel == "image":
                    ref_x, ref_y = _precision_crop_click(
                        self._img_orig, (cx, cy), panel_name="image")
                    self._pending = (ref_x, ref_y)
                    self._mode = "bev"
                    cv2.imshow(self._win_name, self._make_canvas())
                else:  # "bev"
                    if self._pending is not None:
                        ref_bx, ref_by = _precision_crop_click(
                            self._bev_orig, (cx, cy), panel_name="BEV")
                        self.img_pts.append(self._pending)
                        self.bev_pts.append((ref_bx, ref_by))
                        self._pending = None
                        self._mode = "image"
                        cv2.imshow(self._win_name, self._make_canvas())

            if key in (13, 32):
                break
            if key in (27, ord("q"), ord("Q")):
                skipped = True
                break
            if key in (ord("u"), ord("U")):
                self._undo()
                cv2.imshow(self._win_name, self._make_canvas())
            if cv2.getWindowProperty(self._win_name,
                                     cv2.WND_PROP_VISIBLE) < 1:
                skipped = True
                break

        cv2.destroyWindow(self._win_name)
        if skipped:
            return None, None
        return list(self.img_pts), list(self.bev_pts)


def _overlay(img: np.ndarray, text: str, pos: Tuple[int, int],
             active: bool) -> None:
    color     = (0, 230, 255) if active else (100, 100, 100)
    thickness = 2 if active else 1
    cv2.putText(img, text, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                color, thickness, cv2.LINE_AA)


def _precision_crop_click(
    source_img: np.ndarray,
    initial_xy: Tuple[float, float],
    crop_radius: int = 150,
    display_size: int = 600,
    panel_name: str = "",
) -> Tuple[float, float]:
    """Open a zoom-in popup around initial_xy for sub-pixel click refinement.

    Parameters
    ----------
    source_img   : full-resolution image to crop from
    initial_xy   : (x, y) coarse click in source image coordinates
    crop_radius  : half-size of the crop window in source pixels
    display_size : side length (px) of the square popup window
    panel_name   : label shown in the window title ('image' or 'BEV')

    Returns
    -------
    Refined (x, y) in source image coordinates.
    If Esc is pressed the original initial_xy is returned unchanged.
    """
    src_h, src_w = source_img.shape[:2]
    ix, iy = float(initial_xy[0]), float(initial_xy[1])

    x1 = max(0, int(round(ix)) - crop_radius)
    y1 = max(0, int(round(iy)) - crop_radius)
    x2 = min(src_w, int(round(ix)) + crop_radius)
    y2 = min(src_h, int(round(iy)) + crop_radius)

    crop = source_img[y1:y2, x1:x2].copy()
    crop_h, crop_w = crop.shape[:2]
    scale_x = display_size / crop_w
    scale_y = display_size / crop_h

    win_title = (
        f"Refine {panel_name} click  |  "
        "click to confirm  |  Esc = keep original"
    )

    refined = [ix, iy]
    done    = [False]
    hover   = [None]   # (sx, sy) in source coords

    def _draw() -> None:
        disp = cv2.resize(crop, (display_size, display_size),
                          interpolation=cv2.INTER_CUBIC)

        # Green crosshair — original coarse click position
        cx = max(0, min(display_size - 1, int((ix - x1) * scale_x)))
        cy = max(0, min(display_size - 1, int((iy - y1) * scale_y)))
        cv2.line(disp, (0, cy), (display_size - 1, cy), (0, 200, 0), 1)
        cv2.line(disp, (cx, 0), (cx, display_size - 1), (0, 200, 0), 1)
        cv2.circle(disp, (cx, cy), 10, (0, 200, 0), 1)

        # Red crosshair — current hover / refined position
        if hover[0] is not None:
            hsx, hsy = hover[0]
            hx = int((hsx - x1) * scale_x)
            hy = int((hsy - y1) * scale_y)
            if 0 <= hx < display_size and 0 <= hy < display_size:
                cv2.line(disp, (0, hy), (display_size - 1, hy), (0, 0, 220), 1)
                cv2.line(disp, (hx, 0), (hx, display_size - 1), (0, 0, 220), 1)
            coord_lbl = f"({hsx:.1f}, {hsy:.1f})"
        else:
            coord_lbl = f"({ix:.1f}, {iy:.1f})"

        cv2.putText(disp, coord_lbl, (6, display_size - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        cv2.imshow(win_title, disp)

    def _mouse(event: int, mx: int, my: int, flags: int, param: Any) -> None:
        sx = x1 + mx / scale_x
        sy = y1 + my / scale_y
        if event == cv2.EVENT_MOUSEMOVE:
            hover[0] = (sx, sy)
            _draw()
        elif event == cv2.EVENT_LBUTTONDOWN:
            refined[0] = sx
            refined[1] = sy
            done[0] = True

    cv2.namedWindow(win_title, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win_title, display_size, display_size)
    cv2.setMouseCallback(win_title, _mouse)
    _draw()

    while not done[0]:
        key = cv2.waitKey(20) & 0xFF
        if key == 27:   # Esc — keep original
            break
        try:
            if cv2.getWindowProperty(win_title, cv2.WND_PROP_VISIBLE) < 1:
                done[0] = True   # window closed = accept refined (or original)
                break
        except Exception:
            break

    try:
        cv2.destroyWindow(win_title)
    except Exception:
        pass

    return float(refined[0]), float(refined[1])


# ---------------------------------------------------------------------------
# Homography quality visualisation
# ---------------------------------------------------------------------------

def visualise_s4b_homographies(
    clicked_cone_tips_json: Path,
    bev_aligned_path: Path,
    output_dir: Path,
) -> None:
    """Draw per-camera reprojection quality on the aligned drone BEV image.

    Uses drone_bev_aligned.png as the canvas — the same image that was shown
    in the BEV panel during step 4b, so bev_pixel coordinates and H matrix
    are consistent with it.
      - Green  filled circle  — user's direct BEV click (ground truth)
      - Red    filled circle  — H × image_pixel (homography projection)
      - Orange line + px label — error vector

    Saves  output_dir/s4b_homo_viz_cam{id}.png  (one per camera)
    and    output_dir/s4b_homo_viz_all.png       (mosaic, 2 columns).
    """
    with open(clicked_cone_tips_json) as f:
        data = json.load(f)

    tips = data["clicked_cone_tips"]       # list of {cam_id, img_pixel, bev_pixel}
    homos = data["homographies"]           # {cam_id_str: {H, inliers, n_pairs, reproj_err_px}}

    drone_img_base = cv2.imread(str(bev_aligned_path))
    if drone_img_base is None:
        raise FileNotFoundError(f"Cannot load aligned BEV image: {bev_aligned_path}")

    # Group pairs by camera
    cam_pairs: Dict[int, list] = {}
    for entry in tips:
        cam_id = int(entry["cam_id"])
        cam_pairs.setdefault(cam_id, []).append(entry)

    tile_imgs = []

    for cam_id_str, homo_info in sorted(homos.items(), key=lambda x: int(x[0])):
        cam_id = int(cam_id_str)
        pairs = cam_pairs.get(cam_id, [])
        if not pairs:
            continue

        canvas = drone_img_base.copy()
        h_img, w_img = canvas.shape[:2]

        H = np.array(homo_info["H"], dtype=np.float64) if "H" in homo_info else None

        for entry in pairs:
            gx, gy = int(round(entry["bev_pixel"][0])), int(round(entry["bev_pixel"][1]))
            # Ground-truth BEV click — hollow circle (no fill)
            if 0 <= gx < w_img and 0 <= gy < h_img:
                cv2.circle(canvas, (gx, gy), 9, (0, 200, 0), 2)

            if H is not None:
                src = np.array([[[float(entry["img_pixel"][0]),
                                   float(entry["img_pixel"][1])]]], dtype=np.float32)
                proj = cv2.perspectiveTransform(src, H).reshape(2)
                px, py = int(round(proj[0])), int(round(proj[1]))
                # Projected point — cross marker
                if 0 <= px < w_img and 0 <= py < h_img:
                    cv2.drawMarker(canvas, (px, py), (0, 0, 220),
                                   cv2.MARKER_CROSS, 16, 2)
                # Error line (orange)
                if 0 <= gx < w_img and 0 <= gy < h_img and 0 <= px < w_img and 0 <= py < h_img:
                    cv2.line(canvas, (gx, gy), (px, py), (0, 140, 255), 2)
                    err = float(np.hypot(px - gx, py - gy))
                    mid = ((gx + px) // 2 + 4, (gy + py) // 2)
                    cv2.putText(canvas, f"{err:.0f}", mid,
                                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 140, 255), 1)
            else:
                # No H — just mark where the BEV clicks are
                if 0 <= gx < w_img and 0 <= gy < h_img:
                    cv2.circle(canvas, (gx, gy), 9, (0, 200, 0), 2)

        # Stats header
        n_pairs = homo_info.get("n_pairs", len(pairs))
        if "H" in homo_info:
            label = (f"Cam {cam_id}  inliers {homo_info['inliers']}/{n_pairs}"
                     f"  mean {homo_info['reproj_err_px']:.1f} px")
        else:
            label = f"Cam {cam_id}  {n_pairs} pair(s)  (no H — need ≥4)"
        cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 34), (30, 30, 30), -1)
        cv2.putText(canvas, label, (10, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1)

        # Legend
        lx, ly = 10, canvas.shape[0] - 55
        cv2.rectangle(canvas, (lx - 4, ly - 20), (lx + 280, ly + 40), (30, 30, 30), -1)
        cv2.circle(canvas, (lx + 8, ly), 7, (0, 200, 0), 2)
        cv2.putText(canvas, "BEV click (GT)", (lx + 20, ly + 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        cv2.drawMarker(canvas, (lx + 8, ly + 22), (0, 0, 220),
                       cv2.MARKER_CROSS, 14, 2)
        cv2.putText(canvas, "H × image pt (projected)", (lx + 20, ly + 27),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)

        out_path = output_dir / f"s4b_homo_viz_cam{cam_id}.png"
        cv2.imwrite(str(out_path), canvas)
        print(f"  Saved {out_path}")
        tile_imgs.append(canvas)

    # Mosaic (2 columns)
    if tile_imgs:
        max_h = max(i.shape[0] for i in tile_imgs)
        max_w = max(i.shape[1] for i in tile_imgs)
        cols = 2
        rows = (len(tile_imgs) + 1) // cols
        scale = min(1.0, 3200 / (max_w * cols))
        tw, th = int(max_w * scale), int(max_h * scale)
        tiles = [cv2.resize(img, (tw, th)) for img in tile_imgs]
        while len(tiles) < rows * cols:
            tiles.append(np.zeros((th, tw, 3), dtype=np.uint8))
        mosaic = np.vstack([np.hstack(tiles[r * cols:(r + 1) * cols])
                            for r in range(rows)])
        mosaic_path = output_dir / "s4b_homo_viz_all.png"
        cv2.imwrite(str(mosaic_path), mosaic)
        print(f"  Saved mosaic → {mosaic_path}")


# ---------------------------------------------------------------------------
# Pipeline entry point
# ---------------------------------------------------------------------------

def run_step4b(cfg: Config) -> None:
    # ------------------------------------------------------------------ #
    # Required inputs
    # ------------------------------------------------------------------ #
    corr_file    = cfg.output_dir / "correspondences.json"
    xform_file   = cfg.output_dir / "bev_transform.json"
    bev_img_path = cfg.output_dir / "drone_bev_aligned.png"

    for f in (corr_file, xform_file, bev_img_path):
        if not f.exists():
            print(f"ERROR: Required file missing: {f}")
            sys.exit(1)

    print("\n" + "=" * 60)
    print("Step 4b — Image-to-BEV correspondences + Cone projection")
    print("=" * 60)

    with open(corr_file) as fh:
        data = json.load(fh)
    cones = data["cones"]

    bev_transform = BevTransform.load(xform_file)
    bev_base = cv2.imread(str(bev_img_path))
    if bev_base is None:
        print(f"ERROR: Cannot load {bev_img_path}")
        sys.exit(1)
    bev_h, bev_w = bev_base.shape[:2]

    # ------------------------------------------------------------------ #
    # Load poses and intrinsics
    # ------------------------------------------------------------------ #
    # Priority: refined → aligned → original.
    # Guard: skip refined_poses.txt when it predates the current alignment run
    # (stale refined poses are in the wrong coordinate frame).
    refined_path = cfg.output_dir / "refined_poses.txt"
    aligned_path = cfg.output_dir / "aligned_poses.txt"
    if refined_path.exists():
        stale = (
            aligned_path.exists()
            and refined_path.stat().st_mtime < aligned_path.stat().st_mtime
        )
        if stale:
            print("  WARNING: refined_poses.txt predates aligned_poses.txt — "
                  "using aligned poses instead (re-run step 2 to refresh).")
            poses_path = aligned_path if aligned_path.exists() else cfg.poses_file
        else:
            poses_path = refined_path
    elif aligned_path.exists():
        poses_path = aligned_path
    else:
        poses_path = cfg.poses_file
    print(f"  Using poses: {poses_path}")
    poses = read_poses_txt(poses_path)

    intrinsics = build_intrinsics(
        colmap_cameras_path=cfg.colmap_cameras,
        manual_table=cfg.camera_intrinsics,
        poses=poses,
    )

    # Detect whether images_dir points at the undistorted output folder.
    # If so, the images are already undistorted — use K_cropped + zero
    # distortion and skip the undistort call inside the loop.
    undist_json_path = cfg.output_dir / "undistorted_cameras.json"
    images_are_undistorted = (
        undist_json_path.exists()
        and cfg.images_dir.resolve() == (cfg.output_dir / "undistorted").resolve()
    )
    if images_are_undistorted:
        with open(undist_json_path) as _f:
            undist_data = json.load(_f)
        for cam_id_str, cam_info in undist_data.items():
            cid = int(cam_id_str)
            if cid in intrinsics:
                K_cr = np.array(cam_info["K_cropped"])
                intr = dict(intrinsics[cid])
                intr["fx"] = float(K_cr[0, 0])
                intr["fy"] = float(K_cr[1, 1])
                intr["cx"] = float(K_cr[0, 2])
                intr["cy"] = float(K_cr[1, 2])
                for d_key in ("k1", "k2", "p1", "p2", "k3", "k4", "k5", "k6"):
                    if d_key in intr:
                        intr[d_key] = 0.0
                intr["w"] = cam_info["width"]
                intr["h"] = cam_info["height"]
                intrinsics[cid] = intr
        print("  Undistorted images detected — using K_cropped + zero distortion")

    all_cam_ids: List[int] = sorted(set(poses.keys()) & set(intrinsics.keys()))
    print(f"  Found {len(all_cam_ids)} cameras with pose+intrinsics: "
          f"{all_cam_ids}")

    # ------------------------------------------------------------------ #
    # Pre-compute BEV hint positions from world coordinates
    # ------------------------------------------------------------------ #
    bev_hints: List[Tuple[float, float, int]] = []
    for cone in cones:
        wx, wy = cone["coords_3d"][0], cone["coords_3d"][1]
        bx, by = bev_transform.world_to_aligned_bev(wx, wy)
        if 0 <= bx < bev_w and 0 <= by < bev_h:
            bev_hints.append((bx, by, cone["cone_id"]))
    print(f"  {len(bev_hints)} known cone positions projected to BEV as hints")

    # ------------------------------------------------------------------ #
    # Interactive click loop
    # ------------------------------------------------------------------ #
    print("\n  Starting interactive correspondence collection …")
    print("  Left panel = undistorted camera image  |  "
          "Right panel = drone BEV")
    print("  1. Left-click a cone tip in the IMAGE panel")
    print("  2. Left-click the SAME cone tip in the BEV panel")
    print("  3. Repeat for all visible cones (≥4 pairs needed for homography)")
    print("  R-click / U = undo  |  Enter/Space = confirm  |  Esc/Q = skip\n")

    all_clicks: List[Dict[str, Any]] = []
    h_matrices: Dict[str, Any]       = {}
    bev_canvas = bev_base.copy()

    for cam_id in all_cam_ids:
        intr     = intrinsics[cam_id]
        pose     = poses[cam_id]
        img_name = pose.get("name", "")
        if not img_name:
            print(f"  Camera {cam_id}: no image name in pose — skipped")
            continue

        img_path = cfg.images_dir / img_name
        if not img_path.exists():
            print(f"  Camera {cam_id}: image not found at {img_path} — skipped")
            continue

        raw_img = cv2.imread(str(img_path))
        if raw_img is None:
            print(f"  Camera {cam_id}: cannot load image — skipped")
            continue

        K     = make_K(intr)
        dist_ = make_dist(intr)
        K_new, img_hints = _compute_image_hints(cam_id, intr, pose, cones)
        if images_are_undistorted:
            # Image is already undistorted; no need to undistort again.
            # K_new returned by _compute_image_hints is already K_cropped
            # (dist_=zeros, so getOptimalNewCameraMatrix is a no-op).
            img = raw_img
        else:
            img = cv2.undistort(raw_img, K, dist_, newCameraMatrix=K_new)

        print(f"  Camera {cam_id} ({img_name}): "
              f"{len(img_hints)} visible cone hint(s)")

        clicker = _ConeCorrespondenceClicker(
            img=img,
            bev_img=bev_base,
            cam_id=cam_id,
            img_hints=img_hints,
            bev_hints=bev_hints,
            display_scale=cfg.s4b.display_scale,
        )
        img_pts, bev_pts = clicker.run()

        if img_pts is None:
            print(f"    → skipped")
            continue

        n_pairs = len(img_pts)
        print(f"    → {n_pairs} correspondence pair(s) collected")

        # Fit homography when ≥4 pairs available
        H_info: Dict[str, Any] = {"n_pairs": n_pairs}
        if n_pairs >= 4:
            src = np.array(img_pts, dtype=np.float64)
            dst = np.array(bev_pts, dtype=np.float64)
            H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 3.0)
            if H is not None:
                inliers = int(mask.ravel().sum())
                reproj = cv2.perspectiveTransform(
                    src.reshape(-1, 1, 2), H).reshape(-1, 2)
                err = float(np.mean(np.linalg.norm(reproj - dst, axis=1)))
                print(f"    → H fitted: {inliers}/{n_pairs} inliers, "
                      f"mean reproj err = {err:.2f} px")
                H_info.update({"H": H.tolist(),
                               "inliers": inliers,
                               "reproj_err_px": err})
            else:
                print("    → findHomography failed (degenerate configuration?)")
        else:
            print(f"    → only {n_pairs} pair(s); need ≥4 for homography — "
                  "BEV positions taken directly from user BEV clicks")

        h_matrices[str(cam_id)] = H_info

        # BEV position = user's direct BEV click (geometrically exact)
        color = color_for_camera(cam_id)
        r     = cfg.s4b.marker_radius
        t_mk  = cfg.s4b.marker_thickness

        for i, (img_pt, bev_pt) in enumerate(zip(img_pts, bev_pts), start=1):
            bx, by   = bev_pt
            ibx, iby = int(round(bx)), int(round(by))
            in_frame = 0 <= ibx < bev_w and 0 <= iby < bev_h
            label    = f"{cam_id}:{i}"

            all_clicks.append({
                "cam_id":     cam_id,
                "pair_index": i,
                "img_pixel":  list(img_pt),
                "bev_pixel":  list(bev_pt),
                "in_frame":   in_frame,
            })

            if in_frame:
                cv2.circle(bev_canvas, (ibx, iby), r, color, t_mk)
                cv2.putText(bev_canvas, label,
                            (ibx + r + 4, iby + 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1,
                            cv2.LINE_AA)

    # ------------------------------------------------------------------ #
    # Save outputs
    # ------------------------------------------------------------------ #
    out_json = cfg.output_dir / "clicked_cone_tips.json"
    with open(out_json, "w") as fh:
        json.dump({"clicked_cone_tips": all_clicks,
                   "homographies": h_matrices}, fh, indent=2)
    print(f"\n  Saved clicks + homographies → {out_json}")

    out_png = cfg.output_dir / "clicked_cones_on_bev.png"
    cv2.imwrite(str(out_png), bev_canvas)
    print(f"  Saved BEV visualization  → {out_png}")

    in_frame  = sum(c["in_frame"] for c in all_clicks)
    out_frame = len(all_clicks) - in_frame
    print(f"\n  Total: {len(all_clicks)} pair(s) — "
          f"{in_frame} in-frame, {out_frame} outside BEV bounds")

    # Homography quality visualisation
    if any("H" in v for v in h_matrices.values()):
        print("\n--- Step 4b homography quality visualisation ---")
        visualise_s4b_homographies(
            clicked_cone_tips_json=out_json,
            bev_aligned_path=bev_img_path,   # drone_bev_aligned.png — same space as H and bev_pixel
            output_dir=cfg.output_dir,
        )

