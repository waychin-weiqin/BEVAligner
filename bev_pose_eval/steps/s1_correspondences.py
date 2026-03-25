"""Step 1 — Interactive 3D-2D cone correspondence selection.

Displays a z-buffered projection of the point cloud for each camera alongside
the actual camera image.  The user:
  1. Clicks a cone geometry in the projected view  → selects a 3D point
  2. Clicks the same cone in the camera image      → records 2D observation
  3. Presses Enter to confirm the pair

Output: correspondences.json in the configured output directory.

Controls
--------
Left-click projected view : select 3D cone point (zoom popup opens for sub-pixel refinement)
Left-click camera image   : mark 2D location (zoom popup opens for sub-pixel refinement)
Enter / Space             : confirm pair
R                         : reset current selection
U                         : undo last confirmed pair
N / P                     : next / previous camera
O                         : toggle overlay mode (blend PC over image)
[ / ]                     : decrease / increase overlay alpha
+/-                       : increase / decrease display scale
D                         : done (saves and exits)
Q                         : quit (saves and exits)
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from bev_pose_eval.core.camera import (
    make_K_scaled, make_dist, quat_to_R, pose_from_dict, project_points,
)
from bev_pose_eval.config import Config

# ---------------------------------------------------------------------------
# Z-Buffered Projector
# ---------------------------------------------------------------------------

_STATE_SELECT_3D = 0
_STATE_SELECT_2D = 1
_STATE_CONFIRM = 2


class ZBufferedProjector:
    """Project a point cloud into a camera view with per-pixel z-buffering."""

    def __init__(
        self,
        pts_3d: np.ndarray,
        colors: np.ndarray,
        cam_id: int,
        intrinsics: dict,
        pose: dict,
        scale: float = 0.5,
        splat_radius: int = 2,
    ):
        self.pts_3d = pts_3d
        self.colors = colors
        self.cam_id = cam_id
        self.scale = scale

        img_w_full = intrinsics.get("w", 2688)
        img_h_full = intrinsics.get("h", 1520)
        self.img_w = int(img_w_full * scale)
        self.img_h = int(img_h_full * scale)

        self.K = make_K_scaled(intrinsics, scale)
        self.dist = make_dist(intrinsics)

        self.R, self.t = pose_from_dict(pose)
        self.rvec, _ = cv2.Rodrigues(self.R)

        self.index_buffer = np.full((self.img_h, self.img_w), -1, dtype=np.int32)
        self.depth_buffer = np.full((self.img_h, self.img_w), np.inf, dtype=np.float32)
        self.projected_image = np.zeros((self.img_h, self.img_w, 3), dtype=np.uint8)

        self._build(splat_radius)

    def _build(self, splat_radius: int = 2) -> None:
        print(f"    Projecting {len(self.pts_3d):,} points ...", end=" ", flush=True)

        pts_cam = (self.R @ self.pts_3d.T).T + self.t

        in_front = pts_cam[:, 2] > 0.1
        depths = pts_cam[:, 2]

        pts_2d, _ = cv2.projectPoints(
            self.pts_3d, self.rvec, self.t.reshape(3, 1), self.K, self.dist
        )
        pts_2d = pts_2d.reshape(-1, 2)
        px_all = pts_2d[:, 0].astype(np.int32)
        py_all = pts_2d[:, 1].astype(np.int32)

        m = splat_radius
        valid = (
            in_front
            & (px_all >= m) & (px_all < self.img_w - m)
            & (py_all >= m) & (py_all < self.img_h - m)
        )

        idx = np.where(valid)[0]
        px_v, py_v = px_all[valid], py_all[valid]
        depth_v = depths[valid].astype(np.float32)
        colors_v = self.colors[valid] if self.colors is not None else np.full(
            (valid.sum(), 3), 180, dtype=np.uint8)

        # Sort farthest-first so closer points overwrite
        order = np.argsort(-depth_v)
        idx, px_v, py_v = idx[order], px_v[order], py_v[order]
        depth_v, colors_v = depth_v[order], colors_v[order]

        # Circular splat offsets
        offsets = np.array(
            [(dx, dy)
             for dy in range(-splat_radius, splat_radius + 1)
             for dx in range(-splat_radius, splat_radius + 1)
             if dx*dx + dy*dy <= splat_radius*splat_radius],
            dtype=np.int32,
        )
        n_off = len(offsets)

        px_exp = (px_v[:, None] + offsets[:, 0]).ravel()
        py_exp = (py_v[:, None] + offsets[:, 1]).ravel()
        idx_exp = np.repeat(idx, n_off)
        depth_exp = np.repeat(depth_v, n_off)
        col_exp = np.repeat(colors_v, n_off, axis=0)

        self.index_buffer[py_exp, px_exp] = idx_exp
        self.depth_buffer[py_exp, px_exp] = depth_exp
        self.projected_image[py_exp, px_exp] = col_exp

        print("done", flush=True)

    def get_point_near(self, px: int, py: int, radius: int = 15
                       ) -> Tuple[Optional[int], Optional[np.ndarray]]:
        """Return (index, coords_3d) of the nearest visible point to (px, py)."""
        if 0 <= py < self.img_h and 0 <= px < self.img_w:
            idx = int(self.index_buffer[py, px])
            if idx >= 0:
                return idx, self.pts_3d[idx]

        best_idx, best_depth = None, np.inf
        for r in range(1, radius + 1):
            for dy in range(-r, r + 1):
                for dx in range(-r, r + 1):
                    ny, nx = py + dy, px + dx
                    if 0 <= ny < self.img_h and 0 <= nx < self.img_w:
                        idx = int(self.index_buffer[ny, nx])
                        if idx >= 0 and self.depth_buffer[ny, nx] < best_depth:
                            best_depth = self.depth_buffer[ny, nx]
                            best_idx = idx
            if best_idx is not None:
                break
        return (best_idx, self.pts_3d[best_idx]) if best_idx is not None else (None, None)

    def project_one(self, coords_3d: np.ndarray) -> Optional[Tuple[int, int]]:
        """Project a single 3D point — returns (px, py) or None if behind camera."""
        pt = coords_3d.reshape(1, 3)
        pt_cam = self.R @ pt.T + self.t.reshape(3, 1)
        if pt_cam[2, 0] <= 0:
            return None
        p2d, _ = cv2.projectPoints(pt, self.rvec, self.t.reshape(3, 1),
                                   self.K, self.dist)
        return int(p2d[0, 0, 0]), int(p2d[0, 0, 1])


# ---------------------------------------------------------------------------
# Precision crop helper  (zoom popup for sub-pixel click refinement)
# ---------------------------------------------------------------------------

def _precision_crop_click(
    source_img: np.ndarray,
    initial_xy: Tuple[float, float],
    crop_radius: int = 150,
    display_size: int = 600,
    panel_name: str = "",
) -> Tuple[float, float]:
    """Open a zoom-in popup around initial_xy for sub-pixel click refinement.

    Returns refined (x, y) in source image coordinates.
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
        # Green crosshair — original coarse click
        cx = max(0, min(display_size - 1, int((ix - x1) * scale_x)))
        cy = max(0, min(display_size - 1, int((iy - y1) * scale_y)))
        cv2.line(disp, (0, cy), (display_size - 1, cy), (0, 200, 0), 1)
        cv2.line(disp, (cx, 0), (cx, display_size - 1), (0, 200, 0), 1)
        cv2.circle(disp, (cx, cy), 10, (0, 200, 0), 1)
        # Red crosshair — hover / refined position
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
                done[0] = True
                break
        except Exception:
            break

    try:
        cv2.destroyWindow(win_title)
    except Exception:
        pass

    return float(refined[0]), float(refined[1])


# ---------------------------------------------------------------------------
# Cone colour filter
# ---------------------------------------------------------------------------

def _filter_cone_colors(
    pts: np.ndarray,
    colors: np.ndarray,
    hue_range: list,
    sat_min: int = 80,
    val_min: int = 60,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (pts, colors) keeping only points whose BGR colour falls in the
    given HSV hue window (plus the red wrap-around [170, 180]).

    Parameters
    ----------
    colors    : (N, 3) uint8 BGR array (as returned by load_ply)
    hue_range : [h_lo, h_hi] on OpenCV's 0–180 scale
    sat_min   : minimum saturation (ignore grey/muted points)
    val_min   : minimum value (ignore dark points)
    """
    bgr = colors.reshape(1, -1, 3)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).reshape(-1, 3)
    h, s, v = hsv[:, 0].astype(np.int32), hsv[:, 1], hsv[:, 2]
    sv_ok  = (s >= sat_min) & (v >= val_min)
    h_lo, h_hi = int(hue_range[0]), int(hue_range[1])
    hue_ok = ((h >= h_lo) & (h <= h_hi)) | ((h >= 170) & (h <= 180))
    mask   = sv_ok & hue_ok
    n_total, n_kept = len(pts), int(mask.sum())
    print(f"  Cone colour filter: {n_kept:,} / {n_total:,} points kept "
          f"({100 * n_kept / max(n_total, 1):.1f} %)  "
          f"[hue {h_lo}\u2013{h_hi} + 170\u2013180, S\u2265{sat_min}, V\u2265{val_min}]")
    return pts[mask], colors[mask]


# ---------------------------------------------------------------------------
# Interactive selector
# ---------------------------------------------------------------------------

class ConeCorrespondenceSelector:
    """Multi-camera interactive 3D-2D correspondence selection tool."""

    def __init__(
        self,
        pts_3d: np.ndarray,
        colors: np.ndarray,
        poses: Dict,
        intrinsics: Dict,
        images_dir: Path,
        output_file: Path,
        proj_scale: float = 0.5,
        image_space: str = "raw",
        pts_cone: Optional[np.ndarray] = None,
        colors_cone: Optional[np.ndarray] = None,
        cone_filter: bool = False,
    ):
        self.pts_3d = pts_3d
        self.colors = colors
        self.pts_cone = pts_cone
        self.colors_cone = colors_cone
        self._cone_filter: bool = cone_filter and (pts_cone is not None)
        self.poses = poses
        self.intrinsics = intrinsics
        self.images_dir = Path(images_dir)
        self.output_file = output_file
        self.proj_scale = proj_scale
        self.image_space = image_space

        self.camera_ids: List[int] = sorted(poses.keys())
        self.cam_idx = 0

        self.cones: List[dict] = []
        self.next_cone_id = 1

        self.state = _STATE_SELECT_3D
        self.cur_3d_idx: Optional[int] = None
        self.cur_3d_coords: Optional[np.ndarray] = None
        self.cur_3d_px: Optional[Tuple[int, int]] = None
        self.cur_2d_px: Optional[Tuple[int, int]] = None

        self.zp: Optional[ZBufferedProjector] = None
        self.cam_img: Optional[np.ndarray] = None
        self._cam_img_orig: Optional[np.ndarray] = None   # full-res, used by crop popup
        self._coarse_2d_click: Optional[Tuple[int, int]] = None
        self._coarse_3d_click: Optional[Tuple[int, int]] = None

        self.show_overlay = False
        self.overlay_alpha = 0.5

        self._WIN3D = "Projected Point Cloud  [left-click = select 3D]"
        self._WIN2D = "Camera Image  [left-click = mark 2D]"

        self._load_existing()
        self._load_camera(self.camera_ids[self.cam_idx])

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def _load_existing(self) -> None:
        if self.output_file.exists():
            with open(self.output_file) as f:
                data = json.load(f)
            self.cones = data.get("cones", [])
            if self.cones:
                self.next_cone_id = max(c["cone_id"] for c in self.cones) + 1
            print(f"  Loaded {len(self.cones)} existing correspondences from "
                  f"{self.output_file}")

    def save(self) -> None:
        data = {
            "timestamp": datetime.now().isoformat(),
            "num_cones": len(self.cones),
            "image_space": self.image_space,
            "cones": self.cones,
        }
        with open(self.output_file, "w") as f:
            json.dump(data, f, indent=2)
        print(f"  Saved {len(self.cones)} cones → {self.output_file}")

    # ------------------------------------------------------------------
    # Camera loading
    # ------------------------------------------------------------------

    def _load_camera(self, cam_id: int) -> None:
        pose = self.poses[cam_id]
        intr = self.intrinsics.get(cam_id)
        if intr is None:
            print(f"  WARNING: No intrinsics for camera {cam_id} — skipping",
                  file=sys.stderr)
            return

        img_path = self.images_dir / pose["name"]
        print(f"  Camera {cam_id} ({pose['name']})...")

        # Try case-insensitive fallback if image not found
        if not img_path.exists():
            matches = list(self.images_dir.glob(f"*{img_path.suffix}"))
            matches = [m for m in matches
                       if m.stem.lower() == img_path.stem.lower()]
            if matches:
                img_path = matches[0]
            else:
                print(f"  WARNING: Image not found: {img_path}", file=sys.stderr)
                print(f"  Expected in: {self.images_dir}", file=sys.stderr)
                self.cam_img = np.zeros(
                    (intr.get("h", 1520), intr.get("w", 2688), 3), dtype=np.uint8)
        if img_path.exists():
            self.cam_img = cv2.imread(str(img_path))

        if self._cone_filter and self.pts_cone is not None:
            _pts, _cols = self.pts_cone, self.colors_cone
        else:
            _pts, _cols = self.pts_3d, self.colors
        self.zp = ZBufferedProjector(
            _pts, _cols, cam_id, intr, pose, scale=self.proj_scale
        )
        self._cam_img_orig = self.cam_img

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------

    def _draw(self) -> None:
        cam_id = self.camera_ids[self.cam_idx]
        pose = self.poses[cam_id]

        disp3d = self.zp.projected_image.copy()
        disp2d = self.cam_img.copy()

        # Overlay mode
        if self.show_overlay:
            if disp3d.shape[:2] != disp2d.shape[:2]:
                disp3d_r = cv2.resize(disp3d, (disp2d.shape[1], disp2d.shape[0]))
            else:
                disp3d_r = disp3d
            mask = np.any(disp3d_r > 10, axis=2)
            blend = disp2d.copy()
            blend[mask] = cv2.addWeighted(
                disp2d[mask], 1 - self.overlay_alpha,
                disp3d_r[mask], self.overlay_alpha, 0)
            disp2d = blend
            cv2.putText(disp2d,
                        f"OVERLAY  alpha={self.overlay_alpha:.1f}  O=toggle  [/]=adjust",
                        (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

        # Draw confirmed cones
        for cone in self.cones:
            c3d = np.array(cone["coords_3d"])
            cid = cone["cone_id"]
            proj = self.zp.project_one(c3d)
            if proj and 0 <= proj[0] < self.zp.img_w and 0 <= proj[1] < self.zp.img_h:
                col = (0, 200, 0) if str(cam_id) in cone["observations"] else (80, 80, 80)
                cv2.circle(disp3d, proj, 8, col, 2)
                cv2.putText(disp3d, str(cid), (proj[0]+10, proj[1]-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1)
            if str(cam_id) in cone["observations"]:
                obs = tuple(map(int, cone["observations"][str(cam_id)]))
                cv2.circle(disp2d, obs, 12, (0, 200, 0), 2)
                cv2.circle(disp2d, obs, 3,  (0, 200, 0), -1)
                cv2.putText(disp2d, str(cid), (obs[0]+14, obs[1]-14),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 0), 2)

        # Pending selection
        if self.state in (_STATE_SELECT_2D, _STATE_CONFIRM) and self.cur_3d_px:
            cv2.circle(disp3d, self.cur_3d_px, 12, (0, 255, 255), 3)
            cv2.circle(disp3d, self.cur_3d_px, 3,  (0, 255, 255), -1)
            c = self.cur_3d_coords
            cv2.putText(disp3d, f"3D [{c[0]:.2f},{c[1]:.2f},{c[2]:.2f}]",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        if self.state == _STATE_CONFIRM and self.cur_2d_px:
            cv2.circle(disp2d, self.cur_2d_px, 12, (0, 255, 255), 3)
            cv2.circle(disp2d, self.cur_2d_px, 3,  (0, 255, 255), -1)

        # Status bars
        state_lbl = {
            _STATE_SELECT_3D: "Click projected view to select 3D cone",
            _STATE_SELECT_2D: "Click camera image where the cone appears",
            _STATE_CONFIRM:   "Enter=confirm  R=reset",
        }[self.state]
        filter_lbl = "  [F: CONE FILTER ON]" if self._cone_filter else "  [F: cone filter]"
        cv2.putText(disp3d, state_lbl + filter_lbl,
                    (10, disp3d.shape[0] - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        info = (f"Camera {cam_id} ({pose['name']})  "
                f"{self.cam_idx + 1}/{len(self.camera_ids)}  "
                f"Cones: {len(self.cones)}")
        cv2.putText(disp2d, info, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(disp2d, "N=next  P=prev  D=done  Q=quit",
                    (10, disp2d.shape[0] - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        cv2.imshow(self._WIN3D, disp3d)
        cv2.imshow(self._WIN2D, disp2d)

    # ------------------------------------------------------------------
    # Mouse callbacks
    # ------------------------------------------------------------------

    def _on_click_3d(self, event, x, y, flags, param):
        if event != cv2.EVENT_LBUTTONDOWN or self.state != _STATE_SELECT_3D:
            return
        if self._coarse_3d_click is None:  # prevent double-queue while popup is open
            self._coarse_3d_click = (x, y)

    def _on_click_2d(self, event, x, y, flags, param):
        if event != cv2.EVENT_LBUTTONDOWN or self.state != _STATE_SELECT_2D:
            return
        if self._coarse_2d_click is None:  # prevent double-queue while popup is open
            self._coarse_2d_click = (x, y)

    # ------------------------------------------------------------------
    # Key handling
    # ------------------------------------------------------------------

    def _reset(self) -> None:
        self.cur_3d_idx = self.cur_3d_coords = self.cur_3d_px = self.cur_2d_px = None
        self.state = _STATE_SELECT_3D

    def _confirm(self) -> None:
        cam_id = self.camera_ids[self.cam_idx]
        coords = self.cur_3d_coords

        # Check if an existing cone is nearby (< 5 cm)
        existing = next(
            (c for c in self.cones
             if np.linalg.norm(np.array(c["coords_3d"]) - coords) < 0.05),
            None,
        )
        if existing is not None:
            existing["observations"][str(cam_id)] = list(self.cur_2d_px)
            print(f"  Added obs to cone {existing['cone_id']}")
        else:
            self.cones.append({
                "cone_id": self.next_cone_id,
                "coords_3d": coords.tolist(),
                "observations": {str(cam_id): list(self.cur_2d_px)},
            })
            print(f"  Created cone {self.next_cone_id}")
            self.next_cone_id += 1
        self._reset()
        self._draw()

    def _handle_key(self, key: int) -> str:
        """Return 'continue', 'done', or 'quit'."""
        cam_id = self.camera_ids[self.cam_idx]

        if key in (13, 32):  # Enter / Space — confirm
            if self.state == _STATE_CONFIRM:
                self._confirm()

        elif key == ord('r'):
            if self.state in (_STATE_SELECT_2D, _STATE_CONFIRM):
                self._reset(); self._draw()

        elif key == ord('u'):
            if self.cones:
                removed = self.cones.pop()
                print(f"  Removed cone {removed['cone_id']}")
                self._reset(); self._draw()

        elif key == ord('n'):
            if self.cam_idx < len(self.camera_ids) - 1:
                self.cam_idx += 1
                self._load_camera(self.camera_ids[self.cam_idx])
                self._reset(); self._draw()
            else:
                print("  Already at last camera")

        elif key == ord('p'):
            if self.cam_idx > 0:
                self.cam_idx -= 1
                self._load_camera(self.camera_ids[self.cam_idx])
                self._reset(); self._draw()
            else:
                print("  Already at first camera")

        elif key == ord('d'): return 'done'
        elif key == ord('q'): return 'quit'

        elif key in (ord('+'), ord('=')):
            self.proj_scale = min(1.0, self.proj_scale + 0.1)
            print(f"  Display scale: {self.proj_scale:.1f}")
            self._load_camera(self.camera_ids[self.cam_idx])
            self._reset(); self._draw()

        elif key == ord('-'):
            self.proj_scale = max(0.2, self.proj_scale - 0.1)
            print(f"  Display scale: {self.proj_scale:.1f}")
            self._load_camera(self.camera_ids[self.cam_idx])
            self._reset(); self._draw()

        elif key == ord('f'):
            if self.pts_cone is not None:
                self._cone_filter = not self._cone_filter
                mode = "ON" if self._cone_filter else "OFF"
                print(f"  Cone colour filter: {mode}")
                self._load_camera(self.camera_ids[self.cam_idx])
                self._reset(); self._draw()
            else:
                print("  Cone colour filter not available — run with cone_color_filter: true in config")

        elif key == ord('o'):
            self.show_overlay = not self.show_overlay
            print(f"  Overlay: {'ON' if self.show_overlay else 'OFF'}")
            self._draw()

        elif key == ord('['):
            self.overlay_alpha = max(0.1, self.overlay_alpha - 0.1)
            self._draw()

        elif key == ord(']'):
            self.overlay_alpha = min(0.9, self.overlay_alpha + 0.1)
            self._draw()

        return 'continue'

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------

    def run(self) -> bool:
        for win_name, w, h, xoff, yoff in [
            (self._WIN3D, 1280, 720, 50, 50),
            (self._WIN2D, 1280, 720, 1350, 50),
        ]:
            cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(win_name, w, h)
            cv2.moveWindow(win_name, xoff, yoff)

        cv2.setMouseCallback(self._WIN3D, self._on_click_3d)
        cv2.setMouseCallback(self._WIN2D, self._on_click_2d)

        print("\n" + "=" * 70)
        print("Step 1 — Cone Correspondence Selection")
        print("=" * 70)
        print("  1. Click projected view → select 3D cone point")
        print("  2. Click camera image  → mark 2D location")
        print("  3. Enter to confirm    |  R=reset  U=undo  N/P=cameras  D=done")
        print("  Overlay: O=toggle  [/]=alpha adjust  +/-=display scale")
        print("=" * 70 + "\n")

        self._draw()

        while True:
            key = cv2.waitKey(1) & 0xFF

            # Process coarse clicks recorded by the mouse callbacks.
            # Done here (outside the callbacks) so _precision_crop_click can
            # run its own waitKey loop without risking re-entrant callbacks.
            if self._coarse_3d_click is not None:
                x, y = self._coarse_3d_click
                self._coarse_3d_click = None
                rx, ry = _precision_crop_click(
                    self.zp.projected_image, (x, y), panel_name="projected view")
                idx, coords = self.zp.get_point_near(int(round(rx)), int(round(ry)))
                if idx is None:
                    print("  No 3D point near click — try again")
                else:
                    self.cur_3d_idx = idx
                    self.cur_3d_coords = coords
                    proj = self.zp.project_one(coords)
                    self.cur_3d_px = proj or (int(round(rx)), int(round(ry)))
                    print(f"  3D [{coords[0]:.3f},{coords[1]:.3f},{coords[2]:.3f}]  → now click camera")
                    self.state = _STATE_SELECT_2D
                    self._draw()

            if self._coarse_2d_click is not None:
                x, y = self._coarse_2d_click
                self._coarse_2d_click = None
                rx, ry = _precision_crop_click(
                    self._cam_img_orig, (x, y), panel_name="camera")
                self.cur_2d_px = (int(round(rx)), int(round(ry)))
                print(f"  2D ({self.cur_2d_px[0]},{self.cur_2d_px[1]})  → Enter=confirm  R=reset")
                self.state = _STATE_CONFIRM
                self._draw()

            if key == 255:
                continue
            result = self._handle_key(key)
            if result in ('done', 'quit'):
                self.save()
                cv2.destroyAllWindows()
                return result == 'done'


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def run_step1(cfg: Config) -> None:
    # If a correspondences file already exists, ask the user whether to start fresh.
    _existing = cfg.output_dir / "correspondences.json"
    if _existing.exists():
        print(f"\n  WARNING: {_existing} already exists.")
        ans = input("  Delete it and start fresh? [y/N] ").strip().lower()
        if ans == "y":
            _existing.unlink()
            print("  Deleted — starting fresh.")
        else:
            print("  Keeping existing correspondences — new pairs will be appended.")

    from bev_pose_eval.io.ply import load_ply
    from bev_pose_eval.io.colmap import read_poses_txt, build_intrinsics

    print("\n" + "=" * 60)
    print("Step 1 — Cone Correspondence Selection")
    print("=" * 60)

    # Prefer denoised (step 0.2) > aligned (step 0.0) > original
    denoised_ply = cfg.output_dir / "denoised_pointcloud.ply"
    aligned_ply  = cfg.output_dir / "aligned_pointcloud.ply"
    if denoised_ply.exists():
        ply_path = denoised_ply
        print(f"  Using denoised point cloud: {ply_path}")
    elif aligned_ply.exists():
        ply_path = aligned_ply
        print(f"  Using aligned point cloud: {ply_path}")
    else:
        ply_path = cfg.ply_path

    aligned_poses_path = cfg.output_dir / "aligned_poses.txt"
    base_poses_path = aligned_poses_path if aligned_poses_path.exists() else cfg.poses_file
    if aligned_poses_path.exists():
        print(f"  Using aligned poses: {base_poses_path}")

    print("Loading point cloud ...")
    pts_3d, colors = load_ply(ply_path, downsample_factor=cfg.s1.ply_downsample)
    print(f"  {len(pts_3d):,} points loaded")

    poses = read_poses_txt(base_poses_path)
    print(f"  {len(poses)} camera poses loaded")

    intrinsics = build_intrinsics(
        colmap_cameras_path=cfg.colmap_cameras,
        manual_table=cfg.camera_intrinsics,
        poses=poses,
    )
    print(f"  {len(intrinsics)} camera intrinsics loaded")

    # Detect whether images_dir points at the undistorted output folder.
    # If so, swap in K_cropped + zero distortion so the z-buffer projector
    # and stored 2D observations are consistent with the undistorted images.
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
        print(f"  Undistorted images detected — using K_cropped + zero distortion")
    image_space = "undistorted" if images_are_undistorted else "raw"

    # Merge refined poses if present (overrides base poses for re-runs after step 2).
    # Guard: if aligned_poses.txt exists, only merge refined_poses.txt when it is
    # *newer* than aligned_poses.txt — i.e. it was produced after the current
    # alignment run.  A stale refined_poses.txt from a pre-alignment pipeline run
    # holds poses in the old world frame and would corrupt the z-buffer projection.
    refined_path = cfg.output_dir / "refined_poses.txt"
    if refined_path.exists():
        stale = (
            aligned_poses_path.exists()
            and refined_path.stat().st_mtime < aligned_poses_path.stat().st_mtime
        )
        if stale:
            print("  WARNING: refined_poses.txt is older than aligned_poses.txt — "
                  "skipping merge to avoid using pre-alignment poses.")
            print("           Re-run step 2 after collecting fresh correspondences.")
        else:
            from bev_pose_eval.io.colmap import read_poses_txt as _rpt
            refined = _rpt(refined_path)
            for cid, p in refined.items():
                poses[cid] = p
            print(f"  Using refined poses for {len(refined)} cameras")

    output_file = cfg.output_dir / "correspondences.json"

    pts_cone: Optional[np.ndarray] = None
    colors_cone: Optional[np.ndarray] = None
    if cfg.s1.cone_color_filter:
        pts_cone, colors_cone = _filter_cone_colors(
            pts_3d, colors,
            hue_range=cfg.s1.cone_hsv_hue_range,
            sat_min=cfg.s1.cone_hsv_sat_min,
            val_min=cfg.s1.cone_hsv_val_min,
        )

    selector = ConeCorrespondenceSelector(
        pts_3d=pts_3d,
        colors=colors,
        pts_cone=pts_cone,
        colors_cone=colors_cone,
        cone_filter=cfg.s1.cone_color_filter,
        poses=poses,
        intrinsics=intrinsics,
        images_dir=cfg.images_dir,
        output_file=output_file,
        proj_scale=cfg.s1.projection_scale,
        image_space=image_space,
    )
    selector.run()
