"""Step 3 — Drone BEV homography calibration.

Maps a drone/satellite overhead image into the point cloud orthographic BEV
coordinate frame using a 2D homography computed from manually clicked cone
correspondences.  A second manual step lets the user click four corners of
the warped content to produce a clean, perspective-rectified aligned image.

Outputs (all in output_dir/)
----------------------------
  drone_bev_warped.png   — drone image warped into ortho BEV frame
  drone_bev_aligned.png  — perspective-rectified (+ optional 90° CCW) output
  bev_transform.json     — serialised BevTransform used by steps 4 & 5

Controls — main window
-----------------------
  Left-click           Mark current cone in drone image
  Right-drag           Pan
  Scroll               Zoom
  Space                Skip current cone
  C                    Compute homography → open corner selector
  S                    Save correspondences without computing
  R                    Reset zoom/pan
  Q                    Quit

Controls — corner selector (after C)
--------------------------------------
  Left-click (×4)       TL → TR → BR → BL corners
  Enter                 Confirm and apply
  R                     Reset corners
  ESC                   Cancel
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from bev_pose_eval.config import Config
from bev_pose_eval.core.bev import OrthoParams, BevTransform
from bev_pose_eval.io.ply import load_ply


# ---------------------------------------------------------------------------
# Point cloud BEV renderer
# ---------------------------------------------------------------------------

def _render_pc_bev(pts_3d: np.ndarray, colors: np.ndarray,
                   ortho: OrthoParams) -> np.ndarray:
    """Render a top-down point cloud BEV image."""
    img = np.full((ortho.height, ortho.width, 3), 30, dtype=np.uint8)
    x, y = pts_3d[:, 0], pts_3d[:, 1]
    px = ((x - ortho.x_min) * ortho.scale).astype(int)
    py = ((ortho.y_max - y) * ortho.scale).astype(int)
    valid = (px >= 0) & (px < ortho.width) & (py >= 0) & (py < ortho.height)
    for i in np.where(valid)[0][::3]:
        cv2.circle(img, (int(px[i]), int(py[i])), 1, colors[i].tolist(), -1)
    return img


# ---------------------------------------------------------------------------
# Manual corner-based perspective rectification
# ---------------------------------------------------------------------------

def _sort_corners(pts: List[Tuple[float, float]]) -> np.ndarray:
    """Sort 4 arbitrary corner clicks into [TL, TR, BR, BL] order."""
    by_y = sorted(pts, key=lambda p: p[1])
    top = sorted(by_y[:2], key=lambda p: p[0])
    bot = sorted(by_y[2:], key=lambda p: p[0])
    return np.array([top[0], top[1], bot[1], bot[0]], dtype=np.float32)


def select_corners_rectify(warped: np.ndarray) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Show warped image; user clicks the 4 content corners in any order.
    Corners are automatically sorted into TL→TR→BR→BL by coordinate.
    Returns (M_perspective, dst_size) or None if cancelled.
    """
    h, w = warped.shape[:2]
    disp_scale = min(1400 / w, 900 / h, 1.0)
    dw, dh = int(w * disp_scale), int(h * disp_scale)
    corners: List[Tuple[float, float]] = []

    def _mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(corners) < 4:
            ox_, oy_ = x / disp_scale, y / disp_scale
            corners.append((ox_, oy_))
            print(f"  Corner {len(corners)}/4: ({ox_:.1f}, {oy_:.1f})")

    win = "Click 4 corners (any order)  |  Enter=confirm  R=reset  ESC=cancel"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, dw, dh)
    cv2.setMouseCallback(win, _mouse)
    print("\nClick the four corners of the content area in any order.")
    print("The code will automatically sort them into TL/TR/BR/BL.")
    print("Enter=confirm  R=reset  ESC=cancel\n")

    while True:
        display = cv2.resize(warped.copy(), (dw, dh))
        if len(corners) == 4:
            sorted_pts = _sort_corners(corners)
            for i, (sx, sy) in enumerate(sorted_pts):
                px_, py_ = int(sx * disp_scale), int(sy * disp_scale)
                cv2.circle(display, (px_, py_), 8, (0, 255, 0), -1)
                cv2.putText(display, ["TL", "TR", "BR", "BL"][i], (px_ + 12, py_ + 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            for i in range(4):
                p1 = (int(sorted_pts[i][0] * disp_scale), int(sorted_pts[i][1] * disp_scale))
                p2 = (int(sorted_pts[(i + 1) % 4][0] * disp_scale), int(sorted_pts[(i + 1) % 4][1] * disp_scale))
                cv2.line(display, p1, p2, (0, 255, 0), 2)
        else:
            for i, (cx, cy) in enumerate(corners):
                px_, py_ = int(cx * disp_scale), int(cy * disp_scale)
                cv2.circle(display, (px_, py_), 8, (0, 200, 255), -1)
                cv2.putText(display, str(i + 1), (px_ + 12, py_ + 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2)
        n = len(corners)
        status = f"Click corner {n + 1}/4" if n < 4 else "Auto-sorted — verify labels, then press Enter"
        cv2.rectangle(display, (0, 0), (dw, 35), (40, 40, 40), -1)
        cv2.putText(display, f"{status}  |  R=reset  Enter=confirm  ESC=cancel",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        cv2.imshow(win, display)
        key = cv2.waitKey(30) & 0xFF
        if key == 27:   # ESC
            cv2.destroyWindow(win)
            return None
        elif key == ord('r'):
            corners.clear()
            print("  Corners reset")
        elif key == 13 and len(corners) == 4:  # Enter
            break

    cv2.destroyWindow(win)
    src = _sort_corners(corners)
    w1 = np.linalg.norm(src[1] - src[0])
    w2 = np.linalg.norm(src[2] - src[3])
    h1 = np.linalg.norm(src[3] - src[0])
    h2 = np.linalg.norm(src[2] - src[1])
    out_w, out_h = int(max(w1, w2)), int(max(h1, h2))
    dst = np.array([[0, 0], [out_w, 0], [out_w, out_h], [0, out_h]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(src, dst)
    return M, np.array([out_w, out_h])


# ---------------------------------------------------------------------------
# Precision-crop click helper
# ---------------------------------------------------------------------------

def _precision_crop_click(
    source_img: np.ndarray,
    initial_xy: Tuple[float, float],
    crop_radius: int = 150,
    display_size: int = 600,
) -> Tuple[float, float]:
    """Open a zoom-in popup for sub-pixel refinement of a drone-image click.

    Parameters
    ----------
    source_img   : full-resolution drone image to crop from
    initial_xy   : (x, y) coarse click in source image coordinates
    crop_radius  : half-size of the crop in source pixels
    display_size : side length of the square popup window

    Returns
    -------
    Refined (x, y) in source image coordinates.
    Esc returns initial_xy unchanged.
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

    win_title = "Refine drone click  |  click to confirm  |  Esc = keep original"

    refined = [ix, iy]
    done    = [False]
    hover   = [None]  # (sx, sy) in source coords

    def _draw() -> None:
        disp = cv2.resize(crop, (display_size, display_size),
                          interpolation=cv2.INTER_CUBIC)
        cx = max(0, min(display_size - 1, int((ix - x1) * scale_x)))
        cy = max(0, min(display_size - 1, int((iy - y1) * scale_y)))
        cv2.line(disp, (0, cy), (display_size - 1, cy), (0, 200, 0), 1)
        cv2.line(disp, (cx, 0), (cx, display_size - 1), (0, 200, 0), 1)
        cv2.circle(disp, (cx, cy), 10, (0, 200, 0), 1)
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
        if key == 27:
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
# HomographyCalibrator
# ---------------------------------------------------------------------------

class HomographyCalibrator:
    """Interactive tool for computing drone-to-ortho BEV homography."""

    def __init__(
        self,
        drone_img_path: Path,
        correspondences_json: Path,  # from step 1
        pts_3d: np.ndarray,
        colors: np.ndarray,
        ortho: OrthoParams,
        output_dir: Path,
        rotate_ccw_90: bool = True,
    ):
        self.drone_img = cv2.imread(str(drone_img_path))
        if self.drone_img is None:
            raise FileNotFoundError(f"Cannot load drone BEV: {drone_img_path}")

        self.drone_h, self.drone_w = self.drone_img.shape[:2]
        self.ortho = ortho
        self.output_dir = output_dir
        self.rotate_ccw_90 = rotate_ccw_90

        # Load cone 3D positions for ortho BEV reference
        with open(correspondences_json) as f:
            data = json.load(f)
        self.cones = data["cones"]

        # Build ortho BEV image with cone markers
        print("  Building point cloud BEV reference ...")
        self.pc_bev = _render_pc_bev(pts_3d, colors, ortho)
        for cone in self.cones:
            cx, cy = ortho.world_to_bev(cone["coords_3d"][0], cone["coords_3d"][1])
            cv2.circle(self.pc_bev, (int(cx), int(cy)), 6, (0, 165, 255), -1)

        # Correspondence storage  {cone_id: (drone_x, drone_y)}
        self.drone_clicks: Dict[int, Tuple[float, float]] = {}
        self.cone_idx = 0
        self.zoom = 1.0
        self.pan = [0.0, 0.0]
        self.dragging = False
        self.drag_start: Optional[Tuple[int, int]] = None

        # Coarse click stashed by mouse callback; processed in run() so the
        # precision-crop popup can own its own waitKey loop without re-entrant
        # callback issues.
        self._coarse_click: Optional[Tuple[float, float]] = None

        self._corr_file = output_dir / "homography_correspondences.json"
        self._load_existing()

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def _load_existing(self) -> None:
        if self._corr_file.exists():
            with open(self._corr_file) as f:
                saved = json.load(f)
            self.drone_clicks = {int(k): tuple(v)
                                 for k, v in saved.get("drone_clicks", {}).items()}
            print(f"  Loaded {len(self.drone_clicks)} existing drone clicks")

    def _save_correspondences(self) -> None:
        with open(self._corr_file, "w") as f:
            json.dump({
                "drone_clicks": {str(k): list(v)
                                 for k, v in self.drone_clicks.items()},
                "ortho_coords": {
                    str(cone["cone_id"]): list(
                        self.ortho.world_to_bev(
                            cone["coords_3d"][0], cone["coords_3d"][1]
                        )
                    ) for cone in self.cones
                },
            }, f, indent=2)

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------

    def _render_drone(self, win_w: int = 1400, win_h: int = 900) -> np.ndarray:
        vw = self.drone_w / self.zoom
        vh = self.drone_h / self.zoom
        vx = max(0.0, min(self.pan[0], self.drone_w - vw))
        vy = max(0.0, min(self.pan[1], self.drone_h - vh))
        self.pan = [vx, vy]

        x1, y1 = int(vx), int(vy)
        x2, y2 = min(int(vx + vw), self.drone_w), min(int(vy + vh), self.drone_h)
        view = cv2.resize(self.drone_img[y1:y2, x1:x2].copy(), (win_w, win_h))

        sx, sy = win_w / vw, win_h / vh
        # for cid, (cx, cy) in self.drone_clicks.items():
        #     if vx <= cx <= vx + vw and vy <= cy <= vy + vh:
        #         px_, py_ = int((cx - vx) * sx), int((cy - vy) * sy)
        #         cv2.circle(view, (px_, py_), 8, (0, 255, 0), -1)
        #         cv2.putText(view, str(cid), (px_ + 10, py_ + 5),
        #                     cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        cv2.rectangle(view, (0, 0), (win_w, 60), (40, 40, 40), -1)
        if self.cone_idx < len(self.cones):
            cone = self.cones[self.cone_idx]
            cv2.putText(view,
                        f"Click cone {cone['cone_id']}  ({self.cone_idx+1}/{len(self.cones)})",
                        (20, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        else:
            cv2.putText(view,
                        f"All cones marked ({len(self.drone_clicks)}).  Press C to compute.",
                        (20, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(view, "Space=skip  S=save  C=compute  R=reset view  Q=quit",
                    (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        return view

    def _render_ref(self, cone_id: Optional[int] = None) -> np.ndarray:
        img = self.pc_bev.copy()
        if cone_id is not None:
            cone = next((c for c in self.cones if c["cone_id"] == cone_id), None)
            if cone:
                cx, cy = self.ortho.world_to_bev(
                    cone["coords_3d"][0], cone["coords_3d"][1])
                cv2.circle(img, (int(cx), int(cy)), 25, (0, 255, 255), 3)
                cv2.circle(img, (int(cx), int(cy)), 15, (0, 0, 255), -1)
        for cid in self.drone_clicks:
            cone = next((c for c in self.cones if c["cone_id"] == cid), None)
            if cone:
                cx, cy = self.ortho.world_to_bev(
                    cone["coords_3d"][0], cone["coords_3d"][1])
                cv2.circle(img, (int(cx), int(cy)), 8, (0, 255, 0), -1)
        return img

    # ------------------------------------------------------------------
    # Homography computation
    # ------------------------------------------------------------------

    def compute_homography(self) -> Optional[np.ndarray]:
        src, dst = [], []
        for cid, drone_pt in self.drone_clicks.items():
            cone = next((c for c in self.cones if c["cone_id"] == cid), None)
            if cone:
                src.append(drone_pt)
                dst.append(self.ortho.world_to_bev(
                    cone["coords_3d"][0], cone["coords_3d"][1]))

        if len(src) < 4:
            print(f"  Need ≥4 correspondences (have {len(src)})")
            return None

        src_pts = np.array(src, dtype=np.float32)
        dst_pts = np.array(dst, dtype=np.float32)
        H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
        inliers = int(mask.sum()) if mask is not None else 0

        if H is None:
            print("  Homography computation FAILED")
            return None

        errs = np.linalg.norm(
            cv2.perspectiveTransform(src_pts.reshape(-1, 1, 2), H).reshape(-1, 2) - dst_pts,
            axis=1)
        print(f"  Inliers: {inliers}/{len(src)}  mean error: {errs.mean():.2f} px")
        return H

    # ------------------------------------------------------------------
    # Mouse callback
    # ------------------------------------------------------------------

    def _mouse(self, event, x, y, flags, param):
        win_w, win_h = param
        if event == cv2.EVENT_LBUTTONDOWN and self.cone_idx < len(self.cones) \
                and self._coarse_click is None:
            vw, vh = self.drone_w / self.zoom, self.drone_h / self.zoom
            ix = self.pan[0] + (x / win_w) * vw
            iy = self.pan[1] + (y / win_h) * vh
            self._coarse_click = (ix, iy)
        elif event == cv2.EVENT_RBUTTONDOWN:
            self.dragging = True
            self.drag_start = (x, y)
        elif event == cv2.EVENT_RBUTTONUP:
            self.dragging = False
        elif event == cv2.EVENT_MOUSEMOVE and self.dragging and self.drag_start:
            self.pan[0] -= (x - self.drag_start[0]) / self.zoom
            self.pan[1] -= (y - self.drag_start[1]) / self.zoom
            self.drag_start = (x, y)
        elif event == cv2.EVENT_MOUSEWHEEL:
            self.zoom = max(0.5, min(10.0, self.zoom * (1.2 if flags > 0 else 1/1.2)))

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------

    def run(self) -> Optional[BevTransform]:
        WIN_DRONE = "Step 3: Click cones in drone image  (right-drag=pan, scroll=zoom)"
        WIN_REF   = "Reference: Point Cloud BEV"
        WIN_W, WIN_H = 1400, 900

        cv2.namedWindow(WIN_DRONE, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WIN_DRONE, WIN_W, WIN_H)
        cv2.setMouseCallback(WIN_DRONE, self._mouse, (WIN_W, WIN_H))

        cv2.namedWindow(WIN_REF, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WIN_REF, 800, 600)

        print("\nLeft-click = mark cone  |  Space=skip  C=compute  Q=quit\n")

        bev_transform: Optional[BevTransform] = None

        while True:
            cv2.imshow(WIN_DRONE, self._render_drone(WIN_W, WIN_H))

            cur_id = (self.cones[self.cone_idx]["cone_id"]
                      if self.cone_idx < len(self.cones) else None)
            ref = self._render_ref(cur_id)
            max_dim = 800
            if max(ref.shape[:2]) > max_dim:
                sc = max_dim / max(ref.shape[:2])
                ref = cv2.resize(ref, (int(ref.shape[1]*sc), int(ref.shape[0]*sc)))
            cv2.imshow(WIN_REF, ref)

            # Process a coarse click: open zoom popup, then record refined position.
            # Done outside the mouse callback to avoid re-entrant waitKey.
            # Guard cone_idx: the callback may fire a second time while the popup
            # is open (user accidentally clicks the main window), landing here after
            # cone_idx was already incremented to len(self.cones).
            if self._coarse_click is not None:
                coarse = self._coarse_click
                self._coarse_click = None
                if self.cone_idx < len(self.cones):
                    rx, ry = _precision_crop_click(self.drone_img, coarse)
                    cid = self.cones[self.cone_idx]["cone_id"]
                    self.drone_clicks[cid] = (rx, ry)
                    print(f"  Cone {cid} → ({rx:.1f}, {ry:.1f})")
                    self.cone_idx += 1

            key = cv2.waitKey(30) & 0xFF
            if key == ord('q'):
                break
            elif key == ord(' ') and self.cone_idx < len(self.cones):
                print(f"  Skipped cone {self.cones[self.cone_idx]['cone_id']}")
                self.cone_idx += 1
            elif key == ord('s'):
                self._save_correspondences()
                print("  Saved")
            elif key == ord('r'):
                self.zoom, self.pan = 1.0, [0.0, 0.0]
            elif key == ord('c'):
                self._save_correspondences()
                H = self.compute_homography()
                if H is None:
                    continue

                # Warp drone onto ortho BEV
                warped = cv2.warpPerspective(
                    self.drone_img, H, (self.ortho.width, self.ortho.height))
                warp_path = self.output_dir / "drone_bev_warped.png"
                cv2.imwrite(str(warp_path), warped)
                print(f"  Saved warped BEV → {warp_path}")

                # Manual corner rectification
                result = select_corners_rectify(warped)
                if result is None:
                    print("  Corner selection cancelled")
                    continue

                M, dst_sz = result
                pre_rot_w, pre_rot_h = int(dst_sz[0]), int(dst_sz[1])
                rectified = cv2.warpPerspective(warped, M, (pre_rot_w, pre_rot_h))

                if self.rotate_ccw_90:
                    final = cv2.rotate(rectified, cv2.ROTATE_90_COUNTERCLOCKWISE)
                else:
                    final = rectified

                aligned_path = self.output_dir / "drone_bev_aligned.png"
                cv2.imwrite(str(aligned_path), final)
                print(f"  Saved aligned BEV → {aligned_path}")

                bev_transform = BevTransform(
                    ortho_params=self.ortho,
                    perspective_M=M,
                    pre_rotation_size=(pre_rot_w, pre_rot_h),
                    rotate_ccw_90=self.rotate_ccw_90,
                    aligned_size=(final.shape[1], final.shape[0]),
                )
                bev_transform.save(self.output_dir / "bev_transform.json")
                print(f"  Saved bev_transform.json")

                cv2.imshow("Warped BEV", warped)
                cv2.imshow("Aligned BEV", final)

        cv2.destroyAllWindows()
        return bev_transform


# ---------------------------------------------------------------------------
# Per-camera image → drone-BEV homography
# ---------------------------------------------------------------------------

def compute_image_bev_homographies(
    correspondences_json: Path,
    homography_correspondences_json: Path,
    output_path: Path,
) -> None:
    """Compute per-camera homographies mapping camera image pixels → drone BEV pixels.

    Inputs
    ------
    correspondences_json          — step 1 output: cone 3D coords + per-camera 2D observations
    homography_correspondences_json — step 3 output: cone_id → drone BEV pixel (drone_clicks)

    For each camera that has ≥4 cones with both a camera-image observation and
    a drone-BEV click, cv2.findHomography (RANSAC) is used to fit H such that:

        drone_BEV_pixel ≈ H @ [image_px, image_py, 1]ᵀ

    This is a valid planar homography because the cones lie on the ground plane.
    """
    with open(correspondences_json) as f:
        corr_data = json.load(f)
    with open(homography_correspondences_json) as f:
        homo_data = json.load(f)

    drone_clicks: Dict[int, Tuple[float, float]] = {
        int(k): tuple(v) for k, v in homo_data.get("drone_clicks", {}).items()
    }

    # Accumulate per-camera (src_image_px, dst_drone_px) pairs
    cam_pairs: Dict[int, List[Tuple]] = {}
    for cone in corr_data["cones"]:
        cid = cone["cone_id"]
        if cid not in drone_clicks:
            continue
        drone_pt = drone_clicks[cid]
        for cam_id_str, obs in cone.get("observations", {}).items():
            cam_id = int(cam_id_str)
            cam_pairs.setdefault(cam_id, []).append((obs, drone_pt))

    result: Dict[str, dict] = {}
    for cam_id in sorted(cam_pairs):
        pairs = cam_pairs[cam_id]
        if len(pairs) < 4:
            print(f"  Camera {cam_id}: only {len(pairs)} matched cone(s) — need ≥4, skipping")
            continue
        src = np.array([p[0] for p in pairs], dtype=np.float32)
        dst = np.array([p[1] for p in pairs], dtype=np.float32)
        H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
        if H is None:
            print(f"  Camera {cam_id}: homography computation FAILED")
            continue
        inliers = int(mask.sum()) if mask is not None else len(pairs)
        projected = cv2.perspectiveTransform(src.reshape(-1, 1, 2), H).reshape(-1, 2)
        errs = np.linalg.norm(projected - dst, axis=1)
        print(f"  Camera {cam_id}: {inliers}/{len(pairs)} inliers  "
              f"mean error {errs.mean():.2f} px  max {errs.max():.2f} px")
        result[str(cam_id)] = {
            "H": H.tolist(),
            "n_correspondences": len(pairs),
            "n_inliers": inliers,
            "mean_error_px": round(float(errs.mean()), 3),
            "max_error_px": round(float(errs.max()), 3),
        }

    with open(output_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"  Saved {len(result)} camera homographies → {output_path}")


def visualise_image_bev_homographies(
    correspondences_json: Path,
    homography_correspondences_json: Path,
    image_bev_homographies_json: Path,
    drone_img_path: Path,
    output_dir: Path,
) -> None:
    """For each camera draw projected (H * image_pt) vs ground-truth drone-BEV clicks.

    Produces one image per camera saved as  output_dir/homo_viz_cam{id}.png
    and a combined mosaic saved as          output_dir/homo_viz_all.png

    Colour coding on each image:
      Green  filled circle  — ground-truth drone-BEV click (src_pts dst)
      Red    filled circle  — projected point  H @ image_pixel
      Orange line           — error vector between the two
      Yellow cross          — image cones that have no drone-BEV click
    """
    with open(correspondences_json) as f:
        corr_data = json.load(f)
    with open(homography_correspondences_json) as f:
        homo_data = json.load(f)
    with open(image_bev_homographies_json) as f:
        homo_H = json.load(f)

    drone_clicks: Dict[int, Tuple[float, float]] = {
        int(k): tuple(v) for k, v in homo_data.get("drone_clicks", {}).items()
    }

    drone_img_base = cv2.imread(str(drone_img_path))
    if drone_img_base is None:
        raise FileNotFoundError(f"Cannot load drone BEV image: {drone_img_path}")

    # Accumulare per-camera pairs ─ same logic as compute_image_bev_homographies
    cam_pairs: Dict[int, List[Tuple]] = {}
    for cone in corr_data["cones"]:
        cid = cone["cone_id"]
        drone_pt = drone_clicks.get(cid)
        for cam_id_str, obs in cone.get("observations", {}).items():
            cam_id = int(cam_id_str)
            cam_pairs.setdefault(cam_id, []).append((obs, drone_pt, cid))

    tile_imgs = []

    for cam_id in sorted(cam_pairs.keys()):
        if str(cam_id) not in homo_H:
            continue

        H = np.array(homo_H[str(cam_id)]["H"], dtype=np.float64)
        pairs = cam_pairs[cam_id]

        canvas = drone_img_base.copy()

        for (img_pt, drone_pt, cid) in pairs:
            # Project image point through H
            src = np.array([[[float(img_pt[0]), float(img_pt[1])]]], dtype=np.float32)
            proj = cv2.perspectiveTransform(src, H).reshape(2)
            px, py = int(round(proj[0])), int(round(proj[1]))

            # Draw projected point (red)
            h_img, w_img = canvas.shape[:2]
            if 0 <= px < w_img and 0 <= py < h_img:
                cv2.circle(canvas, (px, py), 8, (0, 0, 220), -1)
                cv2.putText(canvas, str(cid), (px + 10, py - 6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 220), 1)

            if drone_pt is not None:
                gx, gy = int(round(drone_pt[0])), int(round(drone_pt[1]))
                # Ground-truth click (green)
                cv2.circle(canvas, (gx, gy), 8, (0, 200, 0), -1)
                # Error line (orange)
                if 0 <= px < w_img and 0 <= py < h_img:
                    cv2.line(canvas, (gx, gy), (px, py), (0, 140, 255), 2)
                err = float(np.hypot(px - gx, py - gy))
                mid = ((gx + px) // 2 + 4, (gy + py) // 2)
                cv2.putText(canvas, f"{err:.0f}", mid,
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 140, 255), 1)
            else:
                # No drone click for this cone — yellow marker
                if 0 <= px < w_img and 0 <= py < h_img:
                    cv2.drawMarker(canvas, (px, py), (0, 220, 220),
                                   cv2.MARKER_CROSS, 14, 2)

        # Stats overlay
        stats = homo_H[str(cam_id)]
        label = (f"Cam {cam_id}  inliers {stats['n_inliers']}/{stats['n_correspondences']}"
                 f"  mean {stats['mean_error_px']:.1f}px  max {stats['max_error_px']:.1f}px")
        cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 34), (30, 30, 30), -1)
        cv2.putText(canvas, label, (10, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1)

        # Legend
        lx, ly = 10, canvas.shape[0] - 55
        cv2.rectangle(canvas, (lx - 4, ly - 20), (lx + 280, ly + 40), (30, 30, 30), -1)
        cv2.circle(canvas, (lx + 8, ly), 7, (0, 200, 0), -1)
        cv2.putText(canvas, "GT drone click", (lx + 20, ly + 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        cv2.circle(canvas, (lx + 8, ly + 22), 7, (0, 0, 220), -1)
        cv2.putText(canvas, "H * image pt (projected)", (lx + 20, ly + 27),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)

        out_path = output_dir / f"homo_viz_cam{cam_id}.png"
        cv2.imwrite(str(out_path), canvas)
        print(f"  Saved {out_path}")
        tile_imgs.append((cam_id, canvas))

    # Build mosaic  (2 columns)
    if tile_imgs:
        imgs = [t[1] for t in tile_imgs]
        max_h = max(i.shape[0] for i in imgs)
        max_w = max(i.shape[1] for i in imgs)
        padded = []
        for img in imgs:
            pad = np.zeros((max_h, max_w, 3), dtype=np.uint8)
            pad[:img.shape[0], :img.shape[1]] = img
            padded.append(pad)
        cols = 2
        rows = (len(padded) + 1) // cols
        scale = min(1.0, 3200 / (max_w * cols))
        tw = int(max_w * scale)
        th = int(max_h * scale)
        tiles = [cv2.resize(p, (tw, th)) for p in padded]
        # pad to full grid
        while len(tiles) < rows * cols:
            tiles.append(np.zeros((th, tw, 3), dtype=np.uint8))
        rows_imgs = [np.hstack(tiles[r * cols:(r + 1) * cols]) for r in range(rows)]
        mosaic = np.vstack(rows_imgs)
        mosaic_path = output_dir / "homo_viz_all.png"
        cv2.imwrite(str(mosaic_path), mosaic)
        print(f"  Saved mosaic → {mosaic_path}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def run_step3(cfg: Config) -> None:
    corr_file = cfg.output_dir / "correspondences.json"
    if not corr_file.exists():
        print(f"ERROR: {corr_file} not found — run step 1 first.")
        sys.exit(1)

    if cfg.drone_bev_path is None or not cfg.drone_bev_path.exists():
        print("ERROR: drone_bev_path not set or image not found in config.")
        sys.exit(1)

    print("\n" + "=" * 60)
    print("Step 3 — BEV Homography Calibration")
    print("=" * 60)

    # Load correspondences to build ortho params
    with open(corr_file) as f:
        data = json.load(f)
    cones = data["cones"]
    if not cones:
        print("ERROR: No cones in correspondences.json")
        sys.exit(1)

    cones_xy = np.array([c["coords_3d"][:2] for c in cones])
    ortho = OrthoParams.from_cones(
        cones_xy, scale=cfg.s3.bev_scale, padding=cfg.s3.bev_padding)
    print(f"  Ortho BEV: {ortho.width}×{ortho.height} px  "
          f"scale={ortho.scale} px/m")

    print("  Loading point cloud for BEV rendering ...")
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
    pts_3d, colors = load_ply(ply_path, downsample_factor=10)

    calibrator = HomographyCalibrator(
        drone_img_path=cfg.drone_bev_path,
        correspondences_json=corr_file,
        pts_3d=pts_3d,
        colors=colors,
        ortho=ortho,
        output_dir=cfg.output_dir,
        rotate_ccw_90=cfg.s3.rotate_ccw_90,
    )
    calibrator.run()

    # Compute per-camera image-pixel → drone-BEV-pixel homographies.
    # These are available as soon as both step-1 and step-3 correspondences exist.
    homo_corr_file = cfg.output_dir / "homography_correspondences.json"
    if homo_corr_file.exists():
        print("\n--- Per-camera image → drone-BEV homographies ---")
        compute_image_bev_homographies(
            correspondences_json=corr_file,
            homography_correspondences_json=homo_corr_file,
            output_path=cfg.output_dir / "image_bev_homographies.json",
        )
