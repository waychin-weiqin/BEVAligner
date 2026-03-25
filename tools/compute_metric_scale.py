"""Compute metric scale (pixels per metre) from the aligned BEV image.

The user clicks two points on a known feature in drone_bev_aligned.png,
then enters the real-world distance between them.  The result is saved as
metric_scale.json in the output directory and can be referenced by step 5.

Usage
-----
    bev-metric-scale --config config.yaml
    bev-metric-scale --config config.yaml --image /path/to/other_image.png
    bev-metric-scale --config config.yaml --save-dir /path/to/dir

Controls
--------
  Left-click   Mark a point (first two clicks define the measurement pair)
  R            Reset and start over
  Enter        Confirm and save
  Q / ESC      Quit without saving
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np


def _pick_two_points(img: np.ndarray) -> Optional[Tuple[Tuple[float, float],
                                                         Tuple[float, float]]]:
    """Show img; user clicks two points.  Returns (p1, p2) or None."""
    h, w = img.shape[:2]
    max_disp = 1300
    scale = min(max_disp / max(w, h), 1.0)
    dw, dh = int(w * scale), int(h * scale)

    points: List[Tuple[float, float]] = []

    def _mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < 2:
            ox_, oy_ = x / scale, y / scale
            points.append((ox_, oy_))
            print(f"  Point {len(points)}: ({ox_:.1f}, {oy_:.1f})")

    win = "Metric scale: click 2 points  |  R=reset  Enter=confirm  Q=quit"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, dw, dh)
    cv2.setMouseCallback(win, _mouse)

    while True:
        disp = cv2.resize(img.copy(), (dw, dh))

        for i, (px, py) in enumerate(points):
            sx_, sy_ = int(px * scale), int(py * scale)
            cv2.circle(disp, (sx_, sy_), 10, (0, 255, 0), -1)
            cv2.putText(disp, f"P{i+1}", (sx_ + 12, sy_ + 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        if len(points) == 2:
            p1 = (int(points[0][0] * scale), int(points[0][1] * scale))
            p2 = (int(points[1][0] * scale), int(points[1][1] * scale))
            cv2.line(disp, p1, p2, (0, 255, 0), 2)
            px_dist = np.hypot(points[1][0] - points[0][0],
                               points[1][1] - points[0][1])
            mid = ((p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2)
            cv2.putText(disp, f"{px_dist:.1f} px",
                        (mid[0] + 8, mid[1] - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

        next_click = f"Click P{len(points)+1}" if len(points) < 2 else "Press Enter to confirm"
        cv2.rectangle(disp, (0, 0), (dw, 38), (40, 40, 40), -1)
        cv2.putText(disp, f"{next_click}  |  R=reset  Q=quit",
                    (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

        cv2.imshow(win, disp)
        key = cv2.waitKey(30) & 0xFF

        if key in (ord('q'), 27):
            cv2.destroyWindow(win)
            return None
        elif key == ord('r'):
            points.clear()
            print("  Reset")
        elif key == 13 and len(points) == 2:
            cv2.destroyWindow(win)
            return (points[0], points[1])

    cv2.destroyWindow(win)
    return None


def compute_metric_scale(image_path: Path, save_dir: Path) -> None:
    img = cv2.imread(str(image_path))
    if img is None:
        print(f"ERROR: Cannot load image: {image_path}")
        sys.exit(1)

    print(f"\nImage: {image_path}")
    print("Click two points on a feature with a known real-world distance.\n")

    pts = _pick_two_points(img)
    if pts is None:
        print("Cancelled — no scale saved.")
        return

    px_dist = np.hypot(pts[1][0] - pts[0][0], pts[1][1] - pts[0][1])
    print(f"\n  Pixel distance: {px_dist:.2f} px")

    while True:
        raw = input("  Enter real-world distance in metres (e.g. 5.0): ").strip()
        try:
            real_m = float(raw)
            if real_m <= 0:
                raise ValueError
            break
        except ValueError:
            print("  Invalid — enter a positive number")

    px_per_m = px_dist / real_m
    print(f"\n  Scale: {px_per_m:.4f} px/m  ({1/px_per_m:.4f} m/px)")

    save_dir.mkdir(parents=True, exist_ok=True)
    out = save_dir / "metric_scale.json"
    with open(out, "w") as f:
        json.dump({
            "px_per_m":         round(px_per_m, 6),
            "m_per_px":         round(1.0 / px_per_m, 8),
            "real_distance_m":  real_m,
            "pixel_distance_px": round(px_dist, 4),
            "point_1":          list(pts[0]),
            "point_2":          list(pts[1]),
            "image":            str(image_path),
        }, f, indent=2)
    print(f"  Saved → {out}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compute metric scale (px/m) from a BEV image.")
    parser.add_argument("--config", required=True,
                        help="Path to YAML config (used for output_dir/drone_bev_path)")
    parser.add_argument("--image", default=None,
                        help="Override image path (default: output_dir/drone_bev_aligned.png)")
    parser.add_argument("--save-dir", default=None,
                        help="Override save directory (default: output_dir from config)")
    args = parser.parse_args()

    from bev_pose_eval.config import load_config
    cfg = load_config(Path(args.config))

    if args.image:
        image_path = Path(args.image)
    else:
        image_path = cfg.output_dir / "drone_bev_aligned.png"
        if not image_path.exists():
            # Fall back to drone BEV source
            if cfg.drone_bev_path and cfg.drone_bev_path.exists():
                image_path = cfg.drone_bev_path
            else:
                print(f"ERROR: No image found. "
                      f"Run step 3 first or pass --image explicitly.")
                sys.exit(1)

    save_dir = Path(args.save_dir) if args.save_dir else cfg.output_dir
    compute_metric_scale(image_path, save_dir)


if __name__ == "__main__":
    main()
