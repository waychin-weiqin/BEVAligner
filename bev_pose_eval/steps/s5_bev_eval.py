"""Step 5 — Evaluate cone positions in BEV.

Loads ground-truth cone world positions (JSON or CSV), projects them into the
aligned BEV via the same BevTransform used in step 4, and computes per-cone
Euclidean errors against the detected/projected cone positions from step 4.
An optional metric scale (px/m) converts pixel errors to metres.

GT formats accepted
-------------------
JSON  — path to a file containing::

    {
      "cones": [
        {"id": 1, "x_m": 1.23, "y_m": 4.56},
        ...
      ]
    }

  or a flat list:  [{"id": 1, "x_m": 1.23, "y_m": 4.56}, ...]

CSV — columns: id, x_m, y_m  (header row expected)

Outputs (all in output_dir/)
----------------------------
  bev_evaluation.json   — per-cone stats + summary
  bev_error_map.png     — detected (green) + GT (red) + error lines on BEV
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from bev_pose_eval.config import Config
from bev_pose_eval.core.bev import BevTransform


def _load_gt(gt_path: Path) -> Dict[int, Tuple[float, float]]:
    """Return {cone_id: (x_m, y_m)} from JSON or CSV."""
    ext = gt_path.suffix.lower()
    if ext == ".json":
        with open(gt_path) as f:
            raw = json.load(f)
        rows = raw if isinstance(raw, list) else raw.get("cones", [])
        return {int(r["id"]): (float(r["x_m"]), float(r["y_m"])) for r in rows}
    elif ext == ".csv":
        result: Dict[int, Tuple[float, float]] = {}
        with open(gt_path, newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                result[int(row["id"])] = (float(row["x_m"]), float(row["y_m"]))
        return result
    else:
        raise ValueError(f"Unsupported GT format: {ext} (use .json or .csv)")


def _load_metric_scale(cfg: Config) -> Optional[float]:
    """Return px/m scale, checking config and metric_scale.json."""
    if cfg.metric_scale_px_per_m is not None:
        return cfg.metric_scale_px_per_m
    scale_file = cfg.output_dir / "metric_scale.json"
    if scale_file.exists():
        with open(scale_file) as f:
            data = json.load(f)
        return float(data.get("px_per_m", 0)) or None
    return None


def run_step5(cfg: Config) -> None:
    # ------------------------------------------------------------------ inputs
    proj_file  = cfg.output_dir / "projected_cones.json"
    xform_file = cfg.output_dir / "bev_transform.json"
    bev_img    = cfg.output_dir / "drone_bev_aligned.png"

    for f in (proj_file, xform_file, bev_img):
        if not f.exists():
            print(f"ERROR: Required file missing: {f}")
            sys.exit(1)

    if cfg.gt_positions_path is None:
        print("ERROR: gt_positions_path not set in config — needed for step 5.")
        sys.exit(1)

    print("\n" + "=" * 60)
    print("Step 5 — BEV Error Evaluation")
    print("=" * 60)

    with open(proj_file) as fh:
        data = json.load(fh)
    projected = {e["cone_id"]: e for e in data["projected_cones"]}

    gt_world = _load_gt(cfg.gt_positions_path)
    bev_transform = BevTransform.load(xform_file)
    base = cv2.imread(str(bev_img))
    if base is None:
        print(f"ERROR: Cannot load {bev_img}")
        sys.exit(1)
    viz = base.copy()

    px_per_m = _load_metric_scale(cfg)
    if px_per_m:
        print(f"  Metric scale: {px_per_m:.2f} px/m")
    else:
        print("  No metric scale — errors in pixels only")

    # ------------------------------------------------------------------ evaluate
    results: List[Dict[str, Any]] = []
    matched = 0

    for cone_id, (gx, gy) in gt_world.items():
        gt_px, gt_py = bev_transform.world_to_aligned_bev(gx, gy)
        gt_ix, gt_iy = int(round(gt_px)), int(round(gt_py))

        h, w = viz.shape[:2]
        gt_in = 0 <= gt_ix < w and 0 <= gt_iy < h

        if gt_in:
            cv2.circle(viz, (gt_ix, gt_iy), 10, (0, 0, 220), -1)
            cv2.putText(viz, f"GT{cone_id}", (gt_ix + 12, gt_iy + 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 220), 1)

        entry: Dict[str, Any] = {
            "cone_id":    cone_id,
            "gt_world_xy": [gx, gy],
            "gt_bev_pixel": [gt_ix, gt_iy],
        }

        det = projected.get(cone_id)
        if det is None or not det["in_frame"]:
            entry["matched"] = False
            entry["error_px"] = None
            entry["error_m"]  = None
        else:
            matched += 1
            det_ix, det_iy = int(det["bev_pixel"][0]), int(det["bev_pixel"][1])
            err_px = float(np.hypot(det_ix - gt_ix, det_iy - gt_iy))

            entry["matched"]       = True
            entry["det_bev_pixel"] = [det_ix, det_iy]
            entry["error_px"]      = round(err_px, 2)
            entry["error_m"]       = (round(err_px / px_per_m, 4)
                                      if px_per_m else None)

            cv2.circle(viz, (det_ix, det_iy), 10, (0, 220, 0), 2)
            cv2.line(viz, (gt_ix, gt_iy), (det_ix, det_iy), (0, 165, 255), 2)
            lx, ly = (gt_ix + det_ix) // 2, (gt_iy + det_iy) // 2
            label = (f"{err_px:.1f}px"
                     if px_per_m is None else f"{err_px/px_per_m:.2f}m")
            cv2.putText(viz, label, (lx + 4, ly),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 165, 255), 1)

        results.append(entry)

    # ------------------------------------------------------------------ summary
    matched_errors  = [r["error_px"] for r in results
                       if r.get("matched") and r["error_px"] is not None]
    mean_px  = float(np.mean(matched_errors))  if matched_errors else None
    median_px = float(np.median(matched_errors)) if matched_errors else None

    summary: Dict[str, Any] = {
        "total_gt_cones":    len(gt_world),
        "matched":           matched,
        "unmatched":         len(gt_world) - matched,
        "mean_error_px":     round(mean_px,   2) if mean_px  else None,
        "median_error_px":   round(median_px, 2) if median_px else None,
        "mean_error_m":      (round(mean_px / px_per_m, 4)
                              if mean_px and px_per_m else None),
        "median_error_m":    (round(median_px / px_per_m, 4)
                              if median_px and px_per_m else None),
        "metric_scale_px_per_m": px_per_m,
    }

    print(f"\n  GT cones: {summary['total_gt_cones']}   "
          f"Matched: {matched}")
    if mean_px is not None:
        print(f"  Mean error:   {mean_px:.2f} px"
              + (f"  ({mean_px/px_per_m:.4f} m)" if px_per_m else ""))
        print(f"  Median error: {median_px:.2f} px"
              + (f"  ({median_px/px_per_m:.4f} m)" if px_per_m else ""))

    # ------------------------------------------------------------------ save
    out_json = cfg.output_dir / "bev_evaluation.json"
    with open(out_json, "w") as fh:
        json.dump({"summary": summary, "per_cone": results}, fh, indent=2)
    print(f"  Saved report → {out_json}")

    out_viz = cfg.output_dir / "bev_error_map.png"
    cv2.imwrite(str(out_viz), viz)
    print(f"  Saved error map → {out_viz}")
