"""Step 0.2 — Point cloud outlier removal.

Two complementary filters are available and can be run individually or in
sequence:

Statistical Outlier Removal (SOR)
    For every point the mean Euclidean distance to its ``sor_k_neighbors``
    nearest neighbours is computed.  Points whose mean distance exceeds
    ``μ + sor_std_ratio · σ``  (global mean and standard deviation) are
    removed.  SOR works well for diffuse sensor noise that is roughly
    uniformly distributed around the object surface.

Radius Outlier Removal (ROR)
    Points that have fewer than ``ror_min_neighbors`` neighbours within a
    sphere of radius ``ror_radius`` metres are removed.  ROR complements SOR
    by pruning thin filaments and isolated micro-clusters that SOR may miss.

Set ``method: both`` to apply SOR first followed by ROR on the survivors.

Outputs (output_dir/)
---------------------
  denoised_pointcloud.ply   — filtered point cloud
  denoising_stats.json      — per-method removal statistics

Downstream auto-detection
-------------------------
Step 1 and any other PLY consumer in this pipeline prefer
``denoised_pointcloud.ply`` over ``aligned_pointcloud.ply`` when both are
present in the output directory.  See the note in Step 1.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from bev_pose_eval.config import Config
from bev_pose_eval.io.ply import load_ply, save_ply


# ---------------------------------------------------------------------------
# Core filters
# ---------------------------------------------------------------------------

def _sor(
    points: np.ndarray,
    k: int,
    std_ratio: float,
) -> np.ndarray:
    """Statistical Outlier Removal.

    Parameters
    ----------
    points    : (N, 3) float array
    k         : number of nearest neighbours to consider (excluding self)
    std_ratio : points further than  μ + std_ratio·σ  are removed

    Returns
    -------
    Boolean keep-mask of shape (N,).  True = keep, False = remove.
    """
    print(f"  SOR: k_neighbors={k}, std_ratio={std_ratio}", flush=True)
    n = len(points)
    if n <= k:
        print(f"  SOR: fewer points ({n}) than k ({k}) — skipping", file=sys.stderr)
        return np.ones(n, dtype=bool)

    tree = cKDTree(points)
    # Query k+1 because the result includes the point itself at distance 0
    dists, _ = tree.query(points, k=k + 1, workers=-1)
    mean_dists = dists[:, 1:].mean(axis=1)   # exclude self-distance (col 0)

    mu    = float(mean_dists.mean())
    sigma = float(mean_dists.std())
    threshold = mu + std_ratio * sigma

    mask      = mean_dists <= threshold
    n_removed = int((~mask).sum())
    print(f"  SOR: μ={mu:.4f} m  σ={sigma:.4f} m  threshold={threshold:.4f} m")
    print(f"  SOR: removed {n_removed:,} / {n:,} ({100 * n_removed / n:.2f} %)")
    return mask


def _ror(
    points: np.ndarray,
    radius: float,
    min_neighbors: int,
) -> np.ndarray:
    """Radius Outlier Removal.

    Parameters
    ----------
    points        : (N, 3) float array
    radius        : search sphere radius in metres
    min_neighbors : minimum number of *other* points required inside radius

    Returns
    -------
    Boolean keep-mask of shape (N,).  True = keep, False = remove.
    """
    print(f"  ROR: radius={radius} m, min_neighbors={min_neighbors}", flush=True)
    n = len(points)
    tree = cKDTree(points)
    # return_length avoids materialising full neighbour lists — much faster
    counts = tree.query_ball_point(points, radius, return_length=True, workers=-1)
    # counts includes the query point itself → subtract 1 to get neighbour count
    mask      = (np.asarray(counts, dtype=np.int32) - 1) >= min_neighbors
    n_removed = int((~mask).sum())
    print(f"  ROR: removed {n_removed:,} / {n:,} ({100 * n_removed / n:.2f} %)")
    return mask


# ---------------------------------------------------------------------------
# Color filter
# ---------------------------------------------------------------------------

def _color_filter(
    colors: np.ndarray,
    dark_max_value: int = 40,
    green_min_g: int = 60,
    green_dominance: float = 1.4,
) -> np.ndarray:
    """Remove black, very dark brown, and green-dominant points by colour.

    Parameters
    ----------
    colors          : (N, 3) uint8 BGR array
    dark_max_value  : points where max(B, G, R) < this are removed (black /
                      very dark brown).  Default 40.
    green_min_g     : absolute minimum green-channel value for the green test
                      (avoids flagging near-black points as green).  Default 60.
    green_dominance : green is considered dominant when
                      G > B * green_dominance AND G > R * green_dominance.
                      Default 1.4.

    Returns
    -------
    Boolean keep-mask of shape (N,).  True = keep, False = remove.
    """
    B = colors[:, 0].astype(np.int32)
    G = colors[:, 1].astype(np.int32)
    R = colors[:, 2].astype(np.int32)

    # Black / very dark brown: all channels below threshold
    dark_mask  = (np.maximum(np.maximum(B, G), R) < dark_max_value)

    # Green: green channel dominates both red and blue
    green_mask = (
        (G >= green_min_g)
        & (G > R * green_dominance)
        & (G > B * green_dominance)
    )

    remove = dark_mask | green_mask
    n = len(colors)
    n_dark  = int(dark_mask.sum())
    n_green = int(green_mask.sum())
    n_total = int(remove.sum())
    print(f"  Color filter: removed {n_dark:,} dark/black  +  {n_green:,} green"
          f"  =  {n_total:,} / {n:,} ({100 * n_total / n:.2f} %)")
    return ~remove


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def run_step02(cfg: Config) -> None:
    print("\n" + "=" * 60)
    print("Step 0.2 — Point Cloud Outlier Removal")
    print("=" * 60)

    # Prefer the aligned PLY produced by step 0.0 as input
    aligned_ply = cfg.output_dir / "aligned_pointcloud.ply"
    if aligned_ply.exists():
        ply_path = aligned_ply
        print(f"  Input (aligned): {ply_path}")
    else:
        ply_path = cfg.ply_path
        print(f"  Input (original): {ply_path}")

    s02   = cfg.s02
    method = s02.method.strip().lower()
    if method not in ("sor", "ror", "both"):
        raise ValueError(
            f"s02.method must be 'sor', 'ror', or 'both'; got '{s02.method}'"
        )

    print("Loading point cloud ...")
    pts, colors = load_ply(ply_path)
    n_original  = len(pts)
    print(f"  {n_original:,} points loaded")

    keep      = np.ones(n_original, dtype=bool)
    sor_stats: dict | None = None
    ror_stats: dict | None = None
    color_stats: dict | None = None

    # ------------------------------------------------------------------ ground guard
    # Points within `ground_z_margin` metres of the lowest z are protected:
    # they are excluded from filtering and always kept.
    ground_mask = np.zeros(n_original, dtype=bool)  # True => protected ground points
    if s02.ground_z_margin > 0.0:
        z_min = float(pts[:, 2].min())
        ground_mask = pts[:, 2] <= z_min + s02.ground_z_margin
        n_ground = int(ground_mask.sum())
        print(f"  Ground guard: z_min={z_min:.4f} m, margin={s02.ground_z_margin} m "
              f"=> protecting {n_ground:,} points ({100 * n_ground / n_original:.1f} %)")

    filter_indices = np.where(~ground_mask)[0]   # indices of points eligible for filtering
    pts_to_filter  = pts[filter_indices]

    # ------------------------------------------------------------------ Color filter
    # Applied first, to all points (no ground guard).
    if s02.color_filter_enabled:
        print("  Color filter: dark_max_value={}, green_min_g={}, green_dominance={}".format(
            s02.color_dark_max_value, s02.color_green_min_g, s02.color_green_dominance))
        cf_mask = _color_filter(
            colors,
            dark_max_value=s02.color_dark_max_value,
            green_min_g=s02.color_green_min_g,
            green_dominance=s02.color_green_dominance,
        )
        n_before = int(keep.sum())
        keep &= cf_mask
        n_after = int(keep.sum())
        n_removed_cf = n_before - n_after
        color_stats = {
            "dark_max_value":   s02.color_dark_max_value,
            "green_min_g":      s02.color_green_min_g,
            "green_dominance":  s02.color_green_dominance,
            "n_removed":        n_removed_cf,
        }
        # Narrow down the spatial-filter candidates to colour-clean non-ground points
        filter_indices = np.where(~ground_mask & keep)[0]
        pts_to_filter  = pts[filter_indices]

    # ------------------------------------------------------------------ SOR
    if method in ("sor", "both"):
        sor_mask  = _sor(pts_to_filter, k=s02.sor_k_neighbors, std_ratio=s02.sor_std_ratio)
        # Remap back to full index space
        remove_in_full = filter_indices[~sor_mask]
        n_before  = int(keep.sum())
        keep[remove_in_full] = False
        n_after   = int(keep.sum())
        sor_stats = {
            "k_neighbors": s02.sor_k_neighbors,
            "std_ratio":   s02.sor_std_ratio,
            "n_removed":   n_before - n_after,
        }

    # ------------------------------------------------------------------ ROR
    # Applied to whatever survived SOR (still excluding ground points);
    # remap the mask back to original index space.
    if method in ("ror", "both"):
        active_indices = np.where(keep & ~ground_mask)[0]
        active_pts     = pts[active_indices]
        ror_mask  = _ror(active_pts,
                         radius=s02.ror_radius,
                         min_neighbors=s02.ror_min_neighbors)
        n_before  = int(keep.sum())
        keep[active_indices[~ror_mask]] = False
        n_after   = int(keep.sum())
        ror_stats = {
            "radius_m":      s02.ror_radius,
            "min_neighbors": s02.ror_min_neighbors,
            "n_removed":     n_before - n_after,
        }

    n_kept          = int(keep.sum())
    n_removed_total = n_original - n_kept

    print(f"\n  Total removed : {n_removed_total:,} / {n_original:,} "
          f"({100 * n_removed_total / n_original:.2f} %)")
    print(f"  Remaining     : {n_kept:,} points")

    # Save denoised PLY
    denoised_out = cfg.output_dir / "denoised_pointcloud.ply"
    save_ply(denoised_out, pts[keep], colors[keep])
    print(f"  Saved → {denoised_out}")

    # Save statistics
    stats = {
        "input_ply":        str(ply_path),
        "method":           method,
        "n_original":       n_original,
        "n_kept":           n_kept,
        "n_removed":        n_removed_total,
        "fraction_removed": round(n_removed_total / n_original, 6),
        "color":            color_stats,
        "sor":              sor_stats,
        "ror":              ror_stats,
    }
    stats_path = cfg.output_dir / "denoising_stats.json"
    with open(stats_path, "w") as f:
        json.dump(stats, f, indent=2)
    print(f"  Stats  → {stats_path}")
