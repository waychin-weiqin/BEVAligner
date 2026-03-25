"""Step 2 — Camera pose evaluation and PnP-based refinement.

Loads 3D-2D cone correspondences from step 1 and:
  - Reports per-camera reprojection errors for the current poses
  - Refines each camera's pose using cv2.solvePnP (multiple methods, best kept)
  - Saves refined poses to refined_poses.txt and a JSON report

Outputs
-------
  output_dir/refined_poses.txt     — refined poses in camID_to_imagename format
  output_dir/pose_evaluation.json  — before/after reprojection error statistics
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from bev_pose_eval.config import Config
from bev_pose_eval.core.camera import (
    make_K, make_dist, pose_from_dict, reprojection_errors,
    quat_to_R, R_to_quat, is_nearly_coplanar,
)


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def evaluate_poses(
    correspondences: List[dict],
    poses: Dict,
    intrinsics: Dict,
) -> Dict[int, dict]:
    """Compute per-camera reprojection error statistics.

    Returns dict of cam_id → {mean, median, max, std, errors, pts_3d, pts_2d}.
    """
    results: Dict[int, dict] = {}

    for cam_id, pose in sorted(poses.items()):
        pts_3d, pts_2d = _collect_points(correspondences, cam_id)
        if len(pts_3d) == 0:
            continue

        intr = intrinsics.get(cam_id)
        if intr is None:
            print(f"  WARNING: No intrinsics for camera {cam_id}", file=sys.stderr)
            continue

        K = make_K(intr)
        dist = make_dist(intr)
        R, t = pose_from_dict(pose)

        errors, projected = reprojection_errors(pts_3d, pts_2d, K, dist, R, t)

        results[cam_id] = {
            "mean": float(np.mean(errors)),
            "median": float(np.median(errors)),
            "max": float(np.max(errors)),
            "std": float(np.std(errors)),
            "errors": errors.tolist(),
            "pts_3d": pts_3d,
            "pts_2d": pts_2d,
        }

    return results


# ---------------------------------------------------------------------------
# Refinement
# ---------------------------------------------------------------------------

def refine_poses(
    correspondences: List[dict],
    poses: Dict,
    intrinsics: Dict,
    min_correspondences: int = 4,
    use_initial_guess: bool = True,
) -> Tuple[Dict, Dict[int, dict]]:
    """Refine camera poses via PnP.

    Returns (refined_poses_dict, results_dict) where results contains
    per-camera statistics equivalent to evaluate_poses().
    """
    refined_poses: Dict = {}
    refined_results: Dict[int, dict] = {}

    _pnp_methods = [
        ("ITERATIVE", cv2.SOLVEPNP_ITERATIVE),
        ("EPNP",      cv2.SOLVEPNP_EPNP),
        ("SQPNP",     cv2.SOLVEPNP_SQPNP),
    ]

    for cam_id, pose in sorted(poses.items()):
        pts_3d, pts_2d = _collect_points(correspondences, cam_id)
        n = len(pts_3d)

        intr = intrinsics.get(cam_id)
        if intr is None:
            continue

        K = make_K(intr)
        dist = make_dist(intr)
        R_init, t_init = pose_from_dict(pose)

        if n < min_correspondences:
            print(f"  Camera {cam_id}: SKIP — {n} correspondences "
                  f"(need ≥ {min_correspondences})")
            continue

        if n < 6:
            print(f"  Camera {cam_id}: WARNING — only {n} correspondences; "
                  "PnP result may be unreliable (≥6 recommended)")

        if is_nearly_coplanar(pts_3d):
            print(f"  Camera {cam_id}: WARNING — cones appear nearly coplanar, "
                  "using IPPE for planar target")
            _pnp_methods = [("IPPE", cv2.SOLVEPNP_IPPE)] + _pnp_methods

        R_ref, t_ref, method = _best_pnp(
            pts_3d, pts_2d, K, dist, R_init, t_init,
            use_initial_guess=use_initial_guess,
            methods=_pnp_methods,
        )

        if R_ref is None:
            print(f"  Camera {cam_id}: PnP FAILED — keeping original pose")
            continue

        errors, _ = reprojection_errors(pts_3d, pts_2d, K, dist, R_ref, t_ref)

        refined_results[cam_id] = {
            "mean":   float(np.mean(errors)),
            "median": float(np.median(errors)),
            "max":    float(np.max(errors)),
            "std":    float(np.std(errors)),
            "errors": errors.tolist(),
            "method": method,
            "pts_3d": pts_3d,
            "pts_2d": pts_2d,
        }

        qw, qx, qy, qz = R_to_quat(R_ref)
        refined_poses[cam_id] = {
            "name": pose["name"],
            "qw": qw, "qx": qx, "qy": qy, "qz": qz,
            "tx": float(t_ref[0]), "ty": float(t_ref[1]), "tz": float(t_ref[2]),
        }

    return refined_poses, refined_results


# ---------------------------------------------------------------------------
# Output writers
# ---------------------------------------------------------------------------

def save_refined_poses(refined_poses: Dict, path: Path) -> None:
    """Write refined poses in camID_to_imagename.txt format."""
    with open(path, "w") as f:
        f.write("# CAMERA_ID  image_name  qw qx qy qz  tx ty tz\n")
        for cam_id, pose in sorted(refined_poses.items()):
            f.write(
                f"{cam_id}  {pose['name']}  "
                f"{pose['qw']:.10f} {pose['qx']:.10f} "
                f"{pose['qy']:.10f} {pose['qz']:.10f}  "
                f"{pose['tx']:.10f} {pose['ty']:.10f} {pose['tz']:.10f}\n"
            )
    print(f"  Saved: {path}")


def save_evaluation_report(
    original: Dict[int, dict],
    refined: Dict[int, dict],
    path: Path,
) -> None:
    """Save a JSON report comparing before/after errors."""
    def _serialise(d: Dict[int, dict]) -> dict:
        return {
            str(k): {kk: vv for kk, vv in v.items()
                     if kk not in ("pts_3d", "pts_2d")}
            for k, v in d.items()
        }

    report = {
        "original": _serialise(original),
        "refined":  _serialise(refined),
        "summary": _build_summary(original, refined),
    }
    with open(path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"  Saved: {path}")


def print_comparison(original: Dict[int, dict], refined: Dict[int, dict]) -> None:
    """Print a before/after comparison table."""
    print(f"\n{'Camera':<12} {'Orig mean':>10} {'Ref mean':>10} {'Delta':>10}")
    print("-" * 45)
    all_o, all_r = [], []
    for cam_id in sorted(original):
        o = original[cam_id]["mean"]
        all_o.append(o)
        if cam_id in refined:
            r = refined[cam_id]["mean"]
            all_r.append(r)
            delta = o - r
            pct = delta / o * 100 if o > 0 else 0
            print(f"{cam_id:<12} {o:>10.2f} {r:>10.2f} {delta:>+8.2f} ({pct:+.1f}%)")
        else:
            print(f"{cam_id:<12} {o:>10.2f} {'—':>10} {'—':>10}")
    print("-" * 45)
    if all_r:
        print(f"{'OVERALL':<12} {np.mean(all_o):>10.2f} {np.mean(all_r):>10.2f} "
              f"{(np.mean(all_o) - np.mean(all_r)):>+8.2f}")


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _collect_points(correspondences: List[dict], cam_id: int
                    ) -> Tuple[np.ndarray, np.ndarray]:
    pts_3d, pts_2d = [], []
    for cone in correspondences:
        obs = cone.get("observations", {})
        if str(cam_id) in obs:
            pts_3d.append(cone["coords_3d"])
            pts_2d.append(obs[str(cam_id)])
    if not pts_3d:
        return np.zeros((0, 3)), np.zeros((0, 2))
    return np.array(pts_3d, dtype=np.float64), np.array(pts_2d, dtype=np.float64)


def _best_pnp(
    pts_3d, pts_2d, K, dist, R_init, t_init,
    use_initial_guess, methods,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], str]:
    rvec_init, _ = cv2.Rodrigues(R_init)
    tvec_init = t_init.reshape(3, 1)

    best_R, best_t, best_err, best_name = None, None, np.inf, "FAILED"

    for name, flag in methods:
        try:
            if use_initial_guess and flag == cv2.SOLVEPNP_ITERATIVE:
                ok, rvec, tvec = cv2.solvePnP(
                    pts_3d, pts_2d, K, dist,
                    rvec=rvec_init.copy(), tvec=tvec_init.copy(),
                    useExtrinsicGuess=True, flags=flag,
                )
            else:
                ok, rvec, tvec = cv2.solvePnP(pts_3d, pts_2d, K, dist, flags=flag)

            if not ok:
                continue

            R, _ = cv2.Rodrigues(rvec)
            t = tvec.flatten()
            errs, _ = reprojection_errors(pts_3d, pts_2d, K, dist, R, t)
            mean_err = float(np.mean(errs))

            if mean_err < best_err:
                best_err, best_R, best_t, best_name = mean_err, R, t, name

        except Exception:
            continue

    return best_R, best_t, best_name


def _build_summary(original: Dict[int, dict], refined: Dict[int, dict]) -> dict:
    all_o = [e for v in original.values() for e in v["errors"]]
    all_r = [e for v in refined.values()  for e in v["errors"]]
    return {
        "original_mean_px":  float(np.mean(all_o)) if all_o else None,
        "refined_mean_px":   float(np.mean(all_r)) if all_r else None,
        "cameras_refined":   len(refined),
        "cameras_original":  len(original),
    }


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def run_step2(cfg: Config) -> None:
    from bev_pose_eval.io.colmap import read_poses_txt, build_intrinsics

    print("\n" + "=" * 60)
    print("Step 2 — Pose Evaluation & PnP Refinement")
    print("=" * 60)

    corr_file = cfg.output_dir / "correspondences.json"
    if not corr_file.exists():
        print(f"ERROR: {corr_file} not found — run step 1 first.")
        sys.exit(1)

    with open(corr_file) as f:
        data = json.load(f)
    correspondences = data["cones"]
    image_space = data.get("image_space", "raw")
    print(f"  {len(correspondences)} correspondences loaded (image_space={image_space})")

    # Prefer aligned poses when step 0.0 has been run
    aligned_poses_path = cfg.output_dir / "aligned_poses.txt"
    poses_path = aligned_poses_path if aligned_poses_path.exists() else cfg.poses_file
    if aligned_poses_path.exists():
        print(f"  Using aligned poses: {poses_path}")

    poses = read_poses_txt(poses_path)
    intrinsics = build_intrinsics(
        colmap_cameras_path=cfg.colmap_cameras,
        manual_table=cfg.camera_intrinsics,
        poses=poses,
    )

    # If step 1 was run with undistorted images, the stored 2D observations are
    # in undistorted pixel space.  Patch intrinsics to use K_cropped + zero
    # distortion so that solvePnP operates in the same coordinate system.
    undist_json_path = cfg.output_dir / "undistorted_cameras.json"
    if image_space == "undistorted" and not undist_json_path.exists():
        print(
            f"ERROR: correspondences.json records image_space='undistorted' but "
            f"{undist_json_path} is missing.\n"
            "       Run step 0.1 (bev-step0-1) first so that K_cropped metadata is "
            "available, then re-run step 1 to regenerate correspondences."
        )
        sys.exit(1)
    if image_space == "undistorted" and undist_json_path.exists():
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
        print("  Using K_cropped + zero distortion (observations from undistorted images)")

    print("\nPhase 1 — evaluating original poses ...")
    original = evaluate_poses(correspondences, poses, intrinsics)
    for cam_id, res in sorted(original.items()):
        print(f"  Camera {cam_id:>4}: mean={res['mean']:.2f} px  "
              f"max={res['max']:.2f} px  n={len(res['errors'])}")

    print("\nPhase 2 — refining poses via PnP ...")
    refined_poses, refined_results = refine_poses(
        correspondences, poses, intrinsics,
        min_correspondences=cfg.s2.min_correspondences,
        use_initial_guess=cfg.s2.use_initial_guess,
    )

    print_comparison(original, refined_results)

    out_poses = cfg.output_dir / "refined_poses.txt"
    out_report = cfg.output_dir / "pose_evaluation.json"

    save_refined_poses(refined_poses, out_poses)
    save_evaluation_report(original, refined_results, out_report)

    print(f"\n  Refined {len(refined_poses)} cameras.")
