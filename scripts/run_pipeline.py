"""Run the full bev_pose_eval pipeline sequentially.

Checks for existing outputs before each step and prompts (or auto-skips)
when outputs already exist.

Usage
-----
    bev-pipeline --config config.yaml
    bev-pipeline --config config.yaml --steps 3 4 5
    bev-pipeline --config config.yaml --force
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List


# Sentinel output files that indicate a step has completed
STEP_OUTPUTS = {
    "0.0": "aligned_pointcloud.ply",
    "0.1": "undistorted_cameras.json",
    "0.2": "denoised_pointcloud.ply",
    "1":   "correspondences.json",
    "2":   "refined_poses.txt",
    "3":   "bev_transform.json",
    "4":   "projected_cones.json",
    "4b":  "clicked_cone_tips.json",
    "5":   "bev_evaluation.json",
}

STEP_DESCRIPTIONS = {
    "0.0": "Align point cloud and poses to ground plane",
    "0.1": "Undistort camera images",
    "0.2": "Remove outliers from the point cloud (SOR/ROR)",
    "1":   "Select 3D–2D cone correspondences",
    "2":   "Evaluate & refine camera poses (PnP)",
    "3":   "Calibrate drone BEV homography",
    "4":   "Project cones onto aligned BEV",
    "4b":  "Click image→BEV correspondences and project cone tips",
    "5":   "Evaluate BEV errors against ground truth",
}

# Canonical execution ordering for step identifiers
_STEP_ORDER = ["0.0", "0.1", "0.2", "1", "2", "3", "4", "4b", "5"]


def _step_done(output_dir: Path, step: str) -> bool:
    sentinel = STEP_OUTPUTS.get(step)
    if sentinel is None:
        return False
    return (output_dir / sentinel).exists()


def _ask_rerun(step: str) -> bool:
    try:
        ans = input(f"  Step {step} output exists.  Re-run? [y/N]: ").strip().lower()
        return ans in ("y", "yes")
    except (EOFError, KeyboardInterrupt):
        return False


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True,
                        help="Path to YAML config file")
    parser.add_argument(
        "--steps", nargs="+", type=str,
        default=["1", "2", "3", "4", "5"],
        help="Steps to run, e.g. 0.0 0.1 1 2 3 4 4b 5 (default: 1 2 3 4 5)",
    )
    parser.add_argument("--force", action="store_true",
                        help="Re-run all steps even if outputs exist")
    args = parser.parse_args()

    from bev_pose_eval.config import load_config
    cfg = load_config(Path(args.config))

    # Deduplicate and sort steps in canonical pipeline order
    requested = set(args.steps)
    unknown = requested - set(_STEP_ORDER)
    if unknown:
        parser.error(f"Unknown step(s): {', '.join(sorted(unknown))}  "
                     f"Valid steps: {' '.join(_STEP_ORDER)}")
    steps: List[str] = [s for s in _STEP_ORDER if s in requested]

    print("\n" + "=" * 60)
    print("bev_pose_eval pipeline")
    print("=" * 60)
    print(f"Config : {args.config}")
    print(f"Output : {cfg.output_dir}")
    print(f"Steps  : {' '.join(steps)}")
    print("=" * 60 + "\n")

    for step in steps:
        desc = STEP_DESCRIPTIONS.get(step, f"Step {step}")
        print(f"\n{'─'*60}")
        print(f"Step {step}: {desc}")
        print(f"{'─'*60}")

        if _step_done(cfg.output_dir, step) and not args.force:
            if not _ask_rerun(step):
                print(f"  Skipped (output exists)")
                continue

        if step == "0.0":
            from bev_pose_eval.steps.s00_align_frame import run_step00
            run_step00(cfg)
        elif step == "0.1":
            from bev_pose_eval.steps.s01_undistort import run_step01
            run_step01(cfg)
        elif step == "0.2":
            from bev_pose_eval.steps.s02_denoise import run_step02
            run_step02(cfg)
        elif step == "1":
            from bev_pose_eval.steps.s1_correspondences import run_step1
            run_step1(cfg)
        elif step == "2":
            from bev_pose_eval.steps.s2_pnp_refine import run_step2
            run_step2(cfg)
        elif step == "3":
            from bev_pose_eval.steps.s3_bev_homography import run_step3
            run_step3(cfg)
        elif step == "4":
            from bev_pose_eval.steps.s4_project_bev import run_step4
            run_step4(cfg)
        elif step == "4b":
            from bev_pose_eval.steps.s4b_click_cones import run_step4b
            run_step4b(cfg)
        elif step == "5":
            from bev_pose_eval.steps.s5_bev_eval import run_step5
            run_step5(cfg)

    print("\n" + "=" * 60)
    print("Pipeline complete")
    print("=" * 60)


if __name__ == "__main__":
    main()
