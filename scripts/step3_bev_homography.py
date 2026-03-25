"""Step 3 — Calibrate drone BEV → point cloud ortho BEV homography."""

import argparse
from pathlib import Path

from bev_pose_eval.config import load_config
from bev_pose_eval.steps.s3_bev_homography import run_step3


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True, help="Path to YAML config file")
    args = p.parse_args()
    run_step3(load_config(Path(args.config)))


if __name__ == "__main__":
    main()
