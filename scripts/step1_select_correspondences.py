"""Step 1 — Select cone correspondences between 3D point cloud and images."""

import argparse
from pathlib import Path

from bev_pose_eval.config import load_config
from bev_pose_eval.steps.s1_correspondences import run_step1


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True, help="Path to YAML config file")
    args = p.parse_args()
    run_step1(load_config(Path(args.config)))


if __name__ == "__main__":
    main()
