"""Step 4 — Project cone positions onto the aligned BEV image."""

import argparse
from pathlib import Path

from bev_pose_eval.config import load_config
from bev_pose_eval.steps.s4_project_bev import run_step4


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True, help="Path to YAML config file")
    args = p.parse_args()
    run_step4(load_config(Path(args.config)))


if __name__ == "__main__":
    main()
