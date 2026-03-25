"""Step 5 — Evaluate cone position errors in BEV against ground truth."""

import argparse
from pathlib import Path

from bev_pose_eval.config import load_config
from bev_pose_eval.steps.s5_bev_eval import run_step5


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True, help="Path to YAML config file")
    args = p.parse_args()
    run_step5(load_config(Path(args.config)))


if __name__ == "__main__":
    main()
