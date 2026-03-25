"""Step 2 — Evaluate and refine camera poses via PnP."""

import argparse
from pathlib import Path

from bev_pose_eval.config import load_config
from bev_pose_eval.steps.s2_pnp_refine import run_step2


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True, help="Path to YAML config file")
    args = p.parse_args()
    run_step2(load_config(Path(args.config)))


if __name__ == "__main__":
    main()
