"""CLI entry point for Step 4b — image-to-BEV homography + click cones."""

import argparse
from pathlib import Path

from bev_pose_eval.config import load_config, config_arg_parser
from bev_pose_eval.steps.s4b_click_cones import run_step4b


def main() -> None:
    parser = config_arg_parser(
        "Step 4b: compute image→BEV homographies and project clicked cone tips"
    )
    args = parser.parse_args()
    run_step4b(load_config(Path(args.config)))


if __name__ == "__main__":
    main()
