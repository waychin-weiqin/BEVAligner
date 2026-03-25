"""CLI shim for Step 0.1: Image undistortion."""

from pathlib import Path

from bev_pose_eval.config import config_arg_parser, load_config
from bev_pose_eval.steps.s01_undistort import run_step01


def main() -> None:
    args = config_arg_parser("Step 0.1: undistort camera images using calibrated intrinsics").parse_args()
    cfg = load_config(Path(args.config))
    run_step01(cfg)


if __name__ == "__main__":
    main()
