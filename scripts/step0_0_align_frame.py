"""CLI shim for Step 0.0: Ground-plane frame alignment."""

from pathlib import Path

from bev_pose_eval.config import config_arg_parser, load_config
from bev_pose_eval.steps.s00_align_frame import run_step00


def main() -> None:
    args = config_arg_parser("Step 0.0: align point cloud and poses to ground plane").parse_args()
    cfg = load_config(Path(args.config))
    run_step00(cfg)


if __name__ == "__main__":
    main()
