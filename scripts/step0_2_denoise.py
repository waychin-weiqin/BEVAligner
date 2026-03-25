"""CLI shim for Step 0.2: Point cloud outlier removal."""

from pathlib import Path

from bev_pose_eval.config import config_arg_parser, load_config
from bev_pose_eval.steps.s02_denoise import run_step02


def main() -> None:
    args = config_arg_parser(
        "Step 0.2: remove outlier points from the point cloud (SOR / ROR)"
    ).parse_args()
    cfg = load_config(Path(args.config))
    run_step02(cfg)


if __name__ == "__main__":
    main()
