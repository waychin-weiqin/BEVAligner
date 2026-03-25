"""Configuration loading and validation."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional

import yaml


@dataclass
class S1Config:
    ply_downsample: int = 1
    projection_scale: float = 0.5
    cone_color_filter: bool = False
    cone_hsv_hue_range: list = field(default_factory=lambda: [0, 25])
    cone_hsv_sat_min: int = 130
    cone_hsv_val_min: int = 100


@dataclass
class S2Config:
    min_correspondences: int = 4
    use_initial_guess: bool = True


@dataclass
class S3Config:
    bev_scale: int = 200
    bev_padding: float = 0.5
    rotate_ccw_90: bool = True


@dataclass
class S4Config:
    marker_radius: int = 12
    marker_thickness: int = 2


@dataclass
class S4bConfig:
    display_scale: float = 0.5
    marker_radius: int = 8
    marker_thickness: int = -1  # filled circles


@dataclass
class S00Config:
    """Step 0.0: ground-plane alignment."""
    ransac_distance_threshold: float = 0.05  # point-to-plane distance (metres)
    ransac_iterations: int = 2000
    min_ground_inliers: int = 500
    ply_downsample: int = 4  # subsample factor for RANSAC only; full cloud is aligned


@dataclass
class S01Config:
    """Step 0.1: image undistortion."""
    alpha: float = 0.0  # 0 = crop to valid pixels, 1 = keep all (black borders)


@dataclass
class S02Config:
    """Step 0.2: point cloud outlier removal."""
    method: str = "sor"           # "sor" | "ror" | "both"
    sor_k_neighbors: int = 20
    sor_std_ratio: float = 2.0
    ror_radius: float = 0.05      # metres
    ror_min_neighbors: int = 5
    ground_z_margin: float = 0.0  # metres above z_min to protect from filtering (0 = disabled)
    # Colour-based removal (applied to all points, no ground guard)
    color_filter_enabled: bool = True
    color_dark_max_value: int = 40      # remove points where max(R,G,B) < this (black / dark brown)
    color_green_min_g: int = 60         # minimum green-channel value to trigger the green test
    color_green_dominance: float = 1.4  # G must exceed R*ratio and B*ratio to be called green


@dataclass
class S5Config:
    cone_match_radius_m: float = 0.5


@dataclass
class Config:
    # Required paths
    ply_path: Path
    images_dir: Path
    poses_file: Path
    output_dir: Path

    # Optional inputs
    colmap_cameras: Optional[Path] = None
    camera_intrinsics: Optional[Dict] = None
    drone_bev_path: Optional[Path] = None
    gt_positions_path: Optional[Path] = None
    metric_scale_px_per_m: Optional[float] = None

    # Per-step settings
    s00: S00Config = field(default_factory=S00Config)
    s01: S01Config = field(default_factory=S01Config)
    s02: S02Config = field(default_factory=S02Config)
    s1: S1Config = field(default_factory=S1Config)
    s2: S2Config = field(default_factory=S2Config)
    s3: S3Config = field(default_factory=S3Config)
    s4: S4Config = field(default_factory=S4Config)
    s4b: S4bConfig = field(default_factory=S4bConfig)
    s5: S5Config = field(default_factory=S5Config)


def load_config(path: str | Path) -> Config:
    """Load and validate a YAML config file, returning a Config dataclass."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    with open(path) as f:
        raw = yaml.safe_load(f) or {}

    # Required fields
    missing = [k for k in ("ply_path", "images_dir", "poses_file", "output_dir")
               if k not in raw]
    if missing:
        raise ValueError(f"Config is missing required fields: {missing}")

    cfg = Config(
        ply_path=Path(raw["ply_path"]),
        images_dir=Path(raw["images_dir"]),
        poses_file=Path(raw["poses_file"]),
        output_dir=Path(raw["output_dir"]),
    )

    # Optional paths
    for attr in ("colmap_cameras", "drone_bev_path", "gt_positions_path"):
        if raw.get(attr):
            setattr(cfg, attr, Path(raw[attr]))

    if raw.get("camera_intrinsics"):
        cfg.camera_intrinsics = {int(k): v for k, v in raw["camera_intrinsics"].items()}

    if raw.get("metric_scale_px_per_m") is not None:
        cfg.metric_scale_px_per_m = float(raw["metric_scale_px_per_m"])

    # Per-step settings
    def _merge(cls, raw_dict):
        defaults = cls()
        for k, v in (raw_dict or {}).items():
            if hasattr(defaults, k):
                setattr(defaults, k, v)
        return defaults

    cfg.s00 = _merge(S00Config, raw.get("s00"))
    cfg.s01 = _merge(S01Config, raw.get("s01"))
    cfg.s1 = _merge(S1Config, raw.get("s1"))
    cfg.s2 = _merge(S2Config, raw.get("s2"))
    cfg.s3 = _merge(S3Config, raw.get("s3"))
    cfg.s4 = _merge(S4Config, raw.get("s4"))
    cfg.s02 = _merge(S02Config, raw.get("s02"))
    cfg.s4b = _merge(S4bConfig, raw.get("s4b"))
    cfg.s5 = _merge(S5Config, raw.get("s5"))

    # Validate existence of required input files
    for label, p in [("ply_path", cfg.ply_path),
                     ("images_dir", cfg.images_dir),
                     ("poses_file", cfg.poses_file)]:
        if not p.exists():
            raise FileNotFoundError(f"{label} not found: {p}")

    if cfg.colmap_cameras and not cfg.colmap_cameras.exists():
        raise FileNotFoundError(f"colmap_cameras not found: {cfg.colmap_cameras}")

    if cfg.colmap_cameras is None and cfg.camera_intrinsics is None:
        raise ValueError(
            "No camera intrinsics source: set either 'colmap_cameras' or "
            "'camera_intrinsics' in config.yaml"
        )

    cfg.output_dir.mkdir(parents=True, exist_ok=True)

    return cfg


def config_arg_parser(description: str) -> argparse.ArgumentParser:
    """Return an argument parser with a single --config argument."""
    p = argparse.ArgumentParser(description=description)
    p.add_argument(
        "--config", default="config.yaml",
        help="Path to config.yaml (default: config.yaml in current directory)"
    )
    return p
