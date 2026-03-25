"""PLY file loader.

Supports binary_little_endian and ASCII PLY files.  Property names and order
are discovered dynamically from the header — no assumption about field layout.
x, y, z and RGB (red/green/blue or r/g/b) properties are extracted; all other
properties are ignored.  NaN / Inf values are filtered out automatically.
"""

from __future__ import annotations

import struct
import sys
from pathlib import Path
from typing import Optional, Tuple

import numpy as np


def load_ply(
    ply_path: str | Path,
    downsample_factor: int = 1,
) -> Tuple[np.ndarray, np.ndarray]:
    """Load a PLY point cloud.

    Parameters
    ----------
    ply_path:
        Path to a binary-little-endian or ASCII PLY file.
    downsample_factor:
        Keep every Nth point (1 = all points).

    Returns
    -------
    points : ndarray, shape (N, 3), float64 — x, y, z coordinates.
    colors : ndarray, shape (N, 3), uint8  — BGR colours (for OpenCV).
    """
    ply_path = Path(ply_path)
    with open(ply_path, "rb") as f:
        header, data_start, props, num_vertices, fmt = _parse_header(f)
        if fmt == "ascii":
            points, colors = _read_ascii(f, props, num_vertices)
        else:
            points, colors = _read_binary(f, props, num_vertices)

    if downsample_factor > 1:
        points = points[::downsample_factor]
        colors = colors[::downsample_factor]
        print(f"  PLY: downsampled to {len(points):,} points "
              f"(factor {downsample_factor})", file=sys.stderr)

    # Filter NaN / Inf
    valid = np.isfinite(points).all(axis=1)
    if not valid.all():
        n_bad = (~valid).sum()
        print(f"  PLY: filtered {n_bad} non-finite points", file=sys.stderr)
        points = points[valid]
        colors = colors[valid]

    return points, colors


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

_SCALAR_FMT = {
    "char": "b", "uchar": "B",
    "short": "h", "ushort": "H",
    "int": "i", "uint": "I",
    "float": "f", "double": "d",
    "int8": "b", "uint8": "B",
    "int16": "h", "uint16": "H",
    "int32": "i", "uint32": "I",
    "float32": "f", "float64": "d",
}

_SCALAR_BYTES = {fmt: struct.calcsize(fmt) for fmt in set(_SCALAR_FMT.values())}

_RGB_NAMES = {
    "red": 0, "green": 1, "blue": 2,
    "r": 0, "g": 1, "b": 2,
    "diffuse_red": 0, "diffuse_green": 1, "diffuse_blue": 2,
}


def _parse_header(f):
    """Read PLY header and return (header_str, byte_offset, props, n_verts, fmt)."""
    header_lines = []
    while True:
        line = f.readline().decode("ascii", errors="replace").strip()
        header_lines.append(line)
        if line == "end_header":
            break

    fmt = "ascii"
    for line in header_lines:
        if "binary_little_endian" in line:
            fmt = "binary_little_endian"
        elif "binary_big_endian" in line:
            fmt = "binary_big_endian"

    num_vertices = 0
    in_vertex = False
    props = []  # list of (name, type_char, n_bytes)
    for line in header_lines:
        parts = line.split()
        if parts[:2] == ["element", "vertex"]:
            num_vertices = int(parts[2])
            in_vertex = True
        elif parts[0] == "element" and parts[1] != "vertex":
            in_vertex = False
        elif in_vertex and parts[0] == "property" and len(parts) == 3:
            ptype, pname = parts[1], parts[2]
            if ptype in _SCALAR_FMT:
                tc = _SCALAR_FMT[ptype]
                props.append((pname, tc, struct.calcsize(tc)))

    return header_lines, None, props, num_vertices, fmt


def _prop_indices(props):
    """Return indices for x, y, z and r, g, b within the props list."""
    pnames = [p[0] for p in props]
    xyz = []
    for axis in ("x", "y", "z"):
        if axis not in pnames:
            raise ValueError(f"PLY is missing required property '{axis}'")
        xyz.append(pnames.index(axis))

    rgb = [None, None, None]  # r, g, b channel indices (may remain None)
    for name, ch in _RGB_NAMES.items():
        if name in pnames and rgb[ch] is None:
            rgb[ch] = pnames.index(name)

    return xyz, rgb


def _read_binary(f, props, num_vertices):
    """Read binary_little_endian vertex data."""
    # Build a numpy dtype from props
    dtype_list = []
    for name, tc, _ in props:
        np_type = np.dtype("<" + tc)
        dtype_list.append((name, np_type))

    dtype = np.dtype(dtype_list)
    data = np.frombuffer(f.read(dtype.itemsize * num_vertices), dtype=dtype)

    xyz_idx, rgb_idx = _prop_indices(props)

    pnames = [p[0] for p in props]
    x = data[pnames[xyz_idx[0]]].astype(np.float64)
    y = data[pnames[xyz_idx[1]]].astype(np.float64)
    z = data[pnames[xyz_idx[2]]].astype(np.float64)
    points = np.column_stack([x, y, z])

    # Build BGR color array
    colors = np.full((num_vertices, 3), 128, dtype=np.uint8)
    ch_map = {0: 2, 1: 1, 2: 0}  # RGB index → BGR index
    for rgb_ch, prop_idx in enumerate(rgb_idx):
        if prop_idx is not None:
            raw = data[pnames[prop_idx]]
            # Normalize to uint8 if float
            if raw.dtype.kind == "f":
                raw = (raw * 255).clip(0, 255).astype(np.uint8)
            else:
                raw = raw.astype(np.uint8)
            colors[:, ch_map[rgb_ch]] = raw

    return points, colors


def _read_ascii(f, props, num_vertices):
    """Read ASCII vertex data (slow — only used as fallback)."""
    xyz_idx, rgb_idx = _prop_indices(props)
    pnames = [p[0] for p in props]
    n_props = len(props)

    pts = np.empty((num_vertices, 3), dtype=np.float64)
    cols = np.full((num_vertices, 3), 128, dtype=np.uint8)
    ch_map = {0: 2, 1: 1, 2: 0}

    for i in range(num_vertices):
        vals = list(map(float, f.readline().split()))
        pts[i] = [vals[xyz_idx[0]], vals[xyz_idx[1]], vals[xyz_idx[2]]]
        for rgb_ch, prop_idx in enumerate(rgb_idx):
            if prop_idx is not None:
                v = vals[prop_idx]
                if v <= 1.0:
                    v *= 255
                cols[i, ch_map[rgb_ch]] = int(v)

    return pts, cols


# ---------------------------------------------------------------------------
# Writer
# ---------------------------------------------------------------------------

def save_ply(path: str | Path, points: np.ndarray,
             colors: Optional[np.ndarray] = None) -> None:
    """Write a point cloud to a binary-little-endian PLY file.

    Parameters
    ----------
    path:
        Output path (will be created or overwritten).
    points:
        (N, 3) float array — x, y, z coordinates.
    colors:
        (N, 3) uint8 array in **BGR** order (as returned by :func:`load_ply`).
        If ``None``, a neutral grey (128, 128, 128) is used.
    """
    path = Path(path)
    points = np.asarray(points, dtype=np.float32)
    n = len(points)

    if colors is not None:
        colors_u8 = np.asarray(colors, dtype=np.uint8)
        # load_ply stores BGR; PLY convention is RGB — swap B and R
        r = colors_u8[:, 2]
        g = colors_u8[:, 1]
        b = colors_u8[:, 0]
    else:
        r = np.full(n, 128, dtype=np.uint8)
        g = np.full(n, 128, dtype=np.uint8)
        b = np.full(n, 128, dtype=np.uint8)

    # Build binary payload: x(f32) y(f32) z(f32) r(u8) g(u8) b(u8)
    dtype = np.dtype([
        ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
        ("red", "u1"), ("green", "u1"), ("blue", "u1"),
    ])
    data = np.empty(n, dtype=dtype)
    data["x"] = points[:, 0]
    data["y"] = points[:, 1]
    data["z"] = points[:, 2]
    data["red"] = r
    data["green"] = g
    data["blue"] = b

    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {n}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property uchar red\n"
        "property uchar green\n"
        "property uchar blue\n"
        "end_header\n"
    )

    with open(path, "wb") as f:
        f.write(header.encode("ascii"))
        f.write(data.tobytes())
