#!/usr/bin/env python3
"""
Visualize colored point cloud with camera frustums.
Self-contained script using Open3D - no additional files required.

Usage
-----
    bev-viz --config config.yaml
    bev-viz --config config.yaml --frustum-scale 0.5

    # Without a config file (all paths explicit):
    bev-viz --ply outputs/aligned_pointcloud.ply \\
            --poses outputs/refined_poses.txt \\
            --cameras assets/sparse/cameras.txt

Pose priority (same as all other pipeline steps):
    refined_poses.txt  >  aligned_poses.txt  >  config poses_file
"""

import argparse
import sys
import numpy as np
from pathlib import Path


def quaternion_to_rotation_matrix(qw, qx, qy, qz):
    """Convert quaternion (w, x, y, z) to 3x3 rotation matrix."""
    # Normalize quaternion
    norm = np.sqrt(qw*qw + qx*qx + qy*qy + qz*qz)
    qw, qx, qy, qz = qw/norm, qx/norm, qy/norm, qz/norm
    
    R = np.array([
        [1 - 2*(qy*qy + qz*qz), 2*(qx*qy - qz*qw), 2*(qx*qz + qy*qw)],
        [2*(qx*qy + qz*qw), 1 - 2*(qx*qx + qz*qz), 2*(qy*qz - qx*qw)],
        [2*(qx*qz - qy*qw), 2*(qy*qz + qx*qw), 1 - 2*(qx*qx + qy*qy)]
    ])
    return R


def parse_camera_intrinsics(cameras_file, camera_ids):
    """
    Parse camera intrinsics from COLMAP cameras.txt file.
    Returns dict: camera_id -> (width, height, fx, fy, cx, cy)
    """
    intrinsics = {}
    with open(cameras_file, 'r') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            parts = line.split()
            cam_id = int(parts[0])
            if cam_id in camera_ids:
                # OPENCV model: CAMERA_ID, MODEL, WIDTH, HEIGHT, fx, fy, cx, cy, k1, k2, p1, p2
                width = int(parts[2])
                height = int(parts[3])
                fx = float(parts[4])
                fy = float(parts[5])
                cx = float(parts[6])
                cy = float(parts[7])
                intrinsics[cam_id] = (width, height, fx, fy, cx, cy)
    return intrinsics


def parse_camera_poses(poses_file):
    """
    Parse camera poses from camID_to_imagename.txt.
    Format: CAMERA_ID, NAME, RIG_FROM_WORLD[QW, QX, QY, QZ, TX, TY, TZ]
    Returns dict: camera_id -> (name, R, t) where R is rotation, t is translation
    """
    poses = {}
    with open(poses_file, 'r') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('CAMERA_ID'):
                continue
            parts = line.split()
            cam_id = int(parts[0])
            name = parts[1]
            qw, qx, qy, qz = float(parts[2]), float(parts[3]), float(parts[4]), float(parts[5])
            tx, ty, tz = float(parts[6]), float(parts[7]), float(parts[8])
            
            # rig_from_world: transforms world points to rig/camera frame
            R = quaternion_to_rotation_matrix(qw, qx, qy, qz)
            t = np.array([tx, ty, tz])
            poses[cam_id] = (name, R, t)
    return poses


def create_camera_frustum(width, height, fx, fy, scale=0.3, color=[1, 0, 0]):
    """
    Create a camera frustum as Open3D LineSet.
    The frustum is centered at origin, looking along +Z axis.
    
    Args:
        width, height: image dimensions
        fx, fy: focal lengths
        scale: frustum depth (size of frustum)
        color: RGB color for the frustum lines
    
    Returns:
        Open3D LineSet representing the frustum
    """
    import open3d as o3d
    # Compute frustum corners at distance 'scale' from camera center
    # Using pinhole camera model: x = fx * X/Z + cx, y = fy * Y/Z + cy
    # At Z = scale, corners are at:
    half_w = width / 2
    half_h = height / 2
    
    # Corner positions at z = scale
    x_extent = (half_w / fx) * scale
    y_extent = (half_h / fy) * scale
    z = scale
    
    # Define 5 points: camera center + 4 corners of the image plane
    points = np.array([
        [0, 0, 0],                    # 0: camera center
        [-x_extent, -y_extent, z],    # 1: top-left
        [x_extent, -y_extent, z],     # 2: top-right
        [x_extent, y_extent, z],      # 3: bottom-right
        [-x_extent, y_extent, z],     # 4: bottom-left
    ])
    
    # Define 8 lines: 4 from center to corners, 4 forming the rectangle
    lines = [
        [0, 1], [0, 2], [0, 3], [0, 4],  # rays from camera center
        [1, 2], [2, 3], [3, 4], [4, 1],  # image plane rectangle
    ]
    
    line_set = o3d.geometry.LineSet()
    line_set.points = o3d.utility.Vector3dVector(points)
    line_set.lines = o3d.utility.Vector2iVector(lines)
    line_set.colors = o3d.utility.Vector3dVector([color] * len(lines))
    
    return line_set


def transform_frustum(frustum, R_world_from_cam, cam_center_world):
    """
    Transform frustum from camera frame to world frame.
    
    Args:
        frustum: Open3D LineSet in camera coordinates
        R_world_from_cam: 3x3 rotation matrix (world from camera)
        cam_center_world: 3D camera center in world coordinates
    
    Returns:
        Transformed LineSet
    """
    import open3d as o3d
    points = np.asarray(frustum.points)
    # Rotate and translate points to world frame
    points_world = (R_world_from_cam @ points.T).T + cam_center_world
    frustum.points = o3d.utility.Vector3dVector(points_world)
    return frustum


def get_camera_world_pose(R_cam_from_world, t_cam_from_world):
    """
    Convert camera-from-world pose to world-from-camera.
    
    Args:
        R_cam_from_world: 3x3 rotation matrix (camera from world)
        t_cam_from_world: 3D translation vector
    
    Returns:
        R_world_from_cam: 3x3 rotation matrix (world from camera)
        cam_center_world: 3D camera center in world coordinates
    """
    # Camera center in world coordinates: C = -R^T * t
    R_world_from_cam = R_cam_from_world.T
    cam_center_world = -R_world_from_cam @ t_cam_from_world
    return R_world_from_cam, cam_center_world


def visualize_point_cloud_with_cameras(
    ply_path,
    poses_file,
    cameras_file,
    frustum_scale=0.3,
    camera_colors=None
):
    """
    Main visualization function.
    
    Args:
        ply_path: Path to the colored point cloud PLY file
        poses_file: Path to camID_to_imagename.txt
        cameras_file: Path to sparse/cameras.txt
        frustum_scale: Size of camera frustums
        camera_colors: Optional list of RGB colors for each camera
    """
    import open3d as o3d
    # Load point cloud
    print(f"Loading point cloud from {ply_path}...")
    pcd = o3d.io.read_point_cloud(str(ply_path))
    print(f"  Loaded {len(pcd.points)} points")
    
    # Parse camera data
    print("Parsing camera poses...")
    poses = parse_camera_poses(poses_file)
    camera_ids = list(poses.keys())
    print(f"  Found {len(poses)} cameras: {camera_ids}")
    
    print("Parsing camera intrinsics...")
    intrinsics = parse_camera_intrinsics(cameras_file, set(camera_ids))
    print(f"  Loaded intrinsics for {len(intrinsics)} cameras")
    
    # Default colors: distinct colors for 8 cameras
    if camera_colors is None:
        camera_colors = [
            [1.0, 0.0, 0.0],   # red
            [0.0, 1.0, 0.0],   # green
            [0.0, 0.0, 1.0],   # blue
            [1.0, 1.0, 0.0],   # yellow
            [1.0, 0.0, 1.0],   # magenta
            [0.0, 1.0, 1.0],   # cyan
            [1.0, 0.5, 0.0],   # orange
            [0.5, 0.0, 1.0],   # purple
        ]
    
    # Create frustums for each camera
    geometries = [pcd]

    # World origin axes (X=red, Y=green, Z=blue), length 1 m
    origin = o3d.geometry.TriangleMesh.create_coordinate_frame(size=1.0, origin=[0, 0, 0])
    geometries.append(origin)

    for i, cam_id in enumerate(sorted(camera_ids)):
        if cam_id not in intrinsics:
            print(f"  Warning: No intrinsics for camera {cam_id}, skipping")
            continue
        
        name, R_cam_from_world, t_cam_from_world = poses[cam_id]
        width, height, fx, fy, cx, cy = intrinsics[cam_id]
        
        # Get world-from-camera transform
        R_world_from_cam, cam_center_world = get_camera_world_pose(
            R_cam_from_world, t_cam_from_world
        )
        
        # Create and transform frustum
        color = camera_colors[i % len(camera_colors)]
        frustum = create_camera_frustum(width, height, fx, fy, frustum_scale, color)
        frustum = transform_frustum(frustum, R_world_from_cam, cam_center_world)
        
        geometries.append(frustum)
        print(f"  Added frustum for camera {cam_id} ({name})")

    # ------------------------------------------------------------------ #
    # Interactive viewer with spacebar auto-rotation                       #
    # ------------------------------------------------------------------ #
    print("Opening visualization...")
    print("  Space  — toggle auto-rotation around Z axis")
    print("  Q / ESC — quit")

    vis = o3d.visualization.VisualizerWithKeyCallback()
    vis.create_window(window_name="Point Cloud with Camera Frustums",
                      width=1280, height=720)
    for geom in geometries:
        vis.add_geometry(geom)

    state = {"rotating": False, "speed": 0.5}

    def toggle_rotation(vis):
        state["rotating"] = not state["rotating"]
        status = "ON" if state["rotating"] else "OFF"
        print(f"  Auto-rotation {status}  (speed {state['speed']:.2f})")
        return False

    def speed_up(vis):
        state["speed"] = min(state["speed"] + 0.25, 10.0)
        print(f"  Rotation speed: {state['speed']:.2f}")
        return False

    def speed_down(vis):
        state["speed"] = max(state["speed"] - 0.25, 0.25)
        print(f"  Rotation speed: {state['speed']:.2f}")
        return False

    def animation_callback(vis):
        if state["rotating"]:
            vis.get_view_control().rotate(state["speed"], 0.0)
        return False

    vis.register_key_callback(32, toggle_rotation)   # spacebar
    vis.register_key_callback(93, speed_up)          # ]
    vis.register_key_callback(91, speed_down)        # [
    vis.register_animation_callback(animation_callback)
    vis.run()
    vis.destroy_window()


def main():
    ap = argparse.ArgumentParser(
        description="Visualise a point cloud with camera frustums (Open3D)."
    )
    ap.add_argument("--config", metavar="YAML",
                    help="Path to config.yaml (recommended — paths are inferred automatically)")
    ap.add_argument("--ply", metavar="FILE",
                    help="Point cloud PLY file (overrides config)")
    ap.add_argument("--poses", metavar="FILE",
                    help="Camera poses file (overrides config + auto-priority)")
    ap.add_argument("--cameras", metavar="FILE",
                    help="COLMAP cameras.txt for intrinsics (overrides config)")
    ap.add_argument("--frustum-scale", type=float, default=0.3, metavar="M",
                    help="Frustum depth in metres (default: 0.3)")
    args = ap.parse_args()

    # ------------------------------------------------------------------ #
    # Resolve paths                                                        #
    # ------------------------------------------------------------------ #
    ply_path = None
    poses_path = None
    cameras_file = None

    if args.config:
        try:
            from bev_pose_eval.config import load_config
        except ImportError:
            print("ERROR: bev_pose_eval package not installed. "
                  "Run: pip install -e .")
            return 1
        cfg = load_config(Path(args.config))
        out = cfg.output_dir

        # Point cloud: denoised → aligned → original
        for candidate in (out / "denoised_pointcloud.ply",
                          out / "aligned_pointcloud.ply",
                          cfg.ply_path):
            if candidate.exists():
                ply_path = candidate
                break

        # Camera poses: refined → aligned → original  (same priority as all steps)
        refined = out / "refined_poses.txt"
        aligned = out / "aligned_poses.txt"
        if refined.exists():
            stale = (aligned.exists()
                     and refined.stat().st_mtime < aligned.stat().st_mtime)
            if stale:
                print("  WARNING: refined_poses.txt predates aligned_poses.txt "
                      "— using aligned poses instead.")
                poses_path = aligned if aligned.exists() else cfg.poses_file
            else:
                poses_path = refined
        elif aligned.exists():
            poses_path = aligned
        else:
            poses_path = cfg.poses_file

        cameras_file = cfg.colmap_cameras

    # CLI overrides always win
    if args.ply:
        ply_path = Path(args.ply)
    if args.poses:
        poses_path = Path(args.poses)
    if args.cameras:
        cameras_file = Path(args.cameras)

    # Validate
    missing = []
    if not ply_path:
        missing.append("Point cloud (--ply or --config)")
    if not poses_path:
        missing.append("Camera poses (--poses or --config)")
    if not cameras_file:
        missing.append("Camera intrinsics (--cameras or colmap_cameras in config)")
    if missing:
        print("ERROR: Missing required inputs:")
        for m in missing:
            print(f"  {m}")
        return 1

    for path, desc in [(ply_path, "Point cloud"),
                       (poses_path, "Camera poses"),
                       (cameras_file, "Camera intrinsics")]:
        if not Path(path).exists():
            print(f"ERROR: {desc} file not found: {path}")
            return 1

    print(f"Point cloud : {ply_path}")
    print(f"Poses       : {poses_path}")
    print(f"Intrinsics  : {cameras_file}")

    visualize_point_cloud_with_cameras(
        ply_path=ply_path,
        poses_file=poses_path,
        cameras_file=cameras_file,
        frustum_scale=args.frustum_scale,
    )
    return 0


if __name__ == "__main__":
    exit(main())
