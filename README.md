# bev_pose_eval

A Python toolkit for evaluating and refining camera poses using 3D point clouds and Bird's Eye View (BEV) visualization.

## Contents

- [Overview](#overview)
- [Workflow](#workflow)
- [Installation](#installation)
- [Quick Start](#quick-start)
  - [1. Prepare a config file](#1-prepare-a-config-file)
  - [2. Run preprocessing](#2-recommended-run-preprocessing)
  - [3. Run individual pipeline steps](#3-run-individual-pipeline-steps)
  - [4. Run the full pipeline](#4-or-run-the-full-pipeline)
  - [Project detections onto the drone BEV](#project-detections-onto-the-drone-bev)
  - [Compute metric scale](#compute-metric-scale)
  - [Refit BEV perspective transform](#refit-bev-perspective-transform)
  - [Compute analytical BEV homographies](#compute-analytical-bev-homographies)
- [Input Requirements](#input-requirements)
- [Output Files](#output-files)
- [Step Reference](#step-reference)
  - [Step 0.0 — Frame Alignment](#step-00--frame-alignment)
  - [Step 0.1 — Image Undistortion](#step-01--image-undistortion)
  - [Step 0.2 — Point Cloud Outlier Removal](#step-02--point-cloud-outlier-removal)
  - [Step 1 Controls](#step-1-controls)
  - [Step 3 Controls](#step-3-controls)
  - [Step 4b Controls](#step-4b-controls)
- [BEV Projection Tool](#bev-projection-tool)
- [Notes](#notes)

## Overview

This package wraps a preprocessing + five-step workflow:

**Preprocessing (optional but recommended)**

- **Step 0.0 — Align frame** — RANSAC-fit a ground plane to the point cloud; rotate and translate the entire scene so that Z is perpendicular to the ground and the origin sits at the scene centroid. Produces an aligned PLY and aligned poses file used by all downstream steps.
- **Step 0.1 — Undistort images** — Undistort all camera images using calibrated intrinsics (`alpha=0`, crop to valid pixels). Saves undistorted images and per-camera `K_cropped` metadata.
- **Step 0.2 — Remove outliers** — Statistical Outlier Removal (SOR) and/or Radius Outlier Removal (ROR) on the point cloud. Removes sensor noise and stray points before correspondence picking, improving z-buffer projection quality.

**Main pipeline**

1. **Select correspondences** — pick 3D-2D cone correspondences between a point cloud and camera images
2. **Refine poses** — evaluate reprojection error and refine camera poses obtained from COLMAP via PnP
3. **BEV homography** — warp a drone BEV image to align with the point cloud coordinate frame
4. **Project to BEV** — project cone positions from every camera onto the aligned BEV
4b. **Click cones (correspondence)** — side-by-side window: click each cone tip in the camera image then the same cone tip in the BEV image. Establishes direct 2D-2D correspondences and fits a per-camera homography from user pairs (RANSAC, ≥4 pairs required). BEV positions come directly from the user's BEV clicks — geometrically exact for any cone height.
5. **Evaluate BEV error** — compare projected cone positions to surveyed ground truth

**Tools** (`tools/`)

- **`project_to_bev.py`** — project detected image-space pixel coordinates onto `drone_bev_aligned.png` using a step-4b homography. Single-camera and batch modes. No `config.yaml` required.
- **`compute_analytical_bev_homographies.py`** — compute per-camera image → aligned-BEV homographies analytically from poses and `bev_transform.json`, without drone BEV clicks. Typical accuracy: 1.5–4 px.
- **`refit_bev_transform.py`** — refit `M_persp` in `bev_transform.json` from the pool of step-4b cone clicks using RANSAC. Typically reduces reprojection error from ~1–3 px to < 1 px.
- **`compute_metric_scale.py`** — interactively measure real-world distance between two BEV points to produce a pixel-to-metre scale factor.
- **`viz_point_cloud_and_cams.py`** — visualise the aligned point cloud together with camera frustums (requires `open3d`).

## Installation

```bash
git clone https://github.com/yourname/bev_pose_eval.git
cd bev_pose_eval
pip install -e .
```

Python 3.9+ required.

## Quick Start

### 1. Prepare a config file

```bash
cp config.example.yaml config.yaml
# Edit config.yaml with your dataset paths
```

### 2. (Recommended) Run preprocessing

```bash
# Step 0.0: align point cloud and poses to ground plane
python scripts/step0_0_align_frame.py --config config.yaml
# outputs/aligned_pointcloud.ply and outputs/aligned_poses.txt are auto-detected
# by downstream steps — no config.yaml changes required.

# Step 0.1: undistort camera images
python scripts/step0_1_undistort.py --config config.yaml
# To use undistorted images in downstream steps, update config.yaml:
#   images_dir: outputs/undistorted

# Step 0.2: remove outliers from the point cloud
python scripts/step0_2_denoise.py --config config.yaml
# outputs/denoised_pointcloud.ply is auto-detected by step 1 and all
# downstream PLY consumers — no config.yaml changes required.
```

### 3. Run individual pipeline steps

```bash
# Step 1: interactively pick 3D-2D correspondences
python scripts/step1_select_correspondences.py --config config.yaml

# Step 2: evaluate and refine camera poses
python scripts/step2_refine_poses.py --config config.yaml

# Step 3: map drone BEV to point cloud coordinates
python scripts/step3_bev_homography.py --config config.yaml

# Step 4: project cones onto the aligned BEV
python scripts/step4_project_cones.py --config config.yaml

# Step 4b: click cones in each image + BEV (side-by-side correspondence)
python scripts/step4b_click_cones.py --config config.yaml

# Step 5: evaluate BEV error against ground truth
python scripts/step5_evaluate_bev.py --config config.yaml
```

### 4. Or run the full pipeline

```bash
# Default: steps 1 2 3 4 5
python scripts/run_pipeline.py --config config.yaml

# Include preprocessing and step 4b
python scripts/run_pipeline.py --config config.yaml --steps 0.0 0.1 1 2 3 4b 5
```

Valid step identifiers: `0.0` `0.1` `0.2` `1` `2` `3` `4` `4b` `5`.  
Steps whose outputs already exist are skipped automatically (re-run with `--force`).

### Project detections onto the drone BEV

Once step 4b has been run and `clicked_cone_tips.json` contains at least one camera homography, you can project any detected image-space points directly onto `drone_bev_aligned.png`.

**Single camera:**
```bash
python tools/project_to_bev.py \
    --input detections/cam179.json \
    --camera 179 \
    --homography outputs/clicked_cone_tips.json \
    --bev outputs/drone_bev_aligned.png \
    --output-dir outputs/projections
# or: bev-project --input detections/cam179.json --camera 179
```

**Batch (all cameras in a directory):**
```bash
python tools/project_to_bev.py --input-dir detections/
# or: bev-project --input-dir detections/
```
Camera IDs are inferred from filenames (e.g. `cam175.json` → camera 175).

### Compute metric scale

```bash
python tools/compute_metric_scale.py --config config.yaml
```

Click two identifiable points in the aligned BEV image, enter the real-world distance between them, and the tool saves `metric_scale.json` to your output directory.

### Refit BEV perspective transform

```bash
python tools/refit_bev_transform.py --config config.yaml
# or, after pip install -e .
bev-refit-bev --config config.yaml
```

Uses the large pool of per-cone BEV-pixel clicks collected during step 4b to refit `M_persp` (the perspective correction matrix stored in `bev_transform.json`) with RANSAC — replacing the 4-point manual corner selection from step 3 with a many-point fit.  This typically reduces the per-cone reprojection error from ~1–3 px to < 1 px.

| Flag | Default | Description |
|------|---------|-------------|
| `--match-threshold PX` | 50 | Maximum distance (px) from an expected cone BEV hint to a step-4b click for it to be accepted |
| `--ransac-threshold PX` | 3.0 | RANSAC inlier threshold (px) |
| `--rewarp DRONE_IMG` | — | Path to the original drone ortho-photo; when supplied, `drone_bev_aligned.png` is re-generated with the updated transform |
| `--dry-run` | — | Print before/after statistics without writing any files |

After running this tool, regenerate `image_bev_homographies.json` by re-running step 3 (press `C`) or calling `compute_image_bev_homographies()` directly (see Notes).

### Compute analytical BEV homographies

```bash
python tools/compute_analytical_bev_homographies.py --config config.yaml
```

Derive per-camera image → aligned-BEV homographies analytically from `refined_poses.txt` and `bev_transform.json` — no drone BEV clicks required.  Useful for re-evaluating cameras after a pose-refinement run without re-running step 4b.

| Flag | Default | Description |
|------|---------|-------------|
| `--no-visualise` | — | Skip writing `homo_viz_analytical_*.png` images |
| `--output FILE` | `image_bev_homographies_analytical.json` | Override output JSON path |

Outputs `image_bev_homographies_analytical.json` and, unless `--no-visualise` is set, `homo_viz_analytical_cam{id}.png` / `homo_viz_analytical_all.png` in the output directory.

## Input Requirements

| File | Description |
|------|-------------|
| `ply_path` | Binary PLY point cloud (x, y, z + RGB) |
| `images_dir` | Directory containing camera images |
| `poses_file` | Camera poses in `camID_to_imagename.txt` format (see below) |
| `colmap_cameras` | *(optional)* COLMAP `cameras.txt` for intrinsics |
| `drone_bev_path` | *(step 3)* Overhead drone/satellite BEV image |
| `gt_positions_path` | *(step 5)* Ground truth cone positions (JSON or CSV) |

### Poses file format (`camID_to_imagename.txt`)

```
CAMERA_ID  image_name  qw qx qy qz  tx ty tz
175        cam175.jpg  0.999 0.01 0.0 0.0  1.2 0.3 0.5
...
```

### Ground truth positions format

JSON:
```json
{"cones": [{"cone_id": 1, "x_m": 1.23, "y_m": 0.45}, ...]}
```

CSV:
```
cone_id,x_m,y_m
1,1.23,0.45
2,2.10,0.80
```

## Output Files

| File | Step | Description |
|------|------|-------------|
| `output_dir/aligned_pointcloud.ply` | 0.0 | Point cloud in aligned world frame |
| `output_dir/aligned_poses.txt` | 0.0 | Camera poses in aligned world frame |
| `output_dir/alignment_transform.json` | 0.0 | R_align, origin, plane-fit statistics |
| `output_dir/denoised_pointcloud.ply` | 0.2 | Point cloud after outlier removal |
| `output_dir/denoising_stats.json` | 0.2 | Per-method removal statistics |
| `output_dir/undistorted/<name>` | 0.1 | Undistorted camera images (one per camera) |
| `output_dir/undistorted_cameras.json` | 0.1 | Per-camera K_new, K_cropped, roi, width, height |
| `output_dir/correspondences.json` | 1 | 3D-2D cone correspondences |
| `output_dir/refined_poses.txt` | 2 | Refined camera poses |
| `output_dir/pose_evaluation.json` | 2 | Per-camera reprojection errors |
| `output_dir/bev_transform.json` | 3 | BEV transform chain (used by steps 4 & 5) |
| `output_dir/drone_bev_warped.png` | 3 | Drone BEV warped to ortho frame |
| `output_dir/drone_bev_aligned.png` | 3 | Rectified and optionally rotated BEV |
| `output_dir/homography_correspondences.json` | 3 | Cone-id → drone-BEV pixel clicks (saved on S / C) |
| `output_dir/image_bev_homographies.json` | 3 | Per-camera H: image pixel → drone BEV pixel (+ error stats) |
| `output_dir/homo_viz_cam{id}.png` | 3 | Per-camera homography quality visualisation |
| `output_dir/homo_viz_all.png` | 3 | Mosaic of all per-camera visualisations |
| `output_dir/cones_on_bev.png` | 4 | All cones projected on BEV |
| `output_dir/projected_cones.json` | 4 | BEV pixel coords per cone |
| `output_dir/clicked_cone_tips.json` | 4b | Image↔BEV pairs, per-camera H + RANSAC stats |
| `output_dir/clicked_cones_on_bev.png` | 4b | BEV visualization of clicked cone tips |
| `output_dir/s4b_homo_viz_cam{id}.png` | 4b | Per-camera homography quality visualisation |
| `output_dir/s4b_homo_viz_all.png` | 4b | Mosaic of all step-4b per-camera visualisations |
| `output_dir/bev_evaluation.json` | 5 | Per-cone BEV error vs ground truth |
| `output_dir/bev_error_map.png` | 5 | Visualized error map |
| `output_dir/metric_scale.json` | tool | Pixels-per-metre scale |
| `output_dir/bev_transform.json` | refit tool | Updated with refitted `M_persp` (overwritten in-place) |
| `output_dir/image_bev_homographies_analytical.json` | analytical tool | Per-camera analytical H (pose-derived, no drone clicks) |
| `output_dir/homo_viz_analytical_cam{id}.png` | analytical tool | Per-camera analytical homography quality visualisation |
| `output_dir/homo_viz_analytical_all.png` | analytical tool | Mosaic of all analytical per-camera visualisations |
| `output_dir/projections/bev_projection_cam{id}.json` | projection | Per-camera projected BEV coordinates |
| `output_dir/projections/bev_projection_cam{id}.png` | projection | Detections overlaid on `drone_bev_aligned.png` |
| `output_dir/projections/bev_projection_all.json` | projection | All cameras combined — flat list of projections |
| `output_dir/projections/bev_projection_all.png` | projection | All cameras combined on one BEV image |

## Step Reference

## Step 0.0 — Frame Alignment

RANSAC fits a plane to a downsampled version of the point cloud, then SVD-refines the normal on the full inlier set. The normal is oriented toward the camera centers so that Z points upward. The alignment rotation `R_align` and ground centroid `origin` are applied to:

- **Point cloud**: `pts_aligned = R_align @ (pts − origin)ᵀ`
- **Each pose**: `R_new = R_old @ R_align.T`, `t_new = R_old @ origin + t_old`

Key config parameters (`s00:` section):

| Parameter | Default | Description |
|-----------|---------|-------------|
| `ransac_distance_threshold` | `0.05` | Point-to-plane inlier distance (metres) |
| `ransac_iterations` | `2000` | Number of RANSAC iterations |
| `min_ground_inliers` | `500` | Minimum inliers required to succeed |
| `ply_downsample` | `4` | Subsample factor used only for RANSAC |

## Step 0.1 — Image Undistortion

Calls `cv2.getOptimalNewCameraMatrix(alpha=0)` (crop to valid pixels) then `cv2.undistort`. The adjusted principal point (`K_cropped`) accounts for the crop offset and is saved to `undistorted_cameras.json` for use by downstream steps.

Key config parameter (`s01:` section):

| Parameter | Default | Description |
|-----------|---------|-------------|
| `alpha` | `0.0` | `0` = crop to valid pixels; `1` = keep all pixels (black borders) |

## Step 0.2 — Point Cloud Outlier Removal

Removes noisy or stray points from the point cloud before correspondence picking.  Uses `scipy.spatial.cKDTree` (parallel, no extra dependencies).

**SOR (Statistical Outlier Removal):** For each point, computes the mean Euclidean distance to its `k` nearest neighbours.  Points whose mean distance exceeds `μ + std_ratio · σ` (global over all points) are removed.  Effective against diffuse sensor noise uniformly distributed around the surface.

**ROR (Radius Outlier Removal):** Removes any point that has fewer than `min_neighbors` other points within a sphere of `radius` metres.  Targets isolated micro-clusters and thin filaments that SOR may keep.

Set `method: both` to run SOR first, then ROR on the survivors.

Key config parameters (`s02:` section):

| Parameter | Default | Description |
|-----------|---------|-------------|
| `method` | `sor` | `sor`, `ror`, or `both` |
| `sor_k_neighbors` | `20` | Neighbours used per point for SOR |
| `sor_std_ratio` | `2.0` | Std-dev multiplier; lower = more aggressive (try `1.5`) |
| `ror_radius` | `0.05` | Search radius in metres |
| `ror_min_neighbors` | `5` | Minimum neighbours required inside radius |
| `ground_z_margin` | `0.0` | Points within this height (m) above the lowest Z are **never filtered**. Set to e.g. `0.15` if ground-plane points are being over-removed. `0` = disabled. |
| `color_filter_enabled` | `true` | Enable colour-based removal (black, dark-brown, green). Runs before SOR/ROR. |
| `color_dark_max_value` | `40` | Remove points where max(R,G,B) < this value — catches black and very dark brown. |
| `color_green_min_g` | `60` | Minimum green-channel value to apply the green test (prevents misclassifying near-black points). |
| `color_green_dominance` | `1.4` | Green test: G must exceed both R and B by this multiplier factor. Raise to keep more vegetation. |

The colour filter is applied to **all** points (ground guard does not apply) and always runs before SOR and ROR so the spatial filters work on a colour-clean subset.

The denoised PLY is **automatically preferred** over the aligned PLY by step 1 — no config change required after running this step.

## Step 4b Controls

Step 4b opens a **side-by-side window** (undistorted camera image on the left, drone BEV on the right). For each corresponance, click the cone tip in the image panel first, then the same cone tip in the BEV panel.

| Action | Effect |
|--------|--------|
| Left-click in IMAGE panel | Place image point (turns blue; awaits BEV click) |
| Left-click in BEV panel | Complete the pair (only active after an image click) |
| Right-click / U | Undo: cancel pending image point, or remove last complete pair |
| Enter / Space | Confirm all pairs; fit homography and move to next camera |
| Esc / Q | Skip this camera |

- Yellow circles in the **image panel** = camera-model projections of known 3D cone positions (hints).
- Cyan circles in the **BEV panel** = world coordinates of known cones mapped to BEV (hints).
- Green filled circles = confirmed image clicks; orange filled circles = confirmed BEV clicks.
- With ≥4 pairs a homography is fitted via RANSAC (`threshold = 3 px`). Inlier count and mean reprojection error are printed.

## Step 1 Controls

| Key | Action |
|-----|--------|
| Left-click (projected view) | Coarse-select a 3D point; opens a **precision-crop popup** for fine adjustment |
| Left-click (camera image) | Coarse-mark 2D location; opens a **precision-crop popup** for fine adjustment |
| Enter / Space | Confirm correspondence pair |
| R | Reset current selection |
| U | Undo last confirmed pair |
| N / P | Next / previous camera |
| F | Toggle cone colour filter (projected view shows only red/orange points) |
| O | Toggle overlay mode |
| [ / ] | Decrease / increase overlay alpha |
| D | Done with all cameras |
| Q | Quit and save |

**Precision-crop popup** — after each click a 600 × 600 px zoomed-in view centred on the coarse click appears.  Green crosshair marks the original position; hover shows a red crosshair.  Click anywhere in the popup to accept the refined coordinate, or press **Esc** to keep the original coarse click.

## Step 3 Controls

| Key | Action |
|-----|--------|
| Left-click (drone view) | Mark cone in drone image |
| Right-drag | Pan |
| Scroll | Zoom |
| Space | Skip current cone |
| C | Compute homography + open corner selector |
| S | Save correspondences |
| Q | Quit |

**Corner selector (after pressing C):**  
Click four corners of the content area in **any order** — positions are assigned automatically (TL/TR/BR/BL). Verify the green labels before pressing **Enter**.

## BEV Projection Tool

`tools/project_to_bev.py` applies a pre-computed step-4b homography to project any set of detected image-space pixel coordinates onto `drone_bev_aligned.png`.  It does **not** require `config.yaml`.

### Detection file format

One JSON file per camera, coordinates in undistorted image pixel space:

```json
{
    "detections": [[u1, v1], [u2, v2], ...],
    "labels":     ["cone", "car", ...]
}
```

`labels` is optional.  If provided, each label appears next to its projected point in the visualisation.

### Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--input FILE` | — | Single detection file (requires `--camera`) |
| `--input-dir DIR` | — | Directory of detection files (batch mode) |
| `--camera ID` | — | Camera ID when using `--input` |
| `--homography FILE` | `outputs/clicked_cone_tips.json` | Step-4b homography file |
| `--bev FILE` | `outputs/drone_bev_aligned.png` | BEV canvas image |
| `--output-dir DIR` | `outputs/projections` | Where to write results |

### Camera ID inference (batch mode)

In batch mode, camera IDs are inferred from the first run of digits in each filename:
- `cam175.json` → camera 175
- `175.json` → camera 175
- `det_180.json` → camera 180

Files from which no ID can be inferred are skipped with a warning.

### Prerequisite

Camera must have been annotated in step 4b with ≥ 4 pairs (so a homography `H` was fitted).  Cameras with fewer pairs will be skipped with a clear warning.

## Notes

- The point cloud coordinate system uses X (right), Y (forward/up), Z (up/out of ground).  
  BEV is the XY plane viewed from above.
- After running step 0.0 the world Z axis is guaranteed to be perpendicular to the ground plane, which makes all BEV math exact.
- Camera intrinsics are read from `colmap_cameras` (COLMAP `cameras.txt`).  
  If not provided, a `camera_intrinsics` table can be specified directly in `config.yaml`.
- PnP refinement requires ≥ 4 correspondences per camera; ≥ 6 is recommended.
- Cones that are nearly coplanar will trigger a planarity warning — PnP solutions may be ambiguous in this case.
- After step 0.0, `aligned_pointcloud.ply` and `aligned_poses.txt` are **automatically detected** by steps 1–4b; no `config.yaml` changes are needed for the point cloud or poses.
- Step 2 will abort with an error if `correspondences.json` records `image_space=undistorted` but `undistorted_cameras.json` is missing. Run step 0.1 first and re-run step 1 to recover.
- Steps 1 and 4b will **skip a stale `refined_poses.txt`** if it is older than `aligned_poses.txt` (i.e. it was produced before a re-alignment run). A warning is printed and the aligned poses are used instead. Re-run step 2 after collecting fresh correspondences to produce an up-to-date `refined_poses.txt`.
- `image_bev_homographies.json` is recomputed automatically at the end of each step 3 session. To regenerate it without re-running the interactive UI:
  ```bash
  python -c "
  from pathlib import Path
  from bev_pose_eval.steps.s3_bev_homography import compute_image_bev_homographies
  compute_image_bev_homographies(
      Path('outputs/correspondences.json'),
      Path('outputs/homography_correspondences.json'),
      Path('outputs/image_bev_homographies.json'),
  )"
  ```
- To visualise how well the per-camera homographies project image points onto the drone BEV (green = GT drone click, red = H × image pixel, orange line = error):
  ```bash
  python -c "
  from pathlib import Path
  from bev_pose_eval.steps.s3_bev_homography import visualise_image_bev_homographies
  visualise_image_bev_homographies(
      Path('outputs/correspondences.json'),
      Path('outputs/homography_correspondences.json'),
      Path('outputs/image_bev_homographies.json'),
      Path('assets/images/bev.png'),
      Path('outputs'),
  )"
  ```
  Outputs: `outputs/homo_viz_cam{id}.png` (one per camera) and `outputs/homo_viz_all.png` (mosaic).
- To compute fully **analytical** per-camera image → aligned-BEV homographies (no drone clicks needed — derived purely from camera poses and `bev_transform.json`):
  ```bash
  python tools/compute_analytical_bev_homographies.py --config config.yaml
  ```
  Outputs `image_bev_homographies_analytical.json` and `homo_viz_analytical_cam{id}.png` / `homo_viz_analytical_all.png`.  Quality is evaluated against noise-free `world_to_aligned_bev()` GT.  Add `--no-visualise` to skip image generation.

- To **refit `M_persp`** from step-4b cone clicks (more accurate than the 4-corner manual selection in step 3):
  ```bash
  python tools/refit_bev_transform.py --config config.yaml
  ```
  Use `--dry-run` first to compare before/after reprojection errors without writing files.  Pass `--rewarp DRONE_IMG` to also regenerate `drone_bev_aligned.png` from the original drone ortho-photo.

- Step 4b automatically generates the same visualisation (`s4b_homo_viz_cam{id}.png` / `s4b_homo_viz_all.png`) after each session. To regenerate it standalone:
  ```bash
  python -c "
  from pathlib import Path
  from bev_pose_eval.steps.s4b_click_cones import visualise_s4b_homographies
  visualise_s4b_homographies(
      Path('outputs/clicked_cone_tips.json'),
      Path('outputs/drone_bev_aligned.png'),
      Path('outputs'),
  )"
  ```

