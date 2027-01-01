# Data contracts

Stages communicate through files in the run folder, never through shared memory.
This file defines what each stage writes. Later stages rely on this file, not on
how an upstream tool happens to behave.

## Stage 1: selected frames (`runs/<run_id>/01_frames/`)

Written by `cyscan.stages.preprocess.stage.run_preprocess`.

- Images are named `<original_index>.<png|jpg>`, the 6-digit zero-padded frame number
  in the source video (for example `000123.png`).
- Images are full resolution and already rotated upright. Read with OpenCV they are
  8-bit BGR arrays of shape (height, width, 3).
- Timestamps are in seconds since the first frame of the video.
- `frames.json` is written LAST. A folder without it is an incomplete stage and must
  not be used.

### frames.json

| Key | Meaning |
|---|---|
| `schema_version` | Integer, currently 1. Changes when this contract changes. |
| `run_id` | The run this belongs to (matches run.json). |
| `created_utc` | ISO timestamp. |
| `video` | Metadata of the source video (size as stored, rotation flag, fps, duration, frame count). |
| `image_size` | `width` and `height` of the saved images, after rotation. |
| `settings` | The preprocess settings used for this run. |
| `summary` | Counts (frames in video, kept, dropped as blurry, dropped as redundant), median sharpness, blur cutoff, elapsed seconds. |
| `dropped` | Original indices dropped, as `blurry` and `redundant` lists. |
| `frames` | One entry per saved image, in video order (below). |

Each entry in `frames`:

| Key | Meaning |
|---|---|
| `file` | Image file name in this folder. |
| `original_index` | Frame number in the source video, starting at 0. |
| `timestamp_s` | Presentation time of that frame in the source video. |
| `sharpness` | Variance of the Laplacian (higher = sharper). |
| `change_from_previous_kept` | 0 to 1 difference from the previously kept frame; `null` for the first. |

## Stage 2: depth and cameras  (`runs/<run_id>/02_depth/`)  DRAFT

Written by the depth stage. This draft becomes final after the first real model output has been
checked against it (the points marked CONFIRM below).

- One entry per frame of `01_frames` (or an evenly spread choice of them, see `depth.max_frames`), in the same order, named by the original video frame number.
- `depth/<frame>.npy`: float32, shape (H, W). H x W is the size the model predicted at, which is
  smaller than the frames in `01_frames` (the model resizes). The values are z-depth: the
  distance along the camera's viewing axis. Checked on 2026-12-31 with DA3-SMALL on 12 frames of the chair video: read
  as z-depth 92% of the lower-picture (mostly floor) points were flat, read as ray length only 38%.
- `conf/<frame>.npy`: float32, shape (H, W), the model's confidence. It starts at 1
  (least sure); the first real run reached 8.9.
- `cameras.json`: for each frame, `extrinsic_w2c` (4x4, world-to-camera, OpenCV convention: x right,
  y down, z forward) and `intrinsic` (3x3, in pixels of the H x W depth image).
- `depth.json` is written LAST. A folder without it is an incomplete stage. It records the model
  name, revision and license, the device, library versions, the H x W the model predicted at, and
  whether the depth scale is relative or metric.
- The model is given the file paths of the frames in `01_frames`, not decoded pixels, so no
  colour-order conversion happens inside CyScan. DA3's loader converts images to RGB (read
  in its code at commit 3d835ec; not tested with a known-colour image).
- Scale: relative unless stated in `depth.json`. Physical scale is established in Phase 4.
- Every prediction is checked by `cyscan.stages.depth.contract.validate_prediction` before saving.
- Read a finished stage back with `cyscan.stages.depth.reader.load_depth_stage(run_root)`: it checks
  the stage is complete, that the folders hold exactly the files `cameras.json` lists, that the sizes
  agree, and then re-runs the same validation that ran before saving.



## Stage 3: masks  (`03_masks/`)

Written by `cyscan.stages.masks.stage.run_masks` (`cyscan masks`). Needs the depth stage.

- `<frame>.png`: one per frame of the depth stage, same size as the frame; 255 = object, 0 = background.
- `masks.json` is written LAST. It holds the model, the prompts, each mask's area and `warnings`.
- The mesh stage fuses only the object's pixels if this stage exists and `mesh.use_masks` is true.

## Stage 6: splat  (`06_splat/`)

Written by `cyscan.stages.splat.stage.run_splat` (`cyscan splat`). Needs the depth and mask stages and an NVIDIA GPU.
Runs BEFORE the mesh stage, which then uses its depth (`mesh.use_splat`). Everything is in the depth stage's world.

- `splat.ply`: standard Gaussian splat file. `07_exports/model.splat`: small web version without view-dependent shine.
- `depth/<frame>.npz` (`depth`, z-depth, 0 = nothing) for each training frame; its corrected camera is in `splat.json`.
- `preview.jpg`: photos on top, the splat below, for frames that were kept out of the training.
- `splat.json` is written LAST. PSNR is given for the whole object and for its inside. The cameras of the held-out
  frames are aligned to the finished splat before scoring.

## Stage 4a: scale from the marker  (`runs/<run_id>/04_geometry/scale.json`)  DRAFT

Written by `cyscan.stages.geometry.scale.run_scale` (`cyscan scale`). Needs the depth stage and the
printed ArUco marker (4x4 family) visible in several frames.

- `model_to_metric`: a 4x4 matrix. Multiplied by a point in the depth stage's world (homogeneous column
  vector), it gives that point in metres in the marker's frame: origin at the marker's centre, x along its
  printed top edge, y up the page, z out of the printed face. Includes the scale, rotation and shift.
- `scale_m_per_model_unit`: the scale part alone.
- `fit`: how many frames were used, the RMS disagreement between the model's camera positions and the
  marker's (metres, and as a fraction of the distance), how far the cameras moved, and how much the scale
  changes when single frames are left out (`scale_jackknife_pct`).
- `observations`: one entry per frame with the reason it was used or not. `warnings`: soft problems.
- Accuracy is limited by the depth stage's focal length estimate (used to measure the marker's
  distance). CONFIRM on the first real run that the depth maps and camera positions share one scale.


## Stage 5: mesh and export  (`05_mesh/`, `07_exports/`)  DRAFT

Written by `cyscan.stages.geometry.mesh.run_mesh` (`cyscan mesh`). Needs the depth and scale stages.

- `05_mesh/mesh.ply`: the coloured mesh in metres, in the marker's frame (z up).
- `07_exports/model.glb`: the same mesh for viewers and web pages, in metres, turned to y up as glTF requires.
- `05_mesh/mesh.json` is written LAST. A folder without it is an incomplete stage. It holds the settings, the
  size and triangle count, and `warnings` (for example when the mesh touches the edge of the region).
- Only the box `mesh.region_min_m` to `mesh.region_max_m` is reconstructed.
- `scale_status` in mesh.json is `scale-calibrated` if scale.json holds a marker fit, otherwise `unscaled`.
- `07_exports/viewer/` (`cyscan view`): a web page with the model, the quality report and photos. Can be rebuilt any time.
