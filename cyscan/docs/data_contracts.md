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

- One entry per frame of `01_frames`, in the same order, named by the original video frame number.
- `depth/<frame>.npy`: float32, shape (H, W). H x W is the size the model predicted at, which is
  smaller than the frames in `01_frames` (the model resizes). CONFIRM: whether the values are the
  distance along the camera's viewing axis (z-depth) or along the pixel's ray.
- `conf/<frame>.npy`: float32, shape (H, W), the model's confidence. CONFIRM: its range.
- `cameras.json`: for each frame, `extrinsic_w2c` (4x4, world-to-camera, OpenCV convention: x right,
  y down, z forward) and `intrinsic` (3x3, in pixels of the H x W depth image).
- `depth.json` is written LAST. A folder without it is an incomplete stage. It records the model
  name, revision and license, the device, library versions, the H x W the model predicted at, and
  whether the depth scale is relative or metric.
- The model is given the file paths of the frames in `01_frames`, not decoded pixels, so no
  colour-order conversion happens inside CyScan. CONFIRM on the first real run (a known-colour test
  image) that the model's own image loader reads the colours correctly.
- Scale: relative unless stated in `depth.json`. Physical scale is established in Phase 4.
- Every prediction is checked by `cyscan.stages.depth.contract.validate_prediction` before saving.
- Read a finished stage back with `cyscan.stages.depth.reader.load_depth_stage(run_root)`: it checks
  the stage is complete, that the folders hold exactly the files `cameras.json` lists, that the sizes
  agree, and then re-runs the same validation that ran before saving.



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