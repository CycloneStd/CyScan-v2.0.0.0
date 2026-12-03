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
