"""Phase 1 stage: a video goes in, the selected frames and frames.json come out.

Two passes: the first measures every frame and decides which to keep without writing
anything; the second decodes again and saves only the chosen frames. frames.json is
written last, so a folder without it is an incomplete stage.
"""

import json
import logging
import os
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import cv2

from cyscan.config import Config
from cyscan.run import Run
from cyscan.stages.preprocess.frame_reader import iter_frames
from cyscan.stages.preprocess.frame_selection import Measurements, Selection, choose_frames, measure_frames
from cyscan.stages.preprocess.video_info import VideoError, VideoInfo, probe_video

logger = logging.getLogger(__name__)

STAGE_DIR = "01_frames"
FRAMES_JSON = "frames.json"
SCHEMA_VERSION = 1
JPG_QUALITY = 95
TIMESTAMP_TOLERANCE_S = 1e-6


def frame_filename(index: int, image_format: str) -> str:
    return f"{index:06d}.{image_format}"


def _write_image(path: Path, image, image_format: str) -> None:
    params = [cv2.IMWRITE_JPEG_QUALITY, JPG_QUALITY] if image_format == "jpg" else []
    if not cv2.imwrite(str(path), image, params):
        raise OSError(f"Could not write the frame image {path}")


def _save_selected_frames(info: VideoInfo, measurements: Measurements, selection: Selection,
                          stage_dir: Path, image_format: str) -> None:
    wanted = set(selection.selected)
    last_wanted = selection.selected[-1]
    written = 0
    frames = iter_frames(info)
    try:
        for frame in frames:
            if frame.index in wanted:
                expected = measurements.timestamps[frame.index]
                if abs(frame.timestamp_s - expected) > TIMESTAMP_TOLERANCE_S:
                    raise VideoError(
                        f"Frame {frame.index} has timestamp {frame.timestamp_s} on the second decode "
                        f"but {expected} on the first; the video decoded inconsistently"
                    )
                _write_image(stage_dir / frame_filename(frame.index, image_format), frame.image, image_format)
                written += 1
            if frame.index >= last_wanted:
                break
    finally:
        frames.close()
    if written != len(wanted):
        raise VideoError(
            f"Saved {written} frames but expected {len(wanted)}; "
            "the video decoded differently the second time"
        )


def _write_json_atomically(path: Path, data: dict) -> None:
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(data, indent=2) + "\n")
    os.replace(temp, path)


def run_preprocess(video_path, config: Config, run: Run) -> dict:
    """Extract and save selected frames into the run and return the frames.json document."""
    settings = config.preprocess
    started = time.monotonic()

    stage_path = run.root / STAGE_DIR
    if stage_path.exists() and any(stage_path.iterdir()):
        raise FileExistsError(f"{stage_path} already contains files; start a new run instead of overwriting it")

    info = probe_video(video_path)
    measurements = measure_frames(iter_frames(info))
    selection = choose_frames(measurements, settings)

    stage_dir = run.stage_dir(STAGE_DIR)
    _save_selected_frames(info, measurements, selection, stage_dir, settings.image_format)

    width, height = info.display_size
    document = {
        "schema_version": SCHEMA_VERSION,
        "run_id": run.run_id,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "video": info.to_dict(),
        "image_size": {"width": width, "height": height},
        "settings": asdict(settings),
        "summary": {
            "frames_in_video": len(measurements.sharpness),
            "frames_kept": len(selection.selected),
            "dropped_blurry": len(selection.blurry),
            "dropped_redundant": len(selection.redundant),
            "median_sharpness": selection.median_sharpness,
            "blur_cutoff": selection.blur_cutoff,
            "elapsed_s": round(time.monotonic() - started, 2),
        },
        "dropped": {"blurry": selection.blurry, "redundant": selection.redundant},
        "frames": [
            {
                "file": frame_filename(index, settings.image_format),
                "original_index": index,
                "timestamp_s": measurements.timestamps[index],
                "sharpness": measurements.sharpness[index],
                "change_from_previous_kept": change,
            }
            for index, change in zip(selection.selected, selection.changes)
        ],
    }
    _write_json_atomically(stage_dir / FRAMES_JSON, document)

    summary = document["summary"]
    logger.info(
        "Kept %d of %d frames (%d blurry, %d near-duplicates dropped) in %.2fs",
        summary["frames_kept"], summary["frames_in_video"], summary["dropped_blurry"],
        summary["dropped_redundant"], summary["elapsed_s"],
    )
    return document
