"""Depth stage: runs a model over the frames chosen in stage 1 and saves depth, confidence and cameras.

The model is a plain function: it receives the file paths of the selected frames and returns a
DepthPrediction. Everything it returns is checked against the contract before anything is saved,
and depth.json is written last, so a folder without it is an incomplete stage.
"""

import json
import logging
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from cyscan.fileio import save_npy_atomically, write_json_atomically
from cyscan.run import Run
from cyscan.stages.depth.contract import (
    CAMERAS_JSON,
    CONF_DIR,
    DEPTH_DIR,
    DEPTH_JSON,
    SCHEMA_VERSION,
    STAGE_DIR,
    DepthPrediction,
    validate_prediction,
)
from cyscan.stages.preprocess.stage import FRAMES_JSON
from cyscan.stages.preprocess.stage import SCHEMA_VERSION as FRAMES_SCHEMA_VERSION
from cyscan.stages.preprocess.stage import STAGE_DIR as FRAMES_DIR

logger = logging.getLogger(__name__)

Predict = Callable[[list[Path]], DepthPrediction]


class DepthStageError(Exception):
    """Raised when the depth stage cannot run: missing inputs, or the model itself failed."""


@dataclass(frozen=True)
class ModelInfo:
    """Who produced the numbers. Recorded in depth.json so every result can be traced to its model."""

    name: str
    checkpoint: str
    revision: str
    license: str
    scale: str
    device: str
    settings: dict = field(default_factory=dict)
    library_versions: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.scale not in ("relative", "metric"):
            raise ValueError(f"scale must be 'relative' or 'metric', got {self.scale!r}")


def _read_selected_frames(run: Run):
    """Return (image_size, frame_paths, original_indices) from the run's stage-1 output."""
    frames_dir = run.root / FRAMES_DIR
    frames_json = frames_dir / FRAMES_JSON
    if not frames_json.is_file():
        raise DepthStageError(
            f"This run has no completed frame selection ({frames_json} is missing). Run 'cyscan preprocess' first."
        )
    try:
        document = json.loads(frames_json.read_text())
    except json.JSONDecodeError as error:
        raise DepthStageError(f"{frames_json} is not valid JSON: {error}") from error
    if not isinstance(document, dict) or document.get("schema_version") != FRAMES_SCHEMA_VERSION:
        raise DepthStageError(
            f"{frames_json} has an unsupported schema version (expected {FRAMES_SCHEMA_VERSION})"
        )
    entries = document.get("frames")
    if not isinstance(entries, list) or not entries:
        raise DepthStageError(f"{frames_json} lists no frames")
    try:
        names = [entry["file"] for entry in entries]
        indices = [entry["original_index"] for entry in entries]
        size = {
            "width": document["image_size"]["width"],
            "height": document["image_size"]["height"],
        }
    except (KeyError, TypeError) as error:
        raise DepthStageError(f"{frames_json} is missing an expected field: {error}") from error
    missing = [name for name in names if not (frames_dir / name).is_file()]
    if missing:
        raise DepthStageError(
            f"{len(missing)} frame image(s) listed in frames.json are missing, for example {missing[0]}"
        )
    return size, [frames_dir / name for name in names], indices


def spread_evenly(count: int, limit: int | None) -> list[int]:
    """Positions of at most `limit` items spread evenly over `count` items, always with the first and the last."""
    if limit is None or count <= limit:
        return list(range(count))
    return [round(i * (count - 1) / (limit - 1)) for i in range(limit)]


def run_depth(run: Run, predict: Predict, info: ModelInfo, max_frames: int | None = None) -> dict:
    """Run the model on selected frames and save the results. Returns depth.json contents."""
    started = time.monotonic()

    stage_path = run.root / STAGE_DIR
    if stage_path.exists() and any(stage_path.iterdir()):
        raise FileExistsError(
            f"{stage_path} already contains files; start a new run instead of overwriting it"
        )

    source_size, paths, indices = _read_selected_frames(run)
    available = len(paths)
    chosen = spread_evenly(available, max_frames)
    paths, indices = [paths[i] for i in chosen], [indices[i] for i in chosen]
    if len(paths) < available:
        logger.info("Using %d of the %d selected frames (depth.max_frames)", len(paths), available)

    logger.info("Running %s on %d frames", info.name, len(paths))
    predict_started = time.monotonic()
    try:
        prediction = predict(paths)
    except Exception as error:
        raise DepthStageError(
            f"The model failed ({type(error).__name__}): {error}"
        ) from error
    predict_seconds = time.monotonic() - predict_started

    report = validate_prediction(prediction, expected_frames=len(paths))
    for warning in report.warnings:
        logger.warning("Depth check: %s", warning)

    stage_dir = run.stage_dir(STAGE_DIR)
    (stage_dir / DEPTH_DIR).mkdir()
    (stage_dir / CONF_DIR).mkdir()
    stems = [path.stem for path in paths]
    for position, stem in enumerate(stems):
        save_npy_atomically(
            stage_dir / DEPTH_DIR / f"{stem}.npy",
            prediction.depth[position],
        )
        save_npy_atomically(
            stage_dir / CONF_DIR / f"{stem}.npy",
            prediction.confidence[position],
        )

    width, height = report.image_size
    depth_size = {"width": width, "height": height}
    cameras = {
        "schema_version": SCHEMA_VERSION,
        "convention": (
            "world-to-camera, OpenCV (x right, y down, z forward); "
            "intrinsics in pixels of the depth image"
        ),
        "depth_image_size": depth_size,
        "cameras": [
            {
                "file": stem,
                "original_index": index,
                "extrinsic_w2c": prediction.extrinsics[position].tolist(),
                "intrinsic": prediction.intrinsics[position].tolist(),
            }
            for position, (stem, index) in enumerate(zip(stems, indices))
        ],
    }
    write_json_atomically(stage_dir / CAMERAS_JSON, cameras)

    document = {
        "schema_version": SCHEMA_VERSION,
        "run_id": run.run_id,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "model": asdict(info),
        "source": {
            "stage": FRAMES_DIR,
            "frame_count": len(paths),
            "frames_available": available,
            "image_size": source_size,
        },
        "depth_image_size": depth_size,
        "model_run": prediction.meta,
        "checks": {
            "warnings": report.warnings,
            "frames": [
                {
                    "file": stem,
                    "original_index": index,
                    **asdict(stats),
                }
                for stem, index, stats in zip(stems, indices, report.frames)
            ],
        },
        "timing": {
            "predict_s": round(predict_seconds, 2),
            "total_s": round(time.monotonic() - started, 2),
        },
    }
    write_json_atomically(stage_dir / DEPTH_JSON, document)

    logger.info(
        "Saved depth, confidence and cameras for %d frames (model took %.2fs)",
        len(paths),
        predict_seconds,
    )
    return document