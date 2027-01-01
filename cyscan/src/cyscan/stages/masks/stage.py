"""Mask stage: cuts the filmed object out of every frame the depth stage used, without any clicking.

Writes 03_masks/<frame>.png (white = object, same size as the frame) and masks.json last.
"""

import json
import logging
import shutil
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from cyscan.config import MasksConfig
from cyscan.fileio import write_json_atomically
from cyscan.run import Run
from cyscan.stages.depth.reader import load_depth_stage
from cyscan.stages.masks.locate import LocateError, box_prompt, locate_object, point_prompts
from cyscan.stages.masks.sam2_adapter import MaskError
from cyscan.stages.preprocess.stage import FRAMES_JSON
from cyscan.stages.preprocess.stage import STAGE_DIR as FRAMES_DIR

logger = logging.getLogger(__name__)

STAGE_DIR = "03_masks"
MASKS_JSON = "masks.json"
SCHEMA_VERSION = 1
AREA_JUMP = 0.4  # a mask that differs this much from its neighbours' typical area is suspicious


def _frames(run_root: Path, stems):
    path = run_root / FRAMES_DIR / FRAMES_JSON
    try:
        document = json.loads(path.read_text())
        files = {Path(entry["file"]).stem: entry["file"] for entry in document["frames"]}
        size = int(document["image_size"]["width"]), int(document["image_size"]["height"])
        return [run_root / FRAMES_DIR / files[stem] for stem in stems], size
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise MaskError(f"Cannot read the frame list {path}: {error!r}") from error


def _suspicious(areas: np.ndarray) -> list[int]:
    found = []
    for i, area in enumerate(areas):
        around = np.median(np.delete(areas[max(0, i - 4):i + 5], min(i, 4)))
        if area == 0 or abs(area - around) > AREA_JUMP * max(around, 1e-9):
            found.append(i)
    return found


def run_masks(run: Run, segment, model_info: dict, settings: MasksConfig, overwrite: bool = False) -> dict:
    started = time.monotonic()
    folder = run.root / STAGE_DIR
    if folder.exists() and any(folder.iterdir()) and not overwrite:
        raise FileExistsError(f"{folder} already contains files; use --overwrite to replace them")
    loaded = load_depth_stage(run.root)
    prediction, count = loaded.prediction, len(loaded.stems)
    paths, (width, height) = _frames(run.root, loaded.stems)
    try:
        located = locate_object(prediction)
    except LocateError as error:
        raise MaskError(str(error)) from error

    depth_height, depth_width = prediction.depth.shape[1:]
    prompts = {}
    for i in np.unique(np.linspace(0, count - 1, min(count, settings.prompt_frames)).round().astype(int)).tolist():
        box = box_prompt(located, prediction, i)
        if box is not None:
            prompts[i] = {
                "box": [box[0] / depth_width, box[1] / depth_height, box[2] / depth_width, box[3] / depth_height],
                "points": [[x / depth_width, y / depth_height] for x, y in point_prompts(located, prediction, i)]}
    if not prompts:
        raise MaskError("The object that was located is not visible in any of the frames")

    try:
        masks = segment(paths, prompts)
    except MaskError:
        raise
    except Exception as error:
        raise MaskError(f"The mask model failed ({type(error).__name__}): {error}") from error
    if len(masks) != count:
        raise MaskError(f"The mask model returned {len(masks)} masks for {count} frames")
    areas = np.array([float(np.mean(mask)) for mask in masks])
    if not areas.any():
        raise MaskError("The mask model found nothing in any frame")

    warnings = []
    odd = _suspicious(areas)
    if odd:
        names = ", ".join(loaded.stems[i] for i in odd[:5])
        warnings.append(f"{len(odd)} mask(s) are empty or differ a lot in size from their neighbours, for example {names}")

    if folder.exists():
        shutil.rmtree(folder)  # only this stage's own output, and only with overwrite
    folder = run.stage_dir(STAGE_DIR)
    for stem, mask in zip(loaded.stems, masks):
        full = cv2.resize(np.asarray(mask, dtype=np.uint8) * 255, (width, height), interpolation=cv2.INTER_LINEAR)
        if not cv2.imwrite(str(folder / f"{stem}.png"), np.where(full > 127, 255, 0).astype(np.uint8)):
            raise OSError(f"Could not write the mask of frame {stem}")
    document = {
        "schema_version": SCHEMA_VERSION, "run_id": run.run_id, "created_utc": datetime.now(timezone.utc).isoformat(),
        "model": model_info, "settings": asdict(settings), "image_size": {"width": width, "height": height},
        "object": {"cells": len(located.cells), "cell_size": located.cell_size, "up": located.up.tolist(),
                   "floor_point": located.floor_point.tolist()},
        "prompts": {loaded.stems[i]: prompt for i, prompt in prompts.items()},
        "frames": [{"file": f"{stem}.png", "area": area} for stem, area in zip(loaded.stems, areas.tolist())],
        "warnings": warnings, "timing": {"total_s": round(time.monotonic() - started, 2)},
    }
    write_json_atomically(folder / MASKS_JSON, document)
    for warning in warnings:
        logger.warning("Mask check: %s", warning)
    logger.info("Saved %d masks", count)
    return document


def load_masks(run_root: Path, stems, width: int, height: int) -> np.ndarray | None:
    """Masks as booleans at the asked size, or None if the run has no finished mask stage."""
    folder = Path(run_root) / STAGE_DIR
    if not (folder / MASKS_JSON).is_file():
        return None
    out = np.empty((len(stems), height, width), dtype=bool)
    for i, stem in enumerate(stems):
        mask = cv2.imread(str(folder / f"{stem}.png"), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise MaskError(f"The mask of frame {stem} is missing or unreadable; run 'cyscan masks' again with --overwrite")
        out[i] = cv2.resize(mask, (width, height), interpolation=cv2.INTER_AREA) > 127
    return out
