"""Decides which frames to keep: drops relatively blurry frames and near-duplicates.

measure_frames() makes one pass over the video and records numbers; it saves nothing.
choose_frames() makes the decisions from those numbers and never touches files.
"""

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

from cyscan.config import PreprocessConfig
from cyscan.stages.preprocess.frame_quality import sharpness as measure_sharpness
from cyscan.stages.preprocess.frame_quality import thumbnail, thumbnail_difference
from cyscan.stages.preprocess.frame_reader import Frame


class SelectionError(Exception):
    """Raised when a video does not contain enough usable frames."""


@dataclass(frozen=True)
class Measurements:
    timestamps: list[float]
    sharpness: list[float]
    thumbnails: list[np.ndarray]


@dataclass(frozen=True)
class Selection:
    selected: list[int]
    changes: list[float | None]
    blurry: list[int]
    redundant: list[int]
    median_sharpness: float
    blur_cutoff: float


def measure_frames(frames: Iterable[Frame]) -> Measurements:
    """One pass over the frames: record timestamp, sharpness and a thumbnail for each."""
    timestamps, scores, thumbnails = [], [], []
    for frame in frames:
        if frame.index != len(timestamps):
            raise ValueError(
                f"Frames must arrive in order starting at 0: expected index {len(timestamps)}, got {frame.index}"
            )
        timestamps.append(frame.timestamp_s)
        scores.append(measure_sharpness(frame.image))
        thumbnails.append(thumbnail(frame.image))
    return Measurements(timestamps, scores, thumbnails)


def choose_frames(measurements: Measurements, config: PreprocessConfig) -> Selection:
    """Pick the frames to keep. Raises SelectionError if too few are usable."""
    count = len(measurements.sharpness)
    if not (len(measurements.timestamps) == count == len(measurements.thumbnails)):
        raise ValueError("Measurements must have one timestamp, sharpness score and thumbnail per frame")
    if count == 0:
        raise SelectionError("The video produced no frames to choose from")

    median = float(np.median(measurements.sharpness))
    cutoff = config.blur_ratio * median

    selected, changes, blurry, redundant = [], [], [], []
    last_kept = None
    for index in range(count):
        if measurements.sharpness[index] < cutoff:
            blurry.append(index)
            continue
        if last_kept is None:
            change = None
        else:
            change = thumbnail_difference(last_kept, measurements.thumbnails[index])
            if change < config.min_change:
                redundant.append(index)
                continue
        selected.append(index)
        changes.append(change)
        last_kept = measurements.thumbnails[index]

    if len(selected) < config.min_selected_frames:
        raise SelectionError(
            f"Only {len(selected)} usable frame(s) out of {count} "
            f"({len(blurry)} blurry, {len(redundant)} near-duplicates); "
            f"at least {config.min_selected_frames} are needed"
        )
    return Selection(selected, changes, blurry, redundant, median, cutoff)
