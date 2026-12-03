from collections.abc import Iterable, Iterator
from dataclasses import dataclass

import cv2
import numpy as np

from cyscan.stages.preprocess.frame_reader import Frame

ANALYSIS_WIDTH = 640
THUMBNAIL_WIDTH = 64


@dataclass(frozen=True)
class FrameScore:
    index: int
    timestamp_s: float
    sharpness: float
    diff_from_previous: float | None


def _check_image(image) -> None:
    if (not isinstance(image, np.ndarray) or image.dtype != np.uint8
            or image.ndim != 3 or image.shape[2] != 3 or image.size == 0):
        raise ValueError("Expected a non-empty height x width x 3 uint8 (BGR) image")


def sharpness(image: np.ndarray) -> float:
    """Variance of the Laplacian of the grey image, measured at a fixed width."""
    _check_image(image)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape
    if width > ANALYSIS_WIDTH:
        new_height = max(1, round(height * ANALYSIS_WIDTH / width))
        gray = cv2.resize(gray, (ANALYSIS_WIDTH, new_height), interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def thumbnail(image: np.ndarray) -> np.ndarray:
    """A tiny grey version of the frame, used for comparing frames cheaply."""
    _check_image(image)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape
    size = (THUMBNAIL_WIDTH, max(1, round(height * THUMBNAIL_WIDTH / width)))
    return cv2.resize(gray, size, interpolation=cv2.INTER_AREA)


def thumbnail_difference(a: np.ndarray, b: np.ndarray) -> float:
    """Average pixel difference between two thumbnails, from 0 (identical) to 1 (black vs white)."""
    if a.shape != b.shape:
        raise ValueError(f"Thumbnails must be the same size, got {a.shape} and {b.shape}")
    return float(np.abs(a.astype(np.int16) - b.astype(np.int16)).mean() / 255)


def analyze_frames(frames: Iterable[Frame]) -> Iterator[FrameScore]:
    """Score frames one at a time. Only the previous thumbnail is kept in memory."""
    previous = None
    for frame in frames:
        small = thumbnail(frame.image)
        difference = None if previous is None else thumbnail_difference(previous, small)
        yield FrameScore(frame.index, frame.timestamp_s, sharpness(frame.image), difference)
        previous = small
