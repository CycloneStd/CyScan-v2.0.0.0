"""Scale stage: uses the printed ArUco marker to turn the model's relative units into metres.

For every kept frame that shows the marker, the marker's known size tells us where the camera was, in
metres, relative to the marker. The depth stage tells us where the model thinks the same camera was, in
its own units. Fitting one set of positions onto the other gives the scale (metres per model unit) and
the rotation and shift between the model's world and the marker's world.

The marker's world: origin at the centre of the marker, x along its printed top edge, y up the page,
z out of the printed face (up, if the sheet lies flat on a table).
"""

import json
import logging
import time
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from cyscan.config import ScaleConfig
from cyscan.fileio import write_json_atomically
from cyscan.run import Run
from cyscan.stages.depth.reader import load_depth_stage
from cyscan.stages.geometry.marker import (
    MarkerError, camera_center_in_marker_frame, detect_marker, make_detector, marker_pose,
)
from cyscan.stages.geometry.similarity import Similarity, SimilarityError, estimate_similarity
from cyscan.stages.preprocess.stage import FRAMES_JSON
from cyscan.stages.preprocess.stage import STAGE_DIR as FRAMES_DIR

logger = logging.getLogger(__name__)

STAGE_DIR = "04_geometry"
SCALE_JSON = "scale.json"
SCHEMA_VERSION = 1
MARKER_DICTIONARY_NAME = "DICT_4X4_50"  # mirrors marker.MARKER_DICTIONARY, recorded in the output

# Limits for trimming and warnings. First guesses, to be checked against the first real run.
OUTLIER_FACTOR = 3.0          # a camera is an outlier if it is this many times worse than the median camera...
OUTLIER_FLOOR_RATIO = 0.005   # ...and also worse than this fraction of the camera-to-marker distance
WARN_FIT_ERROR_RATIO = 0.03
WARN_BASELINE_RATIO = 0.2     # cameras that moved less than this fraction of their distance constrain the scale poorly
WARN_JACKKNIFE_PCT = 2.0


class ScaleError(Exception):
    """Raised when the scale cannot be determined reliably."""


@dataclass(frozen=True)
class MarkerObservation:
    file: str
    original_index: int
    status: str  # "used", "marker not found", "pose failed: ...", "rejected: ...", "outlier in fit"
    reprojection_px: float | None = None
    ambiguity: float | None = None
    side_px: float | None = None


@dataclass(frozen=True, eq=False)
class MarkerFit:
    similarity: Similarity
    used: list[int]            # which of the input points the final fit used
    outliers: list[int]        # which input points were trimmed as outliers
    rmse_m: float
    median_distance_m: float
    error_ratio: float         # rmse as a fraction of the camera-to-marker distance
    baseline_m: float          # the largest distance between two cameras that saw the marker
    baseline_over_distance: float
    scale_jackknife_pct: float | None
    warnings: list[str]


def scale_intrinsics(k, from_size, to_size) -> np.ndarray:
    """Intrinsics of a picture of size `from_size` (width, height), rewritten for the same picture resized to `to_size`."""
    (from_w, from_h), (to_w, to_h) = from_size, to_size
    if min(from_w, from_h, to_w, to_h) <= 0:
        raise ValueError(f"Picture sizes must be positive, got {from_size} and {to_size}")
    sx, sy = to_w / from_w, to_h / from_h
    out = np.array(k, dtype=np.float64)
    out[0, 0] *= sx
    out[1, 1] *= sy
    out[0, 1] *= sx
    out[0, 2] = sx * (k[0][2] + 0.5) - 0.5   # pixel centres sit half a pixel inside the picture
    out[1, 2] = sy * (k[1][2] + 0.5) - 0.5
    return out


def camera_centers(extrinsics) -> np.ndarray:
    """Where each camera is, from world-to-camera poses: -R^T t."""
    extrinsics = np.asarray(extrinsics, dtype=np.float64)
    return -np.einsum("nji,nj->ni", extrinsics[:, :3, :3], extrinsics[:, :3, 3])


def _jackknife_pct(model: np.ndarray, marker: np.ndarray) -> float | None:
    """How much the scale changes when single cameras are left out, as a percentage of the scale."""
    scales = []
    for i in range(len(model)):
        keep = np.delete(np.arange(len(model)), i)
        try:
            scales.append(estimate_similarity(model[keep], marker[keep]).scale)
        except SimilarityError:
            continue
    if len(scales) < 3:
        return None
    s = np.array(scales)
    std = np.sqrt((len(s) - 1) / len(s) * np.sum((s - s.mean()) ** 2))
    return float(100 * std / s.mean())


def fit_to_marker(model_centres, marker_centres, settings: ScaleConfig) -> MarkerFit:
    """Fit the model's camera positions onto the positions measured from the marker."""
    model = np.asarray(model_centres, dtype=np.float64)
    marker = np.asarray(marker_centres, dtype=np.float64)
    if model.ndim != 2 or model.shape[1] != 3 or model.shape != marker.shape:
        raise ValueError(f"Expected two arrays of shape (N, 3), got {model.shape} and {marker.shape}")
    count = len(model)
    if count < settings.min_marker_frames:
        raise ScaleError(f"The marker was usable in only {count} frame(s); at least {settings.min_marker_frames} are needed")

    def fit(indices) -> Similarity:
        try:
            return estimate_similarity(model[indices], marker[indices])
        except SimilarityError as error:
            raise ScaleError(f"The camera positions cannot determine a scale: {error}") from error

    keep = np.arange(count)
    similarity = fit(keep)
    median_distance = float(np.median(np.linalg.norm(marker, axis=1)))  # the marker's centre is the origin

    # one trimming pass: drop cameras that disagree far more than the typical camera does
    residuals = np.linalg.norm(similarity.apply(model) - marker, axis=1)
    limit = max(OUTLIER_FACTOR * float(np.median(residuals)), OUTLIER_FLOOR_RATIO * median_distance)
    inliers = np.flatnonzero(residuals <= limit)
    outliers = [int(i) for i in np.flatnonzero(residuals > limit)]
    if outliers and len(inliers) >= settings.min_marker_frames:
        similarity, keep = fit(inliers), inliers
    else:
        outliers = []

    error_ratio = similarity.rmse / median_distance if median_distance > 0 else float("inf")
    if error_ratio > settings.max_fit_error_ratio:
        raise ScaleError(
            f"The model's camera positions and the marker's disagree by {similarity.rmse * 100:.1f} cm on average "
            f"({error_ratio:.0%} of the distance, limit {settings.max_fit_error_ratio:.0%}): "
            "the model's poses or the marker detections are unreliable"
        )

    used_marker = marker[keep]
    baseline = float(np.linalg.norm(used_marker[:, None, :] - used_marker[None, :, :], axis=2).max())
    baseline_ratio = baseline / median_distance if median_distance > 0 else 0.0
    jackknife = _jackknife_pct(model[keep], used_marker)

    warnings = []
    if baseline_ratio < WARN_BASELINE_RATIO:
        warnings.append(
            f"The cameras that saw the marker moved only {baseline_ratio:.0%} of their distance from it, "
            "so the scale is poorly constrained; walk further around the marker"
        )
    if error_ratio > WARN_FIT_ERROR_RATIO:
        warnings.append(f"The fit error is {error_ratio:.1%} of the distance, which is higher than expected")
    if jackknife is not None and jackknife > WARN_JACKKNIFE_PCT:
        warnings.append(f"The scale changes by about {jackknife:.1f}% when single frames are left out")

    return MarkerFit(
        similarity=similarity, used=[int(i) for i in keep], outliers=outliers, rmse_m=similarity.rmse,
        median_distance_m=median_distance, error_ratio=float(error_ratio), baseline_m=baseline,
        baseline_over_distance=float(baseline_ratio), scale_jackknife_pct=jackknife, warnings=warnings,
    )


def _frame_files(run_root: Path):
    frames_json = run_root / FRAMES_DIR / FRAMES_JSON
    try:
        document = json.loads(frames_json.read_text())
        files = {Path(entry["file"]).stem: entry["file"] for entry in document["frames"]}
        size = (int(document["image_size"]["width"]), int(document["image_size"]["height"]))
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise ScaleError(f"Cannot read the frame list {frames_json}: {error!r}") from error
    return files, size


def observe_markers(run_root: Path, loaded, settings: ScaleConfig):
    """Look for the marker in every frame of the depth stage.

    Returns (observations, positions of the frames that were used, marker-frame camera centres of those).
    """
    files, declared_size = _frame_files(run_root)
    depth_size = (loaded.document["depth_image_size"]["width"], loaded.document["depth_image_size"]["height"])
    detector = make_detector()
    size_m = settings.marker_size_cm / 100

    observations, used_positions, centres = [], [], []
    for position, stem in enumerate(loaded.stems):
        if stem not in files:
            raise ScaleError(f"Frame {stem} is in the depth stage but not in frames.json")
        name, original_index = files[stem], loaded.original_indices[position]
        path = run_root / FRAMES_DIR / name
        image = cv2.imread(str(path))
        if image is None:
            raise ScaleError(f"Cannot read the frame image {path}")
        height, width = image.shape[:2]
        if (width, height) != declared_size:
            raise ScaleError(
                f"{name} is {width}x{height} but frames.json says the frames are {declared_size[0]}x{declared_size[1]}"
            )

        corners = detect_marker(image, settings.marker_id, detector)
        if corners is None:
            observations.append(MarkerObservation(name, original_index, "marker not found"))
            continue
        k = scale_intrinsics(loaded.prediction.intrinsics[position], depth_size, (width, height))
        try:
            pose = marker_pose(corners, k, size_m)
        except (MarkerError, ValueError) as error:
            observations.append(MarkerObservation(name, original_index, f"pose failed: {error}"))
            continue

        problems = []
        if pose.reprojection_px > settings.max_reprojection_px:
            problems.append(f"corners fit badly ({pose.reprojection_px:.2f} px)")
        if pose.ambiguity < settings.min_ambiguity:
            problems.append(f"tilt ambiguous ({pose.ambiguity:.2f})")
        if pose.side_px < settings.min_side_px:
            problems.append(f"marker too small ({pose.side_px:.0f} px)")
        ambiguity = float(pose.ambiguity) if np.isfinite(pose.ambiguity) else None  # JSON cannot hold infinity
        status = ("rejected: " + ", ".join(problems)) if problems else "used"
        observations.append(MarkerObservation(
            name, original_index, status, float(pose.reprojection_px), ambiguity, float(pose.side_px)))
        if not problems:
            used_positions.append(position)
            centres.append(camera_center_in_marker_frame(pose))
    return observations, used_positions, np.array(centres).reshape(-1, 3)


def run_scale(run: Run, settings: ScaleConfig, overwrite: bool = False) -> dict:
    """Determine the scale of a run from its marker, and save it as 04_geometry/scale.json."""
    started = time.monotonic()
    target = run.root / STAGE_DIR / SCALE_JSON
    if target.exists() and not overwrite:
        raise FileExistsError(f"{target} already exists; use --overwrite to replace it (the old file is kept under a new name)")

    loaded = load_depth_stage(run.root)  # also re-validates the depth stage
    observations, used_positions, marker_centres = observe_markers(run.root, loaded, settings)
    logger.info("Marker usable in %d of %d frames", len(used_positions), len(observations))
    model_centres = camera_centers(loaded.prediction.extrinsics[used_positions])
    fit = fit_to_marker(model_centres, marker_centres, settings)

    for outlier in fit.outliers:  # one observation per frame, in frame order, so positions index the list
        position = used_positions[outlier]
        observations[position] = replace(observations[position], status="outlier in fit")

    document = {
        "schema_version": SCHEMA_VERSION,
        "run_id": run.run_id,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "marker": {"dictionary": MARKER_DICTIONARY_NAME, "id": settings.marker_id,
                   "size_m": settings.marker_size_cm / 100},
        "metric_frame": "metres; origin at the marker's centre, x along its printed top edge, "
                        "y up the page, z out of the printed face",
        "model_to_metric": fit.similarity.matrix().tolist(),
        "scale_m_per_model_unit": float(fit.similarity.scale),
        "intrinsics": "the depth stage's (the model's own estimate), rescaled to the frame size",
        "fit": {
            "frames_used": len(fit.used), "frames_total": len(observations), "outliers": len(fit.outliers),
            "rmse_m": float(fit.rmse_m), "median_distance_m": fit.median_distance_m,
            "error_ratio": fit.error_ratio, "baseline_m": fit.baseline_m,
            "baseline_over_distance": fit.baseline_over_distance, "scale_jackknife_pct": fit.scale_jackknife_pct,
        },
        "settings": asdict(settings),
        "warnings": fit.warnings,
        "observations": [asdict(o) for o in observations],
        "timing": {"total_s": round(time.monotonic() - started, 2)},
    }

    stage_dir = run.stage_dir(STAGE_DIR)
    if target.exists():  # only possible with overwrite=True: keep the old result
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f")
        target.replace(stage_dir / f"scale.replaced-{stamp}.json")
    write_json_atomically(target, document)

    for warning in fit.warnings:
        logger.warning("Scale check: %s", warning)
    logger.info("Scale: 1 model unit = %.4f m (marker %.1f cm); fit error %.2f cm",
                fit.similarity.scale, settings.marker_size_cm, fit.rmse_m * 100)
    return document