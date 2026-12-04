"""Reads a finished depth stage back from disk and checks it against the contract."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from cyscan.stages.depth.contract import (
    CAMERAS_JSON,
    CONF_DIR,
    DEPTH_DIR,
    DEPTH_JSON,
    SCHEMA_VERSION,
    STAGE_DIR,
    DepthContractError,
    DepthPrediction,
    validate_prediction,
)


@dataclass(frozen=True, eq=False)
class LoadedDepth:
    stems: list[str]
    original_indices: list[int]
    prediction: DepthPrediction
    document: dict


def _read_json(path: Path, what: str) -> dict:
    try:
        data = json.loads(path.read_text())
    except FileNotFoundError:
        raise DepthContractError(f"{what} is missing: {path}") from None
    except json.JSONDecodeError as error:
        raise DepthContractError(
            f"{what} is not valid JSON ({path}): {error}"
        ) from error
    if not isinstance(data, dict) or data.get("schema_version") != SCHEMA_VERSION:
        raise DepthContractError(
            f"{what} has an unsupported schema version "
            f"(expected {SCHEMA_VERSION}): {path}"
        )
    return data


def _load_array(path: Path) -> np.ndarray:
    try:
        return np.load(path, allow_pickle=False)
    except FileNotFoundError:
        raise DepthContractError(f"Missing file: {path}") from None
    except (ValueError, OSError, EOFError) as error:
        raise DepthContractError(f"Could not read {path}: {error}") from error


def _check_folder(stage_dir: Path, folder: str, stems: list[str]) -> None:
    path = stage_dir / folder
    if not path.is_dir():
        raise DepthContractError(f"Missing folder: {path}")
    on_disk = {item.name for item in path.iterdir()}
    expected = {f"{stem}.npy" for stem in stems}
    missing = sorted(expected - on_disk)
    extra = sorted(on_disk - expected)
    if missing:
        raise DepthContractError(
            f"{folder}/ is missing {len(missing)} file(s), "
            f"for example {missing[0]}"
        )
    if extra:
        raise DepthContractError(
            f"{folder}/ holds {len(extra)} file(s) that "
            f"{CAMERAS_JSON} does not list, for example {extra[0]}"
        )


def load_depth_stage(run_root) -> LoadedDepth:
    """Load the depth stage of a run and re-validate it."""
    stage_dir = Path(run_root) / STAGE_DIR
    if not stage_dir.is_dir():
        raise DepthContractError(
            f"This run has no depth stage ({stage_dir} does not exist)"
        )

    document = _read_json(
        stage_dir / DEPTH_JSON,
        f"{DEPTH_JSON} (the stage is incomplete without it)",
    )
    cameras = _read_json(stage_dir / CAMERAS_JSON, CAMERAS_JSON)
    try:
        entries = cameras["cameras"]
        if not isinstance(entries, list) or not entries:
            raise ValueError("no cameras are listed")
        stems = [entry["file"] for entry in entries]
        indices = [int(entry["original_index"]) for entry in entries]
        extrinsics = np.array(
            [entry["extrinsic_w2c"] for entry in entries],
            dtype=np.float32,
        )
        intrinsics = np.array(
            [entry["intrinsic"] for entry in entries],
            dtype=np.float32,
        )
        width = cameras["depth_image_size"]["width"]
        height = cameras["depth_image_size"]["height"]
    except (KeyError, TypeError, ValueError) as error:
        raise DepthContractError(
            f"{CAMERAS_JSON} is malformed: {error!r}"
        ) from error

    _check_folder(stage_dir, DEPTH_DIR, stems)
    _check_folder(stage_dir, CONF_DIR, stems)
    depth_maps = [
        _load_array(stage_dir / DEPTH_DIR / f"{stem}.npy")
        for stem in stems
    ]
    conf_maps = [
        _load_array(stage_dir / CONF_DIR / f"{stem}.npy")
        for stem in stems
    ]
    if any(
        array.ndim != 2
        for array in depth_maps + conf_maps
    ):
        raise DepthContractError(
            "Every saved depth and confidence map must be "
            "a 2-dimensional array"
        )
    try:
        depth = np.stack(depth_maps)
        confidence = np.stack(conf_maps)
    except ValueError as error:
        raise DepthContractError(
            f"The saved maps do not all have the same size: {error}"
        ) from error

    if depth.shape[1:] != (height, width):
        raise DepthContractError(
            f"{CAMERAS_JSON} says the depth maps are "
            f"{width}x{height} but the files are "
            f"{depth.shape[2]}x{depth.shape[1]}"
        )
    if document.get("depth_image_size") != cameras["depth_image_size"]:
        raise DepthContractError(
            f"{DEPTH_JSON} and {CAMERAS_JSON} disagree "
            "about the depth image size"
        )

    prediction = DepthPrediction(
        depth,
        confidence,
        extrinsics,
        intrinsics,
        meta=document.get("model_run", {}),
    )
    validate_prediction(prediction, expected_frames=len(stems))
    return LoadedDepth(
        stems=stems,
        original_indices=indices,
        prediction=prediction,
        document=document,
    )
