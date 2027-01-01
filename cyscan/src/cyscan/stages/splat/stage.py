"""Splat stage: turns the cut-out frames into a realistic Gaussian splat of the object alone.

Writes 06_splat/splat.ply, depth/<frame>.npz, preview.jpg and splat.json (last), and 07_exports/model.splat.
Everything is in the depth stage's world; splat.json carries the transform to metres if the run has a scale.
"""

import json
import logging
import shutil
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from cyscan.config import SplatConfig
from cyscan.fileio import write_json_atomically
from cyscan.run import Run
from cyscan.stages.depth.reader import load_depth_stage
from cyscan.stages.masks.stage import _frames, load_masks
from cyscan.stages.splat.files import write_ply, write_web_splat
from cyscan.stages.splat.train import SplatError

logger = logging.getLogger(__name__)

STAGE_DIR = "06_splat"
SPLAT_JSON = "splat.json"
SPLAT_PLY = "splat.ply"
DEPTH_DIR = "depth"
WEB_SPLAT = "model.splat"
EXPORT_DIR = "07_exports"
SCHEMA_VERSION = 1


@dataclass(frozen=True, eq=False)
class TrainingData:
    images: np.ndarray        # (N, h, w, 3) uint8, RGB
    masks: np.ndarray         # (N, h, w) bool
    intrinsics: np.ndarray    # for pixel centres at +0.5, as gsplat expects
    extrinsics: np.ndarray    # (N, 4, 4), world to camera
    points: np.ndarray
    point_colors: np.ndarray  # 0..1
    point_sizes: np.ndarray
    scene_size: float         # typical distance from the cameras to the object


def prepare(run_root: Path, loaded, settings: SplatConfig) -> TrainingData:
    prediction = loaded.prediction
    count, low_height, low_width = prediction.depth.shape
    paths, (full_width, full_height) = _frames(run_root, loaded.stems)
    shrink = min(1.0, settings.max_image_side / max(full_width, full_height))
    width, height = round(full_width * shrink), round(full_height * shrink)
    masks = load_masks(run_root, loaded.stems, width, height)
    if masks is None:
        raise SplatError("This run has no masks. Run 'cyscan masks' first.")

    images = np.empty((count, height, width, 3), dtype=np.uint8)
    points, colors = [], []
    extrinsics = np.asarray(prediction.extrinsics, dtype=np.float64)
    v, u = np.mgrid[0:low_height, 0:low_width]
    for i, path in enumerate(paths):
        image = cv2.imread(str(path))
        if image is None:
            raise SplatError(f"Cannot read the frame image {path}")
        images[i] = cv2.cvtColor(cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        small = cv2.resize(masks[i].astype(np.uint8) * 255, (low_width, low_height), interpolation=cv2.INTER_AREA) > 0
        depth, k = prediction.depth[i].astype(np.float64), prediction.intrinsics[i].astype(np.float64)
        use = ndimage.binary_erosion(small) & np.isfinite(depth) & (depth > 0)
        d = depth[use]
        camera = np.stack([(u[use] - k[0, 2]) / k[0, 0] * d, (v[use] - k[1, 2]) / k[1, 1] * d, d], axis=1)
        points.append((camera - extrinsics[i, :3, 3]) @ extrinsics[i, :3, :3])
        colors.append(cv2.resize(images[i], (low_width, low_height), interpolation=cv2.INTER_AREA)[use] / 255)
    points, colors = np.concatenate(points), np.concatenate(colors)
    if len(points) < 100:
        raise SplatError("The masks leave almost no depth to start from")
    center = np.median(points, axis=0)
    away = np.linalg.norm(points - center, axis=1)
    kept = np.flatnonzero(away <= np.percentile(away, 99))
    if len(kept) > settings.start_points:
        kept = np.random.default_rng(0).choice(kept, settings.start_points, replace=False)
    points, colors = points[kept], colors[kept]
    centres = -np.einsum("nji,nj->ni", extrinsics[:, :3, :3], extrinsics[:, :3, 3])
    scene_size = float(np.linalg.norm(centres - center, axis=1).mean())
    sizes = cKDTree(points).query(points, 4)[0][:, 1:].mean(axis=1).clip(1e-4 * scene_size)

    intrinsics = prediction.intrinsics.astype(np.float64).copy()
    for axis, ratio in ((0, width / low_width), (1, height / low_height)):
        intrinsics[:, axis, axis] *= ratio
        intrinsics[:, axis, 2] = ratio * (intrinsics[:, axis, 2] + 0.5)
    return TrainingData(images, masks, intrinsics, extrinsics, points, colors, sizes, scene_size)


def _clean(splats, data: TrainingData, settings: SplatConfig):
    """Drops what cannot be seen, is far too large for this object, or floats away from it."""
    opacity, size = 1 / (1 + np.exp(-splats.opacities)), np.exp(splats.scales).max(axis=1)
    low, high = np.percentile(data.points, [0.5, 99.5], axis=0)
    room = 0.25 * (high - low).max()
    keep = ((opacity > settings.min_opacity) & (size < 0.1 * np.linalg.norm(high - low))
            & ((splats.means > low - room) & (splats.means < high + room)).all(axis=1)
            & np.isfinite(splats.means).all(axis=1))
    return splats.keep(keep)


def run_splat(run: Run, train, trainer_info: dict, settings: SplatConfig, overwrite: bool = False) -> dict:
    started = time.monotonic()
    folder = run.root / STAGE_DIR
    if folder.exists() and any(folder.iterdir()) and not overwrite:
        raise FileExistsError(f"{folder} already contains files; use --overwrite to replace them")
    loaded = load_depth_stage(run.root)
    data = prepare(run.root, loaded, settings)
    try:
        result = train(data)
    except SplatError:
        raise
    except Exception as error:  # out of memory, a CUDA problem, ...
        raise SplatError(f"The splat training failed ({type(error).__name__}): {error}") from error
    trained = result["splats"]
    splats = _clean(trained, data, settings)
    if len(splats) == 0:
        raise SplatError("Nothing was left after cleaning the splat")

    if folder.exists():
        shutil.rmtree(folder)  # only this stage's own output, and only with overwrite
    folder, exports = run.stage_dir(STAGE_DIR), run.stage_dir(EXPORT_DIR)
    (folder / DEPTH_DIR).mkdir()
    write_ply(folder / SPLAT_PLY, splats)
    write_web_splat(exports / WEB_SPLAT, splats)
    intrinsics = data.intrinsics.copy()
    intrinsics[:, :2, 2] -= 0.5  # back to pixel centres at whole numbers, as in the depth stage
    frames = []
    for i, depth in sorted(result["depths"].items()):
        stem = loaded.stems[i]
        np.savez_compressed(folder / DEPTH_DIR / f"{stem}.npz", depth=depth)
        frames.append({"stem": stem, "intrinsics": intrinsics[i].tolist(),
                       "extrinsics": np.asarray(result["extrinsics"][i], dtype=float).tolist()})
    if result["pictures"]:
        rows = [np.hstack([cv2.resize(p[k], None, fx=0.45, fy=0.45, interpolation=cv2.INTER_AREA)
                           for p in result["pictures"]]) for k in (1, 2)]
        cv2.imwrite(str(folder / "preview.jpg"), cv2.cvtColor(np.vstack(rows), cv2.COLOR_RGB2BGR))
    height, width = data.masks.shape[1:]
    document = {
        "schema_version": SCHEMA_VERSION, "run_id": run.run_id, "created_utc": datetime.now(timezone.utc).isoformat(),
        "trainer": trainer_info, "settings": asdict(settings), "image_size": {"width": width, "height": height},
        "splats": len(splats), "splats_removed": len(trained) - len(splats), "metrics": result["metrics"],
        "held_out_frames": [loaded.stems[i] for i in result["held_out"]],
        "preview_frames": [loaded.stems[p[0]] for p in result["pictures"]],
        "frames": frames, "files": {"full": f"{STAGE_DIR}/{SPLAT_PLY}", "web": f"{EXPORT_DIR}/{WEB_SPLAT}"},
        "timing": {"training_s": result["seconds"], "total_s": round(time.monotonic() - started, 2)},
        "peak_gpu_gb": result["peak_gpu_gb"],
    }
    write_json_atomically(folder / SPLAT_JSON, document)
    logger.info("Splat: %d splats, %s", len(splats), result["metrics"])
    return document


def load_splat_depth(run_root: Path):
    """(stems, depths, intrinsics, extrinsics) as rendered from the splat, or None if there is no finished splat."""
    folder = Path(run_root) / STAGE_DIR
    try:
        document = json.loads((folder / SPLAT_JSON).read_text())
    except FileNotFoundError:
        return None
    except json.JSONDecodeError as error:
        raise SplatError(f"{folder / SPLAT_JSON} is not valid JSON: {error}") from error
    if document.get("schema_version") != SCHEMA_VERSION:
        raise SplatError(f"{folder / SPLAT_JSON} is not a splat record this version understands")
    frames, depths = document["frames"], []
    for frame in frames:
        try:
            with np.load(folder / DEPTH_DIR / f"{frame['stem']}.npz", allow_pickle=False) as file:
                depths.append(file["depth"])
        except (OSError, ValueError, KeyError) as error:
            raise SplatError(f"The splat's depth of frame {frame['stem']} is missing or unreadable") from error
    return ([f["stem"] for f in frames], np.stack(depths),
            np.array([f["intrinsics"] for f in frames]), np.array([f["extrinsics"] for f in frames]))
