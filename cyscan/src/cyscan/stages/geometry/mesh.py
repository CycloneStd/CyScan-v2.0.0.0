"""Mesh stage: fuses the depth maps of a run into one true-to-size mesh and exports it as a .glb file.

Needs the depth stage and the scale stage. Works in the marker's world (metres, origin at the marker's
centre, z up). Only the box given by region_min_m and region_max_m is reconstructed: that is what removes
the floor and the background when the run has no masks. If the run has a splat, its depth is used instead.
"""

import json
import logging
import os
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from cyscan.config import MeshConfig
from cyscan.fileio import write_json_atomically
from cyscan.run import Run
from cyscan.stages.depth.reader import load_depth_stage
from cyscan.stages.geometry.fusion import (
    FusionSettings, GeometryError, _open3d, clean_mesh, crop_to_box, fuse_depth_maps, mask_low_confidence,
    mesh_summary, ray_to_z_depth, to_metric_cameras,
)
from cyscan.stages.geometry.glb import write_glb
from cyscan.stages.geometry.scale import SCALE_JSON
from cyscan.stages.geometry.scale import SCHEMA_VERSION as SCALE_SCHEMA_VERSION
from cyscan.stages.geometry.scale import STAGE_DIR as SCALE_DIR
from cyscan.stages.masks.stage import load_masks
from cyscan.stages.splat.stage import load_splat_depth
from cyscan.stages.preprocess.stage import FRAMES_JSON
from cyscan.stages.preprocess.stage import STAGE_DIR as FRAMES_DIR

logger = logging.getLogger(__name__)

STAGE_DIR = "05_mesh"
EXPORT_DIR = "07_exports"
MESH_PLY = "mesh.ply"
MESH_JSON = "mesh.json"
MODEL_GLB = "model.glb"
SCHEMA_VERSION = 1


def _read_scale(run_root: Path) -> dict:
    path = run_root / SCALE_DIR / SCALE_JSON
    try:
        document = json.loads(path.read_text())
    except FileNotFoundError:
        raise GeometryError(f"This run has no scale ({path} is missing). Run 'cyscan scale' first.") from None
    except json.JSONDecodeError as error:
        raise GeometryError(f"{path} is not valid JSON: {error}") from error
    if (not isinstance(document, dict) or document.get("schema_version") != SCALE_SCHEMA_VERSION
            or "model_to_metric" not in document):
        raise GeometryError(f"{path} is not a scale record this version understands")
    return document


def _load_colors(run_root: Path, stems, width: int, height: int) -> np.ndarray:
    """The frames of the depth stage, shrunk to the size of the depth maps, as RGB."""
    path = run_root / FRAMES_DIR / FRAMES_JSON
    try:
        files = {Path(entry["file"]).stem: entry["file"] for entry in json.loads(path.read_text())["frames"]}
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise GeometryError(f"Cannot read the frame list {path}: {error!r}") from error
    colors = np.empty((len(stems), height, width, 3), dtype=np.uint8)
    for i, stem in enumerate(stems):
        if stem not in files:
            raise GeometryError(f"Frame {stem} is in the depth stage but not in frames.json")
        image = cv2.imread(str(run_root / FRAMES_DIR / files[stem]))
        if image is None:
            raise GeometryError(f"Cannot read the frame image {files[stem]}")
        small = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
        colors[i] = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
    return colors


def run_mesh(run: Run, settings: MeshConfig, overwrite: bool = False) -> dict:
    """Build the mesh of a run. Writes 05_mesh/mesh.ply, 07_exports/model.glb, and mesh.json last."""
    started = time.monotonic()
    outputs = [run.root / STAGE_DIR / MESH_JSON, run.root / STAGE_DIR / MESH_PLY, run.root / EXPORT_DIR / MODEL_GLB]
    existing = [path for path in outputs if path.exists()]
    if existing and not overwrite:
        raise FileExistsError(f"{existing[0]} already exists; use --overwrite to replace it")

    lower, upper = np.array(settings.region_min_m, float), np.array(settings.region_max_m, float)
    try:
        fusion = FusionSettings(
            voxel_size_m=settings.voxel_size_m, sdf_trunc_m=settings.sdf_trunc_m,
            depth_trunc_m=settings.depth_trunc_m, conf_drop_percent=settings.conf_drop_percent,
            volume_origin_m=tuple(lower.tolist()), volume_length_m=float((upper - lower).max()),
        )
    except ValueError as error:
        raise GeometryError(f"The mesh settings do not work together: {error}") from error

    loaded = load_depth_stage(run.root)
    scale_document = _read_scale(run.root)
    prediction = loaded.prediction
    splat = load_splat_depth(run.root) if settings.use_splat else None
    if splat is None:
        stems, model_depth, intrinsics, extrinsics = (
            loaded.stems, prediction.depth, prediction.intrinsics, prediction.extrinsics)
    else:
        stems, model_depth, intrinsics, extrinsics = splat
    try:
        cameras, scale = to_metric_cameras(extrinsics, scale_document["model_to_metric"])
    except ValueError as error:
        raise GeometryError(f"The matrix in {SCALE_JSON} is unusable: {error}") from error

    count, height, width = model_depth.shape
    masks = load_masks(run.root, stems, width, height) if settings.use_masks else None
    depths = np.empty((count, height, width), dtype=np.float32)
    for i in range(count):
        depth = model_depth[i]
        if splat is None and settings.depth_kind == "ray":  # the splat's depth is always z
            depth = ray_to_z_depth(depth, intrinsics[i])
        if masks is not None:
            depth = np.where(masks[i], depth, 0.0)
        if splat is None:
            depth = mask_low_confidence(depth, prediction.confidence[i], settings.conf_drop_percent)
        depths[i] = scale * depth

    mesh = fuse_depth_maps(depths, intrinsics, cameras, fusion,
                           _load_colors(run.root, stems, width, height))
    mesh = clean_mesh(crop_to_box(mesh, lower, upper), settings.min_component_fraction)
    if len(mesh.triangles) == 0:
        raise GeometryError("Nothing was left after cleaning the mesh")
    summary = mesh_summary(mesh)

    warnings = []
    low, high = np.array(summary["bbox_min_m"]), np.array(summary["bbox_max_m"])
    margin = 2 * settings.voxel_size_m
    # the bottom is left out: the region is meant to cut the object off just above the floor
    sides = [f"{sign}{axis}" for k, axis in enumerate("xyz") for sign, touching in
             (("-", low[k] - lower[k] < margin and axis != "z"), ("+", upper[k] - high[k] < margin)) if touching]
    if sides:
        warnings.append(f"The mesh reaches the edge of the region ({', '.join(sides)}): either the object is cut "
                        "off or background is included; adjust mesh.region_min_m and mesh.region_max_m")

    stage_dir, export_dir = run.stage_dir(STAGE_DIR), run.stage_dir(EXPORT_DIR)
    (stage_dir / MESH_JSON).unlink(missing_ok=True)  # until the new one is written, the stage is incomplete
    temp = stage_dir / "mesh.tmp.ply"                # Open3D picks the format from the ending
    if not _open3d().io.write_triangle_mesh(str(temp), mesh):
        raise OSError(f"Could not write {temp}")
    os.replace(temp, stage_dir / MESH_PLY)
    write_glb(export_dir / MODEL_GLB, mesh.vertices, mesh.triangles, mesh.vertex_normals, mesh.vertex_colors)

    document = {
        "schema_version": SCHEMA_VERSION,
        "run_id": run.run_id,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "metric_frame": scale_document.get("metric_frame"),
        "scale_m_per_model_unit": scale,
        # only a record that holds a marker fit counts as evidence of the scale
        "scale_status": "scale-calibrated" if scale_document.get("fit") else "unscaled",
        "scale_created_utc": scale_document.get("created_utc"),
        "settings": asdict(settings),
        "frames": count,
        "masks_used": masks is not None,
        "depth_source": "depth stage" if splat is None else "splat",
        "mesh": summary,
        "files": {"mesh": f"{STAGE_DIR}/{MESH_PLY}", "export": f"{EXPORT_DIR}/{MODEL_GLB}"},
        "warnings": warnings,
        "timing": {"total_s": round(time.monotonic() - started, 2)},
    }
    write_json_atomically(stage_dir / MESH_JSON, document)
    for warning in warnings:
        logger.warning("Mesh check: %s", warning)
    logger.info("Mesh: %d triangles, %s m", summary["triangles"], np.round(summary["extent_m"], 3).tolist())
    return document
