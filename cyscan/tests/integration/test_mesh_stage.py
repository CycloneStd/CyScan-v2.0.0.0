import json
from dataclasses import replace

import cv2
import numpy as np
import pytest

from cyscan.cli import main
from cyscan.config import MeshConfig
from cyscan.stages.depth.contract import DepthContractError, DepthPrediction
from cyscan.stages.depth.stage import ModelInfo, run_depth
from cyscan.stages.geometry.fusion import GeometryError
from cyscan.stages.geometry.mesh import run_mesh

SETTINGS = MeshConfig(voxel_size_m=0.005, sdf_trunc_m=0.015, depth_trunc_m=3.0, conf_drop_percent=0, depth_kind="z",
                      region_min_m=[-0.3, -0.3, 0.01], region_max_m=[0.3, 0.3, 0.6], min_component_fraction=0.05)
SCALE = 2.5  # metres per model unit


@pytest.fixture
def box_run(bare_run, shape_scene):
    """A run whose depth and scale stages describe a 30 x 20 x 40 cm orange box, in the model's own units."""
    def build(kind="z"):
        rotation, shift = cv2.Rodrigues(np.array([0.3, -0.5, 0.8]))[0], np.array([1.0, -2.0, 0.5])
        width, height = shape_scene.size
        folder, entries, depths, poses = bare_run.stage_dir("01_frames"), [], [], []
        for i, metric in enumerate(shape_scene.cameras()):
            name = f"{i:06d}.png"
            picture = np.zeros((2 * height, 2 * width, 3), np.uint8)
            picture[:] = (0, 128, 255)  # orange, in OpenCV's blue-green-red order
            cv2.imwrite(str(folder / name), picture)
            entries.append({"file": name, "original_index": i, "timestamp_s": i / 30})
            depths.append(shape_scene.render(shape_scene.box, metric, kind) / SCALE)
            pose = np.eye(4)
            pose[:3, :3] = metric[:3, :3] @ rotation
            pose[:3, 3] = (metric[:3, 3] + metric[:3, :3] @ shift) / SCALE
            poses.append(pose)
        (folder / "frames.json").write_text(json.dumps({
            "schema_version": 1, "run_id": bare_run.run_id,
            "image_size": {"width": 2 * width, "height": 2 * height}, "frames": entries}))
        count = len(entries)
        prediction = DepthPrediction(
            np.stack(depths).astype(np.float32), np.ones((count, height, width), np.float32),
            np.stack(poses).astype(np.float32), np.tile(shape_scene.intrinsics.astype(np.float32), (count, 1, 1)))
        run_depth(bare_run, lambda paths: prediction,
                  ModelInfo("fake-box-model", "none", "test", "test", "relative", "cpu"))
        matrix = np.eye(4)
        matrix[:3, :3], matrix[:3, 3] = SCALE * rotation, shift
        (bare_run.stage_dir("04_geometry") / "scale.json").write_text(
            json.dumps({"schema_version": 1, "model_to_metric": matrix.tolist()}))
        return bare_run
    return build


def test_a_run_without_a_depth_stage_is_reported(frames_run):
    with pytest.raises(DepthContractError, match="no depth stage"):
        run_mesh(frames_run, SETTINGS)


def test_a_run_without_a_scale_fails_cleanly(depth_run, capsys):
    with pytest.raises(GeometryError, match="cyscan scale"):
        run_mesh(depth_run, SETTINGS)
    assert main(["mesh", depth_run.run_id]) == 1
    assert not (depth_run.root / "05_mesh").exists()


def test_a_region_with_too_many_voxels_is_refused(depth_run):
    with pytest.raises(GeometryError, match="voxels"):
        run_mesh(depth_run, replace(SETTINGS, voxel_size_m=0.0005))


def test_the_box_comes_out_true_to_size_and_coloured(box_run):
    o3d = pytest.importorskip("open3d")
    run = box_run()
    document = run_mesh(run, SETTINGS)
    # the region starts 1 cm above the floor, so 39 of the 40 cm are left
    assert np.abs(np.array(document["mesh"]["extent_m"]) - [0.30, 0.20, 0.39]).max() < 0.016
    assert document["warnings"] == []
    assert json.loads((run.root / "05_mesh" / "mesh.json").read_text()) == document

    ply = o3d.io.read_triangle_mesh(str(run.root / "05_mesh" / "mesh.ply"))
    assert np.allclose(np.median(np.asarray(ply.vertex_colors), axis=0), [1.0, 0.5, 0.0], atol=0.02)
    glb = o3d.io.read_triangle_mesh(str(run.root / "07_exports" / "model.glb"))  # an independent reader
    x, y, z = document["mesh"]["extent_m"]
    assert np.allclose(np.ptp(np.asarray(glb.vertices), axis=0), [x, z, y], atol=1e-4)
    assert len(glb.triangles) == document["mesh"]["triangles"]


def test_ray_depths_give_the_same_box(box_run):
    pytest.importorskip("open3d")
    document = run_mesh(box_run("ray"), replace(SETTINGS, depth_kind="ray"))
    assert np.abs(np.array(document["mesh"]["extent_m"]) - [0.30, 0.20, 0.39]).max() < 0.016


def test_a_region_that_cuts_the_object_gives_a_warning(box_run):
    pytest.importorskip("open3d")
    document = run_mesh(box_run(), replace(SETTINGS, region_max_m=[0.05, 0.3, 0.6]))
    assert "+x" in document["warnings"][0]


def test_the_command_works_and_refuses_to_overwrite(box_run, capsys):
    pytest.importorskip("open3d")
    run = box_run()
    assert main(["mesh", run.run_id]) == 0
    assert "model.glb" in capsys.readouterr().out
    assert main(["mesh", run.run_id]) == 1
    assert main(["mesh", run.run_id, "--overwrite"]) == 0


def test_masks_keep_everything_else_out_of_the_mesh(box_run):
    pytest.importorskip("open3d")
    run = box_run()
    whole = run_mesh(run, SETTINGS)
    folder = run.stage_dir("03_masks")
    for path in (run.root / "01_frames").glob("*.png"):
        mask = np.zeros((240, 320), np.uint8)
        mask[:120] = 255  # pretend only the upper half of every picture is the object
        cv2.imwrite(str(folder / path.name), mask)
    (folder / "masks.json").write_text("{}")
    masked = run_mesh(run, SETTINGS, overwrite=True)
    assert masked["masks_used"] and not whole["masks_used"]
    assert masked["mesh"]["triangles"] < 0.8 * whole["mesh"]["triangles"]
    assert not run_mesh(run, replace(SETTINGS, use_masks=False), overwrite=True)["masks_used"]


def test_the_splats_depth_is_used_when_there_is_one(box_run):
    pytest.importorskip("open3d")
    run = box_run()
    from cyscan.stages.depth.reader import load_depth_stage
    loaded = load_depth_stage(run.root)
    folder = run.stage_dir("06_splat")
    (folder / "depth").mkdir()
    frames = []
    for i, stem in enumerate(loaded.stems):
        np.savez_compressed(folder / "depth" / f"{stem}.npz", depth=loaded.prediction.depth[i])
        frames.append({"stem": stem, "intrinsics": loaded.prediction.intrinsics[i].tolist(),
                       "extrinsics": loaded.prediction.extrinsics[i].tolist()})
    (folder / "splat.json").write_text(json.dumps({"schema_version": 1, "frames": frames}))
    with_splat = run_mesh(run, SETTINGS)
    without = run_mesh(run, replace(SETTINGS, use_splat=False), overwrite=True)
    assert (with_splat["depth_source"], without["depth_source"]) == ("splat", "depth stage")
    assert np.allclose(with_splat["mesh"]["extent_m"], without["mesh"]["extent_m"], atol=0.012)
