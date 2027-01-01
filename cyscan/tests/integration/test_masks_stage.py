import json

import cv2
import numpy as np
import pytest

from cyscan import cli
from cyscan.config import MasksConfig
from cyscan.stages.depth.contract import DepthPrediction
from cyscan.stages.depth.stage import ModelInfo, run_depth
from cyscan.stages.masks.locate import LocateError, box_prompt, locate_object, point_prompts
from cyscan.stages.masks.sam2_adapter import MaskError, load_sam2
from cyscan.stages.masks.stage import _suspicious, load_masks, run_masks

SETTINGS = MasksConfig("facebook/sam2.1-hiera-small", "abc", "auto", 4)


def scene(shape_scene, with_box=True):
    """The 30 x 20 x 40 cm box on a floor, with a second, larger box a metre away. Returns prediction and true masks."""
    slab = {"type": "box", "lower": (-3, -3, -0.1), "upper": (3, 3, 0)}
    other = {"type": "box", "lower": (0.9, -0.5, 0), "upper": (1.3, 0.5, 0.5)}
    depths, masks, poses = [], [], [p for p in shape_scene.cameras() if (-p[:3, :3].T @ p[:3, 3])[0] < 0.65]
    for pose in poses:
        layers = [shape_scene.render(s, pose) for s in ([shape_scene.box] if with_box else []) + [slab, other]]
        layers = [np.where(d > 0, d, np.inf) for d in layers]
        nearest = np.min(layers, axis=0)
        masks.append(np.isfinite(layers[0]) & (layers[0] <= nearest))
        depths.append(np.where(np.isfinite(nearest), nearest, 0))
    n = len(poses)
    return DepthPrediction(np.stack(depths).astype(np.float32), np.ones((n, 120, 160), np.float32),
                           np.stack(poses).astype(np.float32),
                           np.tile(shape_scene.intrinsics.astype(np.float32), (n, 1, 1))), masks


@pytest.fixture
def scene_run(bare_run, shape_scene):
    prediction, masks = scene(shape_scene)
    folder, entries = bare_run.stage_dir("01_frames"), []
    for i in range(len(masks)):
        cv2.imwrite(str(folder / f"{i:06d}.png"), np.zeros((240, 320, 3), np.uint8))
        entries.append({"file": f"{i:06d}.png", "original_index": i, "timestamp_s": i / 30})
    (folder / "frames.json").write_text(json.dumps({
        "schema_version": 1, "run_id": bare_run.run_id, "image_size": {"width": 320, "height": 240}, "frames": entries}))
    run_depth(bare_run, lambda paths: prediction, ModelInfo("fake", "none", "test", "test", "relative", "cpu"))
    return bare_run, masks


def test_the_object_is_found_and_the_floor_and_neighbour_are_not(shape_scene):
    prediction, masks = scene(shape_scene)
    located = locate_object(prediction)
    assert located.up @ [0, 0, 1] > 0.999
    assert (np.abs(located.cells[:, :2]) < 0.2).all() and 0.02 < located.cells[:, 2].min() < located.cells[:, 2].max() < 0.43
    for i in range(0, len(masks), 3):
        rows, cols = np.nonzero(masks[i])
        assert np.abs(np.array(box_prompt(located, prediction, i))
                      - [cols.min(), rows.min(), cols.max(), rows.max()]).max() < 9
        points = point_prompts(located, prediction, i)
        assert len(points) >= 3 and all(masks[i][int(y), int(x)] for x, y in points)


def test_an_empty_floor_is_reported(shape_scene):
    prediction, _ = scene(shape_scene, with_box=False)
    prediction.depth[:, :, :][prediction.depth > 1.1] = 0  # the neighbour is out of range too
    with pytest.raises(LocateError):
        locate_object(prediction)


def test_masks_are_saved_at_frame_size_and_read_back(scene_run):
    run, truth = scene_run
    seen = {}

    def segment(paths, prompts):
        seen.update(prompts)
        return truth

    document = run_masks(run, segment, {"checkpoint": "fake"}, SETTINGS)
    assert len(seen) == 4 and all(0 <= v <= 1 for p in seen.values() for v in p["box"])
    assert cv2.imread(str(run.root / "03_masks" / "000000.png"), 0).shape == (240, 320)
    assert json.loads((run.root / "03_masks" / "masks.json").read_text()) == document
    back = load_masks(run.root, [f"{i:06d}" for i in range(len(truth))], 160, 120)
    assert np.mean(back != np.stack(truth)) < 0.01
    with pytest.raises(FileExistsError, match="--overwrite"):
        run_masks(run, segment, {}, SETTINGS)
    run_masks(run, segment, {}, SETTINGS, overwrite=True)


@pytest.mark.parametrize("result, message", [
    (lambda truth: truth[:-1], "returned"),
    (lambda truth: [np.zeros_like(m) for m in truth], "found nothing"),
])
def test_unusable_masks_are_refused_and_nothing_is_written(scene_run, result, message):
    run, truth = scene_run
    with pytest.raises(MaskError, match=message):
        run_masks(run, lambda paths, prompts: result(truth), {}, SETTINGS)
    assert not (run.root / "03_masks").exists() and load_masks(run.root, [], 4, 4) is None


def test_a_mask_that_suddenly_changes_size_is_noticed():
    areas = np.full(20, 0.1)
    assert _suspicious(areas) == []
    areas[7], areas[0] = 0.02, 0.0
    assert _suspicious(areas) == [0, 7]


def test_unknown_checkpoints_are_refused():
    with pytest.raises(MaskError, match="checked license"):
        load_sam2(MasksConfig("someone/other-model", "x", "auto", 8))


def test_the_command_reports_a_run_without_depth(frames_run, monkeypatch):
    monkeypatch.setattr(cli, "load_sam2", lambda settings: (None, {}))
    assert cli.main(["masks", frames_run.run_id]) == 1
