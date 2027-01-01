import json

import cv2
import numpy as np
import pytest

from cyscan.config import MasksConfig, SplatConfig
from cyscan.stages.masks.stage import run_masks
from cyscan.stages.splat.files import SH_C0, Splats, write_ply, write_web_splat
from cyscan.stages.splat.stage import load_splat_depth, prepare, run_splat
from cyscan.stages.splat.train import SplatError
from cyscan.stages.depth.reader import load_depth_stage
from test_masks_stage import scene_run  # noqa: F401  (a fixture)

SETTINGS = SplatConfig(steps=10, max_image_side=320, start_points=3000, test_every=8, camera_rate=0.001, min_opacity=0.05)


def some_splats(means, opacity=3.0, size=0.01):
    n = len(means)
    return Splats(np.asarray(means, np.float32), np.full((n, 3), np.log(size), np.float32),
                  np.tile([1, 0, 0, 0], (n, 1)).astype(np.float32), np.full(n, opacity, np.float32),
                  np.zeros((n, 3), np.float32), np.arange(n * 45, dtype=np.float32).reshape(n, 15, 3))


def fake_trainer(data):
    """Returns the start points as splats, plus one far away, one invisible and one huge splat."""
    good = some_splats(data.points)
    bad = [some_splats(data.points[:1] + 50), some_splats(data.points[:1], opacity=-9), some_splats(data.points[:1], size=9)]
    names = ("means", "scales", "quats", "opacities", "sh0", "sh_rest")
    splats = Splats(*(np.concatenate([getattr(s, n) for s in [good, *bad]]) for n in names))
    height, width = data.masks.shape[1:]
    return {"splats": splats, "extrinsics": data.extrinsics, "held_out": [0], "seconds": 1, "peak_gpu_gb": 0,
            "depths": {i: np.where(data.masks[i], 1.0, 0.0).astype(np.float32) for i in range(1, len(data.masks))},
            "pictures": [(0, data.images[0], data.images[0])], "metrics": {"psnr_unseen": [20.0, 25.0]}}


@pytest.fixture
def masked_run(scene_run):  # noqa: F811
    run, truth = scene_run
    run_masks(run, lambda paths, prompts: truth, {}, MasksConfig("a", "b", "auto", 4))
    return run


def test_the_start_points_lie_on_the_object(masked_run):
    data = prepare(masked_run.root, load_depth_stage(masked_run.root), SETTINGS)
    assert data.images.shape[1:] == (240, 320, 3) and len(data.points) == 3000
    inside = (np.abs(data.points) < [0.16, 0.11, 9]).all(axis=1) & (data.points[:, 2] > -0.01) & (data.points[:, 2] < 0.41)
    assert inside.mean() > 0.97
    # pixel centres: the middle of the 160-pixel depth map (79.5) is the middle of the 320-pixel image (160.0)
    assert data.intrinsics[0, 0, 2] == pytest.approx(160) and data.intrinsics[0, 0, 0] == pytest.approx(280)


def test_the_stage_cleans_saves_and_reads_back(masked_run):
    document = run_splat(masked_run, fake_trainer, {"library": "fake"}, SETTINGS)
    assert document["splats_removed"] >= 3 and document["splats"] > 2900
    root = masked_run.root
    assert json.loads((root / "06_splat" / "splat.json").read_text()) == document
    assert (root / "07_exports" / "model.splat").stat().st_size == 32 * document["splats"]
    assert cv2.imread(str(root / "06_splat" / "preview.jpg")) is not None
    stems, depths, intrinsics, extrinsics = load_splat_depth(root)
    assert "000000" not in stems and depths.shape == (len(stems), 240, 320) and extrinsics.shape[1:] == (4, 4)
    assert intrinsics[0, 0, 2] == pytest.approx(159.5)
    with pytest.raises(FileExistsError, match="--overwrite"):
        run_splat(masked_run, fake_trainer, {}, SETTINGS)
    (root / "06_splat" / "depth" / f"{stems[0]}.npz").unlink()
    with pytest.raises(SplatError, match="missing"):
        load_splat_depth(root)


def test_a_run_without_masks_and_a_failing_trainer_are_reported(scene_run, masked_run):  # noqa: F811
    def broken(data):
        raise RuntimeError("CUDA out of memory")

    with pytest.raises(SplatError, match="out of memory"):
        run_splat(masked_run, broken, {}, SETTINGS)
    assert not (masked_run.root / "06_splat").exists() and load_splat_depth(masked_run.root) is None
    (masked_run.root / "03_masks" / "masks.json").unlink()
    with pytest.raises(SplatError, match="cyscan masks"):
        run_splat(masked_run, fake_trainer, {}, SETTINGS)


def test_file_layouts(tmp_path):
    splats = some_splats([[1, 2, 3], [4, 5, 6]])
    write_ply(tmp_path / "a.ply", splats)
    header, body = (tmp_path / "a.ply").read_bytes().split(b"end_header\n")
    names = [line.split()[-1] for line in header.decode().splitlines() if line.startswith("property")]
    row = dict(zip(names, np.frombuffer(body, "<f4").reshape(2, -1)[0]))
    assert len(names) == 62 and (row["x"], row["z"]) == (1, 3) and row["rot_0"] == 1
    assert (row["f_rest_0"], row["f_rest_1"], row["f_rest_15"]) == (0, 3, 1)  # red of each band first, then green
    faint = Splats(*(np.concatenate([a, b]) for a, b in zip(vars(some_splats([[9, 9, 9]], opacity=-1)).values(),
                                                              vars(splats).values())))
    write_web_splat(tmp_path / "a.splat", faint)
    raw = np.frombuffer((tmp_path / "a.splat").read_bytes(), np.uint8).reshape(3, 32)
    assert raw[0, :12].view("<f4").tolist() == [1, 2, 3] and raw[2, :12].view("<f4").tolist() == [9, 9, 9]
    assert raw[0, 24:].tolist() == [128, 128, 128, 243, 255, 128, 128, 128] and 0.28 < SH_C0 < 0.29


def test_the_viewer_shows_a_run_that_only_has_a_splat(masked_run):
    from cyscan.stages.export_viewer import _splat_view, build_viewer
    document = run_splat(masked_run, fake_trainer, {"library": "fake"}, SETTINGS)
    index = build_viewer(masked_run)
    page = index.read_text()
    assert 'id="splat"' in page and "<model-viewer" not in page and "unscaled" in page and "$" not in page
    assert (index.parent / "model.splat").is_file() and (index.parent / "splat" / "viewer.js").is_file()
    view = _splat_view(masked_run.root, document, index.parent / "model.splat")
    matrix = np.array(view["matrix"])
    assert np.linalg.det(matrix[:3, :3]) > 0  # turned, never mirrored
    top, bottom = matrix @ [0, 0, 0.4, 1], matrix @ [0, 0, 0, 1]
    assert top[1] - bottom[1] == pytest.approx(1, abs=0.06) and abs(top[1] + bottom[1]) < 0.06
