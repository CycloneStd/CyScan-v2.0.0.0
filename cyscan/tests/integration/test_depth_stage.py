import json

import numpy as np

from cyscan import paths
from cyscan.config import Config, PreprocessConfig
from cyscan.run import create_run
from cyscan.stages.depth.contract import (
    CAMERAS_JSON,
    CONF_DIR,
    DEPTH_DIR,
    DEPTH_JSON,
    STAGE_DIR,
    DepthPrediction,
)
from cyscan.stages.depth.stage import run_depth
from cyscan.stages.preprocess.stage import run_preprocess


def frames_document(run):
    return json.loads((run.root / "01_frames" / "frames.json").read_text())


def test_output_folder_holds_exactly_what_the_contract_lists(frames_run, fake_model):
    predict, info, _ = fake_model
    run_depth(frames_run, predict, info)
    folder = frames_run.root / STAGE_DIR
    assert {p.name for p in folder.iterdir()} == {
        DEPTH_DIR,
        CONF_DIR,
        CAMERAS_JSON,
        DEPTH_JSON,
    }
    expected = {
        f"{entry['original_index']:06d}.npy"
        for entry in frames_document(frames_run)["frames"]
    }
    assert {p.name for p in (folder / DEPTH_DIR).iterdir()} == expected
    assert {p.name for p in (folder / CONF_DIR).iterdir()} == expected


def test_each_saved_array_belongs_to_the_frame_it_is_named_after(frames_run, fake_model):
    predict, info, _ = fake_model
    run_depth(frames_run, predict, info)
    folder = frames_run.root / STAGE_DIR
    for position, entry in enumerate(frames_document(frames_run)["frames"]):
        name = f"{entry['original_index']:06d}.npy"
        depth = np.load(folder / DEPTH_DIR / name)
        confidence = np.load(folder / CONF_DIR / name)
        assert depth.dtype == np.float32 and depth.shape == (6, 8)
        assert np.all(depth == 1.0 + position)
        assert np.allclose(confidence, 0.5 + 0.1 * position)


def test_cameras_follow_the_frame_order_and_survive_json(frames_run, fake_model):
    predict, info, _ = fake_model
    run_depth(frames_run, predict, info)
    cameras = json.loads((frames_run.root / STAGE_DIR / CAMERAS_JSON).read_text())
    entries = frames_document(frames_run)["frames"]
    assert cameras["depth_image_size"] == {"width": 8, "height": 6}
    assert [
        camera["original_index"] for camera in cameras["cameras"]
    ] == [entry["original_index"] for entry in entries]
    for position, camera in enumerate(cameras["cameras"]):
        extrinsic = np.array(camera["extrinsic_w2c"], dtype=np.float32)
        assert extrinsic.shape == (4, 4)
        assert extrinsic[0, 3] == np.float32(0.1 * position)
        assert np.array_equal(
            np.array(camera["intrinsic"], dtype=np.float32),
            [[8, 0, 4], [0, 8, 3], [0, 0, 1]],
        )


def test_the_model_receives_selected_frame_paths_in_order(frames_run, fake_model):
    predict, info, calls = fake_model
    run_depth(frames_run, predict, info)
    expected = [
        frames_run.root / "01_frames" / entry["file"]
        for entry in frames_document(frames_run)["frames"]
    ]
    assert calls == [expected]


def test_depth_json_records_model_checks_and_timing(frames_run, fake_model):
    predict, info, _ = fake_model
    returned = run_depth(frames_run, predict, info)
    on_disk = json.loads(
        (frames_run.root / STAGE_DIR / DEPTH_JSON).read_text()
    )
    assert on_disk == returned
    assert on_disk["run_id"] == frames_run.run_id
    assert on_disk["model"]["name"] == "fake-model"
    assert on_disk["model"]["scale"] == "relative"
    assert on_disk["source"] == {
        "stage": "01_frames",
        "frame_count": 4,
        "frames_available": 4,
        "image_size": {"width": 32, "height": 24},
    }
    assert on_disk["depth_image_size"] == {"width": 8, "height": 6}
    assert on_disk["model_run"] == {"peak_gpu_memory_bytes": 123}
    assert on_disk["checks"]["warnings"] == []
    assert [
        frame["original_index"] for frame in on_disk["checks"]["frames"]
    ] == [0, 7, 15, 31]
    assert on_disk["checks"]["frames"][2]["depth_min"] == 3.0
    assert on_disk["timing"]["total_s"] >= on_disk["timing"]["predict_s"] >= 0


def test_warnings_are_recorded_and_do_not_stop_the_stage(
    frames_run,
    fake_model,
):
    predict, info, _ = fake_model

    def cameras_that_never_move(paths):
        prediction = predict(paths)
        still = np.tile(
            np.eye(4, dtype=np.float32),
            (len(paths), 1, 1),
        )
        return DepthPrediction(
            prediction.depth,
            prediction.confidence,
            still,
            prediction.intrinsics,
        )

    document = run_depth(frames_run, cameras_that_never_move, info)
    assert any(
        "does not move" in warning
        for warning in document["checks"]["warnings"]
    )
    assert (
        frames_run.root / STAGE_DIR / DEPTH_JSON
    ).is_file()


def test_real_preprocess_output_feeds_the_depth_stage(
    synthetic_video,
    monkeypatch,
    tmp_path,
    fake_model,
):
    monkeypatch.setenv(paths.ENV_VAR, str(tmp_path / "workspace"))
    config = Config(
        preprocess=PreprocessConfig("png", 0.5, 0.01, 2)
    )
    run = create_run(synthetic_video, config)
    frames = run_preprocess(synthetic_video, config, run)

    predict, info, calls = fake_model
    document = run_depth(run, predict, info)

    kept = [frame["original_index"] for frame in frames["frames"]]
    assert document["source"]["frame_count"] == len(kept)
    saved = sorted(
        path.stem
        for path in (run.root / STAGE_DIR / DEPTH_DIR).iterdir()
    )
    assert saved == [f"{index:06d}" for index in kept]
    assert all(path.is_file() for path in calls[0])


def test_frames_beyond_the_limit_are_thinned_out_evenly(frames_run, fake_model):
    from cyscan.stages.depth.reader import load_depth_stage
    from cyscan.stages.depth.stage import run_depth, spread_evenly

    predict, info, calls = fake_model
    document = run_depth(frames_run, predict, info, max_frames=2)
    assert [path.stem for path in calls[0]] == ["000000", "000031"]
    assert document["source"]["frame_count"] == 2 and document["source"]["frames_available"] == 4
    assert load_depth_stage(frames_run.root).stems == ["000000", "000031"]
    picked = spread_evenly(112, 64)
    assert len(set(picked)) == 64 and picked[0] == 0 and picked[-1] == 111
    assert spread_evenly(5, 64) == [0, 1, 2, 3, 4]
