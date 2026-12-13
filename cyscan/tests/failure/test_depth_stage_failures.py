import json

import pytest

from cyscan.stages.depth import stage
from cyscan.stages.depth.contract import (
    DEPTH_JSON,
    STAGE_DIR,
    DepthContractError,
    DepthPrediction,
)
from cyscan.stages.depth.stage import DepthStageError, ModelInfo, run_depth


def edit_frames_json(run, change):
    path = run.root / "01_frames" / "frames.json"
    document = json.loads(path.read_text())
    change(document)
    path.write_text(json.dumps(document))


def test_a_run_without_frame_selection_is_reported(bare_run, fake_model):
    predict, info, calls = fake_model
    with pytest.raises(DepthStageError, match="cyscan preprocess"):
        run_depth(bare_run, predict, info)
    assert calls == []
    assert not (bare_run.root / STAGE_DIR).exists()


def test_a_corrupted_frames_json_is_reported(frames_run, fake_model):
    predict, info, _ = fake_model
    (frames_run.root / "01_frames" / "frames.json").write_text("{not json")
    with pytest.raises(DepthStageError, match="not valid JSON"):
        run_depth(frames_run, predict, info)


def test_a_frames_json_missing_a_field_is_reported(frames_run, fake_model):
    predict, info, _ = fake_model
    edit_frames_json(frames_run, lambda document: document.pop("image_size"))
    with pytest.raises(DepthStageError, match="missing an expected field"):
        run_depth(frames_run, predict, info)


def test_an_unknown_frames_schema_version_is_refused(frames_run, fake_model):
    predict, info, _ = fake_model
    edit_frames_json(
        frames_run,
        lambda document: document.update(schema_version=99),
    )
    with pytest.raises(DepthStageError, match="schema version"):
        run_depth(frames_run, predict, info)


def test_a_frames_json_with_no_frames_is_refused(frames_run, fake_model):
    predict, info, _ = fake_model
    edit_frames_json(frames_run, lambda document: document.update(frames=[]))
    with pytest.raises(DepthStageError, match="no frames"):
        run_depth(frames_run, predict, info)


def test_a_missing_frame_image_is_reported_before_model_runs(frames_run, fake_model):
    predict, info, calls = fake_model
    (frames_run.root / "01_frames" / "000015.png").unlink()
    with pytest.raises(DepthStageError, match="000015.png"):
        run_depth(frames_run, predict, info)
    assert calls == []


@pytest.mark.parametrize(
    "error",
    [
        RuntimeError("CUDA out of memory"),
        FileNotFoundError("model checkpoint not found"),
    ],
)
def test_a_model_failure_is_reported(frames_run, fake_model, error):
    _, info, _ = fake_model

    def failing(paths):
        raise error

    with pytest.raises(DepthStageError) as raised:
        run_depth(frames_run, failing, info)
    assert type(error).__name__ in str(raised.value)
    assert str(error) in str(raised.value)
    assert raised.value.__cause__ is error
    assert not (frames_run.root / STAGE_DIR).exists()


def test_a_model_that_returns_the_wrong_number_is_rejected(frames_run, fake_model):
    predict, info, _ = fake_model
    with pytest.raises(
        DepthContractError,
        match="returned 3 frames but 4 were sent",
    ):
        run_depth(
            frames_run,
            lambda paths: predict(paths[:3]),
            info,
        )
    assert not (frames_run.root / STAGE_DIR).exists()


def test_a_model_that_returns_something_else_is_rejected(frames_run, fake_model):
    _, info, _ = fake_model
    with pytest.raises(DepthContractError, match="DepthPrediction"):
        run_depth(frames_run, lambda paths: None, info)


def test_unsaveable_extra_information_is_rejected(frames_run, fake_model):
    predict, info, _ = fake_model

    def odd(paths):
        prediction = predict(paths)
        return DepthPrediction(
            prediction.depth,
            prediction.confidence,
            prediction.extrinsics,
            prediction.intrinsics,
            meta={"bad": {1, 2}},
        )

    with pytest.raises(DepthContractError, match="JSON"):
        run_depth(frames_run, odd, info)
    assert not (frames_run.root / STAGE_DIR).exists()


def test_a_run_is_never_overwritten(frames_run, fake_model):
    predict, info, _ = fake_model
    run_depth(frames_run, predict, info)
    with pytest.raises(FileExistsError):
        run_depth(frames_run, predict, info)


def test_a_failed_write_leaves_no_depth_json(
    monkeypatch,
    frames_run,
    fake_model,
):
    predict, info, _ = fake_model

    def disk_full(path, array):
        raise OSError("disk full")

    monkeypatch.setattr(stage, "save_npy_atomically", disk_full)
    with pytest.raises(OSError, match="disk full"):
        run_depth(frames_run, predict, info)
    assert not (
        frames_run.root / STAGE_DIR / DEPTH_JSON
    ).exists()


def test_model_info_rejects_an_unknown_scale():
    with pytest.raises(ValueError, match="scale"):
        ModelInfo(
            name="m",
            checkpoint="c",
            revision="r",
            license="l",
            scale="huge",
            device="cpu",
        )
