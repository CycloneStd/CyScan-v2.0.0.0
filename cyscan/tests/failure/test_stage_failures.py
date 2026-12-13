import pytest

from cyscan import paths
from cyscan.config import Config, PreprocessConfig
from cyscan.run import create_run
from cyscan.stages.preprocess import stage
from cyscan.stages.preprocess.frame_reader import Frame
from cyscan.stages.preprocess.frame_selection import SelectionError
from cyscan.stages.preprocess.stage import FRAMES_JSON, STAGE_DIR, run_preprocess
from cyscan.stages.preprocess.video_info import VideoError


@pytest.fixture(autouse=True)
def isolated_workspace(monkeypatch, tmp_path):
    monkeypatch.setenv(paths.ENV_VAR, str(tmp_path / "workspace"))


def make_config(min_change=0.01, min_selected_frames=2):
    return Config(preprocess=PreprocessConfig("png", 0.5, min_change, min_selected_frames))


def test_a_video_with_too_few_usable_frames_is_rejected_and_nothing_is_written(red_video):
    config = make_config(min_change=0.05, min_selected_frames=10)
    run = create_run(red_video, config)
    with pytest.raises(SelectionError, match="9 near-duplicates"):
        run_preprocess(red_video, config, run)
    assert not (run.root / STAGE_DIR).exists()


def test_a_missing_video_writes_nothing(red_video, tmp_path):
    config = make_config()
    run = create_run(red_video, config)
    with pytest.raises(VideoError, match="not found"):
        run_preprocess(tmp_path / "nope.mp4", config, run)
    assert not (run.root / STAGE_DIR).exists()


def test_a_corrupted_video_writes_nothing(red_video, tmp_path):
    garbage = tmp_path / "garbage.mp4"
    garbage.write_bytes(b"this is not a video" * 100)
    config = make_config()
    run = create_run(garbage, config)
    with pytest.raises(VideoError):
        run_preprocess(garbage, config, run)
    assert not (run.root / STAGE_DIR).exists()


def test_a_run_is_never_overwritten(synthetic_video):
    config = make_config()
    run = create_run(synthetic_video, config)
    run_preprocess(synthetic_video, config, run)
    with pytest.raises(FileExistsError):
        run_preprocess(synthetic_video, config, run)


def test_a_second_decode_that_disagrees_with_the_first_is_detected(monkeypatch, synthetic_video):
    real = stage.iter_frames
    calls = []

    def shifted(info):
        calls.append(1)
        for frame in real(info):
            if len(calls) == 2:
                frame = Frame(frame.index, frame.timestamp_s + 1.0, frame.image)
            yield frame

    monkeypatch.setattr(stage, "iter_frames", shifted)
    config = make_config()
    run = create_run(synthetic_video, config)
    with pytest.raises(VideoError, match="inconsistently"):
        run_preprocess(synthetic_video, config, run)
    assert not (run.root / STAGE_DIR / FRAMES_JSON).exists()


def test_a_failed_image_write_leaves_no_frames_json(monkeypatch, synthetic_video):
    monkeypatch.setattr(stage.cv2, "imwrite", lambda *args, **kwargs: False)
    config = make_config()
    run = create_run(synthetic_video, config)
    with pytest.raises(OSError, match="Could not write"):
        run_preprocess(synthetic_video, config, run)
    assert not (run.root / STAGE_DIR / FRAMES_JSON).exists()
