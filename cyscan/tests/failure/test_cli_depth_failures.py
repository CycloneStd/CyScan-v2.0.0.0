import sys

import pytest

from cyscan import cli
from cyscan.cli import main
from cyscan.logging_setup import LOG_FILE_NAME
from cyscan.stages.depth.stage import DepthStageError


def log_of(run):
    return (
        run.root / "logs" / LOG_FILE_NAME
    ).read_text()


def use_loader(monkeypatch, predict, info):
    monkeypatch.setattr(
        cli,
        "load_da3",
        lambda settings: (predict, info),
    )


def test_unknown_run_prints_clear_error(bare_run, capsys):
    code = main(["depth", "20990101-000000_abcdef"])
    error = capsys.readouterr().err
    assert code == 1
    assert "No run found" in error
    assert "Traceback" not in error


def test_run_without_frames_says_preprocess_first(
    bare_run,
    fake_model,
    monkeypatch,
):
    predict, info, _ = fake_model
    use_loader(monkeypatch, predict, info)
    assert main(["depth", bare_run.run_id]) == 1
    assert "cyscan preprocess" in log_of(bare_run)
    assert not (bare_run.root / "02_depth").exists()


def test_model_load_failure_is_logged(frames_run, monkeypatch):
    def cannot_load(settings):
        raise DepthStageError("Could not load the weights")

    monkeypatch.setattr(cli, "load_da3", cannot_load)
    assert main(["depth", frames_run.run_id]) == 1
    assert "Could not load the weights" in log_of(frames_run)
    assert not (frames_run.root / "02_depth").exists()


def test_model_out_of_memory_is_logged(frames_run, fake_model, monkeypatch):
    _, info, _ = fake_model

    def out_of_memory(paths):
        raise RuntimeError("CUDA out of memory")

    use_loader(monkeypatch, out_of_memory, info)
    assert main(["depth", frames_run.run_id]) == 1
    assert "CUDA out of memory" in log_of(frames_run)
    assert not (frames_run.root / "02_depth").exists()


def test_wrong_number_is_logged(frames_run, fake_model, monkeypatch):
    predict, info, _ = fake_model
    use_loader(
        monkeypatch,
        lambda paths: predict(paths[:3]),
        info,
    )
    assert main(["depth", frames_run.run_id]) == 1
    assert "returned 3 frames but 4 were sent" in log_of(frames_run)
    assert not (frames_run.root / "02_depth").exists()


def test_running_depth_twice_is_refused(frames_run, fake_model, monkeypatch):
    predict, info, _ = fake_model
    use_loader(monkeypatch, predict, info)
    assert main(["depth", frames_run.run_id]) == 0
    assert main(["depth", frames_run.run_id]) == 1
    assert "already contains files" in log_of(frames_run)


def test_noncommercial_checkpoint_is_refused(frames_run, tmp_path):
    override = tmp_path / "large.yaml"
    override.write_text(
        "depth:\n"
        "  checkpoint: depth-anything/DA3-LARGE\n"
    )
    assert main(["depth", frames_run.run_id, "--config", str(override)]) == 1
    assert "commercial" in log_of(frames_run)
    assert not (frames_run.root / "02_depth").exists()


def test_missing_pytorch_is_reported(frames_run, monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)
    assert main(["depth", frames_run.run_id]) == 1
    assert "PyTorch" in log_of(frames_run)


def test_depth_without_run_is_usage_error():
    with pytest.raises(SystemExit) as stop:
        main(["depth"])
    assert stop.value.code == 2
