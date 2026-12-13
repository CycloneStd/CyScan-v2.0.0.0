import pytest

from cyscan import paths
from cyscan.cli import main
from cyscan.logging_setup import LOG_FILE_NAME


@pytest.fixture(autouse=True)
def isolated_workspace(monkeypatch, tmp_path):
    monkeypatch.setenv(paths.ENV_VAR, str(tmp_path / "workspace"))


def run_folders():
    return list(paths.runs_dir().glob("*"))


def test_missing_video_prints_a_clear_error_and_creates_no_run(tmp_path, capsys):
    code = main(["preprocess", str(tmp_path / "nope.mp4")])
    error = capsys.readouterr().err
    assert code == 1
    assert "error:" in error and "not found" in error
    assert "Traceback" not in error
    assert run_folders() == []


def test_corrupted_video_fails_cleanly_and_the_failure_is_in_the_run_log(tmp_path, capsys):
    garbage = tmp_path / "garbage.mp4"
    garbage.write_bytes(b"this is not a video" * 100)
    code = main(["preprocess", str(garbage)])
    assert code == 1
    assert "Traceback" not in capsys.readouterr().err

    (run_dir,) = run_folders()
    log = (run_dir / "logs" / LOG_FILE_NAME).read_text()
    assert "Preprocessing failed" in log and "could not read" in log
    assert not (run_dir / "01_frames").exists()


def test_video_with_too_few_usable_frames_is_rejected(red_video, capsys):
    code = main(["preprocess", str(red_video)])
    assert code == 1
    assert "usable frame" in capsys.readouterr().err


def test_bad_config_value_is_reported_and_no_run_is_created(synthetic_video, tmp_path, capsys):
    bad = tmp_path / "bad.yaml"
    bad.write_text("preprocess:\n  image_fromat: jpg\n")
    code = main(["preprocess", str(synthetic_video), "--config", str(bad)])
    assert code == 1
    assert "image_fromat" in capsys.readouterr().err
    assert run_folders() == []


def test_missing_config_file_is_reported(synthetic_video, tmp_path, capsys):
    code = main(["preprocess", str(synthetic_video), "--config", str(tmp_path / "nope.yaml")])
    assert code == 1
    assert "not found" in capsys.readouterr().err
    assert run_folders() == []


def test_no_command_is_a_usage_error():
    with pytest.raises(SystemExit) as stop:
        main([])
    assert stop.value.code == 2
