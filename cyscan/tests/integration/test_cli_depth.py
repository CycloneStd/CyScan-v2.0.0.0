import json

import pytest

from cyscan import cli, paths
from cyscan.cli import main
from cyscan.config import load_config
from cyscan.logging_setup import LOG_FILE_NAME


@pytest.fixture
def with_fake_model(monkeypatch, fake_model):
    predict, info, calls = fake_model
    seen = []

    def loader(settings):
        seen.append(settings)
        return predict, info

    monkeypatch.setattr(cli, "load_da3", loader)
    return seen, calls


def test_depth_command_reports_model_and_logs(
    frames_run,
    with_fake_model,
    capsys,
):
    code = main(["depth", frames_run.run_id])
    out = capsys.readouterr().out
    assert code == 0
    assert (frames_run.root / "02_depth" / "depth.json").is_file()
    assert "fake-model" in out
    assert "4 (depth maps 8x6)" in out
    assert "Warnings:     0" in out
    assert "Peak GPU memory" in out
    assert "Saved depth" in (
        frames_run.root / "logs" / LOG_FILE_NAME
    ).read_text()


@pytest.mark.parametrize("style", ["id", "latest", "path"])
def test_depth_accepts_id_latest_or_path(
    frames_run,
    with_fake_model,
    style,
):
    identifier = {
        "id": frames_run.run_id,
        "latest": "latest",
        "path": str(frames_run.root),
    }[style]
    assert main(["depth", identifier]) == 0
    assert (frames_run.root / "02_depth" / "depth.json").is_file()


def test_preprocess_then_depth_through_cli(
    synthetic_video,
    monkeypatch,
    tmp_path,
    with_fake_model,
):
    monkeypatch.setenv(paths.ENV_VAR, str(tmp_path / "workspace"))
    override = tmp_path / "override.yaml"
    override.write_text(
        "preprocess:\n"
        "  blur_ratio: 0.5\n"
        "  min_change: 0.01\n"
        "  min_selected_frames: 2\n"
    )

    assert main(["preprocess", str(synthetic_video), "--config", str(override)]) == 0
    assert main(["depth", "latest"]) == 0

    (run_dir,) = paths.runs_dir().glob("*")
    frames = json.loads(
        (run_dir / "01_frames" / "frames.json").read_text()
    )
    depth = json.loads(
        (run_dir / "02_depth" / "depth.json").read_text()
    )
    assert depth["source"]["frame_count"] == frames["summary"]["frames_kept"]
    log = (run_dir / "logs" / LOG_FILE_NAME).read_text()
    assert "Kept" in log
    assert "Saved depth" in log


def test_model_is_loaded_with_config_depth_settings(
    frames_run,
    with_fake_model,
    tmp_path,
):
    seen, _ = with_fake_model
    override = tmp_path / "override.yaml"
    override.write_text("depth:\n  process_res: 672\n")
    assert main(["depth", frames_run.run_id, "--config", str(override)]) == 0
    assert seen[0].process_res == 672
    assert seen[0].checkpoint == load_config().depth.checkpoint
