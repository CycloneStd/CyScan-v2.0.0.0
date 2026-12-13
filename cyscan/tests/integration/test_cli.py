import json
import subprocess
import sys

import pytest

from cyscan import paths
from cyscan.cli import main
from cyscan.logging_setup import LOG_FILE_NAME


@pytest.fixture(autouse=True)
def isolated_workspace(monkeypatch, tmp_path):
    """Every test writes into a throwaway workspace, never your real one."""
    monkeypatch.setenv(paths.ENV_VAR, str(tmp_path / "workspace"))


@pytest.fixture
def override(tmp_path):
    """Settings known to keep plenty of frames from the synthetic video."""
    path = tmp_path / "override.yaml"
    path.write_text("preprocess:\n  blur_ratio: 0.5\n  min_change: 0.01\n  min_selected_frames: 2\n")
    return path


def test_preprocess_succeeds_and_reports_the_run(synthetic_video, override, capsys):
    code = main(["preprocess", str(synthetic_video), "--config", str(override)])
    captured = capsys.readouterr()
    assert code == 0

    (run_dir,) = paths.runs_dir().glob("*")
    document = json.loads((run_dir / "01_frames" / "frames.json").read_text())
    assert document["settings"]["min_change"] == 0.01
    assert str(run_dir) in captured.out
    assert f"{document['summary']['frames_kept']} of 60" in captured.out
    assert "Kept" in (run_dir / "logs" / LOG_FILE_NAME).read_text()


def test_python_dash_m_cyscan_runs_and_returns_the_exit_code(synthetic_video, override, tmp_path):
    good = subprocess.run(
        [sys.executable, "-m", "cyscan", "preprocess", str(synthetic_video), "--config", str(override)],
        capture_output=True, text=True,
    )
    assert good.returncode == 0, good.stderr
    assert "Frames kept" in good.stdout

    bad = subprocess.run(
        [sys.executable, "-m", "cyscan", "preprocess", str(tmp_path / "nope.mp4")],
        capture_output=True, text=True,
    )
    assert bad.returncode == 1
    assert "not found" in bad.stderr
