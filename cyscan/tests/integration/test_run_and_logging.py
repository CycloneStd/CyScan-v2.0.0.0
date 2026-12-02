import logging

from cyscan import paths
from cyscan.config import load_config
from cyscan.logging_setup import LOG_FILE_NAME, setup_logging, shutdown_logging
from cyscan.run import create_run


def test_run_logs_land_inside_the_run_folder(monkeypatch, tmp_path):
    monkeypatch.setenv(paths.ENV_VAR, str(tmp_path / "workspace"))
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"pretend this is a video")

    run = create_run(video, load_config())
    try:
        setup_logging(run.logs_dir)
        logging.getLogger("cyscan.demo").info("stage started")
    finally:
        shutdown_logging()

    log_file = run.root / "logs" / LOG_FILE_NAME
    assert "stage started" in log_file.read_text()
    assert paths.workspace_root() in log_file.parents  # the log is inside the workspace