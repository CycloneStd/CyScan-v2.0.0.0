import cv2
import numpy as np

from cyscan.cli import main
from cyscan.logging_setup import LOG_FILE_NAME


def log_of(run):
    return (run.root / "logs" / LOG_FILE_NAME).read_text()


def test_scale_command_reports_the_result_and_writes_the_file(make_marker_run, capsys):
    built = make_marker_run()
    assert main(["scale", built.run.run_id]) == 0
    out = capsys.readouterr().out
    assert "1 model unit =" in out and "Marker used in" in out
    assert (built.run.root / "04_geometry" / "scale.json").is_file()
    assert "Marker usable" in log_of(built.run)


def test_running_scale_twice_is_refused_unless_overwrite_is_given(make_marker_run):
    built = make_marker_run()
    assert main(["scale", built.run.run_id]) == 0
    assert main(["scale", built.run.run_id]) == 1
    assert "already exists" in log_of(built.run)
    assert main(["scale", built.run.run_id, "--overwrite"]) == 0


def test_a_run_without_depth_fails_cleanly_and_is_logged(frames_run):
    assert main(["scale", frames_run.run_id]) == 1
    assert "no depth stage" in log_of(frames_run)
    assert not (frames_run.root / "04_geometry").exists()


def test_frames_without_the_marker_fail_cleanly(make_marker_run):
    built = make_marker_run()
    for image in (built.run.root / "01_frames").glob("*.png"):
        cv2.imwrite(str(image), np.full((480, 640, 3), 128, dtype=np.uint8))
    assert main(["scale", built.run.run_id]) == 1
    assert "only 0" in log_of(built.run)


def test_an_invalid_marker_size_is_reported_and_nothing_is_written(make_marker_run, capsys):
    built = make_marker_run()
    assert main(["scale", built.run.run_id, "--marker-size-cm", "0"]) == 1
    assert "marker_size_cm" in capsys.readouterr().err
    assert not (built.run.root / "04_geometry").exists()