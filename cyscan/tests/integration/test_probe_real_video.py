import shutil

import pytest

from cyscan.stages.preprocess.video_info import probe_video


def test_metadata_matches_how_the_video_was_made(synthetic_video):
    info = probe_video(synthetic_video)
    assert (info.width, info.height) == (640, 480)
    assert info.codec == "h264"
    assert info.fps == pytest.approx(30.0)
    assert info.duration_s == pytest.approx(2.0, abs=0.1)
    assert info.frame_count == 60 and info.frame_count_exact
    assert info.rotation_deg == 0


def test_rotation_flag_is_detected_in_a_real_file(rotated_video):
    info = probe_video(rotated_video)
    assert info.rotation_deg in (90, 270)
    assert (info.width, info.height) == (640, 480)
    assert info.display_size == (480, 640)


def test_uppercase_extension_is_accepted(synthetic_video, tmp_path):
    copy = tmp_path / "CLIP.MP4"
    shutil.copy(synthetic_video, copy)
    assert probe_video(copy).width == 640