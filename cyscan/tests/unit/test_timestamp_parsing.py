import pytest

from cyscan.stages.preprocess.frame_reader import _parse_timestamps
from cyscan.stages.preprocess.video_info import VideoError


def test_timestamps_are_sorted_and_start_at_zero():
    assert _parse_timestamps("0.100\n0.300\n0.200\n") == pytest.approx([0.0, 0.1, 0.2])


def test_a_start_offset_is_removed():
    assert _parse_timestamps("5.0\n5.5\n") == pytest.approx([0.0, 0.5])


def test_blank_lines_and_trailing_commas_are_ignored():
    assert _parse_timestamps("0.0,\n\n0.5,\n") == pytest.approx([0.0, 0.5])


def test_a_missing_timestamp_is_rejected():
    with pytest.raises(VideoError, match="timestamp"):
        _parse_timestamps("0.0\nN/A\n0.2\n")


def test_nan_is_rejected():
    with pytest.raises(VideoError, match="timestamp"):
        _parse_timestamps("0.0\nnan\n")


def test_empty_output_is_rejected():
    with pytest.raises(VideoError, match="No frame timestamps"):
        _parse_timestamps("")
