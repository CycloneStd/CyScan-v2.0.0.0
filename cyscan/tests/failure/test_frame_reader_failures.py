import pytest

from cyscan.stages.preprocess import frame_reader
from cyscan.stages.preprocess.frame_reader import iter_frames
from cyscan.stages.preprocess.video_info import VideoError, probe_video


READER = "cyscan.stages.preprocess.frame_reader.read_timestamps"


def test_fewer_timestamps_than_frames_is_an_error(monkeypatch, synthetic_video):
    info = probe_video(synthetic_video)
    monkeypatch.setattr(READER, lambda path: [i / 30 for i in range(59)])
    with pytest.raises(VideoError, match="timestamps"):
        list(iter_frames(info))


def test_more_timestamps_than_frames_is_an_error(monkeypatch, synthetic_video):
    info = probe_video(synthetic_video)
    monkeypatch.setattr(READER, lambda path: [i / 30 for i in range(61)])
    with pytest.raises(VideoError, match="timestamps"):
        list(iter_frames(info))


def test_ffmpeg_not_installed(monkeypatch, synthetic_video, tmp_path):
    info = probe_video(synthetic_video)
    monkeypatch.setattr(READER, lambda path: [0.0] * 60)
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises(VideoError, match="ffmpeg was not found"):
        list(iter_frames(info))
