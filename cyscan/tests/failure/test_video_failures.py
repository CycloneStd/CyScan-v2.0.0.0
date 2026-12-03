import pytest

from cyscan.stages.preprocess.video_info import VideoError, probe_video


def test_missing_file(tmp_path):
    with pytest.raises(VideoError, match="Video not found"):
        probe_video(tmp_path / "nope.mp4")


def test_folder_instead_of_file(tmp_path):
    folder = tmp_path / "clips.mp4"
    folder.mkdir()
    with pytest.raises(VideoError, match="Not a file"):
        probe_video(folder)


def test_unsupported_extension(tmp_path):
    path = tmp_path / "notes.txt"
    path.write_text("hello")
    with pytest.raises(VideoError, match="Unsupported"):
        probe_video(path)


def test_empty_file(tmp_path):
    path = tmp_path / "empty.mp4"
    path.write_bytes(b"")
    with pytest.raises(VideoError, match="empty"):
        probe_video(path)


def test_corrupted_file(tmp_path):
    path = tmp_path / "garbage.mp4"
    path.write_bytes(b"this is not a video" * 100)
    with pytest.raises(VideoError, match="could not read"):
        probe_video(path)


def test_truncated_video(synthetic_video, tmp_path):
    data = synthetic_video.read_bytes()
    path = tmp_path / "cut_off.mp4"
    path.write_bytes(data[: len(data) // 2])  # an upload that stopped halfway
    with pytest.raises(VideoError):
        probe_video(path)


def test_file_with_no_video_stream(audio_only_video):
    with pytest.raises(VideoError, match="No video stream"):
        probe_video(audio_only_video)


def test_ffprobe_not_installed(monkeypatch, synthetic_video, tmp_path):
    monkeypatch.setenv("PATH", str(tmp_path))  # an empty folder: no programs can be found
    with pytest.raises(VideoError, match="ffprobe was not found"):
        probe_video(synthetic_video)