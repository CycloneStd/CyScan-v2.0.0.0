import subprocess

import pytest


def _ffmpeg(*args):
    subprocess.run(["ffmpeg", "-v", "error", "-y", *args], check=True)


@pytest.fixture(scope="session")
def synthetic_video(tmp_path_factory):
    """A 2-second 640x480 video at 30 fps (60 frames)."""
    path = tmp_path_factory.mktemp("videos") / "synthetic.mp4"
    _ffmpeg("-f", "lavfi", "-i", "testsrc2=size=640x480:rate=30", "-t", "2",
            "-pix_fmt", "yuv420p", "-c:v", "libx264", str(path))
    return path


@pytest.fixture(scope="session")
def audio_only_video(tmp_path_factory):
    """An .mp4 container that holds sound but no video."""
    path = tmp_path_factory.mktemp("videos") / "audio_only.mp4"
    _ffmpeg("-f", "lavfi", "-i", "sine=frequency=440:duration=1", "-c:a", "aac", str(path))
    return path


@pytest.fixture(scope="session")
def rotated_video(synthetic_video, tmp_path_factory):
    """The synthetic video with a 'rotate by 90 degrees' flag added, like a portrait phone video."""
    path = tmp_path_factory.mktemp("videos") / "rotated.mp4"
    _ffmpeg("-display_rotation", "90", "-i", str(synthetic_video), "-c", "copy", str(path))
    return path


@pytest.fixture(scope="session")
def vfr_video(synthetic_video, tmp_path_factory):
    """Keeps every 3rd frame and the original timing, so frames are 0.1 s apart instead of 1/30 s."""
    path = tmp_path_factory.mktemp("videos") / "vfr.mp4"
    _ffmpeg("-i", str(synthetic_video), "-vf", "select='not(mod(n,3))'", "-fps_mode", "vfr",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path))
    return path


@pytest.fixture(scope="session")
def red_video(tmp_path_factory):
    """A 1-second video of pure red: every frame identical, and the true colour is known."""
    path = tmp_path_factory.mktemp("videos") / "red.mp4"
    _ffmpeg("-f", "lavfi", "-i", "color=c=red:size=64x64:rate=10", "-t", "1",
            "-pix_fmt", "yuv420p", "-c:v", "libx264", str(path))
    return path


@pytest.fixture(scope="session")
def blurry_video(synthetic_video, tmp_path_factory):
    """The synthetic video with a strong blur applied to every frame."""
    path = tmp_path_factory.mktemp("videos") / "blurry.mp4"
    _ffmpeg("-i", str(synthetic_video), "-vf", "gblur=sigma=4",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path))
    return path