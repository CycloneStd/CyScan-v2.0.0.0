"""Decodes a video into frames with FFmpeg, one at a time, each with its real timestamp."""

import logging
import math
import subprocess
import tempfile
import time
from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np

from cyscan.stages.preprocess.video_info import VideoError, VideoInfo

logger = logging.getLogger(__name__)

BYTES_PER_PIXEL = 3  # bgr24: three bytes per pixel, in OpenCV's colour order
TIMESTAMP_TIMEOUT_SECONDS = 120


@dataclass(frozen=True, eq=False)
class Frame:
    index: int          # position in the video, starting at 0
    timestamp_s: float  # seconds since the first frame
    image: np.ndarray   # height x width x 3, uint8, BGR, already rotated upright


def _parse_timestamps(text: str) -> list[float]:
    """Turn ffprobe's list of packet times into sorted times starting at 0."""
    values = []
    for line in text.splitlines():
        field = line.strip().split(",")[0]
        if not field:
            continue
        try:
            value = float(field)
        except ValueError:
            raise VideoError(f"Video has a frame without a usable timestamp ({field!r})") from None
        if not math.isfinite(value):
            raise VideoError(f"Video has a frame without a usable timestamp ({field!r})")
        values.append(value)
    if not values:
        raise VideoError("No frame timestamps found in the video")
    values.sort()  # packets come in decode order, which can differ from display order
    first = values[0]
    return [value - first for value in values]


def read_timestamps(path) -> list[float]:
    """Ask ffprobe for every frame's presentation time (without decoding the video)."""
    command = [
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "packet=pts_time", "-of", "csv=p=0", str(path),
    ]
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=TIMESTAMP_TIMEOUT_SECONDS)
    except FileNotFoundError as error:
        raise VideoError("ffprobe was not found. Install FFmpeg (sudo apt install ffmpeg).") from error
    except subprocess.TimeoutExpired as error:
        raise VideoError(f"ffprobe timed out reading timestamps of {path}") from error
    if result.returncode != 0:
        raise VideoError(f"ffprobe could not read timestamps of {path}: {result.stderr.strip() or 'no details'}")
    return _parse_timestamps(result.stdout)


def iter_frames(info: VideoInfo) -> Iterator[Frame]:
    """Yield every frame of the video in order, one at a time."""
    timestamps = read_timestamps(info.path)
    width, height = info.display_size
    frame_bytes = width * height * BYTES_PER_PIXEL

    command = [
        "ffmpeg", "-v", "error", "-nostdin", "-i", info.path,
        "-map", "0:v:0", "-an", "-sn",
        "-fps_mode", "passthrough",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1",
    ]
    with tempfile.TemporaryFile() as error_log:
        try:
            process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=error_log)
        except FileNotFoundError as error:
            raise VideoError("ffmpeg was not found. Install FFmpeg (sudo apt install ffmpeg).") from error

        count = 0
        started = time.monotonic()
        try:
            while True:
                chunk = process.stdout.read(frame_bytes)
                if not chunk:
                    break
                if len(chunk) < frame_bytes:
                    raise VideoError(f"FFmpeg stopped in the middle of frame {count} of {info.path}")
                if count >= len(timestamps):
                    raise VideoError(
                        f"FFmpeg decoded more frames than the {len(timestamps)} timestamps the video lists"
                    )
                image = np.frombuffer(chunk, dtype=np.uint8).reshape(height, width, BYTES_PER_PIXEL).copy()
                yield Frame(index=count, timestamp_s=timestamps[count], image=image)
                count += 1

            process.wait()
            error_log.seek(0)
            messages = error_log.read().decode(errors="replace").strip()
            if process.returncode != 0:
                raise VideoError(f"FFmpeg failed while decoding {info.path}: {messages or 'no details'}")
            if messages:
                logger.warning("FFmpeg reported problems while decoding %s: %s", info.path, messages)
            if count != len(timestamps):
                raise VideoError(
                    f"FFmpeg decoded {count} frames but the video lists {len(timestamps)} timestamps"
                )
            logger.info("Decoded %d frames in %.2fs", count, time.monotonic() - started)
        finally:
            if process.poll() is None:
                process.kill()
            process.wait()
            process.stdout.close()
