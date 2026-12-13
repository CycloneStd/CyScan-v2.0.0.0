"""Reads and validates a video file with ffprobe (no decoding, so it is fast)."""

import json
import logging
import subprocess
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = (".mp4", ".mov", ".m4v", ".mkv", ".webm", ".avi")
FFPROBE_TIMEOUT_SECONDS = 30


class VideoError(Exception):
    """Raised when a video is missing, unsupported, unreadable or has no usable video stream."""


@dataclass(frozen=True)
class VideoInfo:
    path: str
    format_name: str
    codec: str
    width: int            # stored size, before any rotation flag is applied
    height: int
    rotation_deg: int     # 0, 90, 180 or 270: the rotation flag stored in the file
    fps: float            # average frame rate
    nominal_fps: float    # frame rate the file declares
    duration_s: float
    frame_count: int
    frame_count_exact: bool  # False when frame_count is an estimate (duration * fps)

    @property
    def display_size(self) -> tuple[int, int]:
        """(width, height) as a viewer sees it after the rotation flag is applied."""
        if self.rotation_deg in (90, 270):
            return self.height, self.width
        return self.width, self.height

    def to_dict(self) -> dict:
        return asdict(self)


def _to_float(value) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _parse_fraction(text) -> float:
    """Turn '30000/1001' or '30' into a float. Returns 0.0 for '0/0' or garbage."""
    try:
        return float(Fraction(text))
    except (TypeError, ValueError, ZeroDivisionError):
        return 0.0


def _rotation_degrees(stream: dict) -> int:
    """Read the rotation flag, from the newer or the older place ffprobe may report it."""
    raw = None
    for item in stream.get("side_data_list", []):
        if "rotation" in item:
            raw = item["rotation"]
    if raw is None:
        raw = stream.get("tags", {}).get("rotate")
    if raw is None:
        return 0
    degrees = _to_float(raw)
    return int(round(degrees / 90)) * 90 % 360  # -90 becomes 270


def parse_probe_output(data: dict, path) -> VideoInfo:
    """Turn ffprobe's JSON into a VideoInfo, or raise VideoError if it is not a usable video."""
    streams = [
        s for s in data.get("streams", [])
        if s.get("codec_type") == "video" and not s.get("disposition", {}).get("attached_pic")
    ]
    if not streams:
        raise VideoError(f"No video stream found in {path}")
    stream = streams[0]

    width, height = int(stream.get("width") or 0), int(stream.get("height") or 0)
    if width <= 0 or height <= 0:
        raise VideoError(f"Video has invalid dimensions ({width}x{height}): {path}")

    nominal_fps = _parse_fraction(stream.get("r_frame_rate"))
    average_fps = _parse_fraction(stream.get("avg_frame_rate"))
    fps = average_fps or nominal_fps
    if fps <= 0:
        raise VideoError(f"Could not determine the frame rate of {path}")

    duration = _to_float(stream.get("duration")) or _to_float(data.get("format", {}).get("duration"))
    if duration <= 0:
        raise VideoError(f"Could not determine the duration of {path}")

    try:
        frame_count = int(stream.get("nb_frames"))
    except (TypeError, ValueError):
        frame_count = 0
    exact = frame_count > 0
    if not exact:
        frame_count = round(duration * fps)
    if frame_count <= 0:
        raise VideoError(f"Video appears to contain no frames: {path}")

    return VideoInfo(
        path=str(path),
        format_name=data.get("format", {}).get("format_name", "unknown"),
        codec=stream.get("codec_name", "unknown"),
        width=width,
        height=height,
        rotation_deg=_rotation_degrees(stream),
        fps=fps,
        nominal_fps=nominal_fps or fps,
        duration_s=duration,
        frame_count=frame_count,
        frame_count_exact=exact,
    )


def probe_video(path) -> VideoInfo:
    """Validate a video file and return its metadata. Raises VideoError with a clear reason."""
    video = Path(path).expanduser()
    if not video.exists():
        raise VideoError(f"Video not found: {video}")
    if not video.is_file():
        raise VideoError(f"Not a file: {video}")
    if video.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise VideoError(
            f"Unsupported video format '{video.suffix}'. Supported: {', '.join(SUPPORTED_EXTENSIONS)}"
        )
    if video.stat().st_size == 0:
        raise VideoError(f"Video file is empty: {video}")
    video = video.resolve()

    command = ["ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(video)]
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=FFPROBE_TIMEOUT_SECONDS)
    except FileNotFoundError as error:
        raise VideoError("ffprobe was not found. Install FFmpeg (sudo apt install ffmpeg).") from error
    except subprocess.TimeoutExpired as error:
        raise VideoError(f"ffprobe timed out after {FFPROBE_TIMEOUT_SECONDS}s on {video}") from error

    if result.returncode != 0:
        raise VideoError(f"ffprobe could not read {video}: {result.stderr.strip() or 'no details'}")
    try:
        data = json.loads(result.stdout)
    except json.JSONDecodeError as error:
        raise VideoError(f"ffprobe returned unreadable output for {video}") from error

    info = parse_probe_output(data, video)
    logger.info(
        "Probed %s: %dx%d, %.2f fps, %.2fs, %d frames (%s)",
        video.name, info.width, info.height, info.fps, info.duration_s, info.frame_count,
        "exact" if info.frame_count_exact else "estimated",
    )
    return info