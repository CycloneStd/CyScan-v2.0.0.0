"""Turns a finished depth stage into pictures you can look at."""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from cyscan.run import load_run
from cyscan.stages.depth.contract import DepthContractError
from cyscan.stages.depth.reader import load_depth_stage
from cyscan.stages.preprocess.stage import FRAMES_JSON
from cyscan.stages.preprocess.stage import STAGE_DIR as FRAMES_DIR

PANEL_MIN_WIDTH = 256
HEADER_HEIGHT = 22
PATH_IMAGE_SIZE = 800


def colorize(
    values: np.ndarray,
    valid: np.ndarray,
    near_is_warm: bool = False,
) -> np.ndarray:
    """Turn a map of numbers into a colour picture. Invalid pixels are black."""
    image = np.zeros(values.shape + (3,), dtype=np.uint8)
    if not valid.any():
        return image
    low, high = np.percentile(values[valid], [2, 98])
    span = high - low
    t = (
        np.full(values.shape, 0.5)
        if span <= 0
        else np.clip((values - low) / span, 0, 1)
    )
    t = np.nan_to_num(t, nan=0.0, posinf=1.0, neginf=0.0)
    if near_is_warm:
        t = 1 - t
    colours = cv2.applyColorMap(
        (t * 255).astype(np.uint8),
        cv2.COLORMAP_JET,
    )
    image[valid] = colours[valid]
    return image


def make_panel(
    frame_bgr: np.ndarray,
    depth: np.ndarray,
    conf: np.ndarray,
    label: str,
) -> np.ndarray:
    """Make [original frame | depth | confidence] with a one-line header."""
    height, width = depth.shape
    scale = max(1, round(PANEL_MIN_WIDTH / width))
    size = (width * scale, height * scale)
    depth_valid = np.isfinite(depth) & (depth > 0)
    conf_valid = np.isfinite(conf)
    panels = [
        cv2.resize(frame_bgr, size, interpolation=cv2.INTER_AREA),
        cv2.resize(
            colorize(depth, depth_valid, near_is_warm=True),
            size,
            interpolation=cv2.INTER_NEAREST,
        ),
        cv2.resize(
            colorize(conf, conf_valid),
            size,
            interpolation=cv2.INTER_NEAREST,
        ),
    ]
    header = np.zeros(
        (HEADER_HEIGHT, size[0] * 3, 3),
        dtype=np.uint8,
    )
    if depth_valid.any():
        depth_range = (
            f"{depth[depth_valid].min():.3g}.."
            f"{depth[depth_valid].max():.3g}"
        )
    else:
        depth_range = "none"
    if conf_valid.any():
        conf_range = (
            f"{conf[conf_valid].min():.3g}.."
            f"{conf[conf_valid].max():.3g}"
        )
    else:
        conf_range = "none"
    text = (
        f"{label}  depth {depth_range} (red = near)"
        f"  confidence {conf_range}"
    )
    cv2.putText(
        header,
        text,
        (4, 15),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.4,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return np.vstack([header, np.hstack(panels)])


def camera_centres(extrinsics: np.ndarray) -> np.ndarray:
    """Return camera positions -R^T t."""
    return -np.einsum(
        "nji,nj->ni",
        extrinsics[:, :3, :3],
        extrinsics[:, :3, 3],
    )


def rotation_summary(extrinsics: np.ndarray) -> dict:
    """Calculate first-to-last and cumulative camera turning."""
    rotations = extrinsics[:, :3, :3].astype(np.float64)

    def angle(a, b):
        cosine = (np.trace(a @ b.T) - 1) / 2
        return float(
            np.degrees(np.arccos(np.clip(cosine, -1, 1)))
        )

    steps = [
        angle(rotations[i], rotations[i - 1])
        for i in range(1, len(rotations))
    ]
    return {
        "first_to_last_deg": (
            angle(rotations[-1], rotations[0])
            if len(rotations) > 1
            else 0.0
        ),
        "cumulative_deg": float(sum(steps)),
    }


def camera_path_image(
    extrinsics: np.ndarray,
    size: int = PATH_IMAGE_SIZE,
) -> np.ndarray:
    """Plot cameras in their principal plane of motion."""
    image = np.full((size, size, 3), 30, dtype=np.uint8)
    extrinsics = extrinsics.astype(np.float64)
    centres = camera_centres(extrinsics)
    looks = extrinsics[:, 2, :3]

    centred = centres - centres.mean(axis=0)
    _, _, axes = np.linalg.svd(
        centred,
        full_matrices=True,
    )
    points = centred @ axes[:2].T
    directions = looks @ axes[:2].T
    extent = np.abs(points).max()
    plot_scale = (
        (size / 2 - 90) / extent
        if extent > 1e-12
        else 1.0
    )

    def pixel(point):
        return (
            int(size / 2 + point[0] * plot_scale),
            int(size / 2 - point[1] * plot_scale),
        )

    pixels = [pixel(point) for point in points]
    for first, second in zip(pixels, pixels[1:]):
        cv2.line(
            image,
            first,
            second,
            (160, 160, 160),
            1,
            cv2.LINE_AA,
        )
    stride = max(1, len(pixels) // 12)
    for i in range(0, len(pixels), stride):
        direction = directions[i]
        norm = np.linalg.norm(direction)
        if norm > 1e-6:
            tip = (
                int(pixels[i][0] + 40 * direction[0] / norm),
                int(pixels[i][1] - 40 * direction[1] / norm),
            )
            cv2.arrowedLine(
                image,
                pixels[i],
                tip,
                (0, 200, 255),
                1,
                cv2.LINE_AA,
                tipLength=0.3,
            )
    cv2.circle(image, pixels[0], 7, (0, 220, 0), -1)
    cv2.circle(image, pixels[-1], 7, (0, 0, 230), -1)
    cv2.putText(
        image,
        "start",
        (pixels[0][0] + 10, pixels[0][1] - 8),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (0, 220, 0),
        1,
    )
    cv2.putText(
        image,
        "end",
        (pixels[-1][0] + 10, pixels[-1][1] + 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (0, 0, 230),
        1,
    )
    cv2.putText(
        image,
        "camera path: cameras, plane of motion, relative units",
        (10, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (255, 255, 255),
        1,
    )
    return image


def make_preview(
    run_root,
    out_dir,
    max_frames: int = 8,
) -> dict:
    """Write depth previews and a camera-path image for a run."""
    if max_frames < 1:
        raise ValueError("max_frames must be at least 1")
    run_root = Path(run_root)
    out_dir = Path(out_dir)
    loaded = load_depth_stage(run_root)

    frames_json = run_root / FRAMES_DIR / FRAMES_JSON
    try:
        document = json.loads(frames_json.read_text())
        files = {
            Path(entry["file"]).stem: entry["file"]
            for entry in document["frames"]
        }
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise DepthContractError(
            f"Cannot read the frame list {frames_json}: {error!r}"
        ) from error

    count = len(loaded.stems)
    picks = sorted(
        {
            int(round(value))
            for value in np.linspace(
                0,
                count - 1,
                min(max_frames, count),
            )
        }
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for position in picks:
        stem = loaded.stems[position]
        if stem not in files:
            raise DepthContractError(
                f"Frame {stem} is not listed in {frames_json}"
            )
        frame_path = run_root / FRAMES_DIR / files[stem]
        frame = cv2.imread(str(frame_path))
        if frame is None:
            raise DepthContractError(
                f"Cannot read the frame image {frame_path}"
            )
        panel = make_panel(
            frame,
            loaded.prediction.depth[position],
            loaded.prediction.confidence[position],
            f"frame {stem}",
        )
        cv2.imwrite(
            str(out_dir / f"preview_{stem}.png"),
            panel,
        )
        written.append(f"preview_{stem}.png")
    cv2.imwrite(
        str(out_dir / "camera_path.png"),
        camera_path_image(loaded.prediction.extrinsics),
    )

    return {
        "frames_in_stage": count,
        "previews": written,
        "camera_path": "camera_path.png",
        "rotation": rotation_summary(
            loaded.prediction.extrinsics
        ),
        "model": loaded.document["model"],
        "depth_image_size": loaded.document["depth_image_size"],
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "run",
        help="a run id, the word 'latest', or a run folder",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("/tmp/cyscan_depth_preview"),
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=8,
    )
    args = parser.parse_args(argv)
    try:
        run = load_run(args.run)
        result = make_preview(
            run.root,
            args.out,
            args.max_frames,
        )
    except (OSError, ValueError, DepthContractError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    model = result["model"]
    size = result["depth_image_size"]
    turn = result["rotation"]
    print(f"Run:              {run.run_id}")
    print(
        f"Model:            {model['name']} "
        f"({model['license']}, {model['scale']} scale, "
        f"{model['device']})"
    )
    print(
        f"Frames in stage:  {result['frames_in_stage']} "
        f"(depth maps {size['width']}x{size['height']})"
    )
    print(
        f"Camera turned:    {turn['first_to_last_deg']:.1f} degrees "
        f"from first to last, "
        f"{turn['cumulative_deg']:.1f} degrees in total"
    )
    print(
        f"Pictures in {args.out}: "
        f"{', '.join(result['previews'])}, "
        f"{result['camera_path']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
