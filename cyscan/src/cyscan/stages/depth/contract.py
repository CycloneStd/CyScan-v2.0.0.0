import json
from dataclasses import dataclass, field

import numpy as np

STAGE_DIR = "02_depth"
DEPTH_DIR = "depth"
CONF_DIR = "conf"
CAMERAS_JSON = "cameras.json"
DEPTH_JSON = "depth.json"
SCHEMA_VERSION = 1

# Tolerances and limits. These are first guesses, to be checked against the first real model output.
BOTTOM_ROW_TOLERANCE = 1e-4   # the last row of a pose matrix must be 0 0 0 1
ROTATION_TOLERANCE = 1e-3     # how far R @ R.T may be from the identity matrix
MIN_VALID_FRACTION = 0.5      # below this share of usable depth pixels, warn
FOCAL_RANGE = (0.3, 3.0)      # plausible focal length, as a multiple of the image width
STATIC_CAMERA_SPREAD = 1e-8   # camera positions closer together than this count as "not moving"


class DepthContractError(Exception):
    """Raised when a prediction breaks the contract and must not be saved."""


@dataclass(frozen=True, eq=False)
class DepthPrediction:
    """What a model must hand to the stage: N images in, N of everything out, in the same order.

    depth:        (N, H, W) one value per pixel. Whether it is the distance along the viewing axis or
                  along the pixel's ray, and whether its scale is relative or metric, is NOT assumed
                  here; it is recorded by the stage and confirmed on real output.
    confidence:   (N, H, W)
    extrinsics:   (N, 4, 4) world-to-camera, OpenCV convention (x right, y down, z forward)
    intrinsics:   (N, 3, 3) in pixels of the H x W depth image
    meta:         anything extra the model wants recorded (for example peak GPU memory); must be JSON-friendly
    """

    depth: np.ndarray
    confidence: np.ndarray
    extrinsics: np.ndarray
    intrinsics: np.ndarray
    meta: dict = field(default_factory=dict)


@dataclass(frozen=True)
class FrameStats:
    valid_fraction: float
    depth_min: float
    depth_max: float
    conf_min: float
    conf_max: float


@dataclass(frozen=True)
class PredictionReport:
    frame_count: int
    image_size: tuple[int, int]
    frames: list[FrameStats]
    warnings: list[str]


def _float_array(name: str, value, ndim: int) -> np.ndarray:
    if not isinstance(value, np.ndarray):
        raise DepthContractError(f"{name} must be a numpy array, got {type(value).__name__}")
    if not np.issubdtype(value.dtype, np.floating):
        raise DepthContractError(f"{name} must hold floating-point numbers, got {value.dtype}")
    if value.ndim != ndim:
        raise DepthContractError(f"{name} must have {ndim} dimensions, got shape {value.shape}")
    return value


def validate_prediction(prediction: DepthPrediction, expected_frames: int) -> PredictionReport:
    """Check a prediction against the contract. Raises DepthContractError, or returns a report."""
    if not isinstance(prediction, DepthPrediction):
        raise DepthContractError(f"The model must return a DepthPrediction, got {type(prediction).__name__}")
    if not isinstance(prediction.meta, dict):
        raise DepthContractError(f"meta must be a dictionary, got {type(prediction.meta).__name__}")
    try:
        json.dumps(prediction.meta)
    except (TypeError, ValueError) as error:
        raise DepthContractError(f"meta must be JSON-serialisable: {error}") from error

    depth = _float_array("depth", prediction.depth, 3)
    conf = _float_array("confidence", prediction.confidence, 3)
    extrinsics = _float_array("extrinsics", prediction.extrinsics, 3)
    intrinsics = _float_array("intrinsics", prediction.intrinsics, 3)

    count, height, width = depth.shape
    if count != expected_frames:
        raise DepthContractError(f"The model returned {count} frames but {expected_frames} were sent")
    if count == 0 or height == 0 or width == 0:
        raise DepthContractError("The depth maps are empty")
    if conf.shape != depth.shape:
        raise DepthContractError(f"confidence shape {conf.shape} does not match depth shape {depth.shape}")
    if extrinsics.shape != (count, 4, 4):
        raise DepthContractError(
            f"extrinsics must have shape ({count}, 4, 4), got {extrinsics.shape}; "
            "a 3x4 pose must be extended to 4x4 by the model adapter"
        )
    if intrinsics.shape != (count, 3, 3):
        raise DepthContractError(f"intrinsics must have shape ({count}, 3, 3), got {intrinsics.shape}")

    warnings: list[str] = []
    stats: list[FrameStats] = []
    for i in range(count):
        ext, k = extrinsics[i], intrinsics[i]
        if not (np.isfinite(ext).all() and np.isfinite(k).all()):
            raise DepthContractError(f"image {i}: camera matrices contain NaN or infinity")
        if not np.allclose(ext[3], [0, 0, 0, 1], atol=BOTTOM_ROW_TOLERANCE):
            raise DepthContractError(f"image {i}: the last row of the extrinsic matrix must be 0 0 0 1")
        rotation = ext[:3, :3]
        if not np.allclose(rotation @ rotation.T, np.eye(3), atol=ROTATION_TOLERANCE):
            raise DepthContractError(
                f"image {i}: the extrinsic rotation is not a rotation matrix (its rows are not orthonormal)"
            )
        if np.linalg.det(rotation) < 0:
            raise DepthContractError(f"image {i}: the extrinsic rotation is mirrored (negative determinant)")
        if not np.allclose(k[2], [0, 0, 1], atol=1e-6):
            raise DepthContractError(f"image {i}: the last row of the intrinsic matrix must be 0 0 1")
        fx, fy, cx, cy = k[0, 0], k[1, 1], k[0, 2], k[1, 2]
        if fx <= 0 or fy <= 0:
            raise DepthContractError(f"image {i}: focal lengths must be positive, got {fx} and {fy}")
        if not (0 < cx < width and 0 < cy < height):
            raise DepthContractError(
                f"image {i}: the principal point ({cx}, {cy}) lies outside the {width}x{height} image"
            )
        if abs(k[0, 1]) > 1e-3 * fx:
            warnings.append(f"image {i}: the intrinsics have noticeable skew ({k[0, 1]})")
        if not FOCAL_RANGE[0] * width <= fx <= FOCAL_RANGE[1] * width:
            warnings.append(f"image {i}: unusual focal length {fx:.1f} px for an image {width} px wide")

        d = depth[i]
        valid = np.isfinite(d) & (d > 0)
        fraction = float(valid.mean())
        if fraction == 0:
            raise DepthContractError(
                f"image {i}: depth has no valid pixels (all are zero, negative, NaN or infinite)"
            )
        if fraction < MIN_VALID_FRACTION:
            warnings.append(f"image {i}: only {fraction:.0%} of the depth pixels are valid")
        c = conf[i]
        finite = np.isfinite(c)
        if not finite.any():
            raise DepthContractError(f"image {i}: confidence has no finite values")
        if not finite.all():
            warnings.append(f"image {i}: confidence contains non-finite values")
        stats.append(FrameStats(
            valid_fraction=fraction,
            depth_min=float(d[valid].min()), depth_max=float(d[valid].max()),
            conf_min=float(c[finite].min()), conf_max=float(c[finite].max()),
        ))

    if count > 1:
        centers = -np.einsum("nji,nj->ni", extrinsics[:, :3, :3], extrinsics[:, :3, 3])
        if np.ptp(centers, axis=0).max() < STATIC_CAMERA_SPREAD:
            warnings.append(
                "All camera positions are identical: the camera does not move between images. "
                "That is only valid for a fixed camera filming a turntable."
            )

    return PredictionReport(frame_count=count, image_size=(width, height), frames=stats, warnings=warnings)