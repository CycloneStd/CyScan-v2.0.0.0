"""Finding a printed ArUco marker in a picture and measuring where the camera is relative to it."""

from dataclasses import dataclass

import cv2
import numpy as np

# The marker CyScan expects: the 4x4-bit family, id 7 (the image made with cv2.aruco.generateImageMarker).
MARKER_DICTIONARY = cv2.aruco.DICT_4X4_50
MARKER_ID = 7


class MarkerError(Exception):
    """Raised when the pose of a detected marker cannot be computed."""


@dataclass(frozen=True, eq=False)
class MarkerPose:
    rotation: np.ndarray     # (3, 3): turns marker coordinates into camera coordinates
    translation: np.ndarray  # (3,): the marker's centre in camera coordinates, in the units of marker_size
    reprojection_px: float   # RMS distance, in pixels, between the corners seen and the corners this pose predicts
    ambiguity: float         # error of the runner-up pose divided by this one's; near 1 = the two cannot be told apart
    side_px: float           # average side length of the marker in the picture, in pixels


def make_detector() -> "cv2.aruco.ArucoDetector":
    dictionary = cv2.aruco.getPredefinedDictionary(MARKER_DICTIONARY)
    parameters = cv2.aruco.DetectorParameters()
    parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX  # corners located to a fraction of a pixel
    return cv2.aruco.ArucoDetector(dictionary, parameters)


def detect_marker(image, marker_id: int = MARKER_ID, detector=None):
    """Find our marker. Returns its 4 corners as a (4, 2) array in pixels, or None.

    The corners are in the marker's own order: top-left, top-right, bottom-right, bottom-left as printed,
    whichever way the marker appears in the picture.
    """
    detector = detector or make_detector()
    corners, ids, _ = detector.detectMarkers(image)
    if ids is None:
        return None
    for marker_corners, found_id in zip(corners, ids.flatten()):
        if int(found_id) == marker_id:
            return np.asarray(marker_corners, dtype=np.float64).reshape(4, 2)
    return None


def _marker_corners_3d(marker_size: float) -> np.ndarray:
    """The marker's corners in its own frame: x to the right, y up the page, z out of the printed face."""
    half = marker_size / 2
    return np.array([[-half, half, 0], [half, half, 0], [half, -half, 0], [-half, -half, 0]], dtype=np.float64)


def marker_pose(corners, camera_matrix, marker_size: float) -> MarkerPose:
    """Where the marker is relative to the camera, in the units of marker_size (use metres for metres)."""
    corners = np.asarray(corners, dtype=np.float64)
    camera_matrix = np.asarray(camera_matrix, dtype=np.float64)
    if corners.shape != (4, 2) or not np.isfinite(corners).all():
        raise ValueError(f"corners must be a finite (4, 2) array, got shape {corners.shape}")
    if camera_matrix.shape != (3, 3) or not np.isfinite(camera_matrix).all():
        raise ValueError(f"camera_matrix must be a finite (3, 3) array, got shape {camera_matrix.shape}")
    if not marker_size > 0:
        raise ValueError(f"marker_size must be positive, got {marker_size}")

    object_points = _marker_corners_3d(marker_size)
    no_distortion = np.zeros((5, 1))
    count, rotation_vectors, translation_vectors, _ = cv2.solvePnPGeneric(
        object_points, corners, camera_matrix, no_distortion, flags=cv2.SOLVEPNP_IPPE_SQUARE
    )
    if count < 1:
        raise MarkerError("The marker's pose could not be computed")

    # A square seen from a distance has two mathematically valid poses. Score both ourselves.
    candidates = []
    for rotation_vector, translation_vector in zip(rotation_vectors, translation_vectors):
        projected, _ = cv2.projectPoints(object_points, rotation_vector, translation_vector, camera_matrix, no_distortion)
        error = float(np.sqrt(np.mean(np.sum((projected.reshape(4, 2) - corners) ** 2, axis=1))))
        rotation, _ = cv2.Rodrigues(rotation_vector)
        translation = np.asarray(translation_vector, dtype=np.float64).reshape(3)
        in_front = ((object_points @ rotation.T) + translation)[:, 2] > 0
        if in_front.all():
            candidates.append((error, rotation, translation))
    if not candidates:
        raise MarkerError("Every candidate pose puts the marker behind the camera")
    candidates.sort(key=lambda candidate: candidate[0])

    best = candidates[0]
    ambiguity = candidates[1][0] / max(best[0], 1e-9) if len(candidates) > 1 else float("inf")
    sides = np.linalg.norm(np.roll(corners, -1, axis=0) - corners, axis=1)
    return MarkerPose(rotation=best[1], translation=best[2], reprojection_px=best[0],
                      ambiguity=ambiguity, side_px=float(sides.mean()))


def camera_center_in_marker_frame(pose: MarkerPose) -> np.ndarray:
    """Where the camera is, in the marker's own coordinates (origin at the marker's centre)."""
    return -pose.rotation.T @ pose.translation