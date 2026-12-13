"""Finding the scale, rotation and shift that best map one set of 3D points onto another (Umeyama, 1991)."""

from dataclasses import dataclass

import numpy as np


class SimilarityError(Exception):
    """Raised when no similarity can be determined, for example because the points lie on a line."""


@dataclass(frozen=True, eq=False)
class Similarity:
    """target = scale * (rotation @ source) + translation, for each point."""

    scale: float
    rotation: np.ndarray     # (3, 3), a proper rotation (determinant +1)
    translation: np.ndarray  # (3,)
    rmse: float              # root-mean-square distance between the mapped source points and the target points

    def apply(self, points) -> np.ndarray:
        return self.scale * (np.asarray(points, dtype=np.float64) @ self.rotation.T) + self.translation

    def matrix(self) -> np.ndarray:
        """The same transformation as one 4x4 matrix."""
        m = np.eye(4)
        m[:3, :3] = self.scale * self.rotation
        m[:3, 3] = self.translation
        return m


def estimate_similarity(source, target) -> Similarity:
    """The least-squares similarity that maps the source points onto the target points, in order."""
    source = np.asarray(source, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if source.ndim != 2 or source.shape[1] != 3 or source.shape != target.shape:
        raise ValueError(f"Expected two arrays of shape (N, 3), got {source.shape} and {target.shape}")
    if not (np.isfinite(source).all() and np.isfinite(target).all()):
        raise ValueError("The points contain NaN or infinity")
    n = len(source)
    if n < 3:
        raise SimilarityError(f"At least 3 points are needed, got {n}")

    mean_source, mean_target = source.mean(axis=0), target.mean(axis=0)
    centred_source, centred_target = source - mean_source, target - mean_target
    variance = (centred_source ** 2).sum() / n
    if variance < 1e-12:
        raise SimilarityError("The source points are all in the same place")

    covariance = centred_target.T @ centred_source / n
    u, singular, vt = np.linalg.svd(covariance)
    if singular[1] <= 1e-6 * singular[0]:  # also true when singular[0] is 0
        raise SimilarityError("The points lie on a line (or are identical): the rotation cannot be determined")

    flip = np.eye(3)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        flip[2, 2] = -1  # never return a mirror image: keep the rotation proper
    rotation = u @ flip @ vt
    scale = float((singular * np.diag(flip)).sum() / variance)
    translation = mean_target - scale * rotation @ mean_source

    mapped = scale * (source @ rotation.T) + translation
    rmse = float(np.sqrt(np.mean(np.sum((mapped - target) ** 2, axis=1))))
    return Similarity(scale=scale, rotation=rotation, translation=translation, rmse=rmse)