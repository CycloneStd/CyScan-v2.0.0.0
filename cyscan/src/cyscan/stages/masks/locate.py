"""Finds the filmed object in 3D, so that nobody has to click on it.

The floor is the large plane below every camera. What stands on it is cut into separate pieces; the object is the
piece nearest to the point all cameras look at. Its outline and a few places on it tell the mask model what to cut out.
All sizes are fractions of the typical camera distance, because the depth stage's units are arbitrary.
"""

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from cyscan.stages.depth.contract import DepthPrediction

# First guesses, tried on ONE real video (the chair).
CELL = 0.02              # size of the grid cells used to tell pieces apart
FLOOR_TOLERANCE = 0.01   # how thick the floor plane may be
FLOOR_CLEARANCE = 0.035  # what is lower than this counts as floor (the marker sheet, shadows)
EDGE_LIMIT = 0.02        # relative depth step from pixel to pixel above which a pixel is a smeared edge
REACH = 1.2              # half the side of the searched cube
MIN_PIECE_CELLS = 30
SAMPLED_FRAMES = 56
PIXEL_STEP = 1           # every pixel: a step of 3 skipped thin bars on the chair


class LocateError(Exception):
    """Raised when no object can be found in the depth maps."""


@dataclass(frozen=True, eq=False)
class LocatedObject:
    cells: np.ndarray        # (M, 3) centres of the grid cells the object fills, in the depth stage's world
    cell_size: float
    floor_point: np.ndarray
    up: np.ndarray           # unit vector, away from the floor
    camera_distance: float


def _cameras(prediction: DepthPrediction):
    e = np.asarray(prediction.extrinsics, dtype=np.float64)
    return e, -np.einsum("nji,nj->ni", e[:, :3, :3], e[:, :3, 3])


def _look_point(e, centres) -> np.ndarray:
    """The point closest to the viewing axes of all cameras."""
    axes = e[:, 2, :3]
    m = np.eye(3)[None] - axes[:, :, None] * axes[:, None, :]
    try:
        return np.linalg.solve(m.sum(axis=0), np.einsum("nij,nj->i", m, centres))
    except np.linalg.LinAlgError as error:
        raise LocateError("The cameras all look in the same direction, so the object cannot be located") from error


def _world_points(prediction, e, i) -> np.ndarray:
    depth, k = np.asarray(prediction.depth[i], dtype=np.float64), prediction.intrinsics[i]
    valid = np.isfinite(depth) & (depth > 0)
    safe = np.where(valid, depth, 1.0)
    steps = np.hypot(*np.gradient(np.where(valid, depth, 0.0))) / safe
    v, u = np.mgrid[0:depth.shape[0]:PIXEL_STEP, 0:depth.shape[1]:PIXEL_STEP]
    keep = (valid & (steps < EDGE_LIMIT))[::PIXEL_STEP, ::PIXEL_STEP]
    d, u, v = depth[::PIXEL_STEP, ::PIXEL_STEP][keep], u[keep], v[keep]
    camera = np.stack([(u - k[0, 2]) / k[0, 0] * d, (v - k[1, 2]) / k[1, 1] * d, d], axis=1)
    return (camera - e[i, :3, 3]) @ e[i, :3, :3]


def _find_floor(points, centres, distance, rng):
    best = None
    for _ in range(500):
        a, b, c = points[rng.choice(len(points), 3, replace=False)]
        normal = np.cross(b - a, c - a)
        length = np.linalg.norm(normal)
        if length < 1e-12:
            continue
        normal /= length
        above = (centres - a) @ normal
        if above.mean() < 0:
            normal, above = -normal, -above
        if (above <= 0).any():
            continue  # a floor lies below every camera...
        heights = (points - a) @ normal
        score = (np.abs(heights) < FLOOR_TOLERANCE * distance).sum() - 3 * (heights < -3 * FLOOR_TOLERANCE * distance).sum()
        if best is None or score > best[0]:  # ...and has next to nothing underneath it
            best = (score, normal, a)
    if best is None or best[0] <= 0:
        raise LocateError("No floor was found: film the object standing on a flat floor or table that is in view")
    return best[2], best[1]


def locate_object(prediction: DepthPrediction, seed: int = 0) -> LocatedObject:
    rng = np.random.default_rng(seed)
    e, centres = _cameras(prediction)
    count = len(e)
    look = _look_point(e, centres)
    distance = float(np.median(np.linalg.norm(centres - look, axis=1)))
    if not np.isfinite(distance) or distance <= 0:
        raise LocateError("The camera positions are unusable")

    chosen = np.unique(np.linspace(0, count - 1, min(count, SAMPLED_FRAMES)).round().astype(int))
    clouds = [_world_points(prediction, e, i) for i in chosen]
    everything = np.concatenate(clouds)
    everything = everything[np.linalg.norm(everything - look, axis=1) < 1.5 * distance]
    if len(everything) < 1000:
        raise LocateError("There is almost no usable depth near the point the cameras look at")
    sample = everything[rng.choice(len(everything), min(40000, len(everything)), replace=False)]
    floor_point, up = _find_floor(sample, centres, distance, rng)

    cell = CELL * distance
    corner, side = look - REACH * distance, int(2 * REACH / CELL)
    seen_by = np.zeros((side,) * 3, dtype=int)
    for cloud in clouds:
        cloud = cloud[(cloud - floor_point) @ up > FLOOR_CLEARANCE * distance]
        index = np.floor((cloud - corner) / cell).astype(int)
        index = np.unique(index[((index >= 0) & (index < side)).all(axis=1)], axis=0)
        seen_by[tuple(index.T)] += 1
    filled = seen_by >= min(4, max(2, len(chosen) // 4))
    labels, _ = ndimage.label(filled, np.ones((3, 3, 3)))
    index = np.argwhere(filled)
    piece = labels[filled]
    large = np.bincount(piece, minlength=1)[piece] >= MIN_PIECE_CELLS if len(piece) else np.zeros(0, bool)
    if not large.any():
        raise LocateError("Nothing was found standing on the floor where the cameras look")
    positions = corner + (index + 0.5) * cell
    nearest = np.argmin(np.where(large, np.linalg.norm(positions - look, axis=1), np.inf))
    return LocatedObject(positions[piece == piece[nearest]], cell, floor_point, up, distance)


def _project(cells, prediction, i):
    e, k = np.asarray(prediction.extrinsics[i], dtype=np.float64), prediction.intrinsics[i]
    camera = cells @ e[:3, :3].T + e[:3, 3]
    camera = camera[camera[:, 2] > 1e-6]
    pixels = camera @ np.asarray(k, dtype=np.float64).T
    return pixels[:, :2] / pixels[:, 2:], camera[:, 2]


def box_prompt(located: LocatedObject, prediction: DepthPrediction, i: int):
    """[left, top, right, bottom] around the object in depth-map pixels, or None if it is out of the picture."""
    height, width = prediction.depth[i].shape
    # The lowest slice was left out as floor: let whatever nearly reaches the floor stand on it again.
    heights = (located.cells - located.floor_point) @ located.up
    feet = heights < 2 * FLOOR_CLEARANCE * located.camera_distance
    on_floor = located.cells[feet] - heights[feet, None] * located.up
    pixels, _ = _project(np.concatenate([located.cells, on_floor]), prediction, i)
    if len(pixels) == 0:
        return None
    (left, top), (right, bottom) = np.percentile(pixels, 1, axis=0), np.percentile(pixels, 99, axis=0)
    left, right = np.clip([left, right], 0, width - 1)
    top, bottom = np.clip([top, bottom], 0, height - 1)
    return None if right - left < 2 or bottom - top < 2 else [float(left), float(top), float(right), float(bottom)]


def point_prompts(located: LocatedObject, prediction: DepthPrediction, i: int, count: int = 6) -> list[list[float]]:
    """Up to `count` places on the object that this frame really sees, far apart, as [x, y] in depth-map pixels."""
    depth = np.asarray(prediction.depth[i])
    height, width = depth.shape
    pixels, z = _project(located.cells, prediction, i)
    pixels = np.round(pixels).astype(int)
    inside = ((pixels >= 3) & (pixels < [width - 3, height - 3])).all(axis=1)
    pixels, z = pixels[inside], z[inside]
    x, y = pixels[:, 0], pixels[:, 1]
    here = depth[y, x]
    spread = (ndimage.maximum_filter(depth, 7) - ndimage.minimum_filter(depth, 7))[y, x]
    visible = (np.abs(here - z) < 1.5 * located.cell_size) & (spread < 0.05 * here)  # and not beside an edge
    pixels = pixels[visible]
    if len(pixels) == 0:
        return []
    picked = [int(np.argmin(np.linalg.norm(pixels - np.median(pixels, axis=0), axis=1)))]
    while len(picked) < min(count, len(pixels)):
        gaps = np.min([np.linalg.norm(pixels - pixels[j], axis=1) for j in picked], axis=0)
        picked.append(int(np.argmax(gaps)))
    return pixels[picked].astype(float).tolist()
