import numpy as np
import pytest

from cyscan.stages.geometry.similarity import SimilarityError, estimate_similarity

RNG = np.random.default_rng(1)


def random_rotation():
    q, r = np.linalg.qr(RNG.normal(size=(3, 3)))
    q = q @ np.diag(np.sign(np.diag(r)))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1
    return q


def transform(points, scale, rotation, shift):
    return scale * points @ rotation.T + shift


def test_a_known_similarity_is_recovered_exactly():
    rotation, shift = random_rotation(), np.array([1.0, -2.0, 0.5])
    source = RNG.normal(size=(20, 3))
    found = estimate_similarity(source, transform(source, 2.5, rotation, shift))
    assert found.scale == pytest.approx(2.5, rel=1e-9)
    assert np.allclose(found.rotation, rotation)
    assert np.allclose(found.translation, shift)
    assert found.rmse < 1e-9


def test_flat_point_sets_work_like_cameras_all_at_the_same_height():
    angles = np.radians(np.arange(0, 180, 20))
    ring = np.column_stack([np.cos(angles), np.sin(angles), np.full(len(angles), 0.3)])
    rotation, shift = random_rotation(), np.array([0.2, 0.1, -0.4])
    found = estimate_similarity(ring, transform(ring, 0.4, rotation, shift))
    assert found.scale == pytest.approx(0.4, rel=1e-9)
    assert np.allclose(found.rotation, rotation)
    assert found.rmse < 1e-9


def test_the_rotation_is_always_proper_even_when_the_target_is_a_mirror_image():
    source = RNG.normal(size=(30, 3))
    mirrored = source * np.array([-1.0, 1.0, 1.0])
    found = estimate_similarity(source, mirrored)
    assert np.linalg.det(found.rotation) == pytest.approx(1.0)
    assert found.rmse > 0.1  # a proper rotation cannot fit a mirror image of scattered points


def test_noise_gives_a_small_error_and_a_nearly_right_scale():
    source = RNG.normal(size=(200, 3))
    target = transform(source, 3.0, random_rotation(), np.zeros(3)) + RNG.normal(0, 0.01, size=(200, 3))
    found = estimate_similarity(source, target)
    assert found.scale == pytest.approx(3.0, rel=0.02)
    assert 0.01 < found.rmse < 0.03  # about 0.01 * sqrt(3)


def test_apply_and_matrix_agree():
    source = RNG.normal(size=(10, 3))
    found = estimate_similarity(source, transform(source, 1.7, random_rotation(), np.array([3.0, 0, 1])))
    homogeneous = np.column_stack([source, np.ones(len(source))])
    assert np.allclose((homogeneous @ found.matrix().T)[:, :3], found.apply(source))


def test_points_on_a_line_are_rejected():
    line = np.outer(np.arange(6.0), [1.0, 2.0, 3.0])
    with pytest.raises(SimilarityError, match="line"):
        estimate_similarity(line, line * 2)


def test_identical_source_points_are_rejected():
    with pytest.raises(SimilarityError, match="same place"):
        estimate_similarity(np.ones((5, 3)), RNG.normal(size=(5, 3)))


def test_fewer_than_three_points_are_rejected():
    with pytest.raises(SimilarityError, match="At least 3"):
        estimate_similarity(RNG.normal(size=(2, 3)), RNG.normal(size=(2, 3)))


def test_mismatched_shapes_are_rejected():
    with pytest.raises(ValueError, match="shape"):
        estimate_similarity(RNG.normal(size=(5, 3)), RNG.normal(size=(6, 3)))


def test_non_finite_points_are_rejected():
    points = RNG.normal(size=(5, 3))
    bad = points.copy()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        estimate_similarity(points, bad)