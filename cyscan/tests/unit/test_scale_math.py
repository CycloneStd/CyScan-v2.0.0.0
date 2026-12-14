import cv2
import numpy as np
import pytest

from cyscan.config import ScaleConfig
from cyscan.stages.geometry.scale import ScaleError, camera_centers, fit_to_marker, scale_intrinsics

SETTINGS = ScaleConfig(marker_id=7, marker_size_cm=10.0, min_marker_frames=6, max_reprojection_px=1.5,
                       min_ambiguity=1.5, min_side_px=40.0, max_fit_error_ratio=0.10)
RNG = np.random.default_rng(5)

TRUE_SCALE = 2.5
TRUE_ROTATION = cv2.Rodrigues(np.array([0.3, -0.5, 0.8]))[0]
TRUE_SHIFT = np.array([0.3, -0.2, 0.1])


def rotation_y(degrees):
    a = np.radians(degrees)
    return np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])


def ring(count=12, radius=0.5, span=180):
    """Camera positions on an arc around the marker, in metres, with a little variation in height."""
    a = np.radians(np.linspace(0, span, count))
    return np.column_stack([radius * np.cos(a), radius * np.sin(a), 0.3 + 0.05 * np.sin(3 * a)])


def to_model(marker_points):
    """The same positions as the model would report them: X_model = R^T (X_marker - T) / scale."""
    return (marker_points - TRUE_SHIFT) @ TRUE_ROTATION / TRUE_SCALE


def test_scale_intrinsics_halving_the_picture():
    k = np.array([[600.0, 0, 320], [0, 600.0, 240], [0, 0, 1]])
    half = scale_intrinsics(k, (640, 480), (320, 240))
    assert np.allclose(half, [[300, 0, 159.75], [0, 300, 119.75], [0, 0, 1]])
    assert np.allclose(scale_intrinsics(half, (320, 240), (640, 480)), k)  # and back again


def test_scale_intrinsics_with_different_ratios_on_the_two_axes():
    k = np.array([[100.0, 0, 50.0], [0, 200.0, 80.0], [0, 0, 1]])
    out = scale_intrinsics(k, (100, 200), (300, 100))  # width x3, height x0.5
    assert out[0, 0] == pytest.approx(300.0) and out[1, 1] == pytest.approx(100.0)
    assert out[0, 2] == pytest.approx(3 * 50.5 - 0.5) and out[1, 2] == pytest.approx(0.5 * 80.5 - 0.5)


def test_scale_intrinsics_rejects_empty_pictures():
    with pytest.raises(ValueError, match="positive"):
        scale_intrinsics(np.eye(3), (0, 480), (640, 480))


def test_camera_centers_undo_the_pose():
    centres = np.array([[0.5, 0.0, 0.3], [0.0, 0.5, 0.3], [-0.5, 0.0, 0.3]])
    extrinsics = np.tile(np.eye(4), (3, 1, 1))
    for i, centre in enumerate(centres):
        rotation = rotation_y(40 * i)
        extrinsics[i, :3, :3] = rotation
        extrinsics[i, :3, 3] = -rotation @ centre
    assert np.allclose(camera_centers(extrinsics), centres)


def test_a_known_scale_is_recovered_exactly_from_clean_positions():
    marker = ring(12)
    fit = fit_to_marker(to_model(marker), marker, SETTINGS)
    assert fit.similarity.scale == pytest.approx(TRUE_SCALE, rel=1e-9)
    assert np.allclose(fit.similarity.rotation, TRUE_ROTATION)
    assert fit.outliers == [] and fit.used == list(range(12))
    assert fit.rmse_m < 1e-9 and fit.scale_jackknife_pct < 1e-6
    assert fit.warnings == []


def test_noise_gives_a_small_error_a_nearly_right_scale_and_a_small_jackknife():
    marker = ring(20)
    fit = fit_to_marker(to_model(marker + RNG.normal(0, 0.005, size=marker.shape)), marker, SETTINGS)
    assert fit.similarity.scale == pytest.approx(TRUE_SCALE, rel=0.02)
    assert 0.002 < fit.rmse_m < 0.02
    assert 0 < fit.scale_jackknife_pct < 2.0


def test_one_wrong_camera_is_trimmed_and_does_not_spoil_the_scale():
    marker = ring(12)
    model = to_model(marker)
    bad = marker.copy()
    bad[4] += [0.2, 0.0, 0.0]  # one marker pose that is 20 cm off
    fit = fit_to_marker(model, bad, SETTINGS)
    assert fit.outliers == [4] and 4 not in fit.used
    assert fit.similarity.scale == pytest.approx(TRUE_SCALE, rel=0.01)


def test_too_few_cameras_are_rejected_with_the_count():
    marker = ring(5)
    with pytest.raises(ScaleError, match="only 5"):
        fit_to_marker(to_model(marker), marker, SETTINGS)


def test_cameras_on_a_line_cannot_determine_a_scale():
    line = np.outer(np.arange(8.0), [1.0, 2.0, 3.0])
    with pytest.raises(ScaleError, match="cannot determine"):
        fit_to_marker(line, ring(8), SETTINGS)


def test_two_unrelated_sets_of_positions_are_rejected_as_disagreeing():
    with pytest.raises(ScaleError, match="disagree"):
        fit_to_marker(RNG.normal(size=(10, 3)), ring(10), SETTINGS)


def test_cameras_that_barely_moved_give_a_warning():
    marker = ring(10, span=10)  # a 10 degree arc
    fit = fit_to_marker(to_model(marker), marker, SETTINGS)
    assert any("moved only" in w for w in fit.warnings)
    assert fit.baseline_over_distance < 0.2


def test_mismatched_shapes_are_rejected():
    with pytest.raises(ValueError, match="shape"):
        fit_to_marker(np.zeros((5, 3)), np.zeros((6, 3)), SETTINGS)