import numpy as np
import pytest

from cyscan.stages.depth.contract import DepthContractError, DepthPrediction, validate_prediction


def rotation_y(degrees):
    a = np.radians(degrees)
    return np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])


def make(n=3, height=6, width=8, **changes):
    """A valid prediction: n small images, cameras sliding sideways, a focal length equal to the width."""
    extrinsics = np.tile(np.eye(4, dtype=np.float32), (n, 1, 1))
    extrinsics[:, 0, 3] = 0.1 * np.arange(n)
    intrinsics = np.tile(np.array([[8, 0, 4], [0, 8, 3], [0, 0, 1]], dtype=np.float32), (n, 1, 1))
    values = dict(
        depth=np.full((n, height, width), 2.0, dtype=np.float32),
        confidence=np.full((n, height, width), 1.0, dtype=np.float32),
        extrinsics=extrinsics,
        intrinsics=intrinsics,
    )
    values.update(changes)
    return DepthPrediction(**values)


def edited(array, index, value):
    copy = array.copy()
    copy[index] = value
    return copy


def test_a_valid_prediction_passes_and_reports_the_image_size():
    report = validate_prediction(make(), expected_frames=3)
    assert report.frame_count == 3
    assert report.image_size == (8, 6)
    assert report.warnings == []


def test_report_records_per_frame_statistics():
    depth = np.full((3, 6, 8), 2.0, dtype=np.float32)
    depth[0, 0, 0], depth[0, 0, 1] = 1.0, 5.0
    conf = np.full((3, 6, 8), 1.0, dtype=np.float32)
    conf[0, 0, 0] = 0.25
    stats = validate_prediction(make(depth=depth, confidence=conf), 3).frames[0]
    assert (stats.depth_min, stats.depth_max) == (1.0, 5.0)
    assert (stats.conf_min, stats.conf_max) == (0.25, 1.0)
    assert stats.valid_fraction == 1.0


def test_wrong_frame_count_is_rejected():
    with pytest.raises(DepthContractError, match="returned 3 frames but 2 were sent"):
        validate_prediction(make(n=3), expected_frames=2)


def test_three_by_four_extrinsics_are_rejected_with_a_hint():
    with pytest.raises(DepthContractError, match="4x4"):
        validate_prediction(make(extrinsics=np.zeros((3, 3, 4), dtype=np.float32)), 3)


@pytest.mark.parametrize("bad_depth, message", [
    (np.zeros((3, 6, 8), dtype=np.float32).tolist(), "numpy array"),
    (np.ones((3, 6, 8), dtype=np.int32), "floating-point"),
    (np.ones((6, 8), dtype=np.float32), "3 dimensions"),
])
def test_depth_must_be_a_floating_point_numpy_array_with_three_dimensions(bad_depth, message):
    with pytest.raises(DepthContractError, match=message):
        validate_prediction(make(depth=bad_depth), 3)


def test_confidence_shape_must_match_depth():
    with pytest.raises(DepthContractError, match="confidence shape"):
        validate_prediction(make(confidence=np.ones((3, 6, 7), dtype=np.float32)), 3)


def test_non_finite_camera_matrix_is_rejected_and_the_image_is_named():
    bad = edited(make().extrinsics, (1, 0, 0), np.nan)
    with pytest.raises(DepthContractError, match="image 1.*NaN"):
        validate_prediction(make(extrinsics=bad), 3)


def test_extrinsic_bottom_row_must_be_0_0_0_1():
    bad = edited(make().extrinsics, (0, 3, 3), 2.0)
    with pytest.raises(DepthContractError, match="last row of the extrinsic"):
        validate_prediction(make(extrinsics=bad), 3)


def test_a_scaled_rotation_is_rejected():
    bad = edited(make().extrinsics, (2, slice(0, 3), slice(0, 3)), 2 * np.eye(3))
    with pytest.raises(DepthContractError, match="not a rotation"):
        validate_prediction(make(extrinsics=bad), 3)


def test_a_mirrored_rotation_is_rejected():
    mirrored = np.diag([-1.0, 1.0, 1.0])
    bad = edited(make().extrinsics, (0, slice(0, 3), slice(0, 3)), mirrored)
    with pytest.raises(DepthContractError, match="mirrored"):
        validate_prediction(make(extrinsics=bad), 3)


def test_genuine_rotations_are_accepted():
    extrinsics = make().extrinsics.copy()
    for i in range(3):
        extrinsics[i, :3, :3] = rotation_y(30 * i)
    assert validate_prediction(make(extrinsics=extrinsics), 3).warnings == []


def test_tiny_numeric_noise_in_a_rotation_is_accepted():
    noisy = edited(make().extrinsics, (0, 0, 0), 1.0 + 1e-4)
    validate_prediction(make(extrinsics=noisy), 3)


@pytest.mark.parametrize("row, col, value, message", [
    (0, 0, -8.0, "focal lengths must be positive"),
    (0, 2, 20.0, "principal point"),
    (2, 0, 0.5, "last row of the intrinsic"),
])
def test_bad_intrinsics_are_rejected(row, col, value, message):
    bad = edited(make().intrinsics, (1, row, col), value)
    with pytest.raises(DepthContractError, match=message):
        validate_prediction(make(intrinsics=bad), 3)


def test_an_image_with_no_valid_depth_is_rejected_and_named():
    with pytest.raises(DepthContractError, match="image 1.*no valid pixels"):
        validate_prediction(make(depth=edited(make().depth, 1, 0.0)), 3)


def test_mostly_invalid_depth_is_a_warning_not_an_error():
    depth = make().depth.copy()
    depth[1, :, 1:] = np.nan
    report = validate_prediction(make(depth=depth), 3)
    assert len(report.warnings) == 1 and "image 1" in report.warnings[0]
    assert report.frames[1].valid_fraction == pytest.approx(1 / 8)


def test_some_non_finite_confidence_is_a_warning():
    conf = make().confidence.copy()
    conf[0, 0, 0] = np.nan
    report = validate_prediction(make(confidence=conf), 3)
    assert any("non-finite" in w for w in report.warnings)
    assert report.frames[0].conf_max == 1.0


def test_confidence_with_no_finite_values_is_rejected():
    with pytest.raises(DepthContractError, match="image 2.*no finite"):
        validate_prediction(make(confidence=edited(make().confidence, 2, np.nan)), 3)


def test_cameras_that_never_move_give_a_warning():
    still = np.tile(np.eye(4, dtype=np.float32), (3, 1, 1))
    report = validate_prediction(make(extrinsics=still), 3)
    assert any("does not move" in w for w in report.warnings)


def test_an_unusual_focal_length_gives_a_warning():
    k = make().intrinsics.copy()
    k[:, 0, 0] = k[:, 1, 1] = 0.5
    report = validate_prediction(make(intrinsics=k), 3)
    assert sum("focal length" in w for w in report.warnings) == 3


def test_something_that_is_not_a_prediction_is_rejected():
    with pytest.raises(DepthContractError, match="DepthPrediction"):
        validate_prediction(None, 3)


def test_meta_must_be_a_dictionary():
    with pytest.raises(DepthContractError, match="meta"):
        validate_prediction(make(meta=[1, 2]), 3)


def test_meta_must_be_json_serialisable():
    with pytest.raises(DepthContractError, match="JSON"):
        validate_prediction(make(meta={"bad": {1, 2}}), 3)
