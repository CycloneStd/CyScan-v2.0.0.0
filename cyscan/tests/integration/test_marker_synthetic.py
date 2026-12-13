import cv2
import numpy as np
import pytest

from cyscan.stages.geometry.marker import (
    MARKER_ID, camera_center_in_marker_frame, detect_marker, marker_pose,
)
from cyscan.stages.geometry.similarity import estimate_similarity


def camera_position(angle_deg, radius=0.5, height=0.3):
    a = np.radians(angle_deg)
    return np.array([radius * np.cos(a), radius * np.sin(a), height])


def rotation_angle_deg(a, b):
    """The angle of the rotation that takes b to a."""
    return float(np.degrees(np.arccos(np.clip((np.trace(a @ b.T) - 1) / 2, -1, 1))))


def view(scene, angle_deg):
    position = camera_position(angle_deg)
    rotation, translation = scene.look_at(position)
    return position, rotation, translation, scene.render(rotation, translation)


def test_the_marker_is_found_with_its_corners_in_the_expected_order(marker_scene):
    _, rotation, translation, image = view(marker_scene, 30)
    corners = detect_marker(image)
    half = marker_scene.size_m / 2
    object_points = np.array([[-half, half, 0], [half, half, 0], [half, -half, 0], [-half, -half, 0]])
    expected, _ = cv2.projectPoints(object_points, cv2.Rodrigues(rotation)[0], translation,
                                    marker_scene.camera_matrix, np.zeros(5))
    assert corners is not None and corners.shape == (4, 2)
    assert np.abs(corners - expected.reshape(4, 2)).max() < 1.0  # within one pixel, corner by corner


def test_a_picture_without_the_marker_gives_none():
    assert detect_marker(np.full((480, 640, 3), 128, dtype=np.uint8)) is None


def test_a_different_marker_is_not_mistaken_for_ours(marker_scene):
    rotation, translation = marker_scene.look_at(camera_position(30))
    other = marker_scene.render(rotation, translation, marker_id=MARKER_ID + 1)
    assert detect_marker(other) is None
    assert detect_marker(other, marker_id=MARKER_ID + 1) is not None


def test_the_pose_recovers_the_camera_position_and_orientation(marker_scene):
    position, rotation, _, image = view(marker_scene, 30)
    pose = marker_pose(detect_marker(image), marker_scene.camera_matrix, marker_scene.size_m)
    error = np.linalg.norm(camera_center_in_marker_frame(pose) - position)
    assert error < 0.01 * np.linalg.norm(position)  # within 1% of the distance (about 6 mm here)
    assert rotation_angle_deg(pose.rotation, rotation) < 2.0


def test_an_oblique_view_is_unambiguous_and_fits_well(marker_scene):
    _, _, _, image = view(marker_scene, 60)
    pose = marker_pose(detect_marker(image), marker_scene.camera_matrix, marker_scene.size_m)
    assert pose.ambiguity >= 2.0
    assert pose.reprojection_px < 1.0
    assert pose.side_px > 50


def test_the_result_is_in_the_units_you_give_for_the_marker_size(marker_scene):
    position, _, _, image = view(marker_scene, 30)
    pose_cm = marker_pose(detect_marker(image), marker_scene.camera_matrix, marker_scene.size_m * 100)
    error = np.linalg.norm(camera_center_in_marker_frame(pose_cm) - position * 100)
    assert error < 0.01 * np.linalg.norm(position * 100)  # within 1% of the distance, in cm

def test_scale_rotation_and_position_are_recovered_from_a_walk_around_the_marker(marker_scene):
    true_scale = 2.5                                                   # metres per model unit
    rotation = cv2.Rodrigues(np.array([0.3, -0.5, 0.8]))[0]            # how the model's axes are turned
    shift = np.array([1.0, -2.0, 0.5])
    model_positions, measured_positions = [], []
    for angle in range(0, 190, 20):
        position, _, _, image = view(marker_scene, angle)
        corners = detect_marker(image)
        assert corners is not None, f"the marker was not found from {angle} degrees"
        pose = marker_pose(corners, marker_scene.camera_matrix, marker_scene.size_m)
        measured_positions.append(camera_center_in_marker_frame(pose))            # real metres, from the marker
        model_positions.append(rotation @ position / true_scale + shift)           # where a perfect model puts it

    found = estimate_similarity(np.array(model_positions), np.array(measured_positions))
    assert found.scale == pytest.approx(true_scale, rel=0.03)
    assert found.rmse < 0.01  # within a centimetre
    assert rotation_angle_deg(found.rotation @ rotation, np.eye(3)) < 2.0


@pytest.mark.parametrize("corners, matrix, size, message", [
    (np.zeros((3, 2)), np.eye(3), 0.1, "corners"),
    (np.zeros((4, 2)), np.eye(4), 0.1, "camera_matrix"),
    (np.zeros((4, 2)), np.eye(3), 0.0, "marker_size"),
])
def test_bad_arguments_are_rejected(corners, matrix, size, message):
    with pytest.raises(ValueError, match=message):
        marker_pose(corners, matrix, size)