import numpy as np
import pytest

from cyscan.stages.depth.preview import (
    HEADER_HEIGHT,
    camera_path_image,
    colorize,
    make_panel,
    rotation_summary,
)


def rotation_y(degrees):
    angle = np.radians(degrees)
    return np.array(
        [
            [np.cos(angle), 0, np.sin(angle)],
            [0, 1, 0],
            [-np.sin(angle), 0, np.cos(angle)],
        ]
    )


def poses(*angles):
    extrinsics = np.tile(
        np.eye(4),
        (len(angles), 1, 1),
    )
    for i, angle in enumerate(angles):
        extrinsics[i, :3, :3] = rotation_y(angle)
        extrinsics[i, 0, 3] = 0.1 * i
    return extrinsics.astype(np.float32)


def test_depth_colours_put_near_pixels_warm():
    depth = np.array([[1.0, 5.0]])
    image = colorize(
        depth,
        np.ones(depth.shape, dtype=bool),
        near_is_warm=True,
    )
    near_blue, _, near_red = image[0, 0]
    far_blue, _, far_red = image[0, 1]
    assert near_red > near_blue
    assert far_blue > far_red


def test_invalid_pixels_are_black():
    depth = np.array([[1.0, np.nan, 0.0, 4.0]])
    image = colorize(
        depth,
        np.isfinite(depth) & (depth > 0),
        near_is_warm=True,
    )
    assert not image[0, 1].any()
    assert not image[0, 2].any()
    assert image[0, 0].any()
    assert image[0, 3].any()


def test_a_constant_map_is_coloured_without_error():
    image = colorize(
        np.full((3, 4), 2.0),
        np.ones((3, 4), dtype=bool),
    )
    assert image.shape == (3, 4, 3)
    assert (image == image[0, 0]).all()


def test_a_map_with_no_valid_pixels_is_all_black():
    image = colorize(
        np.zeros((2, 2)),
        np.zeros((2, 2), dtype=bool),
    )
    assert not image.any()


def test_a_steady_turn_adds_up_consistently():
    turn = rotation_summary(poses(0, 30, 60))
    assert turn["first_to_last_deg"] == pytest.approx(
        60,
        abs=0.2,
    )
    assert turn["cumulative_deg"] == pytest.approx(
        60,
        abs=0.2,
    )


def test_shaking_has_cumulative_angle_but_no_net_turn():
    turn = rotation_summary(poses(0, 30, 0))
    assert turn["first_to_last_deg"] == pytest.approx(
        0,
        abs=0.2,
    )
    assert turn["cumulative_deg"] == pytest.approx(
        60,
        abs=0.2,
    )


def test_one_camera_has_turned_zero_degrees():
    assert rotation_summary(poses(0)) == {
        "first_to_last_deg": 0.0,
        "cumulative_deg": 0.0,
    }


def test_camera_path_image_has_requested_size():
    image = camera_path_image(
        poses(0, 30, 60, 90),
        size=300,
    )
    assert image.shape == (300, 300, 3)
    assert image.dtype == np.uint8
    assert (image != 30).any()


@pytest.mark.parametrize(
    "extrinsics",
    [
        poses(0),
        np.tile(
            np.eye(4, dtype=np.float32),
            (3, 1, 1),
        ),
    ],
)
def test_camera_path_image_survives_degenerate_input(extrinsics):
    image = camera_path_image(extrinsics, size=200)
    assert image.shape == (200, 200, 3)


@pytest.mark.parametrize(
    "depth_shape, frame_shape, expected_width, expected_height",
    [
        (
            (6, 8),
            (24, 32, 3),
            3 * 8 * 32,
            HEADER_HEIGHT + 6 * 32,
        ),
        (
            (504, 378),
            (200, 150, 3),
            3 * 378,
            HEADER_HEIGHT + 504,
        ),
    ],
)
def test_panel_is_three_maps_wide_under_header(
    depth_shape,
    frame_shape,
    expected_width,
    expected_height,
):
    panel = make_panel(
        np.zeros(frame_shape, dtype=np.uint8),
        np.ones(depth_shape),
        np.ones(depth_shape),
        "frame x",
    )
    assert panel.shape == (
        expected_height,
        expected_width,
        3,
    )
