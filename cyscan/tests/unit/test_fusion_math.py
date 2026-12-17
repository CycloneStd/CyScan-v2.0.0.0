import cv2
import numpy as np
import pytest

from cyscan.stages.geometry.fusion import (
    FusionSettings, fuse_depth_maps, mask_low_confidence, ray_to_z_depth, to_metric_cameras,
)

GOOD = dict(voxel_size_m=0.005, sdf_trunc_m=0.02, depth_trunc_m=2.0, conf_drop_percent=0.0)


def rotation(vector):
    return cv2.Rodrigues(np.array(vector, dtype=np.float64))[0]


def test_the_centre_ray_is_unchanged_and_a_side_ray_is_shortened():
    k = np.array([[100.0, 0, 50], [0, 100.0, 40], [0, 0, 1]])
    ray = np.ones((81, 101), dtype=np.float32)
    z = ray_to_z_depth(ray, k)
    assert z[40, 50] == pytest.approx(1.0)                       # the pixel at the principal point
    assert z[40, 100] == pytest.approx(1 / np.sqrt(1 + 0.5 ** 2), rel=1e-6)  # 50 px right of the centre: x = 0.5
    assert z.dtype == np.float32 and z.max() <= 1.0


def test_converting_rendered_ray_depths_gives_the_z_depths(shape_scene):
    pose = shape_scene.cameras()[3]
    z_depth = shape_scene.render(shape_scene.box, pose, kind="z")
    ray_depth = shape_scene.render(shape_scene.box, pose, kind="ray")
    assert (z_depth > 0).sum() > 500 and not np.allclose(z_depth, ray_depth)  # the two really differ
    assert np.allclose(ray_to_z_depth(ray_depth, shape_scene.intrinsics), z_depth, atol=1e-5)


def test_metric_cameras_see_the_same_scene_in_metres():
    rng = np.random.default_rng(0)
    scale, rot, shift = 2.5, rotation([0.3, -0.5, 0.8]), np.array([1.0, -2.0, 0.5])
    a = np.eye(4)
    a[:3, :3], a[:3, 3] = scale * rot, shift
    poses = np.tile(np.eye(4), (3, 1, 1))
    for i, vector in enumerate(([0.1, 0.2, 0.3], [-0.4, 0.0, 0.2], [0.0, 0.5, -0.1])):
        poses[i, :3, :3], poses[i, :3, 3] = rotation(vector), rng.normal(size=3)

    metric, found_scale = to_metric_cameras(poses, a)
    points_model = rng.normal(size=(10, 3))
    points_metric = points_model @ (scale * rot).T + shift
    for before, after in zip(poses, metric):
        cam_model = points_model @ before[:3, :3].T + before[:3, 3]   # camera coordinates, in model units
        cam_metric = points_metric @ after[:3, :3].T + after[:3, 3]   # the same, from the metric camera
        assert np.allclose(cam_metric, scale * cam_model)
    assert found_scale == pytest.approx(scale)


def test_a_pure_scale_leaves_rotations_alone_and_scales_translations():
    a = np.diag([2.0, 2.0, 2.0, 1.0])
    pose = np.eye(4)
    pose[:3, 3] = [1.0, 2.0, 3.0]
    metric, scale = to_metric_cameras(pose[None], a)
    assert scale == pytest.approx(2.0) and np.allclose(metric[0, :3, :3], np.eye(3))
    assert np.allclose(metric[0, :3, 3], [2.0, 4.0, 6.0])


@pytest.mark.parametrize("matrix, message", [
    (np.array([[2.0, 0.5, 0, 0], [0, 2.0, 0, 0], [0, 0, 2.0, 0], [0, 0, 0, 1]]), "shears or stretches"),
    (np.diag([-1.0, 1.0, 1.0, 1.0]), "mirrors"),
    (np.array([[1.0, 0, 0, 0], [0, 1.0, 0, 0], [0, 0, 1.0, 0], [0, 0, 1.0, 1]]), "last row"),
])
def test_matrices_that_are_not_a_scaled_rotation_are_rejected(matrix, message):
    with pytest.raises(ValueError, match=message):
        to_metric_cameras(np.eye(4)[None], matrix)


def test_low_confidence_pixels_are_dropped_per_frame():
    depth = np.ones((10, 10), dtype=np.float32)
    conf = np.arange(100, dtype=np.float32).reshape(10, 10)
    out = mask_low_confidence(depth, conf, drop_percent=25)
    assert (out == 0).sum() == 25 and (out[conf < 25] == 0).all() and (out[conf >= 25] == 1).all()


def test_equal_confidence_never_drops_anything():
    depth = np.full((8, 8), 2.0, dtype=np.float32)
    assert (mask_low_confidence(depth, np.ones((8, 8)), drop_percent=50) == 2.0).all()


def test_invalid_depth_stays_invalid():
    depth = np.array([[1.0, np.nan, 0.0, -3.0, np.inf, 2.0]])
    out = mask_low_confidence(depth, np.ones_like(depth), drop_percent=0)
    assert out.tolist() == [[1.0, 0.0, 0.0, 0.0, 0.0, 2.0]]


@pytest.mark.parametrize("change", [
    dict(voxel_size_m=0.0),
    dict(sdf_trunc_m=0.009),            # less than twice the voxel size
    dict(depth_trunc_m=-1.0),
    dict(conf_drop_percent=100),
    dict(voxel_size_m=True),
    dict(volume_length_m=0.01),
    dict(volume_length_m=100.0),
    dict(volume_origin_m=(0.0,0.0))
])
def test_bad_fusion_settings_are_rejected(change):
    with pytest.raises(ValueError):
        FusionSettings(**{**GOOD, **change})


@pytest.mark.parametrize("depths, intrinsics, extrinsics, message", [
    (np.ones((2, 4, 4)), np.tile(np.eye(3), (3, 1, 1)), np.tile(np.eye(4), (2, 1, 1)), "intrinsics"),
    (np.ones((2, 4, 4)), np.tile(np.eye(3), (2, 1, 1)), np.tile(np.eye(4), (3, 1, 1)), "extrinsics_metric"),
    (np.ones((4, 4)), np.tile(np.eye(3), (1, 1, 1)), np.tile(np.eye(4), (1, 1, 1)), "depths_m"),
])
def test_fusion_checks_its_inputs_before_doing_anything(depths, intrinsics, extrinsics, message):
    with pytest.raises(ValueError, match=message):
        fuse_depth_maps(depths, intrinsics, extrinsics, FusionSettings(**GOOD))