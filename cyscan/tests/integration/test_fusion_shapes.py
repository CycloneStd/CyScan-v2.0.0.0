import cv2
import numpy as np
import pytest

o3d = pytest.importorskip("open3d", reason="Open3D is not installed: pip install --no-deps open3d==0.20.0")

from cyscan.stages.geometry.fusion import (  # noqa: E402  (after the skip check on purpose)  # pyright: ignore[reportMissingImports]
    FusionSettings, GeometryError, clean_mesh, crop_to_box, fuse_depth_maps, mesh_summary,
    ray_to_z_depth, to_metric_cameras,
)

SETTINGS = FusionSettings(voxel_size_m=0.005, sdf_trunc_m=0.02, depth_trunc_m=2.0, conf_drop_percent=0.0)
TOLERANCE = 0.04  # 3 voxels: box edges are rounded off and the unseen underside leaves its bottom edge unfinished


def fuse_scene(scene, shape, kind="z"):
    poses = scene.cameras()
    depths = np.stack([scene.render(shape, pose, kind) for pose in poses])
    if kind == "ray":
        depths = np.stack([ray_to_z_depth(d, scene.intrinsics) for d in depths])
    return fuse_depth_maps(depths, np.tile(scene.intrinsics, (len(poses), 1, 1)), poses, SETTINGS), poses, depths


def test_a_box_comes_out_with_its_true_size(shape_scene):
    mesh, _, _ = fuse_scene(shape_scene, shape_scene.box)
    extent = np.array(mesh_summary(mesh)["extent_m"])
    assert np.abs(extent - [0.30, 0.20, 0.40]).max() < TOLERANCE, extent


def test_a_sphere_comes_out_with_its_true_radius(shape_scene):
    mesh, _, _ = fuse_scene(shape_scene, shape_scene.sphere)
    distances = np.linalg.norm(np.asarray(mesh.vertices) - shape_scene.sphere["center"], axis=1)
    radius = shape_scene.sphere["radius"]
    assert abs(np.median(distances) - radius) < 0.001
    assert np.percentile(np.abs(distances - radius), 99) < 0.025


def test_depths_given_as_ray_lengths_give_the_same_surface_after_conversion(shape_scene):
    z_mesh, _, _ = fuse_scene(shape_scene, shape_scene.box, kind="z")
    ray_mesh, _, _ = fuse_scene(shape_scene, shape_scene.box, kind="ray")
    assert np.allclose(mesh_summary(z_mesh)["extent_m"], mesh_summary(ray_mesh)["extent_m"], atol=0.002)


def test_depth_in_model_units_gives_a_metric_surface(shape_scene):
    direct_mesh, metric_poses, metric_depths = fuse_scene(shape_scene, shape_scene.box)

    # Describe the same scene the way the depth stage would: a 'model' world with its own scale and axes.
    scale, rot, shift = 2.5, cv2.Rodrigues(np.array([0.3, -0.5, 0.8]))[0], np.array([1.0, -2.0, 0.5])
    a = np.eye(4)
    a[:3, :3], a[:3, 3] = scale * rot, shift
    model_poses = np.tile(np.eye(4), (len(metric_poses), 1, 1))
    for i, pose in enumerate(metric_poses):
        model_poses[i, :3, :3] = pose[:3, :3] @ rot
        model_poses[i, :3, 3] = (pose[:3, 3] + pose[:3, :3] @ shift) / scale
    model_depths = metric_depths / scale

    metric_cameras, found_scale = to_metric_cameras(model_poses, a)
    assert found_scale == pytest.approx(scale) and np.allclose(metric_cameras, metric_poses, atol=1e-9)
    mesh = fuse_depth_maps(model_depths * found_scale, np.tile(shape_scene.intrinsics, (len(metric_poses), 1, 1)),
                           metric_cameras, SETTINGS)
    assert np.allclose(mesh_summary(mesh)["extent_m"], mesh_summary(direct_mesh)["extent_m"], atol=1e-4)


def test_a_small_floating_blob_is_removed_by_cleaning():
    big = o3d.geometry.TriangleMesh.create_sphere(radius=0.15, resolution=20)
    speck = o3d.geometry.TriangleMesh.create_box(0.01, 0.01, 0.01).translate((1.0, 0.0, 0.0))
    mesh = clean_mesh(big + speck)
    assert np.asarray(mesh.vertices)[:, 0].max() < 0.2          # nothing is left out near x = 1 m
    assert np.allclose(mesh_summary(mesh)["extent_m"], [0.30, 0.30, 0.30], atol=0.01)


def test_crop_keeps_only_the_box_region():
    sphere = o3d.geometry.TriangleMesh.create_sphere(radius=1.0, resolution=30)
    upper_half = crop_to_box(sphere, (-2, -2, 0), (2, 2, 2))
    vertices = np.asarray(upper_half.vertices)
    assert len(vertices) > 100 and vertices[:, 2].min() >= -1e-9


def test_cropping_everything_away_is_an_error():
    sphere = o3d.geometry.TriangleMesh.create_sphere(radius=1.0, resolution=20)
    with pytest.raises(GeometryError, match="removed the whole mesh"):
        crop_to_box(sphere, (5, 5, 5), (6, 6, 6))


def test_the_summary_reports_size_and_counts(shape_scene):
    mesh, _, _ = fuse_scene(shape_scene, shape_scene.sphere)
    summary = mesh_summary(mesh)
    assert summary["triangles"] > 1000 and summary["vertices"] > 500
    assert len(summary["extent_m"]) == 3 and all(e > 0.1 for e in summary["extent_m"])
    assert isinstance(summary["watertight"], bool)


def test_depth_maps_with_no_valid_pixels_are_an_error(shape_scene):
    poses = shape_scene.cameras()[:3]
    nothing = np.zeros((3, 120, 160), dtype=np.float32)
    with pytest.raises(GeometryError, match="no surface"):
        fuse_depth_maps(nothing, np.tile(shape_scene.intrinsics, (3, 1, 1)), poses, SETTINGS)


def test_a_fused_mesh_can_be_saved_and_loaded_back(shape_scene,tmp_path):
    for name,shape in(("box",shape_scene.box),("sphere",shape_scene.sphere)):
        mesh,_,_ = fuse_scene(shape_scene,shape)
        path = tmp_path/f"{name}.ply"
        assert o3d.io.write_triangle_mesh(str(path),mesh)
        loaded =  o3d.io.read_triangle_mesh(str(path))
        assert len(loaded.vertices) == len(mesh.vertices) 
        assert len(loaded.triangles) == len(mesh.triangles)
        assert np.allclose(mesh_summary(loaded)["extent_m"], mesh_summary(mesh)["extent_m"], atol=1e-5)


def test_an_object_outside_the_volume_gives_no_surface(shape_scene):
    poses = shape_scene.cameras()
    depths = np.stack([shape_scene.render(shape_scene.box,pose)for pose in poses])
    elsewhere = FusionSettings(0.005,0.02,2.0,0.0,volume_origin_m=(2.0,2.0,2.0),volume_length_m=0.5)
    with pytest.raises(GeometryError, match="no surface"):
        fuse_depth_maps(depths,np.tile(shape_scene.intrinsics, (len(poses),1,1)),poses,elsewhere)

def test_the_volume_limits_what_is_reconstructed(shape_scene):
    poses  = shape_scene.cameras()
    depths = np.stack([shape_scene.render(shape_scene.box,pose)for pose in poses])
    lower = FusionSettings(0.005,0.02,2.0,0.0,volume_origin_m=(-0.2,-0.2,-0.05),volume_length_m=0.4)
    mesh  = fuse_depth_maps(depths,np.tile(shape_scene.intrinsics, (len(poses),1,1)),poses,lower)
    heights = np.asarray(mesh.vertices)[:,2]
    assert heights.max() <= 0.35 + 1e-3
    assert heights.max() > 0.30