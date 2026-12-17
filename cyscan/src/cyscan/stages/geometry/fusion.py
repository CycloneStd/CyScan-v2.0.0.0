import logging
from dataclasses import dataclass

import numpy as np

logger = logging.getLogger(__name__)


class GeometryError(Exception):
    """Raised when the geometry stage cannot do its job."""


def _open3d():
    try:
        import open3d as o3d
    except ImportError as error:
        raise GeometryError(
            f"Open3D could not be imported ({error}). Install it with: pip install --no-deps open3d==0.20.0 "
            "(then add only the packages the import error names)"
        ) from error
    return o3d

MAX_VOXELS = 120_000_000 

@dataclass(frozen=True)
class FusionSettings:
    voxel_size_m: float
    sdf_trunc_m: float
    depth_trunc_m: float
    conf_drop_percent: float
    volume_origin_m:tuple = (-0.5, -0.5, -0.05)
    volume_length_m:tuple = 1.0

    def __post_init__(self):
        for name in ("voxel_size_m", "sdf_trunc_m", "depth_trunc_m", "volume_length_m"):
            value = getattr(self, name)
            if isinstance(value,bool) or not isinstance(value, (int,float)) or not np.isfinite(value) or value <=0:
                raise ValueError(f"{name} must be a positive number, got {value!r}")

        if self.sdf_trunc_m < 2 * self.voxel_size_m:
            raise ValueError(
                f"sdf_trunc_m ({self.sdf_trunc_m}) must be at least twice the voxel size ({self.voxel_size_m})"
            )
        drop = self.conf_drop_percent
        if isinstance(drop,bool) or not isinstance(drop, (int,float)) or not 0 <= drop <=100:
            raise ValueError(f"cond_drop_percent must be a number between 0 and (not including)100, got {drop!r}")
        origin = self.volume_origin_m
        if (not isinstance(origin, (tuple,list)) or len(origin) !=3
            or any(isinstance(v,bool) or not isinstance(v, (int,float))or not np.isfinite(v) for v in origin)):
            raise ValueError(f"volume_origin_m must be 3 finite numbers, got {origin!r}")
        if self.volume_length_m < 4 * self.voxel_size_m:
            raise ValueError(
                f"volume_length_m ({self.volume_length_m}) must hold at least 4 voxels of {self.voxel_size_m}"
            )
        voxels = self.resolution() ** 3
        if voxels > MAX_VOXELS:
            raise ValueError(
                f"The volume would need {voxels:,} voxels (the limit is {MAX_VOXELS:,}); "
                "use larger voxels or a smaller volume"
            )

    def resolution(self):
        return max(1, round(self.volume_length_m / self.voxel_size_m))

def ray_to_z_depth(depth, intrinsics) -> np.ndarray:
    """Convert depth measured along each pixel's ray into depth along the camera's viewing axis."""
    depth = np.asarray(depth)
    k = np.asarray(intrinsics, dtype=np.float64)
    if depth.ndim != 2 or k.shape != (3, 3):
        raise ValueError(f"Expected a 2-D depth map and a 3x3 intrinsic matrix, got {depth.shape} and {k.shape}")
    height, width = depth.shape
    v = np.arange(height, dtype=np.float64)[:, None]
    u = np.arange(width, dtype=np.float64)[None, :]
    y = (v - k[1, 2]) / k[1, 1]
    x = (u - k[0, 2] - k[0, 1] * y) / k[0, 0]
    return (depth / np.sqrt(1.0 + x * x + y * y)).astype(np.float32)


def to_metric_cameras(extrinsics_model, model_to_metric):
    """Re-express the model's cameras in metres.

    model_to_metric is the matrix from the scale stage: X_metric = s * R @ X_model + t.
    Returns (extrinsics in the metric world, s). Depth values from the model must be multiplied by s.

    Derivation: a camera sees a point at X_cam = E_model(X_model). In metres that is s * X_cam, and
    X_model = R^T (X_metric - t) / s, so the metric extrinsic is [Re R^T | s te - Re R^T t].
    """
    extrinsics = np.asarray(extrinsics_model, dtype=np.float64)
    a = np.asarray(model_to_metric, dtype=np.float64)
    if extrinsics.ndim != 3 or extrinsics.shape[1:] != (4, 4):
        raise ValueError(f"extrinsics must have shape (N, 4, 4), got {extrinsics.shape}")
    if a.shape != (4, 4) or not np.allclose(a[3], [0, 0, 0, 1]):
        raise ValueError("model_to_metric must be a 4x4 matrix whose last row is 0 0 0 1")
    linear, shift = a[:3, :3], a[:3, 3]
    scale = float(np.cbrt(np.linalg.det(linear)))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("model_to_metric mirrors or collapses space (its determinant is not positive)")
    rotation = linear / scale
    if not np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-6):
        raise ValueError("model_to_metric is not a uniform scale times a rotation (it shears or stretches)")

    out = np.tile(np.eye(4), (len(extrinsics), 1, 1))
    for i, e in enumerate(extrinsics):
        relative = e[:3, :3] @ rotation.T
        out[i, :3, :3] = relative
        out[i, :3, 3] = scale * e[:3, 3] - relative @ shift
    return out, scale


def mask_low_confidence(depth, confidence, drop_percent: float) -> np.ndarray:
    """Zero out invalid depth and, per frame, the share of pixels with the lowest confidence (0 means 'no value')."""
    depth = np.asarray(depth, dtype=np.float64)
    confidence = np.asarray(confidence, dtype=np.float64)
    if depth.shape != confidence.shape:
        raise ValueError(f"depth {depth.shape} and confidence {confidence.shape} must have the same shape")
    valid = np.isfinite(depth) & (depth > 0)
    if drop_percent > 0 and valid.any():
        usable = valid & np.isfinite(confidence)
        if usable.any():
            cutoff = np.percentile(confidence[usable], drop_percent)
            valid &= np.isfinite(confidence) & (confidence >= cutoff)  # '>=' keeps ties: equal confidence never drops pixels
    return np.where(valid, depth, 0.0).astype(np.float32)


def fuse_depth_maps(depths_m, intrinsics, extrinsics_metric, settings: FusionSettings, colors_rgb=None):
    """Fuse depth maps (z-depth, in metres) seen from known cameras into one triangle mesh (an Open3D mesh)."""
    depths = np.asarray(depths_m)
    if depths.ndim != 3 or depths.shape[0] == 0:
        raise ValueError(f"depths_m must have shape (N, H, W) with N >= 1, got {depths.shape}")
    count, height, width = depths.shape
    k = np.asarray(intrinsics, dtype=np.float64)
    e = np.asarray(extrinsics_metric, dtype=np.float64)
    if k.shape != (count, 3, 3):
        raise ValueError(f"intrinsics must have shape ({count}, 3, 3), got {k.shape}")
    if e.shape != (count, 4, 4):
        raise ValueError(f"extrinsics_metric must have shape ({count}, 4, 4), got {e.shape}")
    colors = None
    if colors_rgb is not None:
        colors = np.asarray(colors_rgb)
        if colors.shape != (count, height, width, 3) or colors.dtype != np.uint8:
            raise ValueError(
                f"colors_rgb must be uint8 with shape ({count}, {height}, {width}, 3), got {colors.dtype} {colors.shape}"
            )

    o3d = _open3d()
    volume = o3d.pipelines.integration.UniformTSDFVolume(
        length=float(settings.volume_length_m),
        resolution=int(settings.resolution()),
        sdf_trunc=float(settings.sdf_trunc_m),
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8,
        origin=np.asarray(settings.volume_length_m, dtype=np.float64)
    )
    grey = np.full((height, width, 3), 128, dtype=np.uint8)
    integrated = 0
    for i in range(count):
        if not (depths[i] > 0).any():
            continue
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            o3d.geometry.Image(np.ascontiguousarray(colors[i] if colors is not None else grey)),
            o3d.geometry.Image(np.ascontiguousarray(depths[i], dtype=np.float32)),
            depth_scale=1.0,                      # the depth is already in metres
            depth_trunc=settings.depth_trunc_m,
            convert_rgb_to_intensity=False,
        )
        intrinsic = o3d.camera.PinholeCameraIntrinsic(
            int(width), int(height), float(k[i, 0, 0]), float(k[i, 1, 1]), float(k[i, 0, 2]), float(k[i, 1, 2])
        )
        volume.integrate(rgbd, intrinsic, np.ascontiguousarray(e[i]))
        integrated += 1

    mesh = volume.extract_triangle_mesh()
    if integrated == 0 or len(mesh.triangles) == 0:
        raise GeometryError(
            f"Fusion produced no surface ({integrated} of {count} frames had usable depth); "
            "check the depth maps, the cameras and depth_trunc_m and that the volume contains the object"
        )
    logger.info("Fused %d frames into a mesh with %d triangles", integrated, len(mesh.triangles))
    return mesh


def clean_mesh(mesh, min_component_fraction: float = 0.05):
    """Remove degenerate triangles and floating fragments smaller than a fraction of the largest piece."""
    mesh.remove_degenerate_triangles()
    mesh.remove_duplicated_vertices()
    mesh.remove_duplicated_triangles()
    clusters, counts, _ = mesh.cluster_connected_triangles()
    clusters, counts = np.asarray(clusters), np.asarray(counts)
    if len(counts) > 1:
        mesh.remove_triangles_by_mask(counts[clusters] < min_component_fraction * counts.max())
    mesh.remove_unreferenced_vertices()
    mesh.compute_vertex_normals()
    return mesh


def crop_to_box(mesh, lower, upper):
    """Keep only the part of the mesh inside an axis-aligned box (corners lower and upper, in metres)."""
    o3d = _open3d()
    box = o3d.geometry.AxisAlignedBoundingBox(np.asarray(lower, dtype=np.float64), np.asarray(upper, dtype=np.float64))
    cropped = mesh.crop(box)
    if len(cropped.triangles) == 0:
        raise GeometryError("Cropping removed the whole mesh: the crop box does not contain any of it")
    return cropped


def mesh_summary(mesh) -> dict:
    vertices = np.asarray(mesh.vertices)
    lower, upper = vertices.min(axis=0), vertices.max(axis=0)
    return {
        "vertices": int(len(vertices)),
        "triangles": int(len(mesh.triangles)),
        "bbox_min_m": lower.tolist(),
        "bbox_max_m": upper.tolist(),
        "extent_m": (upper - lower).tolist(),
        "watertight": bool(mesh.is_watertight()),
    }