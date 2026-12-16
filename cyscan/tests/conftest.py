import subprocess

import pytest


def _ffmpeg(*args):
    subprocess.run(["ffmpeg", "-v", "error", "-y", *args], check=True)


@pytest.fixture(scope="session")
def synthetic_video(tmp_path_factory):
    """A 2-second 640x480 video at 30 fps (60 frames)."""
    path = tmp_path_factory.mktemp("videos") / "synthetic.mp4"
    _ffmpeg("-f", "lavfi", "-i", "testsrc2=size=640x480:rate=30", "-t", "2",
            "-pix_fmt", "yuv420p", "-c:v", "libx264", str(path))
    return path


@pytest.fixture(scope="session")
def audio_only_video(tmp_path_factory):
    """An .mp4 container that holds sound but no video."""
    path = tmp_path_factory.mktemp("videos") / "audio_only.mp4"
    _ffmpeg("-f", "lavfi", "-i", "sine=frequency=440:duration=1", "-c:a", "aac", str(path))
    return path


@pytest.fixture(scope="session")
def rotated_video(synthetic_video, tmp_path_factory):
    """The synthetic video with a 'rotate by 90 degrees' flag added, like a portrait phone video."""
    path = tmp_path_factory.mktemp("videos") / "rotated.mp4"
    _ffmpeg("-display_rotation", "90", "-i", str(synthetic_video), "-c", "copy", str(path))
    return path


@pytest.fixture(scope="session")
def vfr_video(synthetic_video, tmp_path_factory):
    """Keeps every 3rd frame and the original timing, so frames are 0.1 s apart instead of 1/30 s."""
    path = tmp_path_factory.mktemp("videos") / "vfr.mp4"
    _ffmpeg("-i", str(synthetic_video), "-vf", "select='not(mod(n,3))'", "-fps_mode", "vfr",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path))
    return path


@pytest.fixture(scope="session")
def red_video(tmp_path_factory):
    """A 1-second video of pure red: every frame identical, and the true colour is known."""
    path = tmp_path_factory.mktemp("videos") / "red.mp4"
    _ffmpeg("-f", "lavfi", "-i", "color=c=red:size=64x64:rate=10", "-t", "1",
            "-pix_fmt", "yuv420p", "-c:v", "libx264", str(path))
    return path


@pytest.fixture(scope="session")
def blurry_video(synthetic_video, tmp_path_factory):
    """The synthetic video with a strong blur applied to every frame."""
    path = tmp_path_factory.mktemp("videos") / "blurry.mp4"
    _ffmpeg("-i", str(synthetic_video), "-vf", "gblur=sigma=4",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path))
    return path


@pytest.fixture
def bare_run(monkeypatch, tmp_path):
    """An empty run in a throwaway workspace: nothing has been processed yet."""
    from cyscan import paths
    from cyscan.config import load_config
    from cyscan.run import create_run

    monkeypatch.setenv(paths.ENV_VAR, str(tmp_path / "workspace"))
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"pretend this is a video")
    return create_run(video, load_config())


@pytest.fixture
def frames_run(bare_run):
    """The same run after stage 1: four tiny PNG frames and a frames.json."""
    import json

    import cv2
    import numpy as np

    folder = bare_run.stage_dir("01_frames")
    entries = []
    for index in (0, 7, 15, 31):
        name = f"{index:06d}.png"
        cv2.imwrite(
            str(folder / name),
            np.full((24, 32, 3), index * 8, dtype=np.uint8),
        )
        entries.append(
            {"file": name, "original_index": index, "timestamp_s": index / 30}
        )
    document = {
        "schema_version": 1,
        "run_id": bare_run.run_id,
        "image_size": {"width": 32, "height": 24},
        "frames": entries,
    }
    (folder / "frames.json").write_text(json.dumps(document))
    return bare_run


@pytest.fixture
def fake_model():
    """A fake model that returns traceable depths and cameras."""
    import numpy as np

    from cyscan.stages.depth.contract import DepthPrediction
    from cyscan.stages.depth.stage import ModelInfo

    calls = []

    def predict(paths):
        calls.append(list(paths))
        n = len(paths)
        depth = np.stack(
            [np.full((6, 8), 1.0 + i, dtype=np.float32) for i in range(n)]
        )
        confidence = np.stack(
            [np.full((6, 8), 0.5 + 0.1 * i, dtype=np.float32) for i in range(n)]
        )
        extrinsics = np.tile(np.eye(4, dtype=np.float32), (n, 1, 1))
        extrinsics[:, 0, 3] = 0.1 * np.arange(n)
        intrinsics = np.tile(
            np.array([[8, 0, 4], [0, 8, 3], [0, 0, 1]], dtype=np.float32),
            (n, 1, 1),
        )
        return DepthPrediction(
            depth,
            confidence,
            extrinsics,
            intrinsics,
            meta={"peak_gpu_memory_bytes": 123},
        )

    info = ModelInfo(
        name="fake-model",
        checkpoint="none",
        revision="test",
        license="test",
        scale="relative",
        device="cpu",
    )
    return predict, info, calls


@pytest.fixture
def depth_run(frames_run, fake_model):
    """The same run after the depth stage, produced with the fake model."""
    from cyscan.stages.depth.stage import run_depth

    predict, info, _ = fake_model
    run_depth(frames_run, predict, info)
    return frames_run

@pytest.fixture(scope="session")
def marker_scene():
    """Pictures of a printed ArUco marker seen from known camera positions."""
    from types import SimpleNamespace

    import cv2
    import numpy as np

    from cyscan.stages.geometry.marker import MARKER_DICTIONARY, MARKER_ID

    size_m = 0.10                 # the black square is 10 cm wide
    image_size = (640, 480)       # width, height
    camera_matrix = np.array([[600.0, 0, 320.0], [0, 600.0, 240.0], [0, 0, 1]])
    oversample = 4                # draw 4x larger, then shrink by averaging: smooth edges, like a real camera
    marker_px = 240               # 6 modules of 40 px each, so every module has a whole number of pixels
    border_px = 60                # the white margin the detector needs

    def look_at(center, target=(0.0, 0.0, 0.0), up=(0.0, 0.0, 1.0)):
        """World-to-camera pose (R, t) of a camera at `center` looking at `target`. The world is the marker's frame."""
        center = np.asarray(center, dtype=np.float64)
        forward = np.asarray(target, dtype=np.float64) - center
        forward /= np.linalg.norm(forward)
        right = np.cross(forward, up)
        right /= np.linalg.norm(right)
        down = np.cross(forward, right)
        rotation = np.stack([right, down, forward])
        return rotation, -rotation @ center

    def render(rotation, translation, marker_id=MARKER_ID):
        dictionary = cv2.aruco.getPredefinedDictionary(MARKER_DICTIONARY)
        marker = cv2.aruco.generateImageMarker(dictionary, marker_id, marker_px)
        sheet = cv2.copyMakeBorder(marker, border_px, border_px, border_px, border_px,
                                   cv2.BORDER_CONSTANT, value=255)
        sheet = cv2.cvtColor(sheet, cv2.COLOR_GRAY2BGR)

        centre = (marker_px + 2 * border_px - 1) / 2
        unit = size_m / marker_px
        to_plane = np.array([[unit, 0, -centre * unit], [0, -unit, centre * unit], [0, 0, 1]])

        s = oversample
        fine_matrix = np.array([[s * camera_matrix[0, 0], 0, s * (camera_matrix[0, 2] + 0.5) - 0.5],
                                [0, s * camera_matrix[1, 1], s * (camera_matrix[1, 2] + 0.5) - 0.5],
                                [0, 0, 1]])
        homography = fine_matrix @ np.column_stack([rotation[:, 0], rotation[:, 1], translation]) @ to_plane
        fine_size = (image_size[0] * s, image_size[1] * s)
        canvas = np.full((fine_size[1], fine_size[0], 3), 128, dtype=np.uint8)
        fine = cv2.warpPerspective(sheet, homography, fine_size, dst=canvas,
                                   flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_TRANSPARENT)
        return cv2.resize(fine, image_size, interpolation=cv2.INTER_AREA)

    return SimpleNamespace(size_m=size_m, image_size=image_size, camera_matrix=camera_matrix,
                           look_at=look_at, render=render)


@pytest.fixture
def make_marker_run(bare_run, marker_scene):

    import json
    from types import SimpleNamespace

    import cv2
    import numpy as np

    from cyscan.stages.depth.contract import DepthPrediction
    from cyscan.stages.depth.stage import ModelInfo, run_depth

    def build(scramble_poses=False):
        scene = marker_scene
        truth = SimpleNamespace(
            scale=2.5,  # metres per model unit
            rotation=cv2.Rodrigues(np.array([0.3, -0.5, 0.8]))[0],
            translation=np.array([1.0, -2.0, 0.5]),
        )  # model world -> marker world:  X_marker = scale * rotation @ X_model + translation
        rng = np.random.default_rng(3)

        folder = bare_run.stage_dir("01_frames")
        entries, poses = [], []
        for i in range(11):
            a = np.radians(20 * i)
            radius, height = 0.5 + 0.05 * np.sin(i), 0.3 + 0.03 * np.cos(i)
            position = np.array([radius * np.cos(a), radius * np.sin(a), height])
            r_cam, t_cam = scene.look_at(position)               # the camera in the marker's world, in metres
            name = f"{i * 10:06d}.png"
            cv2.imwrite(str(folder / name), scene.render(r_cam, t_cam))
            entries.append({"file": name, "original_index": i * 10, "timestamp_s": i / 3})

            pose = np.eye(4)                                     # the same camera as the model would report it
            pose[:3, :3] = r_cam @ truth.rotation
            pose[:3, 3] = (r_cam @ truth.translation + t_cam) / truth.scale
            if scramble_poses:                                   # a model whose poses are nonsense
                q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
                pose[:3, :3] = q * np.sign(np.linalg.det(q))
                pose[:3, 3] = rng.normal(size=3)
            poses.append(pose)

        (folder / "frames.json").write_text(json.dumps({
            "schema_version": 1, "run_id": bare_run.run_id,
            "image_size": {"width": scene.image_size[0], "height": scene.image_size[1]},
            "frames": entries,
        }))

        # the depth maps are half the size of the frames: fx = 300, and the principal point moves by
        # (320 + 0.5) / 2 - 0.5 = 159.75 and (240 + 0.5) / 2 - 0.5 = 119.75
        k_depth = np.array([[300.0, 0, 159.75], [0, 300.0, 119.75], [0, 0, 1]], dtype=np.float32)
        count = len(entries)
        prediction = DepthPrediction(
            depth=np.ones((count, 240, 320), dtype=np.float32),
            confidence=np.ones((count, 240, 320), dtype=np.float32),
            extrinsics=np.stack(poses).astype(np.float32),
            intrinsics=np.tile(k_depth, (count, 1, 1)),
        )
        info = ModelInfo(name="fake-marker-model", checkpoint="none", revision="test", license="test",
                         scale="relative", device="cpu")
        run_depth(bare_run, lambda paths: prediction, info)

        truth.matrix = np.eye(4)
        truth.matrix[:3, :3] = truth.scale * truth.rotation
        truth.matrix[:3, 3] = truth.translation
        return SimpleNamespace(run=bare_run, truth=truth, frame_count=count)

    return build


@pytest.fixture(scope="session")
def shape_scene():
    """Depth maps of simple shapes of known size, seen from cameras on two rings around them."""
    from types import SimpleNamespace

    import numpy as np

    width, height = 160, 120
    k = np.array([[140.0, 0, 79.5], [0, 140.0, 59.5], [0, 0, 1]])  # the image centre is at (160 - 1) / 2

    def look_at(center, target, up=(0.0, 0.0, 1.0)):
        """World-to-camera 4x4 matrix of a camera at `center` looking at `target`."""
        center = np.asarray(center, dtype=np.float64)
        forward = np.asarray(target, dtype=np.float64) - center
        forward /= np.linalg.norm(forward)
        right = np.cross(forward, up)
        right /= np.linalg.norm(right)
        down = np.cross(forward, right)
        rotation = np.stack([right, down, forward])
        pose = np.eye(4)
        pose[:3, :3] = rotation
        pose[:3, 3] = -rotation @ center
        return pose

    def cameras(target=(0.0, 0.0, 0.2)):
        poses = []
        for i in range(12):  # a low ring, 90 cm from the object
            a = 2 * np.pi * i / 12
            poses.append(look_at((0.9 * np.cos(a), 0.9 * np.sin(a), 0.25), target))
        for i in range(12):  # a high ring that looks down onto it
            a = 2 * np.pi * (i + 0.5) / 12
            poses.append(look_at((0.6 * np.cos(a), 0.6 * np.sin(a), 0.9), target))
        return np.stack(poses)

    def render(shape, extrinsic, kind="z"):
        """Exact depth of a box or a sphere. 'z' gives depth along the viewing axis, 'ray' along each pixel's ray."""
        u = np.arange(width, dtype=np.float64)[None, :]
        v = np.arange(height, dtype=np.float64)[:, None]
        d_cam = np.stack([np.broadcast_to((u - k[0, 2]) / k[0, 0], (height, width)),
                          np.broadcast_to((v - k[1, 2]) / k[1, 1], (height, width)),
                          np.ones((height, width))], axis=-1)   # every pixel's ray, with z = 1
        rotation, translation = extrinsic[:3, :3], extrinsic[:3, 3]
        origin = -rotation.T @ translation
        d = d_cam @ rotation                                    # the same rays in the world (R^T d)
        # a hit at ray parameter t is at camera depth z = t, because the camera-frame ray has z = 1
        if shape["type"] == "sphere":
            oc = origin - np.asarray(shape["center"], dtype=np.float64)
            a = np.sum(d * d, axis=-1)
            b = 2 * np.sum(d * oc, axis=-1)
            c = oc @ oc - shape["radius"] ** 2
            disc = b * b - 4 * a * c
            hit = disc >= 0
            t = (-b - np.sqrt(np.where(hit, disc, 0.0))) / (2 * a)
            hit &= t > 0
        else:
            lower, upper = np.asarray(shape["lower"], dtype=np.float64), np.asarray(shape["upper"], dtype=np.float64)
            safe = np.where(np.abs(d) < 1e-12, 1e-12, d)
            t1, t2 = (lower - origin) / safe, (upper - origin) / safe
            t_near = np.minimum(t1, t2).max(axis=-1)
            t_far = np.maximum(t1, t2).min(axis=-1)
            hit = (t_far >= t_near) & (t_near > 0)              # the cameras are outside the box
            t = t_near
        depth = np.where(hit, t, 0.0)
        if kind == "ray":
            depth = depth * np.linalg.norm(d_cam, axis=-1)
        return depth.astype(np.float32)

    return SimpleNamespace(
        size=(width, height), intrinsics=k, cameras=cameras, render=render,
        box={"type": "box", "lower": (-0.15, -0.10, 0.0), "upper": (0.15, 0.10, 0.40)},      # 30 x 20 x 40 cm
        sphere={"type": "sphere", "center": (0.0, 0.0, 0.2), "radius": 0.12},
    )