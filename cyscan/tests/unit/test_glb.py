import json
import struct

import numpy as np
import pytest

from cyscan.stages.geometry.glb import srgb_to_linear, write_glb, z_up_to_y_up

VERTICES = np.array([[0, 0, 0], [1, 0, 0], [0, 2, 0], [0, 0, 3]], dtype=float)
TRIANGLES = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])


def read_glb(path):
    data = path.read_bytes()
    magic, version, total = struct.unpack_from("<4sII", data)
    assert (magic, version, total) == (b"glTF", 2, len(data))
    length, kind = struct.unpack_from("<I4s", data, 12)
    assert kind == b"JSON" and length % 4 == 0
    document = json.loads(data[20:20 + length])
    blob_length, kind = struct.unpack_from("<I4s", data, 20 + length)
    assert kind == b"BIN\0"
    blob = data[28 + length:]
    assert len(blob) == blob_length == document["buffers"][0]["byteLength"]

    def array(index):
        accessor = document["accessors"][index]
        view = document["bufferViews"][accessor["bufferView"]]
        dtype = {5126: "<f4", 5125: "<u4"}[accessor["componentType"]]
        values = np.frombuffer(blob[view["byteOffset"]:view["byteOffset"] + view["byteLength"]], dtype)
        return values.reshape(accessor["count"], -1)

    primitive = document["meshes"][0]["primitives"][0]
    return document, {k: array(v) for k, v in primitive["attributes"].items()}, array(primitive["indices"])


def test_the_file_holds_the_mesh_with_y_up(tmp_path):
    path = tmp_path / "a.glb"
    colors = np.tile([1.0, 0.5, 0.0], (4, 1))
    write_glb(path, VERTICES, TRIANGLES, normals=np.tile([0, 0, 1.0], (4, 1)), colors_srgb=colors)
    document, attributes, indices = read_glb(path)
    assert np.allclose(attributes["POSITION"][3], [0, 3, 0])       # what was up (z) is up (y)
    assert np.allclose(attributes["NORMAL"], [0, 1, 0])
    assert np.allclose(attributes["COLOR_0"][0], [1.0, 0.2140, 0.0], atol=1e-3)
    assert (indices.reshape(-1, 3) == TRIANGLES).all()
    position = document["accessors"][0]
    assert position["min"] == [0, 0, -2] and position["max"] == [1, 3, 0]
    assert not list(tmp_path.glob("*.tmp"))


def test_the_axis_change_is_a_rotation_not_a_mirror():
    assert np.linalg.det(z_up_to_y_up(np.eye(3)).T) == pytest.approx(1.0)


def test_black_and_white_are_unchanged_by_the_colour_conversion():
    assert np.allclose(srgb_to_linear([0.0, 1.0]), [0.0, 1.0])


@pytest.mark.parametrize("vertices, triangles, extra", [
    (np.empty((0, 3)), TRIANGLES, {}),
    (VERTICES, np.empty((0, 3), int), {}),
    (VERTICES, np.array([[0, 1, 4]]), {}),
    (VERTICES * np.nan, TRIANGLES, {}),
    (VERTICES, TRIANGLES, {"colors_srgb": np.ones((3, 3))}),
])
def test_bad_meshes_are_rejected_and_nothing_is_written(tmp_path, vertices, triangles, extra):
    with pytest.raises(ValueError):
        write_glb(tmp_path / "a.glb", vertices, triangles, **extra)
    assert not list(tmp_path.iterdir())
