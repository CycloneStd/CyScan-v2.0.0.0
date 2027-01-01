"""Writes a triangle mesh as a .glb file (binary glTF 2.0).

Open3D 0.20.0 can write .glb too, but the file it produced here could not be read back, so CyScan writes
its own. CyScan's metric world has z up; glTF requires y up, so the axes are turned on the way out.
"""

import json
import os
import struct
from pathlib import Path

import numpy as np

_FLOAT, _UINT32 = 5126, 5125                 # glTF codes for number types
_VERTEX_BUFFER, _INDEX_BUFFER = 34962, 34963  # glTF codes for what a block of data is used for


def z_up_to_y_up(vectors) -> np.ndarray:
    """(x, y, z) with z up becomes (x, z, -y) with y up. A pure rotation: sizes do not change."""
    v = np.asarray(vectors)
    return np.stack([v[:, 0], v[:, 2], -v[:, 1]], axis=1)


def srgb_to_linear(colors) -> np.ndarray:
    """Photographs store sRGB values; glTF vertex colours must be linear."""
    c = np.clip(np.asarray(colors, dtype=np.float64), 0.0, 1.0)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def write_glb(path: Path, vertices, triangles, normals=None, colors_srgb=None) -> None:
    """Save a mesh in metres, z up. Colours are 0 to 1 per vertex."""
    vertices = np.asarray(vertices, dtype=np.float64)
    triangles = np.asarray(triangles)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or len(vertices) == 0 or not np.isfinite(vertices).all():
        raise ValueError(f"vertices must be a finite (N, 3) array with N >= 1, got shape {vertices.shape}")
    if triangles.ndim != 2 or triangles.shape[1] != 3 or len(triangles) == 0:
        raise ValueError(f"triangles must be an (M, 3) array with M >= 1, got shape {triangles.shape}")
    if triangles.min() < 0 or triangles.max() >= len(vertices):
        raise ValueError("triangles refer to vertices that do not exist")
    for name, values in (("normals", normals), ("colors_srgb", colors_srgb)):
        if values is not None and np.shape(values) != vertices.shape:
            raise ValueError(f"{name} must have shape {vertices.shape}, got {np.shape(values)}")

    blob, views, accessors = bytearray(), [], []

    def add(array, component, kind, target, **extra) -> int:
        data = array.tobytes()  # every type used here is 4 bytes wide, so the blocks stay aligned
        views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": len(data), "target": target})
        accessors.append({"bufferView": len(views) - 1, "componentType": component,
                          "count": len(array), "type": kind, **extra})
        blob.extend(data)
        return len(accessors) - 1

    positions = z_up_to_y_up(vertices).astype("<f4")
    attributes = {"POSITION": add(positions, _FLOAT, "VEC3", _VERTEX_BUFFER,
                                  min=positions.min(axis=0).tolist(), max=positions.max(axis=0).tolist())}
    if normals is not None:
        attributes["NORMAL"] = add(z_up_to_y_up(normals).astype("<f4"), _FLOAT, "VEC3", _VERTEX_BUFFER)
    if colors_srgb is not None:
        attributes["COLOR_0"] = add(srgb_to_linear(colors_srgb).astype("<f4"), _FLOAT, "VEC3", _VERTEX_BUFFER)
    indices = add(triangles.astype("<u4").reshape(-1), _UINT32, "SCALAR", _INDEX_BUFFER)

    document = {
        "asset": {"version": "2.0", "generator": "CyScan"},
        "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"attributes": attributes, "indices": indices, "material": 0}]}],
        "materials": [{"pbrMetallicRoughness": {"metallicFactor": 0.0, "roughnessFactor": 1.0},
                       "doubleSided": True}],
        "buffers": [{"byteLength": len(blob)}], "bufferViews": views, "accessors": accessors,
    }
    text = json.dumps(document, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 4)
    total = 12 + 8 + len(text) + 8 + len(blob)

    path = Path(path)
    temp = path.with_name(path.name + ".tmp")
    with open(temp, "wb") as handle:
        handle.write(struct.pack("<4sII", b"glTF", 2, total))
        handle.write(struct.pack("<I4s", len(text), b"JSON") + text)
        handle.write(struct.pack("<I4s", len(blob), b"BIN\0") + blob)
    os.replace(temp, path)
