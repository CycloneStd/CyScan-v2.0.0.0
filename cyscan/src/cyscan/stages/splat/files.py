"""Writes Gaussian splats: the full .ply every splat tool reads, and the small .splat used on the web."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from cyscan.fileio import write_bytes_atomically

SH_C0 = 0.28209479177387814


@dataclass(frozen=True, eq=False)
class Splats:
    """As trained: scales are logarithms, opacities are logits, quats are w x y z, sh_rest is (N, K, 3)."""
    means: np.ndarray
    scales: np.ndarray
    quats: np.ndarray
    opacities: np.ndarray
    sh0: np.ndarray
    sh_rest: np.ndarray

    def __post_init__(self):
        n, rest = len(self.means), self.sh_rest.shape
        expected = {"means": (n, 3), "scales": (n, 3), "quats": (n, 4), "opacities": (n,), "sh0": (n, 3)}
        for name, shape in expected.items():
            if getattr(self, name).shape != shape:
                raise ValueError(f"{name} must have shape {shape}, got {getattr(self, name).shape}")
        if len(rest) != 3 or rest[0] != n or rest[2] != 3:
            raise ValueError(f"sh_rest must have shape ({n}, K, 3), got {rest}")

    def __len__(self):
        return len(self.means)

    def keep(self, chosen) -> "Splats":
        return Splats(*(getattr(self, name)[chosen] for name in
                        ("means", "scales", "quats", "opacities", "sh0", "sh_rest")))


def write_ply(path: Path, splats: Splats) -> None:
    rest = splats.sh_rest.transpose(0, 2, 1).reshape(len(splats), -1)  # all red values first, then green, then blue
    names = (["x", "y", "z", "nx", "ny", "nz"] + [f"f_dc_{i}" for i in range(3)]
             + [f"f_rest_{i}" for i in range(rest.shape[1])] + ["opacity"]
             + [f"scale_{i}" for i in range(3)] + [f"rot_{i}" for i in range(4)])
    table = np.concatenate([splats.means, np.zeros_like(splats.means), splats.sh0, rest, splats.opacities[:, None],
                            splats.scales, splats.quats], axis=1).astype("<f4")
    header = "\n".join(["ply", "format binary_little_endian 1.0", f"element vertex {len(splats)}",
                        *(f"property float {name}" for name in names), "end_header", ""])
    write_bytes_atomically(path, header.encode("ascii") + table.tobytes())


def write_web_splat(path: Path, splats: Splats) -> None:
    """32 bytes per splat. Shine that changes with the viewing angle is lost; the .ply keeps it."""
    opacity = 1 / (1 + np.exp(-splats.opacities))
    size = np.exp(splats.scales)
    order = np.argsort(-opacity * size.prod(axis=1), kind="stable")  # the most visible ones load first
    record = np.zeros(len(splats), dtype=[("p", "<f4", 3), ("s", "<f4", 3), ("c", "u1", 4), ("r", "u1", 4)])
    record["p"], record["s"] = splats.means, size
    colour = np.concatenate([0.5 + SH_C0 * splats.sh0, opacity[:, None]], axis=1)
    record["c"] = np.round(np.clip(colour, 0, 1) * 255)
    unit = splats.quats / np.linalg.norm(splats.quats, axis=1, keepdims=True).clip(1e-12)
    record["r"] = np.clip(np.round(unit * 128 + 128), 0, 255)
    write_bytes_atomically(path, record[order].tobytes())
