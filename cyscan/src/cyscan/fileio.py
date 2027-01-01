"""Small helpers for writing files safely: write to a temporary name, then rename."""

import json
import os
from pathlib import Path

import numpy as np


def write_json_atomically(path: Path, data: dict) -> None:
    """A reader sees either the old file or the complete new one, never half of it."""
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(data, indent=2) + "\n")
    os.replace(temp, path)


def write_bytes_atomically(path: Path, data: bytes) -> None:
    temp = path.with_name(path.name + ".tmp")
    temp.write_bytes(data)
    os.replace(temp, path)


def save_npy_atomically(path: Path, array: np.ndarray) -> None:
    """Save an array as a float32 .npy file, using the same write-then-rename approach."""
    temp = path.with_name(path.name + ".tmp")
    with open(temp, "wb") as handle:
        np.save(handle, np.asarray(array, dtype=np.float32))
    os.replace(temp, path)
