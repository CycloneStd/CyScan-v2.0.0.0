import json

import numpy as np

from cyscan.fileio import save_npy_atomically, write_json_atomically


def test_json_is_written_and_no_temporary_file_is_left(tmp_path):
    target = tmp_path / "a.json"
    write_json_atomically(target, {"x": 1})
    assert json.loads(target.read_text()) == {"x": 1}
    assert [p.name for p in tmp_path.iterdir()] == ["a.json"]


def test_an_existing_json_file_is_replaced_completely(tmp_path):
    target = tmp_path / "a.json"
    target.write_text(json.dumps({"old": list(range(100))}))
    write_json_atomically(target, {"new": 1})
    assert json.loads(target.read_text()) == {"new": 1}


def test_an_array_is_saved_as_float32_and_no_temporary_file_is_left(tmp_path):
    target = tmp_path / "a.npy"
    save_npy_atomically(
        target,
        np.arange(6, dtype=np.float64).reshape(2, 3),
    )
    loaded = np.load(target)
    assert loaded.dtype == np.float32 and loaded.shape == (2, 3)
    assert [p.name for p in tmp_path.iterdir()] == ["a.npy"]
