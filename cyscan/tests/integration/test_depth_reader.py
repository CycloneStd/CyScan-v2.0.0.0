import numpy as np

from cyscan.stages.depth.reader import load_depth_stage


def test_the_reader_returns_exactly_what_the_stage_saved(depth_run):
    loaded = load_depth_stage(depth_run.root)
    assert loaded.stems == [
        "000000",
        "000007",
        "000015",
        "000031",
    ]
    assert loaded.original_indices == [0, 7, 15, 31]
    for position in range(4):
        assert np.all(
            loaded.prediction.depth[position] == 1.0 + position
        )
        assert np.allclose(
            loaded.prediction.confidence[position],
            0.5 + 0.1 * position,
        )
        assert (
            loaded.prediction.extrinsics[position, 0, 3]
            == np.float32(0.1 * position)
        )
    assert loaded.prediction.depth.dtype == np.float32
    assert loaded.document["run_id"] == depth_run.run_id
    assert loaded.prediction.meta == {
        "peak_gpu_memory_bytes": 123
    }
