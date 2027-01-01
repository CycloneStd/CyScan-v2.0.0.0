import sys
from types import SimpleNamespace

import numpy as np
import pytest

from cyscan.config import DepthConfig, load_config
from cyscan.stages.depth.contract import DepthContractError, validate_prediction
from cyscan.stages.depth.da3_adapter import (
    check_checkpoint, load_da3, to_depth_prediction,
)
from cyscan.stages.depth.stage import DepthStageError


def settings(**changes):
    values = dict(checkpoint="depth-anything/DA3-BASE", process_res=504, ref_view_strategy="middle",
                  device="auto", allow_noncommercial=False)
    values.update(changes)
    return DepthConfig(**values)


def poses_3x4(n):
    poses = np.zeros((n, 3, 4), dtype=np.float64)
    poses[:, :3, :3] = np.eye(3)
    poses[:, 0, 3] = 0.1 * np.arange(n)
    return poses


def raw(n=2, **changes):
    """Something shaped like DA3's Prediction object: attributes holding arrays."""
    values = dict(
        depth=np.ones((n, 6, 8)),
        conf=np.ones((n, 6, 8)),
        extrinsics=poses_3x4(n),
        intrinsics=np.tile(np.array([[8, 0, 4], [0, 8, 3], [0, 0, 1]], dtype=np.float64), (n, 1, 1)),
        processed_images=np.zeros((n, 6, 8, 3), dtype=np.uint8),
    )
    values.update(changes)
    return SimpleNamespace(**values)


class FakeTensor:
    """Behaves like a PyTorch tensor as far as the adapter can tell."""

    def __init__(self, array):
        self.array = array
        self.shape = array.shape

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self.array


# ---- the license check ----

def test_the_default_checkpoint_is_commercially_usable():
    check_checkpoint(load_config().depth.checkpoint, allow_noncommercial=False)  # must not raise


def test_the_commercial_base_and_small_checkpoints_are_accepted():
    assert check_checkpoint("depth-anything/DA3-BASE", False) == ("Apache-2.0", "relative")
    assert check_checkpoint("depth-anything/DA3-SMALL", False) == ("Apache-2.0", "relative")


def test_checkpoint_names_are_matched_without_regard_to_case_or_repository_prefix():
    assert check_checkpoint("da3-base", False)[0] == "Apache-2.0"
    assert check_checkpoint("  depth-anything/da3-BASE ", False)[0] == "Apache-2.0"
    assert check_checkpoint("/models/local-copy/DA3-Small", False)[0] == "Apache-2.0"


@pytest.mark.parametrize("name", ["depth-anything/DA3-LARGE", "depth-anything/DA3-GIANT",
                                  "depth-anything/DA3NESTED-GIANT-LARGE"])
def test_non_commercial_checkpoints_are_refused_by_default(name):
    with pytest.raises(DepthStageError, match="commercial"):
        check_checkpoint(name, allow_noncommercial=False)


def test_non_commercial_checkpoints_can_be_allowed_explicitly_for_research():
    assert check_checkpoint("depth-anything/DA3-LARGE", True) == ("CC-BY-NC-4.0", "relative")
    assert check_checkpoint("depth-anything/DA3NESTED-GIANT-LARGE", True) == ("CC-BY-NC-4.0", "metric")


def test_unknown_checkpoints_are_refused_even_when_non_commercial_is_allowed():
    for allow in (False, True):
        with pytest.raises(DepthStageError, match="Unknown checkpoint"):
            check_checkpoint("someone/da3-base-finetuned-v2", allow)
    with pytest.raises(DepthStageError, match="Unknown checkpoint"):
        check_checkpoint("", False)


# ---- turning DA3's output into a DepthPrediction ----

def test_a_3x4_pose_is_extended_to_4x4():
    prediction = to_depth_prediction(raw())
    assert prediction.extrinsics.shape == (2, 4, 4)
    assert np.array_equal(prediction.extrinsics[:, :3, :], poses_3x4(2).astype(np.float32))
    assert np.array_equal(prediction.extrinsics[:, 3, :], [[0, 0, 0, 1], [0, 0, 0, 1]])


def test_a_4x4_pose_passes_through_unchanged():
    poses = np.tile(np.eye(4), (2, 1, 1))
    poses[1, 0, 3] = 0.5
    prediction = to_depth_prediction(raw(extrinsics=poses))
    assert np.array_equal(prediction.extrinsics, poses.astype(np.float32))


def test_arrays_are_converted_to_float32():
    prediction = to_depth_prediction(raw())  # raw() holds float64 and uint8 arrays
    for array in (prediction.depth, prediction.confidence, prediction.extrinsics, prediction.intrinsics):
        assert array.dtype == np.float32


def test_tensor_like_outputs_are_converted():
    tensors = raw(depth=FakeTensor(np.full((2, 6, 8), 3.0)), conf=FakeTensor(np.full((2, 6, 8), 0.5)),
                  extrinsics=FakeTensor(poses_3x4(2)),
                  intrinsics=FakeTensor(np.tile(np.eye(3), (2, 1, 1))))
    prediction = to_depth_prediction(tensors)
    assert isinstance(prediction.depth, np.ndarray) and prediction.depth[0, 0, 0] == 3.0
    assert prediction.extrinsics.shape == (2, 4, 4)


@pytest.mark.parametrize("missing, message", [
    ("depth", "depth maps"),
    ("conf", "confidence maps"),
    ("extrinsics", "camera poses"),
    ("intrinsics", "intrinsics"),
])
def test_a_missing_output_is_reported_by_name(missing, message):
    with pytest.raises(DepthStageError, match=message):
        to_depth_prediction(raw(**{missing: None}))


def test_meta_gets_the_processed_image_shape_and_keeps_extra_entries():
    meta = to_depth_prediction(raw(), {"device": "cpu"}).meta
    assert meta == {"device": "cpu", "processed_image_shape": [2, 6, 8, 3]}
    assert "processed_image_shape" not in to_depth_prediction(raw(processed_images=None)).meta


def test_a_malformed_pose_is_left_for_the_contract_to_reject():
    prediction = to_depth_prediction(raw(extrinsics=np.tile(np.eye(3), (2, 1, 1))))  # 3x3: neither 3x4 nor 4x4
    with pytest.raises(DepthContractError, match="extrinsics must have shape"):
        validate_prediction(prediction, expected_frames=2)


def test_a_converted_prediction_passes_the_contract():
    report = validate_prediction(to_depth_prediction(raw()), expected_frames=2)
    assert report.warnings == [] and report.image_size == (8, 6)


# ---- loading the model (only the parts that need no PyTorch) ----

def test_load_refuses_a_non_commercial_checkpoint_before_importing_anything(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)  # an import of torch would fail with ImportError
    with pytest.raises(DepthStageError, match="commercial"):
        load_da3(settings(checkpoint="depth-anything/DA3-LARGE"))


def test_load_reports_missing_pytorch_clearly(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)
    with pytest.raises(DepthStageError, match="PyTorch"):
        load_da3(settings())


def test_missing_unused_packages_get_placeholders_that_fail_when_used(monkeypatch):
    import sys

    from cyscan.stages.depth import da3_adapter

    monkeypatch.setattr(da3_adapter, "UNUSED_DA3_MODULES", {
        "not_a_real_package": ("not_a_real_package.core.things", ("Thing",)),
        "json": ("json.tool", ()),  # installed: must be left alone
    })
    before = sys.modules["json"]
    try:
        assert da3_adapter.add_placeholders_for_unused_modules() == ["not_a_real_package"]
        from not_a_real_package.core.things import Thing
        with pytest.raises(DepthStageError, match="not used by CyScan"):
            Thing()
        assert sys.modules["json"] is before
    finally:
        for name in [n for n in sys.modules if n.split(".")[0] == "not_a_real_package"]:
            del sys.modules[name]


def test_half_precision_is_ignored_on_the_cpu_and_always_restored():
    from types import SimpleNamespace

    from cyscan.stages.depth.da3_adapter import suitable_precision

    original = object()
    torch = SimpleNamespace(autocast=original)
    with pytest.raises(RuntimeError):
        with suitable_precision(torch, "cpu"):
            with torch.autocast(device_type="cpu", dtype="half"):
                raise RuntimeError("the model failed")
    assert torch.autocast is original


@pytest.mark.parametrize("native", [True, False])
def test_emulated_bfloat16_does_not_count_as_supported(native):
    from types import SimpleNamespace

    from cyscan.stages.depth.da3_adapter import suitable_precision

    def is_bf16_supported(including_emulation=True):
        return native or including_emulation

    torch = SimpleNamespace(autocast="untouched", cuda=SimpleNamespace(is_bf16_supported=is_bf16_supported))
    with suitable_precision(torch, "cuda"):
        assert torch.cuda.is_bf16_supported() is native
        assert torch.autocast == "untouched"
    assert torch.cuda.is_bf16_supported is is_bf16_supported
