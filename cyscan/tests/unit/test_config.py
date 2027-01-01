import pytest

from cyscan.config import ConfigError, load_config


def test_default_config_loads():
    assert load_config().preprocess.image_format == "png"


def test_override_changes_only_the_given_value(tmp_path):
    override = tmp_path / "override.yaml"
    override.write_text("preprocess:\n  image_format: jpg\n")
    assert load_config(override).preprocess.image_format == "jpg"


def test_unknown_key_is_rejected(tmp_path):
    override = tmp_path / "typo.yaml"
    override.write_text("preprocess:\n  image_fromat: jpg\n")  
    with pytest.raises(ConfigError, match="image_fromat"):
        load_config(override)


def test_unknown_section_is_rejected(tmp_path):
    override = tmp_path / "extra.yaml"
    override.write_text("marketplace:\n  steps: 100\n")
    with pytest.raises(ConfigError, match="marketplace"):
        load_config(override)


def test_invalid_value_is_rejected(tmp_path):
    override = tmp_path / "bad.yaml"
    override.write_text("preprocess:\n  image_format: bmp\n")
    with pytest.raises(ConfigError, match="image_format"):
        load_config(override)


def test_missing_override_file_is_rejected(tmp_path):
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "does_not_exist.yaml")


@pytest.mark.parametrize("text", [
    "blur_ratio: 1.5", "blur_ratio: -0.1", "blur_ratio: fast",
    "min_change: 0", "min_change: 2",
    "min_selected_frames: 0", "min_selected_frames: 2.5", "min_selected_frames: true",
])
def test_bad_selection_values_are_rejected(tmp_path, text):
    override = tmp_path / "bad.yaml"
    override.write_text(f"preprocess:\n  {text}\n")
    with pytest.raises(ConfigError, match=text.split(":")[0]):
        load_config(override)


def test_selection_settings_can_be_overridden(tmp_path):
    override = tmp_path / "override.yaml"
    override.write_text("preprocess:\n  blur_ratio: 0.3\n  min_change: 0.05\n  min_selected_frames: 4\n")
    pre = load_config(override).preprocess
    assert (pre.blur_ratio, pre.min_change, pre.min_selected_frames) == (0.3, 0.05, 4)


def test_default_depth_settings_are_valid_and_never_allow_non_commercial_models():
    depth = load_config().depth
    assert depth.allow_noncommercial is False  # CyScan is commercial: this default must not change by accident
    assert depth.ref_view_strategy in ("first", "middle", "saddle_balanced", "saddle_sim_range")
    assert depth.process_res >= 64 and depth.checkpoint


@pytest.mark.parametrize("text", [
    "checkpoint: ''",
    "process_res: 10",
    "process_res: 504.5",
    "ref_view_strategy: random",
    "device: tpu",
    "allow_noncommercial: maybe",
    "max_frames: 1",
])
def test_bad_depth_values_are_rejected(tmp_path, text):
    override = tmp_path / "bad.yaml"
    override.write_text(f"depth:\n  {text}\n")
    with pytest.raises(ConfigError, match=text.split(":")[0]):
        load_config(override)


def test_depth_settings_can_be_overridden(tmp_path):
    override = tmp_path / "override.yaml"
    override.write_text("depth:\n  process_res: 672\n  device: cpu\n")
    depth = load_config(override).depth
    assert (depth.process_res, depth.device) == (672, "cpu")
    assert depth.checkpoint == load_config().depth.checkpoint  # the other values keep their defaults


def test_default_scale_settings_are_valid():
    scale = load_config().scale
    assert 0 <= scale.marker_id <= 49 and scale.marker_size_cm > 0 and scale.min_marker_frames >= 4


@pytest.mark.parametrize("text", [
    "marker_id: 99",
    "marker_size_cm: 0",
    "marker_size_cm: big",
    "min_marker_frames: 3",
    "min_ambiguity: 0.5",
    "min_side_px: -1",
    "max_fit_error_ratio: 2",
])
def test_bad_scale_values_are_rejected(tmp_path, text):
    override = tmp_path / "bad.yaml"
    override.write_text(f"scale:\n  {text}\n")
    with pytest.raises(ConfigError, match=text.split(":")[0]):
        load_config(override)


def test_scale_settings_can_be_overridden(tmp_path):
    override = tmp_path / "override.yaml"
    override.write_text("scale:\n  marker_size_cm: 9.8\n  marker_id: 12\n")
    scale = load_config(override).scale
    assert (scale.marker_size_cm, scale.marker_id) == (9.8, 12)
    assert scale.min_marker_frames == load_config().scale.min_marker_frames  # the rest keep their defaults


@pytest.mark.parametrize("text", [
    "voxel_size_m: 0",
    "sdf_trunc_m: 0.006",
    "conf_drop_percent: 100",
    "depth_kind: sideways",
    "region_min_m: [0, 0]",
    "region_max_m: [-1, 1, 1]",
    "min_component_fraction: 2",
])
def test_bad_mesh_values_are_rejected(tmp_path, text):
    override = tmp_path / "bad.yaml"
    override.write_text(f"mesh:\n  {text}\n")
    with pytest.raises(ConfigError, match=text.split(":")[0]):
        load_config(override)
