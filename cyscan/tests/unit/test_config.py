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
    override.write_text("splat:\n  steps: 100\n")
    with pytest.raises(ConfigError, match="splat"):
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