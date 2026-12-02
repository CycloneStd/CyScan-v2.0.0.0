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