from dataclasses import dataclass, fields
from pathlib import Path

import yaml

from cyscan import paths


class ConfigError(Exception):
    """Raised when a config file is missing, malformed or has bad values."""


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


@dataclass(frozen=True)
class PreprocessConfig:
    image_format: str
    blur_ratio: float
    min_change: float
    min_selected_frames: int

    def __post_init__(self):
        if self.image_format not in ("png", "jpg"):
            raise ValueError(f"image_format must be 'png' or 'jpg', got {self.image_format!r}")
        if not _is_number(self.blur_ratio) or not 0 <= self.blur_ratio <= 1:
            raise ValueError(f"blur_ratio must be a number from 0 to 1, got {self.blur_ratio!r}")
        if not _is_number(self.min_change) or not 0 < self.min_change <= 1:
            raise ValueError(f"min_change must be a number above 0 and up to 1, got {self.min_change!r}")
        if (isinstance(self.min_selected_frames, bool) or not isinstance(self.min_selected_frames, int)
                or self.min_selected_frames < 1):
            raise ValueError(
                f"min_selected_frames must be a whole number of at least 1, "
                f"got {self.min_selected_frames!r}"
            )


@dataclass(frozen=True)
class Config:
    preprocess: PreprocessConfig


def _read_yaml(path: Path) -> dict:
    if not path.is_file():
        raise ConfigError(f"Config file not found: {path}")
    data = yaml.safe_load(path.read_text())
    if data is None:  # an empty file is allowed
        return {}
    if not isinstance(data, dict):
        raise ConfigError(f"Config file must contain key: value pairs: {path}")
    return data


def _merge(base: dict, extra: dict) -> dict:
    """Return base with extra laid on top. Nested dicts are merged key by key."""
    merged = dict(base)
    for key, value in extra.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _build_section(cls, data, section: str):
    """Create one config section, rejecting unknown keys."""
    if not isinstance(data, dict):
        raise ConfigError(f"Section '{section}' must contain key: value pairs")
    unknown = set(data) - {f.name for f in fields(cls)}
    if unknown:
        raise ConfigError(f"Unknown key(s) in '{section}': {sorted(unknown)}")
    try:
        return cls(**data)
    except (TypeError, ValueError) as error:
        raise ConfigError(f"Invalid '{section}' config: {error}") from error


def load_config(override: Path | None = None) -> Config:
    """Load default.yaml, optionally laying an override file on top."""
    data = _read_yaml(paths.configs_dir() / "default.yaml")
    if override is not None:
        data = _merge(data, _read_yaml(Path(override)))

    unknown_sections = set(data) - {"preprocess"}
    if unknown_sections:
        raise ConfigError(f"Unknown config section(s): {sorted(unknown_sections)}")

    return Config(preprocess=_build_section(PreprocessConfig, data.get("preprocess", {}), "preprocess"))