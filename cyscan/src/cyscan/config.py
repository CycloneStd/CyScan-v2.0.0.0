"""Loads and validates CyScan settings from YAML files."""

from dataclasses import dataclass, fields
from pathlib import Path

import yaml

from cyscan import paths

REF_VIEW_STRATEGIES = ("first", "middle", "saddle_balanced", "saddle_sim_range")
DEVICES = ("auto", "cuda", "cpu")


class ConfigError(Exception):
    """Raised when a config file is missing, malformed or has bad values."""


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


@dataclass(frozen=True)
class PreprocessConfig:
    image_format: str          # no defaults here: the defaults live in default.yaml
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
            raise ValueError(f"min_selected_frames must be a whole number of at least 1, got {self.min_selected_frames!r}")


@dataclass(frozen=True)
class DepthConfig:
    checkpoint: str
    process_res: int
    ref_view_strategy: str
    device: str
    allow_noncommercial: bool
    max_frames: int = 112

    def __post_init__(self):
        if isinstance(self.max_frames, bool) or not isinstance(self.max_frames, int) or self.max_frames < 2:
            raise ValueError(f"max_frames must be a whole number of at least 2, got {self.max_frames!r}")
        if not isinstance(self.checkpoint, str) or not self.checkpoint.strip():
            raise ValueError(f"checkpoint must be a non-empty text, got {self.checkpoint!r}")
        if isinstance(self.process_res, bool) or not isinstance(self.process_res, int) or self.process_res < 64:
            raise ValueError(f"process_res must be a whole number of at least 64, got {self.process_res!r}")
        if self.ref_view_strategy not in REF_VIEW_STRATEGIES:
            raise ValueError(f"ref_view_strategy must be one of {REF_VIEW_STRATEGIES}, got {self.ref_view_strategy!r}")
        if self.device not in DEVICES:
            raise ValueError(f"device must be one of {DEVICES}, got {self.device!r}")
        if not isinstance(self.allow_noncommercial, bool):
            raise ValueError(f"allow_noncommercial must be true or false, got {self.allow_noncommercial!r}")

@dataclass(frozen=True)
class ScaleConfig: 
    marker_id: int
    marker_size_cm: float
    min_marker_frames: int
    max_reprojection_px: float
    min_ambiguity: float
    min_side_px: float
    max_fit_error_ratio: float

    def __post_init__(self):
        if isinstance(self.marker_id, bool) or not isinstance(self.marker_id, int) or not 0 <= self.marker_id <= 49:
            raise ValueError(f"marker_id must be a whole number from 0 to 49, got {self.marker_id!r}")
        if not _is_number(self.marker_size_cm) or not 0 < self.marker_size_cm <= 200:
            raise ValueError(f"marker_size_cm must be a number above 0 and at most 200, got {self.marker_size_cm!r}")
        if (isinstance(self.min_marker_frames, bool) or not isinstance(self.min_marker_frames, int)
                or self.min_marker_frames < 4):
            raise ValueError(f"min_marker_frames must be a whole number of at least 4, got {self.min_marker_frames!r}")
        if not _is_number(self.max_reprojection_px) or self.max_reprojection_px <= 0:
            raise ValueError(f"max_reprojection_px must be a number above 0, got {self.max_reprojection_px!r}")
        if not _is_number(self.min_ambiguity) or self.min_ambiguity < 1:
            raise ValueError(f"min_ambiguity must be a number of at least 1, got {self.min_ambiguity!r}")
        if not _is_number(self.min_side_px) or self.min_side_px <= 0:
            raise ValueError(f"min_side_px must be a number above 0, got {self.min_side_px!r}")
        if not _is_number(self.max_fit_error_ratio) or not 0 < self.max_fit_error_ratio <= 1:
            raise ValueError(f"max_fit_error_ratio must be a number above 0 and up to 1, got {self.max_fit_error_ratio!r}")

@dataclass(frozen=True)
class Config:
    preprocess: PreprocessConfig
    # load_config always fills this in. It is optional only so that code and tests that deal with
    # the preprocess stage alone do not have to build a depth section.
    depth: DepthConfig | None = None
    scale: ScaleConfig | None = None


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

    unknown_sections = set(data) - {"preprocess", "depth", "scale"}
    if unknown_sections:
        raise ConfigError(f"Unknown config section(s): {sorted(unknown_sections)}")

    return Config(
        preprocess=_build_section(PreprocessConfig, data.get("preprocess", {}), "preprocess"),
        depth=_build_section(DepthConfig, data.get("depth", {}), "depth"),
        scale=_build_section(ScaleConfig, data.get("scale", {}), "scale"),
    )