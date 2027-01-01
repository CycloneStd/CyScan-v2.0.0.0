"""Single source of truth for every folder CyScan reads or writes.

No other module should build folder paths by hand. Ask this module instead.
"""

import os
from pathlib import Path

# Environment variable that moves the workspace somewhere else.
ENV_VAR = "CYSCAN_HOME"


def _find_repo_root() -> Path:
    """Walk upward from this file until the folder containing pyproject.toml."""
    here = Path(__file__).resolve()
    for folder in here.parents:
        if (folder / "pyproject.toml").is_file():
            return folder
    raise RuntimeError(f"Could not find the project root: no pyproject.toml above {here}")


REPO_ROOT = _find_repo_root()


def workspace_root() -> Path:
    """Where all generated data lives. CYSCAN_HOME wins if it is set."""
    override = os.environ.get(ENV_VAR)
    if override:
        return Path(override).expanduser().resolve()
    return REPO_ROOT / "cyscan_workspace"


def configs_dir() -> Path:
    return REPO_ROOT / "cyscan" / "configs"


def viewer_assets_dir() -> Path:
    return REPO_ROOT / "cyscan" / "viewer"


def videos_dir() -> Path:
    return workspace_root() / "data" / "videos"


def models_dir() -> Path:
    return workspace_root() / "models"


def runs_dir() -> Path:
    return workspace_root() / "runs"


def temp_dir() -> Path:
    return workspace_root() / "temp"


def cache_dir() -> Path:
    return workspace_root() / "cache"


def ensure_workspace() -> None:
    """Create the workspace folders if they do not exist yet."""
    for folder in (videos_dir(), models_dir(), runs_dir(), temp_dir(), cache_dir()):
        folder.mkdir(parents=True, exist_ok=True)