"""Creates a run: one uniquely named folder holding everything a processing job produces."""

import hashlib
import json
import platform
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

from cyscan import paths
from cyscan.config import Config

# The only stage folders a run may contain, in pipeline order.
STAGE_DIRS = ("01_frames", "02_depth", "03_masks", "04_geometry", "05_mesh", "06_splat", "07_exports")

HASH_CHARS_IN_ID = 6
READ_CHUNK_BYTES = 1024 * 1024  # hash videos 1 MB at a time so big files never fill memory


def hash_file(path: Path) -> str:
    """Return the SHA-256 fingerprint of a file as 64 hex characters."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(READ_CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class Run:
    run_id: str
    root: Path

    @property
    def logs_dir(self) -> Path:
        return self.root / "logs"

    def stage_dir(self, name: str) -> Path:
        """Return a stage folder, creating it the first time it is asked for."""
        if name not in STAGE_DIRS:
            raise ValueError(f"Unknown stage folder {name!r}. Valid names: {STAGE_DIRS}")
        folder = self.root / name
        folder.mkdir(exist_ok=True)
        return folder


def create_run(video_path, config: Config, now: datetime | None = None) -> Run:
    """Create the run folder, logs folder and run.json for one video."""
    video = Path(video_path).expanduser().resolve()
    if not video.is_file():
        raise FileNotFoundError(f"Video not found: {video}")

    now = now or datetime.now(timezone.utc)
    sha256 = hash_file(video)
    run_id = f"{now:%Y%m%d-%H%M%S}_{sha256[:HASH_CHARS_IN_ID]}"

    root = paths.runs_dir() / run_id
    root.mkdir(parents=True)  # raises FileExistsError if this run id is already taken
    (root / "logs").mkdir()

    info = {
        "run_id": run_id,
        "created_utc": now.isoformat(),
        "cyscan_version": version("cyscan"),
        "python_version": platform.python_version(),
        "video": {"path": str(video), "sha256": sha256, "size_bytes": video.stat().st_size},
        "config": asdict(config),
    }
    (root / "run.json").write_text(json.dumps(info, indent=2) + "\n")
    return Run(run_id=run_id, root=root)


def load_run(identifier) -> Run:
    """Find an existing run from its id, the word 'latest', or the path of its folder."""
    text = str(identifier)
    runs = paths.runs_dir()
    if text == "latest":
        candidates = (
            sorted(
                path
                for path in runs.glob("*")
                if (path / "run.json").is_file()
            )
            if runs.is_dir()
            else []
        )
        if not candidates:
            raise FileNotFoundError(f"There are no runs in {runs}")
        root = candidates[-1]
    elif (runs / text / "run.json").is_file():
        root = runs / text
    elif (Path(text).expanduser() / "run.json").is_file():
        root = Path(text).expanduser()
    else:
        raise FileNotFoundError(
            f"No run found for '{text}' (no run.json in {runs / text})"
        )

    root = root.resolve()
    try:
        run_id = json.loads((root / "run.json").read_text())["run_id"]
    except (json.JSONDecodeError, KeyError, TypeError) as error:
        raise ValueError(
            f"{root / 'run.json'} is not a valid run record: {error!r}"
        ) from error
    return Run(run_id=run_id, root=root)