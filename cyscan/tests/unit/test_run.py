import hashlib
import json
import re
from datetime import datetime, timezone

import pytest

from cyscan import paths
from cyscan.config import load_config
from cyscan.run import create_run, hash_file, load_run

FIXED_TIME = datetime(2026, 12, 2, 14, 15, 0, tzinfo=timezone.utc)


@pytest.fixture(autouse=True)
def isolated_workspace(monkeypatch, tmp_path):
    """Every test writes into a throwaway workspace, never your real one."""
    monkeypatch.setenv(paths.ENV_VAR, str(tmp_path / "workspace"))


@pytest.fixture
def video(tmp_path):
    # The content is fake on purpose: run creation only hashes the bytes.
    path = tmp_path / "clip.mp4"
    path.write_bytes(b"pretend this is a video")
    return path


def test_run_id_format(video):
    run = create_run(video, load_config())
    assert re.fullmatch(r"\d{8}-\d{6}_[0-9a-f]{6}", run.run_id)


def test_create_run_makes_folder_with_logs_and_run_json(video):
    run = create_run(video, load_config(), now=FIXED_TIME)
    assert run.run_id.startswith("20261202-141500_")
    assert run.root == paths.runs_dir() / run.run_id
    assert run.logs_dir.is_dir()
    assert (run.root / "run.json").is_file()


def test_run_json_records_video_hash_and_config(video):
    run = create_run(video, load_config(), now=FIXED_TIME)
    info = json.loads((run.root / "run.json").read_text())
    assert info["run_id"] == run.run_id
    assert info["created_utc"] == "2026-12-02T14:15:00+00:00"
    assert info["video"]["sha256"] == hashlib.sha256(b"pretend this is a video").hexdigest()
    assert info["video"]["path"] == str(video.resolve())
    assert info["video"]["size_bytes"] == video.stat().st_size
    assert info["config"]["preprocess"]["image_format"] == "png"


def test_same_content_gives_same_hash_part_and_different_content_does_not(tmp_path, video):
    copy = tmp_path / "copy_of_clip.mov"
    copy.write_bytes(video.read_bytes())
    other = tmp_path / "other.mp4"
    other.write_bytes(b"a different video")
    config = load_config()

    a = create_run(video, config, now=FIXED_TIME)
    b = create_run(copy, config, now=FIXED_TIME.replace(second=1))
    c = create_run(other, config, now=FIXED_TIME.replace(second=2))

    assert a.run_id.split("_")[1] == b.run_id.split("_")[1]  # same bytes, different file name
    assert a.run_id.split("_")[1] != c.run_id.split("_")[1]


def test_missing_video_raises_and_creates_nothing(tmp_path):
    with pytest.raises(FileNotFoundError):
        create_run(tmp_path / "nope.mp4", load_config())
    assert list(paths.runs_dir().glob("*")) == []


def test_duplicate_run_id_is_refused(video):
    config = load_config()
    create_run(video, config, now=FIXED_TIME)
    with pytest.raises(FileExistsError):
        create_run(video, config, now=FIXED_TIME)


def test_stage_dir_creates_only_the_requested_folder(video):
    run = create_run(video, load_config())
    folder = run.stage_dir("01_frames")
    assert folder == run.root / "01_frames"
    assert folder.is_dir()
    assert not (run.root / "02_depth").exists()


def test_stage_dir_rejects_unknown_name(video):
    run = create_run(video, load_config())
    with pytest.raises(ValueError, match="frames_typo"):
        run.stage_dir("frames_typo")


def test_hash_file_matches_hashlib_for_a_file_larger_than_one_chunk(tmp_path):
    data = b"x" * (2 * 1024 * 1024 + 123)  # forces several 1 MB reads
    path = tmp_path / "big.bin"
    path.write_bytes(data)
    assert hash_file(path) == hashlib.sha256(data).hexdigest()


def test_load_run_finds_a_run_by_its_id(video):
    run = create_run(video, load_config(), now=FIXED_TIME)
    found = load_run(run.run_id)
    assert found.run_id == run.run_id
    assert found.root == run.root.resolve()


def test_load_run_finds_a_run_by_its_folder_path(video):
    run = create_run(video, load_config(), now=FIXED_TIME)
    assert load_run(str(run.root)).run_id == run.run_id
    assert load_run(run.root).run_id == run.run_id


def test_latest_means_the_newest_run(video):
    config = load_config()
    older = create_run(video, config, now=FIXED_TIME)
    newer = create_run(
        video,
        config,
        now=FIXED_TIME.replace(second=30),
    )
    assert load_run("latest").run_id == newer.run_id
    assert load_run("latest").run_id != older.run_id


def test_latest_with_no_runs_is_an_error():
    with pytest.raises(FileNotFoundError, match="no runs"):
        load_run("latest")


def test_an_unknown_run_is_an_error():
    with pytest.raises(FileNotFoundError, match="No run found"):
        load_run("20990101-000000_abcdef")


def test_a_folder_without_run_json_is_not_a_run(tmp_path):
    (tmp_path / "just_a_folder").mkdir()
    with pytest.raises(FileNotFoundError, match="No run found"):
        load_run(tmp_path / "just_a_folder")


def test_a_corrupted_run_json_is_reported(video):
    run = create_run(video, load_config(), now=FIXED_TIME)
    (run.root / "run.json").write_text("{not json")
    with pytest.raises(ValueError, match="not a valid run record"):
        load_run(run.run_id)