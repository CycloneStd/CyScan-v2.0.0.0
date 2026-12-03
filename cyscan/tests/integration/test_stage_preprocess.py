import json
import os

import cv2
import numpy as np
import pytest

from cyscan import paths
from cyscan.config import Config, PreprocessConfig
from cyscan.run import create_run
from cyscan.stages.preprocess.frame_reader import iter_frames
from cyscan.stages.preprocess.stage import FRAMES_JSON, STAGE_DIR, run_preprocess
from cyscan.stages.preprocess.video_info import probe_video


@pytest.fixture(autouse=True)
def isolated_workspace(monkeypatch, tmp_path):
    monkeypatch.setenv(paths.ENV_VAR, str(tmp_path / "workspace"))


def make_config(image_format="png", min_change=0.01, min_selected_frames=2):
    return Config(preprocess=PreprocessConfig(image_format, 0.5, min_change, min_selected_frames))


def process(video, config=None):
    config = config or make_config()
    run = create_run(video, config)
    return run, run_preprocess(video, config, run)


def decoded_frame(video, index):
    for frame in iter_frames(probe_video(video)):
        if frame.index == index:
            return frame


def test_folder_holds_exactly_the_listed_frames_and_frames_json(synthetic_video):
    run, doc = process(synthetic_video)
    listed = {entry["file"] for entry in doc["frames"]}
    assert set(os.listdir(run.root / STAGE_DIR)) == listed | {FRAMES_JSON}
    assert len(listed) == doc["summary"]["frames_kept"] >= 2


def test_each_saved_image_is_the_frame_it_claims_to_be(synthetic_video):
    run, doc = process(synthetic_video)
    wanted = {entry["original_index"]: entry for entry in doc["frames"]}
    checked = 0
    for frame in iter_frames(probe_video(synthetic_video)):
        if frame.index in wanted:
            entry = wanted[frame.index]
            saved = cv2.imread(str(run.root / STAGE_DIR / entry["file"]))
            assert np.array_equal(saved, frame.image)
            assert entry["timestamp_s"] == pytest.approx(frame.timestamp_s)
            checked += 1
    assert checked == len(wanted)


def test_frames_json_on_disk_matches_what_was_returned_and_is_consistent(synthetic_video):
    run, doc = process(synthetic_video)
    on_disk = json.loads((run.root / STAGE_DIR / FRAMES_JSON).read_text())
    assert on_disk == doc
    assert doc["run_id"] == run.run_id
    indices = [entry["original_index"] for entry in doc["frames"]]
    assert indices == sorted(indices) and len(set(indices)) == len(indices)
    assert doc["frames"][0]["change_from_previous_kept"] is None
    assert all(entry["change_from_previous_kept"] >= 0.01 for entry in doc["frames"][1:])


def test_every_frame_of_the_video_is_accounted_for(synthetic_video):
    _, doc = process(synthetic_video)
    summary = doc["summary"]
    assert summary["frames_in_video"] == 60
    assert summary["frames_kept"] + summary["dropped_blurry"] + summary["dropped_redundant"] == 60
    assert len(doc["dropped"]["blurry"]) == summary["dropped_blurry"]
    assert len(doc["dropped"]["redundant"]) == summary["dropped_redundant"]


def test_jpg_setting_writes_readable_jpg_files_close_to_the_original(synthetic_video):
    run, doc = process(synthetic_video, make_config(image_format="jpg"))
    entry = doc["frames"][0]
    assert entry["file"].endswith(".jpg")
    saved = cv2.imread(str(run.root / STAGE_DIR / entry["file"]))
    original = decoded_frame(synthetic_video, entry["original_index"])
    assert saved.shape == original.image.shape
    assert np.abs(saved.astype(int) - original.image.astype(int)).mean() < 5


def test_rotated_video_is_saved_upright(rotated_video):
    run, doc = process(rotated_video)
    assert doc["image_size"] == {"width": 480, "height": 640}
    saved = cv2.imread(str(run.root / STAGE_DIR / doc["frames"][0]["file"]))
    assert saved.shape == (640, 480, 3)
