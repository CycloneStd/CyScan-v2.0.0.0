import json
import shutil

import numpy as np
import pytest

from cyscan.stages.depth.contract import (
    CAMERAS_JSON,
    CONF_DIR,
    DEPTH_DIR,
    DEPTH_JSON,
    STAGE_DIR,
    DepthContractError,
)
from cyscan.stages.depth.reader import load_depth_stage


def edit_json(path, change):
    document = json.loads(path.read_text())
    change(document)
    path.write_text(json.dumps(document))


def test_a_run_without_a_depth_stage_is_reported(frames_run):
    with pytest.raises(DepthContractError, match="no depth stage"):
        load_depth_stage(frames_run.root)


def test_a_stage_without_depth_json_is_incomplete(depth_run):
    (
        depth_run.root / STAGE_DIR / DEPTH_JSON
    ).unlink()
    with pytest.raises(DepthContractError, match="incomplete"):
        load_depth_stage(depth_run.root)


def test_an_unknown_schema_version_is_refused(depth_run):
    edit_json(
        depth_run.root / STAGE_DIR / CAMERAS_JSON,
        lambda doc: doc.update(schema_version=99),
    )
    with pytest.raises(
        DepthContractError,
        match="unsupported schema version",
    ):
        load_depth_stage(depth_run.root)


def test_a_missing_depth_file_is_named(depth_run):
    (
        depth_run.root
        / STAGE_DIR
        / DEPTH_DIR
        / "000007.npy"
    ).unlink()
    with pytest.raises(DepthContractError, match="000007.npy"):
        load_depth_stage(depth_run.root)


def test_a_missing_confidence_file_is_named(depth_run):
    (
        depth_run.root
        / STAGE_DIR
        / CONF_DIR
        / "000015.npy"
    ).unlink()
    with pytest.raises(DepthContractError, match="000015.npy"):
        load_depth_stage(depth_run.root)


def test_a_missing_folder_is_reported(depth_run):
    shutil.rmtree(
        depth_run.root / STAGE_DIR / DEPTH_DIR
    )
    with pytest.raises(DepthContractError, match="Missing folder"):
        load_depth_stage(depth_run.root)


def test_a_stray_file_is_reported(depth_run):
    np.save(
        depth_run.root
        / STAGE_DIR
        / DEPTH_DIR
        / "stray.npy",
        np.zeros(1),
    )
    with pytest.raises(DepthContractError, match="stray.npy"):
        load_depth_stage(depth_run.root)


def test_a_corrupted_array_file_is_reported(depth_run):
    (
        depth_run.root
        / STAGE_DIR
        / CONF_DIR
        / "000031.npy"
    ).write_bytes(b"garbage")
    with pytest.raises(DepthContractError, match="Could not read"):
        load_depth_stage(depth_run.root)


def test_maps_of_different_sizes_are_reported(depth_run):
    np.save(
        depth_run.root
        / STAGE_DIR
        / DEPTH_DIR
        / "000007.npy",
        np.ones((5, 8), dtype=np.float32),
    )
    with pytest.raises(DepthContractError, match="same size"):
        load_depth_stage(depth_run.root)


def test_a_size_in_cameras_json_that_disagrees_is_reported(depth_run):
    edit_json(
        depth_run.root / STAGE_DIR / CAMERAS_JSON,
        lambda doc: doc["depth_image_size"].update(width=9),
    )
    with pytest.raises(
        DepthContractError,
        match="cameras.json says the depth maps are 9x6 "
        "but the files are 8x6",
    ):
        load_depth_stage(depth_run.root)


def test_a_camera_edited_after_saving_is_caught(depth_run):
    def tamper(doc):
        doc["cameras"][0]["extrinsic_w2c"][0][0] = 2.0

    edit_json(
        depth_run.root / STAGE_DIR / CAMERAS_JSON,
        tamper,
    )
    with pytest.raises(
        DepthContractError,
        match="not a rotation",
    ):
        load_depth_stage(depth_run.root)


def test_a_malformed_cameras_file_is_reported(depth_run):
    edit_json(
        depth_run.root / STAGE_DIR / CAMERAS_JSON,
        lambda doc: doc["cameras"][0].pop("intrinsic"),
    )
    with pytest.raises(DepthContractError, match="malformed"):
        load_depth_stage(depth_run.root)
