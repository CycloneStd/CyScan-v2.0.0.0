import json
from dataclasses import replace

import cv2
import numpy as np
import pytest

from cyscan.config import ScaleConfig
from cyscan.stages.depth.contract import DepthContractError
from cyscan.stages.geometry.scale import SCALE_JSON, STAGE_DIR, ScaleError, run_scale

SETTINGS = ScaleConfig(marker_id=7, marker_size_cm=10.0, min_marker_frames=6, max_reprojection_px=1.5,
                       min_ambiguity=1.5, min_side_px=40.0, max_fit_error_ratio=0.10)


def rotation_angle_deg(a, b):
    return float(np.degrees(np.arccos(np.clip((np.trace(a @ b.T) - 1) / 2, -1, 1))))


def test_scale_and_placement_are_recovered_from_the_rendered_frames(make_marker_run):
    built = make_marker_run()
    document = run_scale(built.run, SETTINGS)
    truth = built.truth

    scale = document["scale_m_per_model_unit"]
    assert scale == pytest.approx(truth.scale, rel=0.03)
    found = np.array(document["model_to_metric"])
    assert rotation_angle_deg(found[:3, :3] / scale, truth.rotation) < 2.0

    # What matters is that places near the marker land where they should. (The shift alone is not a fair
    # test: this model's origin is 2.4 m from the scene, so a small scale error moves it a lot.)
    marker_points = np.array([[0, 0, 0], [0.1, 0, 0.1], [0, 0.1, 0.2], [-0.1, -0.1, 0.05]])
    model_points = (marker_points - truth.translation) @ truth.rotation / truth.scale
    mapped = (np.column_stack([model_points, np.ones(len(model_points))]) @ found.T)[:, :3]
    assert np.abs(mapped - marker_points).max() < 0.015  # within 1.5 cm
    assert document["fit"]["frames_used"] >= 6 and document["fit"]["rmse_m"] < 0.02


def test_scale_json_matches_the_result_and_accounts_for_every_frame(make_marker_run):
    built = make_marker_run()
    document = run_scale(built.run, SETTINGS)
    on_disk = json.loads((built.run.root / STAGE_DIR / SCALE_JSON).read_text())
    assert on_disk == document
    assert document["marker"] == {"dictionary": "DICT_4X4_50", "id": 7, "size_m": 0.1}
    assert [o["original_index"] for o in document["observations"]] == [i * 10 for i in range(built.frame_count)]
    assert all(o["file"].endswith(".png") and o["status"] for o in document["observations"])
    assert document["fit"]["frames_total"] == built.frame_count


def test_the_scale_is_proportional_to_the_marker_size_and_the_old_result_is_kept(make_marker_run):
    built = make_marker_run()
    first = run_scale(built.run, SETTINGS)
    second = run_scale(built.run, replace(SETTINGS, marker_size_cm=20.0), overwrite=True)
    assert second["scale_m_per_model_unit"] == pytest.approx(2 * first["scale_m_per_model_unit"], rel=1e-3)

    kept = list((built.run.root / STAGE_DIR).glob("scale.replaced-*.json"))
    assert len(kept) == 1
    assert json.loads(kept[0].read_text())["scale_m_per_model_unit"] == first["scale_m_per_model_unit"]


def test_an_existing_result_is_not_overwritten_without_permission(make_marker_run):
    built = make_marker_run()
    run_scale(built.run, SETTINGS)
    with pytest.raises(FileExistsError, match="--overwrite"):
        run_scale(built.run, SETTINGS)


def test_frames_without_the_marker_are_reported(make_marker_run):
    built = make_marker_run()
    for image in (built.run.root / "01_frames").glob("*.png"):
        cv2.imwrite(str(image), np.full((480, 640, 3), 128, dtype=np.uint8))
    with pytest.raises(ScaleError, match="only 0"):
        run_scale(built.run, SETTINGS)


def test_a_marker_that_looks_too_small_is_not_used(make_marker_run):
    built = make_marker_run()
    with pytest.raises(ScaleError, match="only 0"):
        run_scale(built.run, replace(SETTINGS, min_side_px=1000.0))


def test_a_run_without_a_depth_stage_is_reported(frames_run):
    with pytest.raises(DepthContractError, match="no depth stage"):
        run_scale(frames_run, SETTINGS)


def test_a_frame_size_that_disagrees_with_frames_json_is_reported(make_marker_run):
    built = make_marker_run()
    path = built.run.root / "01_frames" / "frames.json"
    document = json.loads(path.read_text())
    document["image_size"]["width"] = 641
    path.write_text(json.dumps(document))
    with pytest.raises(ScaleError, match="frames.json says"):
        run_scale(built.run, SETTINGS)


def test_nonsense_camera_poses_from_the_model_are_rejected(make_marker_run):
    built = make_marker_run(scramble_poses=True)
    with pytest.raises(ScaleError, match="disagree|cannot determine"):
        run_scale(built.run, SETTINGS)