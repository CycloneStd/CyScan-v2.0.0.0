import cv2
import numpy as np
import pytest

from cyscan.config import PreprocessConfig
from cyscan.stages.preprocess.frame_quality import thumbnail
from cyscan.stages.preprocess.frame_reader import Frame
from cyscan.stages.preprocess.frame_selection import (
    Measurements, SelectionError, choose_frames, measure_frames,
)


def cfg(**changes):
    values = dict(image_format="png", blur_ratio=0.5, min_change=0.1, min_selected_frames=2)
    values.update(changes)
    return PreprocessConfig(**values)


def flat(value, shape=(480, 640, 3)):
    return np.full(shape, value, dtype=np.uint8)


def measurements(grey_values, sharpness=None):
    sharpness = [100.0] * len(grey_values) if sharpness is None else list(sharpness)
    return Measurements(
        timestamps=[i / 30 for i in range(len(grey_values))],
        sharpness=sharpness,
        thumbnails=[thumbnail(flat(v)) for v in grey_values],
    )


def test_frames_that_all_differ_are_all_kept():
    result = choose_frames(measurements([0, 60, 120, 180, 240]), cfg())
    assert result.selected == [0, 1, 2, 3, 4]
    assert result.blurry == [] and result.redundant == []


def test_near_duplicates_are_dropped():
    result = choose_frames(measurements([0, 0, 0, 100, 100, 200]), cfg())
    assert result.selected == [0, 3, 5]
    assert result.redundant == [1, 2, 4]


def test_slow_drift_is_measured_against_the_last_kept_frame():
    result = choose_frames(measurements([0, 10, 20, 30, 40]), cfg())
    assert result.selected == [0, 3]
    assert result.redundant == [1, 2, 4]


def test_blurry_frames_are_dropped():
    result = choose_frames(measurements([0, 60, 120, 180, 240], [100, 100, 10, 100, 100]), cfg())
    assert result.blurry == [2]
    assert result.selected == [0, 1, 3, 4]


def test_a_blurry_first_frame_is_never_used_as_the_reference():
    result = choose_frames(measurements([0, 60, 120, 180], [5, 100, 100, 100]), cfg())
    assert result.blurry == [0]
    assert result.selected[0] == 1
    assert result.changes[0] is None


def test_every_frame_is_in_exactly_one_group():
    result = choose_frames(measurements([0, 0, 100, 100, 200, 200], [100, 100, 10, 100, 100, 100]), cfg())
    assert result.selected == [0, 3, 4] and result.blurry == [2] and result.redundant == [1, 5]
    everything = result.selected + result.blurry + result.redundant
    assert sorted(everything) == list(range(6))


def test_recorded_changes_match_the_real_difference():
    result = choose_frames(measurements([0, 100]), cfg())
    assert result.changes[0] is None
    assert result.changes[1] == pytest.approx(100 / 255)


def test_too_few_usable_frames_is_an_error_with_the_counts():
    with pytest.raises(SelectionError, match=r"Only 1 usable frame\(s\) out of 4"):
        choose_frames(measurements([50, 50, 50, 50]), cfg(min_selected_frames=3))


def test_no_frames_at_all_is_an_error():
    with pytest.raises(SelectionError, match="no frames"):
        choose_frames(Measurements([], [], []), cfg())


def test_a_featureless_video_does_not_crash_or_reject_everything_as_blurry():
    result = choose_frames(measurements([50, 50, 50], [0, 0, 0]), cfg(min_selected_frames=1))
    assert result.blurry == []
    assert result.selected == [0]


def test_blur_ratio_zero_turns_the_blur_filter_off():
    result = choose_frames(measurements([0, 60, 120], [100, 1, 100]), cfg(blur_ratio=0))
    assert result.blurry == []


def test_mismatched_measurement_lengths_are_rejected():
    bad = Measurements(timestamps=[0.0, 0.1], sharpness=[1.0], thumbnails=[thumbnail(flat(0))])
    with pytest.raises(ValueError, match="one timestamp"):
        choose_frames(bad, cfg())


def noisy(value, seed, blur_sigma=0):
    noise = np.random.default_rng(seed).normal(0, 40, (240, 320, 3))
    image = np.clip(value + noise, 0, 255).astype(np.uint8)
    return cv2.GaussianBlur(image, (0, 0), blur_sigma) if blur_sigma else image


def test_blurred_frames_among_sharp_ones_are_found_with_the_real_measurements():
    frames = [
        Frame(i, i / 30, noisy(30 + 40 * i, seed=i, blur_sigma=3 if i in (2, 4) else 0))
        for i in range(6)
    ]
    result = choose_frames(measure_frames(frames), cfg())
    assert result.blurry == [2, 4]
    assert result.selected == [0, 1, 3, 5]


def test_measure_frames_gives_one_set_of_numbers_per_frame():
    frames = [Frame(i, 0.5 + i, noisy(100, seed=i)) for i in range(3)]
    result = measure_frames(frames)
    assert result.timestamps == [0.5, 1.5, 2.5]
    assert len(result.sharpness) == len(result.thumbnails) == 3


def test_measure_frames_rejects_frames_out_of_order():
    frames = [Frame(0, 0.0, noisy(100, 0)), Frame(2, 0.2, noisy(100, 1))]
    with pytest.raises(ValueError, match="in order"):
        measure_frames(frames)
