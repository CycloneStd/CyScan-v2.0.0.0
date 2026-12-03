import cv2
import numpy as np
import pytest

from cyscan.stages.preprocess.frame_quality import (
    analyze_frames, sharpness, thumbnail, thumbnail_difference,
)
from cyscan.stages.preprocess.frame_reader import Frame

RNG = np.random.default_rng(0)
TEXTURED = RNG.integers(0, 256, (480, 640, 3), dtype=np.uint8)


def blurred(image, sigma):
    return cv2.GaussianBlur(image, (0, 0), sigma)


def flat(value, shape=(480, 640, 3)):
    return np.full(shape, value, dtype=np.uint8)


def test_sharp_image_scores_far_higher_than_a_blurred_copy():
    assert sharpness(TEXTURED) > 10 * sharpness(blurred(TEXTURED, 3))


def test_stronger_blur_scores_lower():
    scores = [sharpness(blurred(TEXTURED, sigma)) for sigma in (1, 3, 6)]
    assert scores[0] > scores[1] > scores[2]


def test_flat_image_has_zero_sharpness():
    assert sharpness(flat(128)) == 0.0


def test_sharpness_does_not_depend_on_resolution():
    big = RNG.integers(0, 256, (960, 1280, 3), dtype=np.uint8)
    small = cv2.resize(big, (640, 480), interpolation=cv2.INTER_AREA)
    assert sharpness(big) == pytest.approx(sharpness(small), rel=0.05)


def test_sharpness_rejects_wrong_input():
    with pytest.raises(ValueError):
        sharpness(np.zeros((480, 640), dtype=np.uint8))
    with pytest.raises(ValueError):
        sharpness(np.zeros((480, 640, 3), dtype=np.float32))


def test_thumbnail_keeps_the_aspect_ratio():
    assert thumbnail(flat(0, (480, 640, 3))).shape == (48, 64)
    assert thumbnail(flat(0, (720, 1280, 3))).shape == (36, 64)


def test_identical_images_have_zero_difference():
    assert thumbnail_difference(thumbnail(TEXTURED), thumbnail(TEXTURED)) == 0.0


def test_black_versus_white_is_one():
    assert thumbnail_difference(thumbnail(flat(0)), thumbnail(flat(255))) == 1.0


def test_difference_grows_with_the_size_of_the_change():
    base = flat(0)
    small_change, big_change = flat(0), flat(0)
    small_change[:48] = 255
    big_change[:240] = 255
    small = thumbnail_difference(thumbnail(base), thumbnail(small_change))
    big = thumbnail_difference(thumbnail(base), thumbnail(big_change))
    assert small == pytest.approx(0.1, abs=0.01)
    assert big == pytest.approx(0.5, abs=0.01)


def test_difference_is_symmetric():
    other = RNG.integers(0, 256, (480, 640, 3), dtype=np.uint8)
    a, b = thumbnail(TEXTURED), thumbnail(other)
    assert thumbnail_difference(a, b) == thumbnail_difference(b, a)


def test_difference_rejects_different_sizes():
    with pytest.raises(ValueError, match="same size"):
        thumbnail_difference(thumbnail(flat(0, (480, 640, 3))), thumbnail(flat(0, (360, 640, 3))))


def test_analyze_frames_scores_the_change_between_neighbours():
    frames = [Frame(i, i / 30, image) for i, image in enumerate([flat(0), flat(0), flat(255)])]
    scores = list(analyze_frames(frames))
    assert scores[0].diff_from_previous is None
    assert scores[1].diff_from_previous == 0.0
    assert scores[2].diff_from_previous == 1.0


def test_analyze_frames_keeps_index_and_timestamp():
    frames = [Frame(5, 0.5, TEXTURED), Frame(6, 0.6, TEXTURED)]
    scores = list(analyze_frames(frames))
    assert [(s.index, s.timestamp_s) for s in scores] == [(5, 0.5), (6, 0.6)]


def test_analyze_frames_rejects_frames_that_change_size():
    frames = [Frame(0, 0.0, flat(0, (480, 640, 3))), Frame(1, 0.1, flat(0, (360, 640, 3)))]
    with pytest.raises(ValueError, match="same size"):
        list(analyze_frames(frames))
