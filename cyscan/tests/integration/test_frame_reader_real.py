import numpy as np
import pytest

from cyscan.stages.preprocess.frame_reader import iter_frames
from cyscan.stages.preprocess.video_info import probe_video


def decode(path):
    return list(iter_frames(probe_video(path)))


def test_every_frame_is_decoded_with_the_expected_shape(synthetic_video):
    frames = decode(synthetic_video)
    assert len(frames) == 60
    assert [f.index for f in frames] == list(range(60))
    assert all(f.image.shape == (480, 640, 3) and f.image.dtype == np.uint8 for f in frames)


def test_timestamps_follow_the_frame_rate(synthetic_video):
    timestamps = [f.timestamp_s for f in decode(synthetic_video)]
    assert timestamps == pytest.approx([i / 30 for i in range(60)], abs=1e-4)


def test_frames_are_real_pictures_that_change_over_time(synthetic_video):
    frames = decode(synthetic_video)
    assert frames[0].image.max() > 0
    assert not np.array_equal(frames[0].image, frames[-1].image)


def test_rotated_video_comes_out_upright(rotated_video):
    frames = decode(rotated_video)
    assert len(frames) == 60
    assert frames[0].image.shape == (640, 480, 3)


def test_timestamps_come_from_the_file_not_from_frame_numbers(vfr_video):
    frames = decode(vfr_video)
    assert len(frames) == 20
    assert [f.timestamp_s for f in frames] == pytest.approx([i * 0.1 for i in range(20)], abs=1e-3)


def test_stopping_early_does_not_hang_or_fail(synthetic_video):
    frames = iter_frames(probe_video(synthetic_video))
    assert next(frames).index == 0
    assert next(frames).index == 1
    frames.close()


def test_colour_order_is_bgr(red_video):
    image = decode(red_video)[0].image
    blue, green, red = image.reshape(-1, 3).mean(axis=0)
    assert red > 240
    assert green < 15 and blue < 15
