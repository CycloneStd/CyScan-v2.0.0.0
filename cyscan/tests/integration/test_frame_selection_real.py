from cyscan.config import PreprocessConfig
from cyscan.stages.preprocess.frame_quality import thumbnail_difference
from cyscan.stages.preprocess.frame_reader import iter_frames
from cyscan.stages.preprocess.frame_selection import choose_frames, measure_frames
from cyscan.stages.preprocess.video_info import probe_video


CONFIG = PreprocessConfig(image_format="png", blur_ratio=0.5, min_change=0.015, min_selected_frames=2)


def measure(path):
    return measure_frames(iter_frames(probe_video(path)))


def test_a_video_of_identical_frames_keeps_only_one(red_video):
    m = measure(red_video)
    result = choose_frames(m, PreprocessConfig("png", 0.5, 0.02, 1))
    assert result.selected == [0]
    assert len(result.redundant) == len(m.sharpness) - 1


def test_a_moving_video_keeps_a_sensible_subset(synthetic_video):
    m = measure(synthetic_video)
    result = choose_frames(m, CONFIG)
    assert 1 < len(result.selected) < 60

    for earlier, later in zip(result.selected, result.selected[1:]):
        assert thumbnail_difference(m.thumbnails[earlier], m.thumbnails[later]) >= CONFIG.min_change

    for dropped in result.redundant:
        reference = max(kept for kept in result.selected if kept < dropped)
        assert thumbnail_difference(m.thumbnails[reference], m.thumbnails[dropped]) < CONFIG.min_change
