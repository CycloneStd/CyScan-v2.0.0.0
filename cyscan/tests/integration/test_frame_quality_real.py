import numpy as np

from cyscan.stages.preprocess.frame_quality import analyze_frames
from cyscan.stages.preprocess.frame_reader import iter_frames
from cyscan.stages.preprocess.video_info import probe_video


def score(path):
    return list(analyze_frames(iter_frames(probe_video(path))))


def test_every_frame_of_a_real_video_is_scored(synthetic_video):
    scores = score(synthetic_video)
    assert [s.index for s in scores] == list(range(60))
    assert scores[0].diff_from_previous is None
    assert all(s.sharpness > 0 for s in scores)
    differences = [s.diff_from_previous for s in scores[1:]]
    assert all(0 <= d < 1 for d in differences)
    assert max(differences) > 0


def test_a_blurred_video_scores_lower_than_the_original(synthetic_video, blurry_video):
    sharp_mean = np.mean([s.sharpness for s in score(synthetic_video)])
    blurry_mean = np.mean([s.sharpness for s in score(blurry_video)])
    assert blurry_mean < 0.5 * sharp_mean


def test_repeated_frames_have_almost_no_difference(red_video):
    differences = [s.diff_from_previous for s in score(red_video)][1:]
    assert len(differences) >= 5
    assert max(differences) < 0.01
