import json

import pytest

from cyscan.stages.preprocess.video_info import VideoError, parse_probe_output


def make_probe(**stream_changes):
    """A realistic ffprobe result for a 10 s, 1080p, 30 fps phone video."""
    stream = {
        "codec_type": "video", "codec_name": "h264", "width": 1920, "height": 1080,
        "r_frame_rate": "30/1", "avg_frame_rate": "30/1", "duration": "10.000000", "nb_frames": "300",
    }
    stream.update(stream_changes)
    return {"format": {"format_name": "mov,mp4,m4a,3gp,3g2,mj2", "duration": "10.000000"}, "streams": [stream]}


def test_basic_fields_are_read():
    info = parse_probe_output(make_probe(), "clip.mp4")
    assert (info.width, info.height) == (1920, 1080)
    assert info.codec == "h264"
    assert info.fps == 30.0
    assert info.duration_s == 10.0
    assert info.frame_count == 300 and info.frame_count_exact
    assert info.rotation_deg == 0
    assert info.display_size == (1920, 1080)


def test_fractional_frame_rate_is_parsed():
    info = parse_probe_output(make_probe(r_frame_rate="30000/1001", avg_frame_rate="30000/1001"), "clip.mp4")
    assert info.fps == pytest.approx(29.97, abs=0.01)


def test_zero_average_rate_falls_back_to_nominal_rate():
    info = parse_probe_output(make_probe(avg_frame_rate="0/0"), "clip.mp4")
    assert info.fps == 30.0


def test_missing_frame_count_is_estimated_and_flagged():
    info = parse_probe_output(make_probe(nb_frames="N/A"), "clip.mp4")
    assert info.frame_count == 300
    assert not info.frame_count_exact


def test_duration_falls_back_to_the_container_value():
    info = parse_probe_output(make_probe(duration="N/A"), "clip.mp4")
    assert info.duration_s == 10.0


def test_rotation_flag_in_side_data_is_read_and_swaps_display_size():
    stream = make_probe(side_data_list=[{"side_data_type": "Display Matrix", "rotation": -90}])
    info = parse_probe_output(stream, "clip.mp4")
    assert info.rotation_deg == 270
    assert (info.width, info.height) == (1920, 1080)  # stored size is unchanged
    assert info.display_size == (1080, 1920)


def test_old_style_rotate_tag_is_read():
    info = parse_probe_output(make_probe(tags={"rotate": "90"}), "clip.mp4")
    assert info.rotation_deg == 90


def test_cover_art_is_not_treated_as_video():
    with pytest.raises(VideoError, match="No video stream"):
        parse_probe_output(make_probe(disposition={"attached_pic": 1}), "song.mp4")


def test_file_with_only_audio_is_rejected():
    data = make_probe()
    data["streams"] = [{"codec_type": "audio", "codec_name": "aac"}]
    with pytest.raises(VideoError, match="No video stream"):
        parse_probe_output(data, "audio.mp4")


def test_zero_dimensions_are_rejected():
    with pytest.raises(VideoError, match="dimensions"):
        parse_probe_output(make_probe(width=0), "clip.mp4")


def test_unknown_frame_rate_is_rejected():
    with pytest.raises(VideoError, match="frame rate"):
        parse_probe_output(make_probe(r_frame_rate="0/0", avg_frame_rate="0/0"), "clip.mp4")


def test_unknown_duration_is_rejected():
    data = make_probe(duration="N/A")
    data["format"]["duration"] = "N/A"
    with pytest.raises(VideoError, match="duration"):
        parse_probe_output(data, "clip.mp4")


def test_info_can_be_saved_as_json():
    info = parse_probe_output(make_probe(), "clip.mp4")
    assert json.loads(json.dumps(info.to_dict()))["width"] == 1920