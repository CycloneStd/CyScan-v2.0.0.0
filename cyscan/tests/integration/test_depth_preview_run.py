import cv2
import pytest

from cyscan.stages.depth.preview import (
    HEADER_HEIGHT,
    main,
    make_preview,
)


def test_preview_writes_expected_files(depth_run, tmp_path):
    result = make_preview(
        depth_run.root,
        tmp_path / "view",
        max_frames=3,
    )
    assert result["previews"] == [
        "preview_000000.png",
        "preview_000015.png",
        "preview_000031.png",
    ]
    assert sorted(
        path.name
        for path in (tmp_path / "view").iterdir()
    ) == sorted(
        result["previews"] + ["camera_path.png"]
    )
    assert result["frames_in_stage"] == 4


def test_more_frames_than_exist_gives_every_frame(
    depth_run,
    tmp_path,
):
    result = make_preview(
        depth_run.root,
        tmp_path / "view",
        max_frames=50,
    )
    assert len(result["previews"]) == 4


def test_each_preview_is_named_after_its_frame(
    depth_run,
    tmp_path,
):
    out = tmp_path / "view"
    make_preview(
        depth_run.root,
        out,
        max_frames=50,
    )
    for index in (0, 7, 15, 31):
        panel = cv2.imread(
            str(out / f"preview_{index:06d}.png")
        )
        left = panel[
            HEADER_HEIGHT:,
            : panel.shape[1] // 3,
        ]
        assert left.mean() == pytest.approx(
            index * 8,
            abs=2,
        )


def test_main_writes_pictures_and_summary(
    depth_run,
    tmp_path,
    capsys,
):
    code = main([
        depth_run.run_id,
        "--out",
        str(tmp_path / "view"),
        "--max-frames",
        "2",
    ])
    out = capsys.readouterr().out
    assert code == 0
    assert (
        tmp_path / "view" / "camera_path.png"
    ).is_file()
    assert "fake-model" in out
    assert "camera_path.png" in out
    assert "Camera turned" in out


@pytest.mark.parametrize(
    "which, message",
    [
        ("unknown", "No run found"),
        ("no_depth", "no depth stage"),
    ],
)
def test_main_reports_without_traceback(
    frames_run,
    tmp_path,
    capsys,
    which,
    message,
):
    identifier = (
        "20990101-000000_abcdef"
        if which == "unknown"
        else frames_run.run_id
    )
    code = main([
        identifier,
        "--out",
        str(tmp_path / "view"),
    ])
    error = capsys.readouterr().err
    assert code == 1
    assert message in error
    assert "Traceback" not in error


def test_max_frames_must_be_positive(depth_run, tmp_path):
    with pytest.raises(ValueError, match="max_frames"):
        make_preview(
            depth_run.root,
            tmp_path / "view",
            max_frames=0,
        )
