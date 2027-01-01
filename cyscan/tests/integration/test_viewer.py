import json
import threading
import urllib.error
import urllib.request

import pytest

from cyscan import cli
from cyscan.stages.export_viewer import build_viewer, make_server
from cyscan.stages.geometry.fusion import GeometryError


@pytest.fixture
def meshed_run(frames_run):
    def build(status="scale-calibrated", warnings=()):
        (frames_run.stage_dir("07_exports") / "model.glb").write_bytes(b"glTF stand-in")
        (frames_run.stage_dir("05_mesh") / "mesh.json").write_text(json.dumps({
            "schema_version": 1, "scale_status": status, "created_utc": "2027-01-01T10:20:30+00:00", "frames": 4,
            "mesh": {"extent_m": [0.3, 0.2, 0.4], "triangles": 1234, "watertight": False},
            "warnings": list(warnings)}))
        return frames_run
    return build


def test_the_page_shows_size_photos_and_offers_ar(meshed_run):
    index = build_viewer(meshed_run())
    page = index.read_text()
    assert "30.0 x 20.0 x 40.0 cm" in page and 'ar-scale="fixed"' in page and "No problems were found" in page
    assert {p.name for p in index.parent.iterdir()} == {
        "index.html", "model.glb", "model-viewer.min.js", "model-viewer.LICENSE",
        "photo_1.jpg", "photo_2.jpg", "photo_3.jpg", "photo_4.jpg"}


def test_a_model_without_a_verified_scale_claims_no_size_and_no_ar(meshed_run):
    page = build_viewer(meshed_run("unscaled")).read_text()
    assert "30.0 x" not in page and "ar-scale" not in page and "no verified scale" in page


def test_warnings_are_shown_as_text_not_as_html(meshed_run):
    page = build_viewer(meshed_run(warnings=["<script>bad</script>"])).read_text()
    assert "&lt;script&gt;bad" in page and "<script>bad" not in page


def test_a_run_without_a_mesh_is_reported(frames_run, capsys):
    with pytest.raises(GeometryError, match="cyscan mesh"):
        build_viewer(frames_run)
    assert cli.main(["view", frames_run.run_id]) == 1
    assert "cyscan mesh" in capsys.readouterr().err


def test_the_server_shows_only_the_viewer_folder(meshed_run):
    run = meshed_run()
    assert (run.root / "run.json").is_file()  # two folders above the viewer
    server = make_server(build_viewer(run).parent, port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        base = f"http://127.0.0.1:{server.server_port}"
        assert urllib.request.urlopen(f"{base}/model.glb", timeout=5).read() == b"glTF stand-in"
        with pytest.raises(urllib.error.HTTPError):
            urllib.request.urlopen(f"{base}/../../run.json", timeout=5)
    finally:
        server.shutdown()
        server.server_close()


@pytest.mark.parametrize("failing, expected", [
    (None, ["preprocess", "depth", "masks", "scale", "mesh", "view"]),
    ("scale", ["preprocess", "depth", "masks", "scale"]),
])
def test_run_does_every_stage_in_order_and_stops_at_a_failure(monkeypatch, capsys, failing, expected):
    called = []
    for name in ("preprocess", "depth", "masks", "scale", "mesh", "view"):
        def command(args, name=name):
            called.append(name)
            if name == "preprocess":
                args.run = "the-run"
            assert args.run == "the-run"
            return int(name == failing)
        monkeypatch.setattr(cli, f"{name}_command", command)
    assert cli.main(["run", "clip.mp4"]) == int(failing is not None)
    assert called == expected
