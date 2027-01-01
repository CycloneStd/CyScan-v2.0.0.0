"""Builds a web page for a finished run: the 3D model to turn around, its quality report and some photos.

The page is a plain folder (07_exports/viewer) that works on any web server and needs no internet.
"""

import functools
import html
import json
import logging
import shutil
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from string import Template

import cv2
import numpy as np

from cyscan import paths
from cyscan.run import Run
from cyscan.stages.geometry.fusion import GeometryError
from cyscan.stages.geometry.mesh import EXPORT_DIR, MESH_JSON, MODEL_GLB
from cyscan.stages.geometry.mesh import SCHEMA_VERSION as MESH_SCHEMA_VERSION
from cyscan.stages.geometry.mesh import STAGE_DIR as MESH_DIR
from cyscan.stages.geometry.scale import SCALE_JSON
from cyscan.stages.geometry.scale import STAGE_DIR as SCALE_DIR
from cyscan.stages.masks.stage import MASKS_JSON
from cyscan.stages.masks.stage import STAGE_DIR as MASKS_DIR
from cyscan.stages.preprocess.stage import FRAMES_JSON
from cyscan.stages.preprocess.stage import STAGE_DIR as FRAMES_DIR
from cyscan.stages.splat.stage import SPLAT_JSON, WEB_SPLAT
from cyscan.stages.splat.stage import STAGE_DIR as SPLAT_DIR

logger = logging.getLogger(__name__)

VIEWER_DIR = "viewer"
LIBRARY = ("model-viewer.min.js", "model-viewer.LICENSE")
PHOTO_COUNT = 4
PHOTO_LONG_SIDE = 640


def _read(path: Path, hint: str) -> dict:
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        raise GeometryError(f"{path} is missing. {hint}") from None
    except json.JSONDecodeError as error:
        raise GeometryError(f"{path} is not valid JSON: {error}") from error


def _save_photos(run_root: Path, target: Path) -> list[str]:
    frames = _read(run_root / FRAMES_DIR / FRAMES_JSON, "Run 'cyscan preprocess' first.")["frames"]
    count = min(PHOTO_COUNT, len(frames))
    chosen = [frames[i * len(frames) // count] for i in range(count)]
    names = []
    for number, entry in enumerate(chosen, 1):
        image = cv2.imread(str(run_root / FRAMES_DIR / entry["file"]))
        if image is None:
            raise GeometryError(f"Cannot read the frame image {entry['file']}")
        shrink = min(1.0, PHOTO_LONG_SIDE / max(image.shape[:2]))
        small = cv2.resize(image, None, fx=shrink, fy=shrink, interpolation=cv2.INTER_AREA)
        name = f"photo_{number}.jpg"
        if not cv2.imwrite(str(target / name), small, [cv2.IMWRITE_JPEG_QUALITY, 85]):
            raise OSError(f"Could not write {target / name}")
        names.append(name)
    return names


def _splat_view(run_root: Path, splat: dict, web_file: Path) -> dict:
    """How to place the splat: upright, its middle at the origin, about one unit large, seen from the filmed side."""
    records = np.frombuffer(web_file.read_bytes(), dtype="<f4").reshape(-1, 8)[:, :3].astype(np.float64)
    up = None
    scale_file, masks_file = run_root / SCALE_DIR / SCALE_JSON, run_root / MASKS_DIR / MASKS_JSON
    if scale_file.is_file():
        matrix = np.asarray(_read(scale_file, "")["model_to_metric"], dtype=np.float64)
        up = matrix[2, :3]  # the marker's z axis, written in the depth stage's world
    elif masks_file.is_file():
        up = np.asarray(_read(masks_file, "").get("object", {}).get("up", [0, -1, 0]), dtype=np.float64)
    if up is None or not np.linalg.norm(up) > 0:
        raise GeometryError("It is unknown which way is up: run 'cyscan masks' or 'cyscan scale' first")
    up = up / np.linalg.norm(up)
    poses = np.array([frame["extrinsics"] for frame in splat["frames"]], dtype=np.float64)
    centres = -np.einsum("nji,nj->ni", poses[:, :3, :3], poses[:, :3, 3])
    low, high = np.percentile(records, [1, 99], axis=0)
    middle = (low + high) / 2
    forward = np.median(centres, axis=0) - middle
    forward = forward - (forward @ up) * up
    if np.linalg.norm(forward) < 1e-9:  # filmed evenly from all around
        forward = np.cross(up, [1.0, 0, 0] if abs(up[0]) < 0.9 else [0, 1.0, 0])
    forward /= np.linalg.norm(forward)
    rotation = np.stack([np.cross(up, forward), up, forward])  # x right, y up, z towards the viewer
    turned = (records - middle) @ rotation.T
    low, high = np.percentile(turned, [0.5, 99.5], axis=0)
    size = 1 / (high - low).max()
    matrix = np.eye(4)
    matrix[:3, :3] = size * rotation
    matrix[:3, 3] = -size * (rotation @ middle + (low + high) / 2)
    return {"matrix": np.round(matrix, 6).tolist(), "camera": [0.35, 0.75, 1.75]}


def build_viewer(run: Run) -> Path:
    """Create (or refresh) the viewer folder of a run and return the path of its index.html.

    Shows the mesh, the splat, or both, depending on which stages are finished.
    """
    mesh_file, splat_file = run.root / MESH_DIR / MESH_JSON, run.root / SPLAT_DIR / SPLAT_JSON
    web_splat, model = run.root / EXPORT_DIR / WEB_SPLAT, run.root / EXPORT_DIR / MODEL_GLB
    splat = _read(splat_file, "") if splat_file.is_file() else None
    if splat is not None and not web_splat.is_file():
        raise GeometryError(f"The splat stage of this run is incomplete; run 'cyscan splat {run.run_id} --overwrite'")
    document = None
    if splat is None or mesh_file.is_file():
        document = _read(mesh_file, "Run 'cyscan mesh' first.")
        if document.get("schema_version") != MESH_SCHEMA_VERSION or not model.is_file():
            raise GeometryError(f"The mesh stage of this run is incomplete; run 'cyscan mesh {run.run_id} --overwrite'")

    view = _splat_view(run.root, splat, web_splat) if splat else None
    target = run.stage_dir(EXPORT_DIR) / VIEWER_DIR
    target.mkdir(exist_ok=True)
    photos = _save_photos(run.root, target)
    scripts, views, facts, warnings = [], [], [], []
    calibrated = document is not None and document.get("scale_status") == "scale-calibrated"

    if splat and document:
        views.append('<div class="tabs"><button type="button" data-show="splat" aria-pressed="true">Realistic view</button>'
                     '<button type="button" data-show="model" aria-pressed="false">3D model</button></div>')
    if splat:
        shutil.copyfile(web_splat, target / WEB_SPLAT)
        shutil.copytree(paths.viewer_assets_dir() / "splat", target / "splat", dirs_exist_ok=True)
        scripts.append('<script type="importmap">{"imports": {"three": "./splat/three.module.min.js", '
                       '"three/addons/controls/OrbitControls.js": "./splat/OrbitControls.js", '
                       '"three/addons/postprocessing/Pass.js": "./splat/Pass.js"}}</script>\n'
                       '<script type="module" src="splat/viewer.js"></script>')
        views.append(f'<div id="splat" data-view="{html.escape(json.dumps(view))}"><p id="splat-status">Loading...</p>'
                     '<div class="bar"><button id="splat-reset" type="button">Reset view</button></div></div>')
    if document:
        shutil.copyfile(model, target / MODEL_GLB)
        for name in LIBRARY:
            shutil.copyfile(paths.viewer_assets_dir() / name, target / name)
        scripts.append('<script type="module" src="model-viewer.min.js"></script>')
        ar = 'ar ar-modes="webxr scene-viewer quick-look" ar-scale="fixed"' if calibrated else ""
        views.append('<model-viewer id="viewer" src="model.glb" alt="3D model of the scanned object" camera-controls '
                     f'touch-action="pan-y" shadow-intensity="0.6" interaction-prompt="none" {ar}{" hidden" if splat else ""}>'
                     '<div class="bar"><button id="reset" type="button">Reset view</button></div></model-viewer>')

    if calibrated:
        width, depth, height = (f"{100 * value:.1f}" for value in document["mesh"]["extent_m"])
        size = f"{width} x {depth} x {height} cm (width, depth, height; from the marker, not checked independently)"
    else:
        size = "Unknown: this model has no verified scale"
        warnings.append("The model has no verified scale, so it is not offered in AR.")
    facts += [("Size", size), ("Scale", document.get("scale_status", "unscaled") if document else "unscaled")]
    if document:
        mesh = document["mesh"]
        warnings = list(document["warnings"]) + warnings
        facts += [("Triangles", f"{mesh['triangles']:,}"),
                  ("Model file", f"{model.stat().st_size / 1e6:.1f} MB"),
                  ("Closed surface", "yes" if mesh["watertight"] else "no: parts that were not filmed are open")]
    if splat:
        facts += [("Splats", f"{splat['splats']:,}"), ("Splat file", f"{web_splat.stat().st_size / 1e6:.1f} MB")]
        unseen = splat["metrics"].get("psnr_unseen")
        if unseen:
            facts.append(("Match with unseen photos", f"{unseen[0]:.1f} dB on the whole object, {unseen[1]:.1f} dB inside its outline"))
    latest = document or splat
    facts += [("Frames used", str(document["frames"] if document else len(splat["frames"]))),
              ("Created", latest["created_utc"][:16].replace("T", " ") + " UTC")]
    page = Template((paths.viewer_assets_dir() / "index.template.html").read_text()).substitute(
        title=html.escape(run.run_id), scripts="\n".join(scripts), views="\n".join(views),
        facts="".join(f"<dt>{html.escape(k)}</dt><dd>{html.escape(v)}</dd>" for k, v in facts),
        warnings=('<ul class="warnings">' + "".join(f"<li>{html.escape(w)}</li>" for w in warnings) + "</ul>")
        if warnings else "<p>No problems were found.</p>",
        photos="".join(f'<img src="{name}" alt="Frame from the capture video" loading="lazy">' for name in photos),
    )
    index = target / "index.html"
    index.write_text(page)
    logger.info("Viewer written to %s", index)
    return index


def make_server(folder: Path, host: str = "127.0.0.1", port: int = 8000) -> ThreadingHTTPServer:
    """A small web server that shows only the viewer folder. The caller runs and closes it."""
    return ThreadingHTTPServer((host, port), functools.partial(SimpleHTTPRequestHandler, directory=str(folder)))
