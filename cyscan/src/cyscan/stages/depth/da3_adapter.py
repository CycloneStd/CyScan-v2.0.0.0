import contextlib
import importlib.util
import logging
import sys
import types
from importlib import metadata

import numpy as np

from cyscan.config import DepthConfig
from cyscan.stages.depth.contract import DepthPrediction
from cyscan.stages.depth.stage import DepthStageError, ModelInfo, Predict

logger = logging.getLogger(__name__)

KNOWN_CHECKPOINTS = {
    "da3-base": ("Apache-2.0", True, "relative"),
    "da3-small": ("Apache-2.0", True, "relative"),
    "da3-large": ("CC-BY-NC-4.0", False, "relative"),
    "da3-giant": ("CC-BY-NC-4.0", False, "relative"),
    "da3nested-giant-large": ("CC-BY-NC-4.0", False, "metric"),
}


# Depth Anything 3 imports these when it starts, but only its exporters and its alignment to poses supplied by the
# caller use them. CyScan uses neither, so they need not be installed (check evo's licence before ever adding it).
UNUSED_DA3_MODULES = {
    "evo": ("evo.core.trajectory", ("PosePath3D",)),
    "moviepy": ("moviepy.editor", ()),
    "pycolmap": ("pycolmap", ()),
}


def _placeholder_module(name: str, attributes) -> types.ModuleType:
    module = types.ModuleType(name)
    module.__path__ = []

    def unavailable(attribute):
        def fail(*args, **kwargs):
            raise DepthStageError(f"{name}.{attribute} is not installed: this part of Depth Anything 3 is not used by CyScan")
        return fail

    for attribute in attributes:
        setattr(module, attribute, unavailable(attribute))
    return module


def add_placeholders_for_unused_modules() -> list[str]:
    """Let Depth Anything 3 be imported without the packages above. Installed packages are left alone."""
    added = []
    for package, (dotted, attributes) in UNUSED_DA3_MODULES.items():
        if package in sys.modules or importlib.util.find_spec(package) is not None:
            continue
        parts = dotted.split(".")
        for i in range(1, len(parts) + 1):
            name = ".".join(parts[:i])
            sys.modules[name] = _placeholder_module(name, attributes if i == len(parts) else ())
            if i > 1:
                setattr(sys.modules[".".join(parts[:i - 1])], parts[i - 1], sys.modules[name])
        added.append(package)
    return added


@contextlib.contextmanager
def suitable_precision(torch, device: str):
    """Correct the number format Depth Anything 3 chooses, while the model runs.

    CPU: it always asks for half precision, which took nearly twice as long as float32 on a laptop (4 frames at
    252 px: 7.1 s against 4.0 s), so the request is ignored.
    GPU: it uses bfloat16 whenever PyTorch says it is supported, and PyTorch also says so for cards that only emulate
    it, such as the Tesla T4. There, 48 frames asked for 97 GiB of memory. Answering for real support only
    makes it take its own float16 path. Cards with real bfloat16 support are not affected.
    """
    if device == "cpu":
        owner, name, replacement = torch, "autocast", lambda *args, **kwargs: contextlib.nullcontext()
    else:
        really_supported = torch.cuda.is_bf16_supported(including_emulation=False)
        owner, name, replacement = torch.cuda, "is_bf16_supported", lambda *args, **kwargs: really_supported
    original = getattr(owner, name)
    setattr(owner, name, replacement)
    try:
        yield
    finally:
        setattr(owner, name, original)


def check_checkpoint(checkpoint: str, allow_noncommercial: bool) -> tuple[str, str]:
    """Return (license, scale) for a checkpoint, or raise if it is unknown or not commercially usable."""
    name = checkpoint.strip().split("/")[-1].lower()
    known = KNOWN_CHECKPOINTS.get(name)
    if known is None:
        raise DepthStageError(
            f"Unknown checkpoint '{checkpoint}'. Only checkpoints listed in da3_adapter.KNOWN_CHECKPOINTS "
            "are allowed, so that every model has a recorded license. Check its license, then add it."
        )
    license_name, commercial_ok, scale = known
    if not commercial_ok:
        if not allow_noncommercial:
            raise DepthStageError(
                f"{checkpoint} is licensed {license_name}, which does not allow commercial use. CyScan is a "
                "commercial product, so it is refused. For a research-only comparison, set "
                "depth.allow_noncommercial: true in a config override."
            )
        logger.warning("%s is %s: for research comparison only, never for the product pipeline",
                       checkpoint, license_name)
    return license_name, scale


def _as_numpy(value, what: str) -> np.ndarray:
    if value is None:
        raise DepthStageError(f"Depth Anything 3 returned no {what}")
    if hasattr(value, "detach"):  # a PyTorch tensor: move it to the CPU first
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=np.float32)


def to_depth_prediction(raw, meta: dict | None = None) -> DepthPrediction:
    """Turn what model.inference() returned into a DepthPrediction (the stage's own format)."""
    depth = _as_numpy(getattr(raw, "depth", None), "depth maps")
    confidence = _as_numpy(getattr(raw, "conf", None), "confidence maps")
    intrinsics = _as_numpy(getattr(raw, "intrinsics", None), "intrinsics")
    extrinsics = _as_numpy(getattr(raw, "extrinsics", None), "camera poses")

    # The DA3 documentation gives the pose shape as 3x4 in one place and 4x4 in another.
    # A 3x4 pose is extended to 4x4 here. Anything else is left for the contract check to reject.
    if extrinsics.ndim == 3 and extrinsics.shape[1:] == (3, 4):
        bottom = np.tile(np.array([[0, 0, 0, 1]], dtype=np.float32), (extrinsics.shape[0], 1, 1))
        extrinsics = np.concatenate([extrinsics, bottom], axis=1)

    meta = dict(meta or {})
    images = getattr(raw, "processed_images", None)
    if images is not None:
        meta["processed_image_shape"] = [int(x) for x in images.shape]
    return DepthPrediction(depth, confidence, extrinsics, intrinsics, meta)


def load_da3(settings: DepthConfig) -> tuple[Predict, ModelInfo]:
    """Load the model named in the settings. Returns the predict function and a record of the model."""
    license_name, scale = check_checkpoint(settings.checkpoint, settings.allow_noncommercial)
    try:
        import torch
        add_placeholders_for_unused_modules()
        from depth_anything_3.api import DepthAnything3
    except ImportError as error:
        raise DepthStageError(
            f"PyTorch and Depth Anything 3 must be installed to run the depth stage ({error}). "
            "They are installed separately, on the machine that runs the model."
        ) from error

    device = settings.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise DepthStageError("depth.device is 'cuda' but PyTorch cannot see a CUDA GPU")

    logger.info("Loading %s on %s", settings.checkpoint, device)
    try:
        model = DepthAnything3.from_pretrained(settings.checkpoint).to(device)
    except Exception as error:  # a download problem, missing weights, not enough memory, ...
        raise DepthStageError(f"Could not load {settings.checkpoint}: {type(error).__name__}: {error}") from error
    model.eval()

    def predict(paths) -> DepthPrediction:
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        with torch.no_grad(), suitable_precision(torch, device):
            raw = model.inference(
                image=[str(path) for path in paths],
                process_res=settings.process_res,
                ref_view_strategy=settings.ref_view_strategy,
            )
        meta = {"device": device}
        if device == "cuda":
            meta["peak_gpu_memory_bytes"] = int(torch.cuda.max_memory_allocated())
        return to_depth_prediction(raw, meta)

    try:
        da3_version = metadata.version("depth-anything-3")
    except metadata.PackageNotFoundError:
        da3_version = "unknown"
    gpu = f" ({torch.cuda.get_device_name(0)})" if device == "cuda" else ""
    info = ModelInfo(
        name=settings.checkpoint.split("/")[-1].lower(),
        checkpoint=settings.checkpoint,
        revision="unpinned: whatever the Hugging Face repository held when it was downloaded",
        license=license_name,
        scale=scale,
        device=device + gpu,
        settings={"process_res": settings.process_res, "ref_view_strategy": settings.ref_view_strategy},
        library_versions={"torch": torch.__version__, "cuda": str(torch.version.cuda),
                          "depth_anything_3": da3_version},
    )
    return predict, info