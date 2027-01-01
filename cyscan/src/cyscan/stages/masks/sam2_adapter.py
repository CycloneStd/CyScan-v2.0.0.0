"""Runs SAM 2 (through the transformers library) over the frames and follows the object from picture to picture."""

import logging

import cv2
import numpy as np

from cyscan.config import MasksConfig

logger = logging.getLogger(__name__)

KNOWN_CHECKPOINTS = {"sam2.1-hiera-tiny": "Apache-2.0", "sam2.1-hiera-small": "Apache-2.0"}


class MaskError(Exception):
    """Raised when the masks cannot be made or read."""


def load_sam2(settings: MasksConfig):
    """Returns (segment, info). segment(paths, prompts) gives one boolean mask per picture, in the same order."""
    name = settings.checkpoint.strip().split("/")[-1].lower()
    if name not in KNOWN_CHECKPOINTS:
        raise MaskError(f"Unknown checkpoint '{settings.checkpoint}': only {sorted(KNOWN_CHECKPOINTS)} have a checked license")
    try:
        import torch
        import transformers
        from transformers import Sam2VideoModel, Sam2VideoProcessor
    except ImportError as error:
        raise MaskError(f"PyTorch and transformers must be installed to make masks ({error})") from error

    device = settings.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise MaskError("masks.device is 'cuda' but PyTorch cannot see a CUDA GPU")
    dtype = torch.float16 if device == "cuda" else torch.float32
    logger.info("Loading %s on %s", settings.checkpoint, device)
    try:
        model = Sam2VideoModel.from_pretrained(settings.checkpoint, revision=settings.revision, dtype=dtype)
        processor = Sam2VideoProcessor.from_pretrained(settings.checkpoint, revision=settings.revision)
    except Exception as error:  # a download problem, missing files, ...
        raise MaskError(f"Could not load {settings.checkpoint}: {type(error).__name__}: {error}") from error
    model = model.to(device).eval()

    def segment(paths, prompts) -> list[np.ndarray]:
        frames = []
        for path in paths:
            image = cv2.imread(str(path))
            if image is None:
                raise MaskError(f"Cannot read the frame image {path}")
            shrink = min(1.0, 1024 / max(image.shape[:2]))  # the model works at 1024 pixels
            frames.append(cv2.cvtColor(cv2.resize(image, None, fx=shrink, fy=shrink, interpolation=cv2.INTER_AREA),
                                       cv2.COLOR_BGR2RGB))
        height, width = frames[0].shape[:2]
        masks = {}
        with torch.inference_mode():
            session = processor.init_video_session(video=frames, inference_device=device,
                                                   video_storage_device="cpu", dtype=dtype)
            for position, prompt in prompts.items():  # box and points are fractions of the picture's size
                left, top, right, bottom = prompt["box"]
                extra = {}
                if prompt["points"]:
                    points = [[x * width, y * height] for x, y in prompt["points"]]
                    extra = {"input_points": [[points]], "input_labels": [[[1] * len(points)]]}
                processor.add_inputs_to_inference_session(
                    inference_session=session, frame_idx=position, obj_ids=1,
                    input_boxes=[[[left * width, top * height, right * width, bottom * height]]], **extra)
                model(inference_session=session, frame_idx=position)
            for output in model.propagate_in_video_iterator(session, start_frame_idx=0):
                mask = processor.post_process_masks([output.pred_masks], original_sizes=[[height, width]], binarize=True)
                masks[output.frame_idx] = mask[0][0, 0].cpu().numpy().astype(bool)
        return [masks[i] for i in range(len(frames))]

    return segment, {"checkpoint": settings.checkpoint, "revision": settings.revision, "device": device,
                     "license": KNOWN_CHECKPOINTS[name], "transformers": transformers.__version__}
