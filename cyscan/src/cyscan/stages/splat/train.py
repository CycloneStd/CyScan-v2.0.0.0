"""Trains the Gaussian splats with gsplat. Needs an NVIDIA GPU; everything around it is in stage.py."""

import logging
import math
import time

import numpy as np

from cyscan.config import SplatConfig
from cyscan.stages.splat.files import SH_C0, Splats

logger = logging.getLogger(__name__)


class SplatError(Exception):
    """Raised when the splat cannot be made or read."""


def make_trainer(settings: SplatConfig):
    """Returns (train, info). Loading problems show up here, before any work is done."""
    try:
        import gsplat
        import torch
    except ImportError as error:
        raise SplatError(f"PyTorch and gsplat must be installed to make a splat ({error})") from error
    if not torch.cuda.is_available():
        raise SplatError("Making a splat needs an NVIDIA GPU, and PyTorch cannot see one on this computer")
    info = {"library": "gsplat", "version": gsplat.__version__, "license": "Apache-2.0",
            "gpu": torch.cuda.get_device_name(0)}
    return (lambda data: _train(data, settings)), info


def _gaussian_window(torch, device):
    line = torch.exp(-((torch.arange(11.0, device=device) - 5) ** 2) / 4.5)
    line = line / line.sum()
    return (line[:, None] * line[None])[None, None].repeat(3, 1, 1, 1)


def _ssim(functional, a, b, window):
    a, b = (x.permute(2, 0, 1)[None] for x in (a, b))
    blur = lambda x: functional.conv2d(x, window, padding=5, groups=3)  # noqa: E731
    mean_a, mean_b = blur(a), blur(b)
    var_a, var_b, cov = blur(a * a) - mean_a**2, blur(b * b) - mean_b**2, blur(a * b) - mean_a * mean_b
    return (((2 * mean_a * mean_b + 1e-4) * (2 * cov + 9e-4))
            / ((mean_a**2 + mean_b**2 + 1e-4) * (var_a + var_b + 9e-4))).mean()


def _train(data, settings: SplatConfig):
    import torch
    import torch.nn.functional as F
    from gsplat import DefaultStrategy, rasterization

    started, device = time.monotonic(), "cuda"
    torch.manual_seed(0)
    rng = np.random.default_rng(0)

    def tensor(array):
        return torch.tensor(np.asarray(array), dtype=torch.float32, device=device)

    count, height, width = data.masks.shape
    points = len(data.points)
    params = torch.nn.ParameterDict({
        "means": tensor(data.points),
        "scales": torch.log(tensor(data.point_sizes))[:, None].repeat(1, 3),
        "quats": tensor(rng.normal(size=(points, 4))),
        "opacities": torch.logit(torch.full((points,), 0.3, device=device)),
        "sh0": ((tensor(data.point_colors) - 0.5) / SH_C0)[:, None],
        "shN": torch.zeros(points, 15, 3, device=device),
    }).to(device)
    rates = {"means": 1.6e-4 * data.scene_size, "scales": 5e-3, "quats": 1e-3, "opacities": 5e-2,
             "sh0": 2.5e-3, "shN": 1.25e-4}
    optimizers = {k: torch.optim.Adam([{"params": params[k], "lr": rates[k], "name": k}], eps=1e-15) for k in params}
    strategy = DefaultStrategy(refine_start_iter=500, refine_stop_iter=int(settings.steps * 0.6),
                               reset_every=10**9, verbose=False)
    strategy.check_sanity(params, optimizers)
    state = strategy.initialize_state(scene_scale=data.scene_size)
    shifts = torch.zeros(count, 6, device=device, requires_grad=True)  # small corrections of the cameras
    camera_optimizer = torch.optim.Adam([shifts], lr=max(settings.camera_rate, 1e-12))
    intrinsics, extrinsics = tensor(data.intrinsics), tensor(data.extrinsics)
    images, masks = torch.tensor(data.images), torch.tensor(data.masks)
    window = _gaussian_window(torch, device)

    def camera(i):
        w, zero = shifts[i, :3], torch.zeros((), device=device)
        skew = torch.stack([torch.stack([zero, -w[2], w[1]]), torch.stack([w[2], zero, -w[0]]),
                            torch.stack([-w[1], w[0], zero])])
        top = torch.cat([torch.linalg.matrix_exp(skew), shifts[i, 3:, None] * data.scene_size], dim=1)
        return torch.cat([top, tensor([[0, 0, 0, 1]])]) @ extrinsics[i]

    def draw(i, background=None, degree=3, mode="RGB"):
        color, alpha, extra = rasterization(
            params["means"], F.normalize(params["quats"], dim=-1), torch.exp(params["scales"]),
            torch.sigmoid(params["opacities"]), torch.cat([params["sh0"], params["shN"]], 1),
            camera(i)[None], intrinsics[i][None], width, height, sh_degree=degree, packed=False,
            backgrounds=None if background is None else background[None], render_mode=mode)
        return color[0], alpha[0, ..., 0], extra

    def photo(i, background):
        mask = masks[i].to(device).float()
        return images[i].to(device).float() / 255 * mask[..., None] + background * (1 - mask[..., None]), mask

    held_out = [i for i in range(count) if settings.test_every and i % settings.test_every == settings.test_every // 2]
    training = [i for i in range(count) if i not in held_out]
    for step in range(settings.steps):
        i = training[int(rng.integers(len(training)))]
        background = torch.rand(3, device=device)  # a new colour each time: only the object can explain the picture
        target, mask = photo(i, background)
        color, alpha, extra = draw(i, background, min(3, step // 1000))
        strategy.step_pre_backward(params, optimizers, state, step, extra)
        loss = (0.8 * (color - target).abs().mean() + 0.2 * (1 - _ssim(F, color, target, window))
                + 0.1 * (alpha - mask).abs().mean())
        loss.backward()
        for optimizer in (*optimizers.values(), camera_optimizer):
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        optimizers["means"].param_groups[0]["lr"] = rates["means"] * 0.01 ** (step / settings.steps)
        camera_optimizer.param_groups[0]["lr"] = settings.camera_rate * 0.1 ** (step / settings.steps)
        strategy.step_post_backward(params, optimizers, state, step, extra, packed=False)
        if step % 1000 == 0:
            logger.info("Splat step %d of %d: loss %.4f, %d splats, %.0f s", step, settings.steps, loss.item(),
                        len(params["means"]), time.monotonic() - started)

    # The test cameras were never corrected. Fit only them, with the splat frozen, or the score would measure
    # the depth model's camera errors instead of the splat.
    if held_out and settings.camera_rate > 0:
        for param in params.values():
            param.requires_grad_(False)
        fit = torch.optim.Adam([shifts], lr=settings.camera_rate)
        for step in range(60 * len(held_out)):
            i, background = held_out[step % len(held_out)], torch.rand(3, device=device)
            (draw(i, background)[0] - photo(i, background)[0]).abs().mean().backward()
            fit.step()
            fit.zero_grad(set_to_none=True)

    def score(i):
        """PSNR on the object, on its inside only (3 pixels from its outline), and the two pictures."""
        white = torch.full((3,), 0.95, device=device)
        target, mask = photo(i, white)
        color = draw(i, white)[0].clamp(0, 1)
        inside = -F.max_pool2d(-mask[None, None], 7, 1, 3)[0, 0]
        error = (color - target) ** 2
        values = [-10 * math.log10(max(error[m > 0.5].mean().item(), 1e-10)) if (m > 0.5).any() else math.nan
                  for m in (mask, inside)]
        return values, [(x.cpu().numpy() * 255).astype(np.uint8) for x in (target, color)]

    def average(frames):
        values = np.array([score(i)[0] for i in frames], dtype=float).reshape(-1, 2)
        return [round(float(v), 2) for v in np.nanmean(values, axis=0)] if len(values) else None

    depths, pictures = {}, []
    with torch.no_grad():
        for i in training:
            depth, alpha, _ = draw(i, mode="ED")
            depths[i] = torch.where(alpha > 0.5, depth[..., 0], 0.0).cpu().numpy().astype(np.float32)
        shown = held_out or training
        for i in [shown[k] for k in np.unique(np.linspace(0, len(shown) - 1, 4).astype(int))]:
            pictures.append((i, *score(i)[1]))
        metrics = {"psnr_training": average(training[::6]), "psnr_unseen": average(held_out),
                   "psnr_order": ["whole object", "inside, 3 px from the outline"],
                   "mean_camera_shift": round(float(shifts[training, 3:].norm(dim=1).mean()), 5)}
        poses = np.stack([camera(i).cpu().numpy() for i in range(count)])
        out = {k: v.detach().cpu().numpy() for k, v in params.items()}
    return {"splats": Splats(out["means"], out["scales"], out["quats"], out["opacities"], out["sh0"][:, 0], out["shN"]),
            "extrinsics": poses, "depths": depths, "pictures": pictures, "metrics": metrics,
            "held_out": held_out, "seconds": round(time.monotonic() - started, 1),
            "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2)}
