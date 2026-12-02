"""Image losses in linear RGB, with visible local statistics for SSIM.

Unlike the zero-padded window in some rasterizer implementations, these windows
are valid: every reported center has a full observed neighborhood. Channels are
treated separately. This choice is part of the experiment, not an implementation
detail to change between ablations.
"""
import math

import torch
import torch.nn.functional as F


def effective_window(image, window_size=7):
    if isinstance(window_size, bool) or int(window_size) != window_size or window_size < 1 or window_size % 2 != 1:
        raise ValueError("window_size must be a positive odd integer")
    n = min(int(window_size), int(image.shape[0]), int(image.shape[1]))
    return n if n % 2 else n - 1


def _pair(prediction, target):
    if prediction.ndim != 3 or prediction.shape[-1] != 3 or min(prediction.shape[:2]) < 1:
        raise ValueError("images must be nonempty H by W by 3")
    target = torch.as_tensor(target, dtype=prediction.dtype, device=prediction.device)
    if target.shape != prediction.shape:
        raise ValueError("target and prediction shapes differ")
    if not bool(torch.isfinite(prediction).all() and torch.isfinite(target).all()):
        raise ValueError("images must be finite")
    return prediction, target


def ssim_statistics(prediction, target, window_size=7, sigma=1.5):
    """Return local means, population variances/covariance and SSIM as H'×W'×3."""
    prediction, target = _pair(prediction, target)
    if not math.isfinite(sigma) or sigma <= 0:
        raise ValueError("sigma must be positive")
    n = effective_window(prediction, window_size)
    x = torch.arange(n, dtype=prediction.dtype, device=prediction.device) - n // 2
    weights = torch.exp(-.5 * (x / sigma).square())
    weights = weights / weights.sum()
    kernel = (weights[:, None] * weights[None, :])[None, None].expand(3, 1, n, n)
    p, q = [v.permute(2, 0, 1)[None] for v in (prediction, target)]
    average = lambda value: F.conv2d(value, kernel, groups=3)
    mp, mq = average(p), average(q)
    vp, vq = average(p.square()) - mp.square(), average(q.square()) - mq.square()
    covariance = average(p * q) - mp * mq
    c1, c2 = .01 ** 2, .03 ** 2
    score = ((2 * mp * mq + c1) * (2 * covariance + c2)
             / ((mp.square() + mq.square() + c1) * (vp + vq + c2)))
    unbatch = lambda value: value[0].permute(1, 2, 0)
    return {"mean_prediction": unbatch(mp), "mean_target": unbatch(mq),
            "variance_prediction": unbatch(vp), "variance_target": unbatch(vq),
            "covariance": unbatch(covariance), "map": unbatch(score),
            "window_size": n, "weights": weights[:, None] * weights[None, :]}


def ssim_map(prediction, target, window_size=7, sigma=1.5):
    return ssim_statistics(prediction, target, window_size, sigma)["map"]


def image_loss(prediction, target, kind="mse", ssim_weight=.2, window_size=7, sigma=1.5):
    """Mean MSE/L1, 1-SSIM, or (1-w)*L1+w*(1-SSIM), all in linear RGB."""
    prediction, target = _pair(prediction, target)
    if kind not in ("mse", "l1", "ssim", "mixed"):
        raise ValueError("unknown image loss")
    if not math.isfinite(ssim_weight) or not 0 <= ssim_weight <= 1:
        raise ValueError("ssim_weight must lie in [0,1]")
    residual = prediction - target
    if kind == "mse":
        return residual.square().mean()
    l1 = residual.abs().mean()
    if kind == "l1":
        return l1
    structural = 1 - ssim_map(prediction, target, window_size, sigma).mean()
    return structural if kind == "ssim" else (1 - ssim_weight) * l1 + ssim_weight * structural
