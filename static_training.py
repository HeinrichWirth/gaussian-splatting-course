"""Inspectable static Gaussian learning on CPU (and ordinary PyTorch devices).

The differentiable dense renderer has the same forward conventions as S06.
Sorting, clipping and tile membership are discrete decisions; derivatives are
local to a fixed decision. There is no hidden alpha cap or covariance floor.
Checkpoints contain numeric arrays, optimizer moments and density statistics.
"""
from copy import deepcopy
from dataclasses import asdict, dataclass, field
import math

import numpy as np
import torch
from torch import nn

from render_scene import validate_scene
from static_losses import image_loss, ssim_map


PARAMETER_NAMES = ("centers", "log_scales", "quaternions", "opacity_logits", "color_logits", "sh_coefficients")
DEFAULT_RATES = {"centers": .003, "log_scales": .01, "quaternions": .005,
                 "opacity_logits": .03, "color_logits": .03, "sh_coefficients": .01}
C0 = 1 / math.sqrt(4 * math.pi)


def quaternion_matrices(raw):
    norm = torch.linalg.vector_norm(raw, dim=-1, keepdim=True)
    if bool((norm == 0).any()):
        raise ValueError("a zero quaternion has no rotation")
    w, x, y, z = (raw / norm).unbind(-1)
    return torch.stack((1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y),
                        2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x),
                        2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)), -1).reshape(-1, 3, 3)


def sh_basis(direction, degree=3):
    """Graphdeco real SH order, polynomial form avoiding pole singularities."""
    if degree not in (0, 1, 2, 3):
        raise ValueError("degree must be 0,1,2,3")
    norm = torch.linalg.vector_norm(direction, dim=-1, keepdim=True)
    if bool((norm == 0).any()):
        raise ValueError("SH direction must be nonzero")
    x, y, z = (direction / norm).unbind(-1)
    values = [torch.ones_like(x) * C0]
    if degree >= 1:
        c = math.sqrt(3 / (4 * math.pi))
        values += [-c*y, c*z, -c*x]
    if degree >= 2:
        a, b, c = math.sqrt(15/(4*math.pi)), math.sqrt(5/(16*math.pi)), math.sqrt(15/(16*math.pi))
        values += [a*x*y, -a*y*z, b*(3*z*z-1), -a*x*z, c*(x*x-y*y)]
    if degree >= 3:
        a, b, c, d, e = (math.sqrt(35/(32*math.pi)), math.sqrt(105/(4*math.pi)),
                         math.sqrt(21/(32*math.pi)), math.sqrt(7/(16*math.pi)), math.sqrt(105/(16*math.pi)))
        values += [-a*y*(3*x*x-y*y), b*x*y*z, -c*y*(5*z*z-1), d*z*(5*z*z-3),
                   -c*x*(5*z*z-1), e*z*(x*x-y*y), -a*x*(x*x-3*y*y)]
    return torch.stack(values, -1)


class GaussianModel(nn.Module):
    """Raw independent variables; physical parameters are computed properties.

    Fixed colors use sigmoid. SH uses .5 + a linear basis sum, clipped to [0,1]
    at rendering, exactly as S07. Constant SH therefore has a different raw
    parametrization from fixed RGB; a comparison should state that explicitly.
    """
    @classmethod
    def from_scene(cls, scene, sh_degree=-1, dtype=torch.float64, device="cpu"):
        scene = validate_scene(scene)
        if sh_degree not in (-1, 0, 1, 2, 3):
            raise ValueError("sh_degree must be -1 or 0..3")
        result = cls()
        result.template = deepcopy(scene)
        result.ids = [s["id"] for s in scene["splats"]]
        result.sh_degree = sh_degree
        make = lambda a: torch.as_tensor(np.asarray(a), dtype=dtype, device=device)
        n = len(result.ids)
        result.centers = nn.Parameter(make([s["center"] for s in scene["splats"]]).reshape(n, 3))
        result.log_scales = nn.Parameter(make([s["scales"] for s in scene["splats"]]).reshape(n, 3).log())
        result.quaternions = nn.Parameter(make([s["rotation_wxyz"] for s in scene["splats"]]).reshape(n, 4))
        # Finite logits cannot represent the closed endpoints. Record the
        # explicit initialization epsilon instead of hiding a clamp in render.
        result.logit_epsilon = 1e-6
        result.opacity_logits = nn.Parameter(torch.logit(make([s["opacity"] for s in scene["splats"]]), eps=result.logit_epsilon))
        colors = make([s["color_linear"] for s in scene["splats"]]).reshape(n, 3)
        result.color_logits = nn.Parameter(torch.logit(colors, eps=result.logit_epsilon))
        coefficients = torch.zeros((n, 16, 3), dtype=dtype, device=device)
        coefficients[:, 0] = (colors - .5) / C0
        for i, s in enumerate(scene["splats"]):
            if "sh_coefficients" in s:
                c = make(s["sh_coefficients"])
                coefficients[i, :len(c)] = c
        result.sh_coefficients = nn.Parameter(coefficients)
        return result

    @property
    def count(self):
        return len(self.ids)

    @property
    def dtype(self):
        return self.centers.dtype

    @property
    def device(self):
        return self.centers.device

    def physical(self):
        return {"centers": self.centers, "scales": self.log_scales.exp(),
                "rotations": quaternion_matrices(self.quaternions),
                "opacity": self.opacity_logits.sigmoid(), "colors": self.color_logits.sigmoid()}

    def scene(self, camera=None, image_size_px=None):
        result = deepcopy(self.template)
        if camera is not None:
            result["camera"] = deepcopy(camera)
        if image_size_px is not None:
            result["image_size_px"] = list(image_size_px)
        with torch.no_grad():
            q = self.quaternions / torch.linalg.vector_norm(self.quaternions, dim=-1, keepdim=True)
            arrays = [v.detach().cpu().numpy() for v in
                      (self.centers, self.log_scales.exp(), q, self.opacity_logits.sigmoid(), self.color_logits.sigmoid())]
            result["splats"] = []
            for i, name in enumerate(self.ids):
                s = dict(id=name, center=arrays[0][i].tolist(), scales=arrays[1][i].tolist(),
                         rotation_wxyz=arrays[2][i].tolist(), opacity=float(arrays[3][i]), color_linear=arrays[4][i].tolist())
                if self.sh_degree >= 0:
                    s["sh_coefficients"] = self.sh_coefficients[i, :(self.sh_degree+1)**2].detach().cpu().tolist()
                result["splats"].append(s)
        return validate_scene(result)


@dataclass
class RenderResult:
    image: torch.Tensor
    screen_means: torch.Tensor
    visible: torch.Tensor
    depth: torch.Tensor
    radii: torch.Tensor
    covariance: torch.Tensor
    work: dict


def _project(model, camera, image_size_px, filter_mode):
    a = lambda x: torch.as_tensor(x, dtype=model.dtype, device=model.device)
    w, center = a(camera["world_to_camera"]), a(camera["center"])
    k = a(camera["intrinsics"])
    if k.shape == (3, 3):
        k = k[[0, 1, 0, 1], [0, 1, 2, 2]]
    fx, fy, cx, cy = k.unbind()
    xyz = (model.centers-center) @ w.T
    depth = xyz[:, 2]
    valid = depth.detach() > camera.get("near", .05)
    # Discarded centers must not enter an ill-conditioned projection. Changing
    # only their denominator leaves large x/y in J and can make float32 JΣJᵀ
    # singular before the near-plane mask is applied to the drawing order.
    safe_xyz = torch.where(valid[:, None], xyz, a([0, 0, camera.get("near", .05)]))
    z = safe_xyz[:, 2]
    uv = torch.stack((fx*safe_xyz[:, 0]/z+cx, fy*safe_xyz[:, 1]/z+cy), -1)
    if uv.requires_grad:
        uv.retain_grad()
    zero = torch.zeros_like(z)
    j = torch.stack((fx/z, zero, -fx*safe_xyz[:, 0]/z.square(), zero, fy/z,
                     -fy*safe_xyz[:, 1]/z.square()), -1).reshape(-1, 2, 3)
    rotations = quaternion_matrices(model.quaternions)
    transform = (j @ w @ rotations) * model.log_scales.exp()[:, None, :]
    covariance = transform @ transform.transpose(-1, -2)
    # This identity is only a placeholder for excluded rows, not a covariance
    # floor for visible splats. Mask before det/inv so backward stays finite.
    identity = torch.eye(2, dtype=model.dtype, device=model.device)
    covariance = torch.where(valid[:, None, None], covariance, identity)
    amplitude = torch.ones_like(z)
    if filter_mode == "gaussian":
        original_det = torch.linalg.det(covariance)
        covariance = covariance + torch.eye(2, dtype=model.dtype, device=model.device)/12
        amplitude = torch.sqrt(original_det/torch.linalg.det(covariance))
    conic = torch.linalg.inv(covariance)
    if model.sh_degree < 0:
        colors = model.color_logits.sigmoid()
    else:
        # Clipped centers at the camera itself need no directional evaluation.
        direction = model.centers-center
        direction = torch.where(valid[:, None], direction, torch.ones_like(direction))
        basis = sh_basis(direction, model.sh_degree)
        colors = (.5 + (basis[:, :, None]*model.sh_coefficients[:, :basis.shape[1]]).sum(1)).clamp(0, 1)
    if model.device.type == "xpu":
        # A symmetric 2×2 matrix has an analytic largest eigenvalue. Avoid the
        # XPU eigvalsh CPU fallback for this detached visibility diagnostic.
        detached = covariance.detach()
        a, b, d = detached[:, 0, 0], detached[:, 0, 1], detached[:, 1, 1]
        maximum = (a+d+torch.sqrt((a-d).square()+4*b.square()))/2
        radii = 3*torch.sqrt(maximum)
    else:
        radii = 3*torch.sqrt(torch.linalg.eigvalsh(covariance).detach()[:, -1])
    width, height = image_size_px
    visible = valid & (uv.detach()[:, 0]+radii >= -.5) & (uv.detach()[:, 0]-radii <= width-.5)
    visible &= (uv.detach()[:, 1]+radii >= -.5) & (uv.detach()[:, 1]-radii <= height-.5)
    order = torch.argsort(depth.detach(), stable=True)
    if model.device.type == "xpu":
        # Some Intel drivers fail on advanced boolean indexing even for two
        # entries. index_select expresses the same gather on the device.
        selected = torch.nonzero(torch.index_select(valid, 0, order)).flatten()
        order = torch.index_select(order, 0, selected)
    else:
        order = order[valid[order]]
    return uv, covariance, conic, amplitude, colors, depth, radii, visible, order


def render(model, camera=None, image_size_px=None, filter_mode="point", backend="dense",
           tile_size=16, support_sigma=3., early_threshold=1e-4):
    """Render linear RGB. Dense is exact S06; tiled has explicit approximations.

    The tile path is readable PyTorch, not a fused CUDA rasterizer. It actually
    omits out-of-support tile pairs and stops pixel calculations below the
    remaining-transmittance threshold. Its CPU wall time may exceed dense time.
    """
    if filter_mode not in ("point", "gaussian") or backend not in ("dense", "tiled"):
        raise ValueError("unsupported filter or backend")
    if isinstance(tile_size, bool) or int(tile_size) != tile_size or tile_size < 1:
        raise ValueError("tile_size must be a positive integer")
    if support_sigma is not None and (not math.isfinite(support_sigma) or support_sigma <= 0):
        raise ValueError("support_sigma must be positive or None")
    if not math.isfinite(early_threshold) or not 0 <= early_threshold < 1:
        raise ValueError("early_threshold must lie in [0,1)")
    camera = model.template["camera"] if camera is None else camera
    size = model.template["image_size_px"] if image_size_px is None else image_size_px
    width, height = map(int, size)
    if width < 1 or height < 1 or list(size) != [width, height]:
        raise ValueError("image dimensions must be positive integers")
    bg = torch.as_tensor(model.template["background_linear"], dtype=model.dtype, device=model.device)
    yy, xx = torch.meshgrid(torch.arange(height, dtype=model.dtype, device=model.device),
                           torch.arange(width, dtype=model.dtype, device=model.device), indexing="ij")
    pixels = torch.stack((xx, yy), -1).reshape(-1, 2)
    uv, cov, inverse, amplitude, colors, depth, radii, visible, order = _project(model, camera, size, filter_mode)
    opacity = model.opacity_logits.sigmoid()*amplitude
    work = dict(backend=backend, splats=model.count, valid_splats=len(order),
                pixel_splat_pairs=0, composited_pairs=0, tiles=0, selected_tile_splat_pairs=0)
    if not len(order):
        image = bg.expand(height, width, 3) + model.centers.sum()*0
    elif backend == "dense":
        if model.device.type == "xpu":
            means = uv.index_select(0, order)
            inverse_ordered = inverse.index_select(0, order)
            opacity_ordered = opacity.index_select(0, order)
            colors_ordered = colors.index_select(0, order)
            delta = pixels[None]-means[:, None]
            distance = (delta*(delta @ inverse_ordered)).sum(-1).clamp_min(0)
            alpha = opacity_ordered[:, None]*torch.exp(-.5*distance)
        else:
            delta = pixels[None]-uv[order, None]
            distance = (delta*(delta @ inverse[order])).sum(-1).clamp_min(0)
            alpha = opacity[order, None]*torch.exp(-.5*distance)
        through = torch.cumprod(torch.cat((torch.ones_like(alpha[:1]), 1-alpha), 0), 0)
        if model.device.type == "xpu":
            image = ((through[:-1]*alpha).T @ colors_ordered + through[-1, :, None]*bg).reshape(height, width, 3)
        else:
            image = ((through[:-1]*alpha).T @ colors[order] + through[-1, :, None]*bg).reshape(height, width, 3)
        work["pixel_splat_pairs"] = work["composited_pairs"] = len(order)*width*height
    else:
        # Tile rectangles include only integer sample centers. Bounding extents
        # from diagonal covariance contain the entire chosen Mahalanobis shell.
        pieces, indices = [], []
        for top in range(0, height, tile_size):
            for left in range(0, width, tile_size):
                right, bottom = min(width, left+tile_size), min(height, top+tile_size)
                ids = (torch.arange(top, bottom, device=model.device)[:, None]*width
                       + torch.arange(left, right, device=model.device)[None]).reshape(-1)
                selected = order
                if support_sigma is not None:
                    if model.device.type == "xpu":
                        diagonal = torch.stack((cov.detach()[:, 0, 0], cov.detach()[:, 1, 1]), -1)
                        ext = support_sigma*torch.sqrt(diagonal)
                    else:
                        ext = support_sigma*torch.sqrt(cov.detach()[:, [0, 1], [0, 1]])
                    centers = uv.detach()
                    hit = ((centers[:, 0]+ext[:, 0] >= left) & (centers[:, 0]-ext[:, 0] <= right-1)
                           & (centers[:, 1]+ext[:, 1] >= top) & (centers[:, 1]-ext[:, 1] <= bottom-1))
                    if model.device.type == "xpu":
                        tile_rows = torch.nonzero(torch.index_select(hit, 0, order)).flatten()
                        selected = torch.index_select(order, 0, tile_rows)
                    else:
                        selected = order[hit[order]]
                total = torch.zeros((len(ids), 3), dtype=model.dtype, device=model.device)
                transmittance = torch.ones(len(ids), dtype=model.dtype, device=model.device)
                for i in selected:
                    if model.device.type == "xpu":
                        # The readable tile loop already synchronizes on active
                        # pixel counts; the scalar row is not a hidden GPU kernel.
                        i = int(i)
                    active = torch.nonzero(transmittance.detach() >= early_threshold).flatten()
                    if not len(active):
                        break
                    if model.device.type == "xpu":
                        pixel_rows = torch.index_select(ids, 0, active)
                        delta = torch.index_select(pixels, 0, pixel_rows)-uv[i]
                    else:
                        delta = pixels[ids[active]]-uv[i]
                    q = (delta*(delta @ inverse[i])).sum(-1).clamp_min(0)
                    alpha = opacity[i]*torch.exp(-.5*q)
                    work["pixel_splat_pairs"] += len(active)
                    if support_sigma is not None:
                        alpha = alpha*(q.detach() <= support_sigma**2)
                    if model.device.type == "xpu":
                        active_transmittance = torch.index_select(transmittance, 0, active)
                        contribution = active_transmittance*alpha
                    else:
                        contribution = transmittance[active]*alpha
                    total = total.index_add(0, active, contribution[:, None]*colors[i])
                    if model.device.type == "xpu":
                        transmittance = transmittance.index_copy(0, active, active_transmittance*(1-alpha))
                    else:
                        transmittance = transmittance.index_copy(0, active, transmittance[active]*(1-alpha))
                    work["composited_pairs"] += int((alpha.detach() != 0).sum())
                pieces.append(total+transmittance[:, None]*bg)
                indices.append(ids)
                work["tiles"] += 1
                work["selected_tile_splat_pairs"] += len(selected)
        image = torch.zeros((width*height, 3), dtype=model.dtype, device=model.device)
        image = image.index_copy(0, torch.cat(indices), torch.cat(pieces)).reshape(height, width, 3)
    # An empty/clipped view still has a valid background loss. Connect zero to
    # every active parameter so backward produces zero rather than failing or
    # skipping Adam's moment decay for a parameter absent from this view.
    if not len(order) or not image.requires_grad:
        zero = sum((p.sum()*0 for p in model.parameters() if p.requires_grad), 0.)
        image = image+zero
    return RenderResult(image, uv, visible, depth, radii, cov, work)


@dataclass
class TrainingConfig:
    train_groups: tuple = PARAMETER_NAMES
    rates: dict = field(default_factory=lambda: dict(DEFAULT_RATES))
    loss: str = "mse"
    ssim_weight: float = .2
    ssim_window: int = 7
    ssim_sigma: float = 1.5
    batch_size: int = 1
    beta1: float = .9
    beta2: float = .999
    adam_epsilon: float = 1e-8
    schedule_steps: int = 1000
    final_rate_factor: float = 1.
    filter_mode: str = "point"
    backend: str = "dense"
    tile_size: int = 16
    support_sigma: float | None = 3.
    early_threshold: float = 1e-4
    density_every: int = 0
    density_start: int = 100
    density_stop: int = 1000
    density_gradient: float = 2e-4
    density_split_scale: float = .05
    density_max_new: int = 16
    max_splats: int = 512
    prune_opacity: float = .005
    reset_opacity_every: int = 0
    reset_opacity_value: float = .1

    def validate(self):
        self.train_groups = tuple(self.train_groups)
        if not self.train_groups or len(set(self.train_groups)) != len(self.train_groups) or not set(self.train_groups) <= set(PARAMETER_NAMES):
            raise ValueError("train_groups must be distinct known parameter names")
        merged = dict(DEFAULT_RATES)
        if not set(self.rates) <= set(PARAMETER_NAMES):
            raise ValueError("unknown learning-rate group")
        merged.update(self.rates)
        if any(not math.isfinite(v) or v < 0 for v in merged.values()):
            raise ValueError("learning rates must be finite and nonnegative")
        self.rates = merged
        if self.loss not in ("mse", "l1", "ssim", "mixed") or not 0 <= self.ssim_weight <= 1:
            raise ValueError("invalid loss")
        for name in ("batch_size", "schedule_steps", "tile_size", "max_splats", "density_max_new"):
            value = getattr(self, name)
            if isinstance(value, bool) or int(value) != value or value < 1:
                raise ValueError(name + " must be a positive integer")
        for name in ("density_every", "density_start", "density_stop", "reset_opacity_every"):
            value = getattr(self, name)
            if isinstance(value, bool) or int(value) != value or value < 0:
                raise ValueError(name + " must be a nonnegative integer")
        if not 0 <= self.beta1 < 1 or not 0 <= self.beta2 < 1 or not math.isfinite(self.adam_epsilon) or self.adam_epsilon <= 0:
            raise ValueError("invalid Adam constants")
        if not math.isfinite(self.final_rate_factor) or self.final_rate_factor <= 0:
            raise ValueError("final_rate_factor must be positive")
        if not math.isfinite(self.density_gradient) or self.density_gradient < 0 or not math.isfinite(self.density_split_scale) or self.density_split_scale <= 0:
            raise ValueError("invalid density thresholds")
        if not 0 <= self.prune_opacity < 1 or not 0 < self.reset_opacity_value < 1:
            raise ValueError("invalid opacity settings")
        if self.filter_mode not in ("point", "gaussian") or self.backend not in ("dense", "tiled"):
            raise ValueError("invalid render settings")
        if self.ssim_window < 1 or self.ssim_window % 2 != 1 or not math.isfinite(self.ssim_sigma) or self.ssim_sigma <= 0:
            raise ValueError("invalid SSIM window")
        return self


class StaticTrainer:
    """Deterministic cyclic minibatches and explicit topology/Adam bookkeeping.

    The frame order is an input to the experiment. A checkpoint restores its
    update number; the caller supplies the identical ordered, fingerprinted data.
    New topology rows get zero moments but retain the group's Adam step counter,
    as in common tensor-based 3DGS optimizers. They do not get independent ages.
    """
    def __init__(self, model, config=None):
        self.model = model
        self.config = deepcopy(config or TrainingConfig()).validate()
        self.step_index = 0
        self.next_id = 0
        self.events = []
        self.optimizer = self._optimizer()
        self._clear_statistics()

    def _optimizer(self):
        groups = []
        for name, p in self.model.named_parameters():
            p.requires_grad_(name in self.config.train_groups)
            if p.requires_grad:
                groups.append(dict(params=[p], name=name, lr=self.config.rates[name]))
        return torch.optim.Adam(groups, betas=(self.config.beta1, self.config.beta2),
                                eps=self.config.adam_epsilon, foreach=False)

    def _clear_statistics(self):
        self.gradient_sum = torch.zeros(self.model.count, dtype=self.model.dtype, device=self.model.device)
        self.observation_count = torch.zeros_like(self.gradient_sum)
        self.max_radii = torch.zeros_like(self.gradient_sum)

    def _render(self, frame):
        c = self.config
        return render(self.model, frame.get("camera"), frame.get("image_size_px"), c.filter_mode,
                      c.backend, c.tile_size, c.support_sigma, c.early_threshold)

    def step(self, frames):
        frames = [f for f in frames if f.get("split", "train") == "train"]
        if not frames:
            raise ValueError("training requires at least one training frame")
        batch = [frames[(self.step_index*self.config.batch_size+j) % len(frames)]
                 for j in range(min(self.config.batch_size, len(frames)))]
        self.optimizer.zero_grad(set_to_none=True)
        factor = self.config.final_rate_factor ** min(1., self.step_index/self.config.schedule_steps)
        for group in self.optimizer.param_groups:
            group["lr"] = self.config.rates[group["name"]]*factor
        losses, mses, rendered = [], [], []
        # Backward per view avoids retaining several full image graphs. Dividing
        # before backward still gives the gradient of the mean minibatch loss.
        for frame in batch:
            result = self._render(frame)
            target = torch.as_tensor(frame["target_linear"], dtype=self.model.dtype, device=self.model.device)
            loss = image_loss(result.image, target, self.config.loss, self.config.ssim_weight,
                              self.config.ssim_window, self.config.ssim_sigma)
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError("nonfinite loss; inspect the last saved scene and step size")
            (loss/len(batch)).backward()
            losses.append(float(loss.detach()))
            mses.append(float((result.image.detach()-target).square().mean()))
            with torch.no_grad():
                if result.screen_means.grad is not None:
                    # Undo minibatch averaging for a per-view diagnostic; the
                    # image loss itself remains averaged over pixels/channels.
                    magnitude = torch.linalg.vector_norm(result.screen_means.grad, dim=1)*len(batch)
                    self.gradient_sum += torch.where(result.visible, magnitude, 0)
                    self.observation_count += result.visible
                self.max_radii = torch.maximum(self.max_radii, torch.where(result.visible, result.radii, 0))
            rendered.append(result.work)
        for name, p in self.model.named_parameters():
            if p.grad is not None and not bool(torch.isfinite(p.grad).all()):
                raise FloatingPointError("nonfinite gradient in " + name)
        gradient_norms = {name: float(torch.linalg.vector_norm(p.grad)) if p.grad is not None else 0.
                          for name, p in self.model.named_parameters()}
        self.optimizer.step()
        self.step_index += 1
        events = []
        c = self.config
        if c.density_every and c.density_start <= self.step_index <= c.density_stop and self.step_index % c.density_every == 0:
            events.append(self.densify())
        if c.reset_opacity_every and self.step_index % c.reset_opacity_every == 0:
            events.append(self.reset_opacity(c.reset_opacity_value))
        return dict(step=self.step_index, loss=float(np.mean(losses)), mse=float(np.mean(mses)),
                    frame_ids=[str(f.get("id", f.get("name", ""))) for f in batch],
                    splats=self.model.count, rates={g["name"]:g["lr"] for g in self.optimizer.param_groups},
                    gradient_norms=gradient_norms, work=rendered, events=events)

    def scene(self, camera=None, image_size_px=None):
        return self.model.scene(camera, image_size_px)

    def _fresh_id(self, parent, kind):
        while True:
            self.next_id += 1
            candidate = f"{parent}.{kind}{self.next_id}"
            if candidate not in self.model.ids:
                return candidate

    def topology(self, clone=(), split=(), prune=(), split_offset=.5, split_shrink=1.6):
        """Change rows and Adam states together; splits replace a parent by two.

        Cloning starts at the parent center. Splitting uses deterministic ±offset
        along its largest local axis, and divides all scales by split_shrink.
        Neither operation exactly preserves the rendered function. Subsequent
        optimization is required; the event records that discrete intervention.
        """
        n = self.model.count
        groups = [list(map(int, v)) for v in (clone, split, prune)]
        if any(len(v) != len(set(v)) or any(i < 0 or i >= n for i in v) for v in groups):
            raise ValueError("topology indices must be distinct valid row indices")
        clone, split, prune = groups
        if (set(clone)&set(split)) or (set(clone)&set(prune)) or (set(split)&set(prune)):
            raise ValueError("clone, split and prune sets must be disjoint")
        if not math.isfinite(split_offset) or split_offset < 0 or not math.isfinite(split_shrink) or split_shrink <= 1:
            raise ValueError("invalid split geometry")
        keep = [i for i in range(n) if i not in set(split+prune)]
        sources = keep + clone + [i for i in split for _ in range(2)]
        if len(sources) > self.config.max_splats:
            raise ValueError("topology exceeds max_splats")
        new_ids = ([self.model.ids[i] for i in keep]
                   + [self._fresh_id(self.model.ids[i], "c") for i in clone]
                   + [self._fresh_id(self.model.ids[i], "s") for i in split for _ in range(2)])
        source = torch.tensor(sources, dtype=torch.long, device=self.model.device)
        old_named = dict(self.model.named_parameters())
        old_states = {name: deepcopy(self.optimizer.state.get(p, {})) for name, p in old_named.items()}
        new_values = {name: p.detach()[source].clone() for name, p in old_named.items()}
        with torch.no_grad():
            rotations = quaternion_matrices(self.model.quaternions)
            scales = self.model.log_scales.exp()
            for j, parent in enumerate(split):
                axis = int(scales[parent].argmax())
                displacement = rotations[parent, :, axis]*scales[parent, axis]*split_offset
                start = len(keep)+len(clone)+2*j
                new_values["centers"][start] -= displacement
                new_values["centers"][start+1] += displacement
                new_values["log_scales"][start:start+2] -= math.log(split_shrink)
        old_groups = {g["name"]:g for g in self.optimizer.param_groups}
        for name, value in new_values.items():
            p = nn.Parameter(value, requires_grad=old_named[name].requires_grad)
            setattr(self.model, name, p)
            if name in old_groups:
                old_groups[name]["params"] = [p]
                state = old_states[name]
                for key in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
                    if key in state:
                        transferred = torch.zeros_like(p)
                        transferred[:len(keep)] = state[key][keep]
                        state[key] = transferred
                if state:
                    self.optimizer.state[p] = state
            self.optimizer.state.pop(old_named[name], None)
        self.model.ids = new_ids
        self._clear_statistics()
        event = dict(kind="topology", step=self.step_index, before=n, after=len(sources),
                     kept=keep, cloned=clone, split=split, pruned=prune,
                     source_rows=sources, new_rows=list(range(len(keep), len(sources))),
                     split_offset=split_offset, split_shrink=split_shrink,
                     new_moments="zero", adam_step="retained per parameter group")
        self.events.append(event)
        return deepcopy(event)

    def densify(self):
        c = self.config
        with torch.no_grad():
            opacity = self.model.opacity_logits.sigmoid()
            prune = torch.nonzero(opacity < c.prune_opacity).flatten().tolist()
            if len(prune) == self.model.count and self.model.count:
                prune.remove(int(opacity.argmax()))
            averages = self.gradient_sum/self.observation_count.clamp_min(1)
            eligible = [i for i in range(self.model.count) if i not in prune and self.observation_count[i] > 0
                        and averages[i] >= c.density_gradient]
            eligible.sort(key=lambda i: (-float(averages[i]), i))
            room = max(0, c.max_splats-(self.model.count-len(prune)))
            eligible = eligible[:min(c.density_max_new, room)]
            largest = self.model.log_scales.exp().amax(1)
            split = [i for i in eligible if largest[i] > c.density_split_scale]
            clone = [i for i in eligible if i not in split]
        event = self.topology(clone, split, prune)
        event["screen_gradient_threshold"] = c.density_gradient
        event["selected_mean_screen_gradients"] = [float(averages[i]) for i in eligible]
        self.events[-1] = deepcopy(event)
        return event

    def reset_opacity(self, maximum=.1):
        if not math.isfinite(maximum) or not 0 < maximum < 1:
            raise ValueError("opacity cap must lie strictly between zero and one")
        p = self.model.opacity_logits
        with torch.no_grad():
            selected = p.sigmoid() > maximum
            p[selected] = math.log(maximum/(1-maximum))
            state = self.optimizer.state.get(p, {})
            for key in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
                if key in state:
                    state[key][selected] = 0
        event = dict(kind="opacity_reset", step=self.step_index, maximum=maximum,
                     rows=torch.nonzero(selected).flatten().cpu().tolist(), moments="reset only changed rows")
        self.events.append(event)
        return deepcopy(event)

    def checkpoint(self):
        states = {}
        for name, p in self.model.named_parameters():
            s = self.optimizer.state.get(p, {})
            states[name] = {key:value.detach().cpu().tolist() if isinstance(value, torch.Tensor) else value
                            for key, value in s.items()}
        return dict(format="gs-course-static-checkpoint-v1", step=self.step_index,
                    dtype=str(self.model.dtype).split(".")[-1], config=asdict(self.config),
                    scene=self.model.scene(), ids=list(self.model.ids), sh_degree=self.model.sh_degree,
                    raw_parameters={n:p.detach().cpu().tolist() for n,p in self.model.named_parameters()},
                    optimizer=states, current_rates={g["name"]:g["lr"] for g in self.optimizer.param_groups},
                    gradient_sum=self.gradient_sum.detach().cpu().tolist(),
                    observation_count=self.observation_count.detach().cpu().tolist(),
                    max_radii=self.max_radii.detach().cpu().tolist(), next_id=self.next_id,
                    events=deepcopy(self.events))

    @classmethod
    def from_checkpoint(cls, checkpoint, device="cpu"):
        if checkpoint.get("format") != "gs-course-static-checkpoint-v1":
            raise ValueError("unknown checkpoint format")
        if checkpoint.get("dtype") not in ("float32", "float64"):
            raise ValueError("checkpoint dtype must be float32/float64")
        dtype = getattr(torch, checkpoint["dtype"])
        model = GaussianModel.from_scene(checkpoint["scene"], checkpoint["sh_degree"], dtype, device)
        if checkpoint["ids"] != model.ids:
            raise ValueError("checkpoint ids disagree with scene")
        with torch.no_grad():
            for name, p in model.named_parameters():
                value = torch.as_tensor(checkpoint["raw_parameters"][name], dtype=dtype, device=device).reshape(p.shape)
                if not bool(torch.isfinite(value).all()):
                    raise ValueError("nonfinite checkpoint parameter")
                p.copy_(value)
        result = cls(model, TrainingConfig(**checkpoint["config"]))
        result.step_index = int(checkpoint["step"])
        result.next_id = int(checkpoint["next_id"])
        if result.step_index < 0 or result.next_id < 0:
            raise ValueError("negative checkpoint counter")
        for group in result.optimizer.param_groups:
            name, p = group["name"], group["params"][0]
            state = {}
            for key, value in checkpoint["optimizer"][name].items():
                if key == "step":
                    state[key] = torch.tensor(value, dtype=torch.float32)
                elif key in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
                    state[key] = torch.as_tensor(value, dtype=dtype, device=device).reshape(p.shape)
                else:
                    raise ValueError("unexpected optimizer state")
            if state:
                result.optimizer.state[p] = state
            group["lr"] = checkpoint["current_rates"][name]
        for name in ("gradient_sum", "observation_count", "max_radii"):
            value = torch.as_tensor(checkpoint[name], dtype=dtype, device=device)
            if value.shape != (model.count,) or not bool(torch.isfinite(value).all()):
                raise ValueError("invalid density statistics")
            setattr(result, name, value)
        result.events = deepcopy(checkpoint["events"])
        return result


def gradient_check(model, frame, groups=None, epsilon=1e-5, filter_mode="point", backend="dense", **render_options):
    """Central differences at the largest analytic derivative in each raw family.

    The report includes its index and both values. A zero derivative is reported
    honestly (e.g. rotation of an isotropic splat), not silently called coverage.
    """
    if not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("epsilon must be positive")
    original_flags = {n:p.requires_grad for n,p in model.named_parameters()}
    try:
        for p in model.parameters():
            p.requires_grad_(True)
        model.zero_grad(set_to_none=True)
        target = torch.as_tensor(frame["target_linear"], dtype=model.dtype, device=model.device)
        evaluate = lambda: image_loss(render(model, frame.get("camera"), frame.get("image_size_px"),
                                              filter_mode, backend, **render_options).image, target)
        loss = evaluate()
        loss.backward()
        reports = []
        for name in (groups or PARAMETER_NAMES):
            p = getattr(model, name)
            if p.numel() == 0 or p.grad is None:
                reports.append(dict(group=name, active=False, index=None, analytic=0., numerical=0., absolute_error=0.))
                continue
            index = np.unravel_index(int(p.grad.abs().argmax()), p.shape)
            analytic = float(p.grad[index])
            original = float(p.detach()[index])
            with torch.no_grad():
                p[index] = original+epsilon
                plus = float(evaluate())
                p[index] = original-epsilon
                minus = float(evaluate())
                p[index] = original
            numerical = (plus-minus)/(2*epsilon)
            reports.append(dict(group=name, active=abs(analytic)>1e-12, index=list(map(int,index)),
                                analytic=analytic, numerical=numerical,
                                absolute_error=abs(analytic-numerical)))
        return reports
    finally:
        for name, p in model.named_parameters():
            p.requires_grad_(original_flags[name])
