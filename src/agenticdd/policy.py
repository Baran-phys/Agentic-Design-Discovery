"""CFM proposals, archive-conditioned denoising and one scored NFT update.

Model time zero is the data endpoint. A parent seeds the *initial law*, so its
conditional field uses the same parameters as the unconditional CFM field.
The host owns the fixed repair, verification, group labels and search budget.
"""

from __future__ import annotations

import base64
import copy
import hashlib
import io
import math
from collections import OrderedDict
from fractions import Fraction

import torch
from torch import nn

from agenticdd import discrete_policy
from agenticdd.flow.nft import nft_objective
from agenticdd.flow.optimizer import PersistentAdamW
from agenticdd.flow.path import conditional_path, sample_time


def _integer(x, name, maximum):
    if type(x) is not int or not 1 <= x <= maximum:
        raise ValueError(f"{name} must be an integer in [1, {maximum}]")
    return x


def _positive(x, name, *, allow_zero=False):
    if type(x) not in (int, float) or not math.isfinite(x) or x < 0 or (not x and not allow_zero):
        raise ValueError(f"Invalid {name}")
    return float(x)


def _keys(settings, required, optional=()):
    if (
        not isinstance(settings, dict)
        or set(settings) - set(required) - set(optional)
        or set(required) - set(settings)
    ):
        raise ValueError(f"Expected {sorted(required)} and optional {sorted(optional)}")


def _matching(prior, target):
    """Reorder target columns into prior order by minimum squared displacement."""
    from scipy.optimize import linear_sum_assignment

    costs = (
        torch.cdist(
            prior.transpose(1, 2), target.transpose(1, 2), compute_mode="donot_use_mm_for_euclid_dist"
        )
        .square()
        .detach()
        .cpu()
        .numpy()
    )
    columns = [linear_sum_assignment(c)[1].tolist() for c in costs]
    order = torch.tensor(columns, device=target.device)[:, None].expand_as(target)
    return target.gather(2, order)


class _OrderedField(nn.Module):
    def __init__(self, shape, width, depth):
        super().__init__()
        size = math.prod(shape)
        layers = [nn.Linear(size + 1, width), nn.SiLU()]
        for _ in range(depth - 1):
            layers.extend((nn.Linear(width, width), nn.SiLU()))
        output = nn.Linear(width, size)
        nn.init.zeros_(output.weight)
        nn.init.zeros_(output.bias)
        self.layers = nn.Sequential(*layers, output)

    def forward(self, t, x):
        return self.layers(torch.cat((x.flatten(1), t[:, None]), dim=1)).reshape_as(x)


def _field(architecture, device, seed=0):
    # Initialization is the only use of PyTorch's global generator. All training
    # and sampling randomness is supplied explicitly, and fields use no dropout.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        if "categorical_sizes" in architecture:
            model = discrete_policy.CategoricalField(architecture)
        elif architecture["symmetry"] == "set":
            from agenticdd.models.set_transformer import FlowSetTransformer

            model = FlowSetTransformer(
                architecture["shape"][0],
                dim_hidden=architecture["width"],
                num_heads=architecture["heads"],
                num_isab=architecture["depth"],
                cond_dim_in=0,
                layer_dropout=0.0,
                attn_dropout=0.0,
                ff_dropout=0.0,
            )
        else:
            model = _OrderedField(architecture["shape"], architecture["width"], architecture["depth"])
    return model.to(device)


def _residual(fun, x):
    value = fun(x)
    if (
        not isinstance(value, torch.Tensor)
        or value.ndim != 1
        or not value.numel()
        or not torch.isfinite(value).all()
    ):
        raise ValueError("PCFM requires a finite nonempty vector of constraint residuals")
    return value


def _project(x, residual, *, anchor=None):
    value = _residual(residual, x)
    if (value == 0).all():
        return x
    jac = torch.func.jacrev(residual)(x).reshape(value.numel(), -1)
    # Inactive inequalities have zero derivative. Keep violated singular rows
    # in the residual diagnostic; a bounded projection cannot always fix them.
    active = jac.ne(0).any(dim=1)
    jac, value = jac[active], value[active]
    if not len(jac):
        return x
    delta = (anchor - x).flatten() if anchor is not None else torch.zeros_like(x.flatten())
    rhs = value + jac @ delta
    damping = 1e-10 if anchor is not None else 1e-6
    if jac.shape[0] <= jac.shape[1]:
        gram = jac @ jac.T
        gram.diagonal().add_(damping)
        step = jac.T @ torch.linalg.solve(gram, rhs)
    else:
        gram = jac.T @ jac
        gram.diagonal().add_(damping)
        step = torch.linalg.solve(gram, jac.T @ rhs)
    direction = (delta - step).reshape_as(x)
    candidate = x + direction
    before = _residual(residual, x).square().sum()
    # A full Newton step near a singular sign equation can increase the squared
    # residual by orders of magnitude. Keep the upstream step when it descends;
    # otherwise shorten it until the residual decreases or keep the finite input.
    for _ in range(24):
        trial = residual(candidate)
        if torch.isfinite(trial).all() and trial.square().sum() <= before:
            return candidate
        direction = 0.5 * direction
        candidate = x + direction
    return x


def _pcfm_step(x, initial, velocity, progress, dt, residual):
    # Repo root-mode Euler lookahead, original start, guided relaxed interpolation.
    endpoint = x + (1.0 - progress) * velocity
    projected = _project(endpoint, residual)
    following = progress + dt
    target = (1.0 - following) * initial + following * projected
    gamma = max(1.0 - following, 1e-3)
    point = target
    for _ in range(20):
        with torch.enable_grad():
            free = point.detach().requires_grad_()
            violation = _residual(residual, free + gamma * velocity)
            if torch.equal(point, target) and (violation == 0).all():
                break
            penalty = (free - target).square().sum() + violation.square().sum()
            (grad,) = torch.autograd.grad(penalty, free)
        step = 0.01
        for _ in range(24):
            trial = (free - step * grad).detach()
            val = residual(trial + gamma * velocity)
            trial_loss = (trial - target).square().sum() + val.square().sum()
            if torch.isfinite(trial_loss) and trial_loss <= penalty.detach():
                break
            step *= 0.5
        else:
            break
        point = trial
    return point


@torch.no_grad()
def integrate(initial, radius, velocity, sampler, steps, residual=None):
    """Integrate one (features,tokens) state from model time radius to zero."""
    steps = _integer(steps, "sampler steps", 4096)
    if sampler not in ("midpoint", "pcfm") or not 0 < _positive(radius, "radius") <= 1:
        raise ValueError("Expected midpoint or pcfm and an exploration radius in (0,1]")
    if sampler == "pcfm" and not callable(residual):
        raise ValueError("PCFM requires a registered differentiable residual")
    initial = initial.double()
    x = initial
    dt = 1.0 / steps
    # Normalized solver progress goes from 0 to 1 even when starting midway
    # along the native path. Its velocity is minus radius times model velocity.
    for i in range(steps):
        progress = i * dt
        model_time = radius * (1.0 - progress)
        v = -radius * velocity(model_time, x)
        if sampler == "midpoint":
            mid = x + (0.5 * dt) * v
            x = x - radius * dt * velocity(model_time - 0.5 * radius * dt, mid)
        else:
            x = _pcfm_step(x, initial, v, progress, dt, residual)
    if sampler == "pcfm":
        anchor = x.clone()
        for _ in range(64):
            error = _residual(residual, x).abs().max()
            if error <= 1e-8:
                break
            projected = _project(x, residual, anchor=anchor)
            if _residual(residual, projected).abs().max() >= error:
                projected = _project(x, residual)
            if torch.equal(projected, x):
                break
            x = projected
    if not torch.isfinite(x).all():
        raise FloatingPointError("Nonfinite numerical proposal")
    return x


def _pack(architecture, field, optimizer, phase):
    buffer = io.BytesIO()
    torch.save(
        {
            "version": discrete_policy.VERSION if "categorical_sizes" in architecture else FlowPolicy.version,
            "architecture": architecture,
            "weights": field.state_dict(),
            "optimizer": optimizer.state_dict(),
            "phase": phase,
        },
        buffer,
    )
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _tensor(values, task, device, dtype=torch.float32):
    out = torch.as_tensor(values, dtype=dtype, device=device)
    if tuple(out.shape) != tuple(task.shape) or not torch.isfinite(out).all():
        raise ValueError("A finite numerical object with the registered shape is required")
    return out


def _fit_architecture(task, settings):
    _keys(settings, ("updates", "batch_size", "width", "depth", "lr"), ("heads",))
    _integer(settings["batch_size"], "fit batch_size", 65536)
    _integer(settings["updates"], "fit updates", 10**7)
    if _positive(settings["lr"], "fit learning rate") > 1:
        raise ValueError("Learning rate must be at most one")
    width = _integer(settings["width"], "field width", 2048)
    depth = _integer(settings["depth"], "field depth", 24)
    if task.symmetry not in ("set", "ordered") or ("heads" in settings and task.symmetry != "set"):
        raise ValueError("Select set or ordered symmetry; heads applies only to set attention")
    shape = list(task.shape)
    if len(shape) != 2 or any(type(n) is not int or n < 1 for n in shape):
        raise ValueError("Policy states must have positive feature and token dimensions")
    arch = {"shape": shape, "symmetry": task.symmetry, "width": width, "depth": depth}
    sizes = discrete_policy.alphabet_sizes(task)
    if sizes is not None:
        arch.update(categorical_sizes=sizes, categorical_codec=getattr(task, "categorical_codec_version", task.version))
    if task.symmetry == "set":
        arch["heads"] = _integer(settings.get("heads", 8), "attention heads", 64)
    return arch


def _batch(values, task, device, dtype):
    # Task adapters supply one independent prior per seed. Transfer and check
    # the whole minibatch once, avoiding a GPU synchronization per occurrence.
    batch = torch.stack([torch.as_tensor(v, dtype=dtype) for v in values]).to(device)
    if tuple(batch.shape[1:]) != tuple(task.shape) or not torch.isfinite(batch).all():
        raise ValueError("Invalid batched policy inputs")
    return batch


class FlowPolicy:
    version = "conditional-cfm-nft-v1"
    # A fixed inference shape makes seedwise results independent of how callers
    # partition their midpoint draws (GEMM kernels can vary by batch size).
    _midpoint_batch = 16

    @classmethod
    def for_task(cls, task, device="cpu"):
        version = discrete_policy.VERSION if discrete_policy.alphabet_sizes(task) is not None else cls.version
        return cls(device, version=version)

    def bind_task(self, task):
        expected = discrete_policy.VERSION if discrete_policy.alphabet_sizes(task) is not None else FlowPolicy.version
        if self._bound_version is not None and self._bound_version != expected:
            raise ValueError("Pinned policy version is incompatible with the task representation")
        return self if self.version == expected else type(self)(self.device, version=expected)

    def __init__(self, device="cpu", *, version=None):
        if version is not None and version not in (FlowPolicy.version, discrete_policy.VERSION):
            raise ValueError("Unknown discovery policy version")
        self._bound_version = version
        if version is not None:
            self.version = version
        self.device = torch.device(device)
        if self.device.type not in ("cpu", "cuda"):
            raise ValueError("The registered PCFM double-precision solves require CPU or CUDA")
        if self.device.type == "cuda" and (
            not torch.cuda.is_available()
            or self.device.index is not None
            and self.device.index >= torch.cuda.device_count()
        ):
            raise ValueError("Requested CUDA device is unavailable")
        self._models = OrderedDict()
        self._last_source = None
        self._last_digest = None

    def _load_checkpoint(self, checkpoint):
        payload = torch.load(
            io.BytesIO(base64.b64decode(checkpoint, validate=True)), map_location="cpu", weights_only=True
        )
        expected = discrete_policy.VERSION if "categorical_sizes" in payload["architecture"] else FlowPolicy.version
        if payload["version"] != expected or self._bound_version not in (None, expected):
            raise ValueError("Incompatible discovery policy checkpoint")
        model = _field(payload["architecture"], self.device)
        model.load_state_dict(payload.pop("weights"), strict=True)
        model.eval().requires_grad_(False)
        return model, payload

    def _read(self, task, checkpoint):
        # A digest-keyed field cache retains only the last serialized checkpoint.
        # Adam moments stay on CPU until an actual parameter update needs them.
        if checkpoint is self._last_source:
            key = self._last_digest
        else:
            key = hashlib.sha256(checkpoint.encode("ascii")).digest()
            self._last_source, self._last_digest = checkpoint, key
        if key not in self._models:
            self._models[key] = self._load_checkpoint(checkpoint)
            if len(self._models) > 3:
                self._models.popitem(last=False)
        self._models.move_to_end(key)
        model, payload = self._models[key]
        arch = payload["architecture"]
        sizes = discrete_policy.alphabet_sizes(task)
        if (
            list(task.shape) != arch["shape"]
            or task.symmetry != arch["symmetry"]
            or sizes != arch.get("categorical_sizes")
            or (sizes is not None and arch["categorical_codec"] != getattr(task, "categorical_codec_version", task.version))
        ):
            raise ValueError("Checkpoint representation differs from this task")
        return model, payload

    def preflight(self, task, action, settings, *, previous=None, reference=None):
        """Check the numerical recipe and supplied checkpoints before budget reservation."""
        categorical = discrete_policy.alphabet_sizes(task) is not None
        if self._bound_version not in (None, discrete_policy.VERSION if categorical else FlowPolicy.version):
            raise ValueError("Policy version differs from the declared task representation")
        if action in ("fit", "refit"):
            arch = _fit_architecture(task, settings)
            if previous is not None and self._read(task, previous)[1]["architecture"] != arch:
                raise ValueError("The refit must retain the registered architecture")
        elif action == "capture":
            from agenticdd.contract import validate_action

            validate_action("capture", settings)
            if categorical != (settings["sampler"] == "categorical"):
                raise ValueError("A categorical task requires the categorical sampler and codec")
            if settings["sampler"] == "pcfm" and not callable(getattr(task, "constraints", None)):
                raise ValueError("PCFM requires a task residual")
            if previous is not None:
                self._read(task, previous)
        elif action in ("search", "update"):
            keys = ("lr", "nft_beta", "nft_reference_coefficient")
            if action == "search" and set(settings) != set(keys):
                from agenticdd.contract import validate_action

                validate_action("search", settings)
            else:
                _keys(settings, keys)
            if _positive(settings["lr"], "NFT learning rate") > 1:
                raise ValueError("Learning rate must be at most one")
            for k in ("nft_beta", "nft_reference_coefficient"):
                value = _positive(settings[k], k, allow_zero=k == "nft_reference_coefficient")
                finite32 = float(torch.tensor(value, dtype=torch.float32))
                if not math.isfinite(finite32) or (value and not finite32):
                    raise ValueError(f"{k} is outside the numerical range of the field")
            versions = [
                self._read(task, ck)[1]["architecture"] for ck in (previous, reference) if ck is not None
            ]
            if len(versions) == 2 and versions[0] != versions[1]:
                raise ValueError("NFT reference has a different field architecture")
        else:
            raise ValueError("Unknown numerical action")

    @staticmethod
    def _optimizer(model, lr, phase, previous=None):
        optimizer = PersistentAdamW(model.parameters(), lr=lr)
        if previous is not None and previous["phase"] == phase:
            optimizer.load_state_dict(copy.deepcopy(previous["optimizer"]))
        optimizer.set_phase(phase, lr)
        return optimizer

    def fit(self, task, objects, settings, seed, previous=None):
        self.preflight(task, "refit" if previous is not None else "fit", settings, previous=previous)
        arch = _fit_architecture(task, settings)
        batch, updates, lr = settings["batch_size"], settings["updates"], settings["lr"]
        data_rows = (task.encode(obj) for obj in objects)
        if "categorical_sizes" in arch:
            targets = discrete_policy.tokens(task, data_rows, self.device)
        else:
            targets = _batch(data_rows, task, self.device, torch.float32)
        if previous is None:
            model = _field(arch, self.device, seed)
            payload = None
        else:
            old, payload = self._read(task, previous)
            model = copy.deepcopy(old).requires_grad_(True)
        optimizer = self._optimizer(model, lr, "supervised", payload)
        rng = torch.Generator(device="cpu").manual_seed(seed)
        model.train()
        for _ in range(updates):
            if "categorical_sizes" in arch:
                loss = discrete_policy.fit_loss(task, model, targets, batch, rng)
            else:
                chosen = torch.randint(len(targets), (batch,), generator=rng).to(self.device)
                data = targets[chosen]
                seeds = torch.randint(0, 2**63 - 1, (batch,), generator=rng).tolist()
                prior = _batch((task.prior(k) for k in seeds), task, self.device, torch.float32)
                if task.symmetry == "set":
                    data = _matching(prior, data)
                time = sample_time(batch, "cpu", generator=rng).to(self.device)
                path = conditional_path(data, prior, time)
                loss = (model(time, path.x_t) - path.velocity).square().mean()
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite CFM loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        return _pack(arch, model, optimizer, "supervised")

    @torch.no_grad()
    def validation_loss(self, task, checkpoint, objects, seed):
        """Evaluate every held-out object on a common independent, replayable CFM path."""
        from agenticdd.training_validation import VALIDATION_BATCH

        model, payload = self._read(task, checkpoint)
        rng = torch.Generator(device="cpu").manual_seed(seed)
        if not objects:
            raise ValueError("Supervised validation needs at least one held-out row")
        total = 0.0
        for start in range(0, len(objects), VALIDATION_BATCH):
            rows = objects[start:start + VALIDATION_BATCH]
            n = len(rows)
            raw = (task.encode(obj) for obj in rows)
            seeds = torch.randint(0, 2**63 - 1, (n,), generator=rng).tolist()
            time = sample_time(n, "cpu", generator=rng).to(self.device)
            if "categorical_sizes" in payload["architecture"]:
                path = discrete_policy.get_path()
                clean = discrete_policy.tokens(task, raw, self.device)
                prior = path.draw_source(task, seeds, self.device)
                state = path.interpolate(clean, prior, time, rng)
                logits = model(time, state)
                loss = torch.nn.functional.cross_entropy(logits.transpose(1, 2), clean)
            else:
                clean = _batch(raw, task, self.device, torch.float32)
                prior = _batch((task.prior(s) for s in seeds), task, self.device, torch.float32)
                if task.symmetry == "set":
                    clean = _matching(prior, clean)
                path = conditional_path(clean, prior, time)
                loss = (model(time, path.x_t) - path.velocity).square().mean()
            total += float(loss)*n
        return total/len(objects)

    def sample(self, task, checkpoint, parent, radius, seed, sampler, steps, constraints, *, zero=False,
               corruption=None):
        return self.sample_many(
            task, checkpoint, parent, radius, [seed], sampler, steps, constraints, zero=zero,
            **({"corruption": corruption} if corruption is not None else {})
        )[0]

    @torch.no_grad()
    def sample_many(
        self, task, checkpoint, parent, radius, seeds, sampler, steps, constraints, *, zero=False,
        corruption=None
    ):
        """Return one raw action per seed, preserving occurrence order and shared parent."""
        field, payload = self._read(task, checkpoint)
        _integer(steps, "sampler steps", 4096)
        if not 0 < _positive(radius, "radius") <= 1 or (parent is None and radius != 1.0):
            raise ValueError("A partial-noise draw needs a radius in (0,1] and a parent")
        if payload["version"] == discrete_policy.VERSION:
            if sampler != "categorical":
                raise ValueError("A categorical checkpoint requires the categorical sampler")
            return discrete_policy.sample_many(task, field, parent, radius, list(seeds), steps, zero,
                                               self.device, self._midpoint_batch,
                                               **({"corruption": corruption} if corruption is not None else {}))
        if corruption is not None:
            raise ValueError("corruption requires a categorical sampler")
        if sampler not in ("midpoint", "pcfm"):
            raise ValueError("Expected midpoint or pcfm")
        seeds = list(seeds)
        result = []
        center = None if parent is None else _tensor(task.encode(parent), task, self.device, torch.float64)
        for start in range(0, len(seeds), self._midpoint_batch):
            chunk = seeds[start : start + self._midpoint_batch]
            initial = _batch((task.prior(s) for s in chunk), task, self.device, torch.float64)
            if center is not None:
                parents = center[None].expand_as(initial)
                if task.symmetry == "set":
                    initial = _matching(parents, initial)
                initial = torch.lerp(parents, initial, radius)
            if sampler == "midpoint":
                if not zero:
                    if len(chunk) < self._midpoint_batch:
                        padding = initial[-1:].expand(self._midpoint_batch - len(chunk), -1, -1)
                        initial = torch.cat((initial, padding))

                    def velocities(t, x):
                        times = torch.full((len(x),), t, dtype=torch.float32, device=self.device)
                        return field(times, x.float()).double()

                    initial = integrate(initial, radius, velocities, sampler, steps)[: len(chunk)]
                result.extend(initial.cpu().tolist())
            else:

                def velocity(t, pos):
                    if zero:
                        return torch.zeros_like(pos)
                    timer = torch.tensor([t], device=self.device, dtype=torch.float32)
                    return field(timer, pos.float()[None])[0].double()

                for point in initial:
                    end = integrate(
                        point, radius, velocity, sampler, steps, lambda x: task.constraints(x, constraints)
                    )
                    result.append(end.cpu().tolist())
        return result

    def update(self, task, checkpoint, reference, rows, settings, seed, *, zero_grad=False):
        self.preflight(task, "update", settings, previous=checkpoint, reference=reference)
        lr = settings["lr"]
        old, payload = self._read(task, checkpoint)
        base, ref_payload = self._read(task, reference)
        if ref_payload["architecture"] != payload["architecture"] or not rows:
            raise ValueError("NFT requires matching field architectures and a scored group")
        model = copy.deepcopy(old).requires_grad_(True).eval()
        optimizer = self._optimizer(model, lr, "reward", payload)
        if payload["version"] == discrete_policy.VERSION:
            loss = discrete_policy.update_loss(task, model, old, base, rows, settings, seed, self.device)
        else:
            loss = self._continuous_update_loss(task, model, old, base, rows, settings, seed)
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite NFT loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if zero_grad:
            return checkpoint  # preserve both weights and momentum, while exercising the same loss
        optimizer.step()
        return _pack(payload["architecture"], model, optimizer, "reward")

    def _continuous_update_loss(self, task, model, old, base, rows, settings, seed):
        observations = _batch((row["raw"] for row in rows), task, self.device, torch.float32)
        rng = torch.Generator(device="cpu").manual_seed(seed)
        fresh = torch.randint(0, 2**63 - 1, (len(rows),), generator=rng).tolist()
        noise = [task.prior(k) for k in fresh]
        if any(row["parent"] is None and row["radius"] != 1.0 for row in rows):
            raise ValueError("Partial NFT corruption requires an archive parent")
        parents = [
            task.encode(row["parent"]) if row["parent"] is not None else z for row, z in zip(rows, noise)
        ]
        centers = _batch(parents, task, self.device, torch.float32)
        priors = _batch(noise, task, self.device, torch.float32)
        if task.symmetry == "set":
            priors = _matching(centers, priors)
        # Corrupt each raw policy action with an independent sample from its
        # parent's partial-noise law, preserving that parent's token ordering.
        unit_time = sample_time(len(rows), "cpu", generator=rng).to(self.device)
        radii = torch.tensor([r["radius"] for r in rows], dtype=torch.float32, device=self.device)
        if not ((radii > 0) & (radii <= 1)).all():
            raise ValueError("NFT exploration radii must be in (0,1]")
        starts = torch.lerp(centers, priors, radii[:, None, None])
        model_time = radii * unit_time
        path = conditional_path(observations, starts, unit_time)
        with torch.no_grad():
            baseline = base(model_time, path.x_t)
            collection = old(model_time, path.x_t)
        labels = torch.tensor([r["label"] for r in rows], dtype=torch.float64, device=self.device)
        # Raw exact rewards remain in the host ledger. Only diagnostic moments
        # use bounded floating values; the NFT objective consumes the registered
        # labels verbatim. Form differences exactly before any float conversion.
        scores = [Fraction(r["reward"]) for r in rows]
        minimum, maximum = min(scores), max(scores)
        span = maximum - minimum or 1
        rewards = torch.tensor(
            [float((score - minimum) / span) for score in scores], dtype=torch.float64, device=self.device
        )
        config = {
            "nft_beta": settings["nft_beta"],
            "nft_reference_coefficient": settings["nft_reference_coefficient"],
            "nft_advantage_clip": 1.0,
        }
        loss, _ = nft_objective(
            model(model_time, path.x_t),
            collection,
            baseline,
            path.x_t,
            observations,
            model_time,
            rewards,
            config,
            soft_labels=labels,
        )
        return loss
