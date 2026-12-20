"""Time-qualified EMA checkpoints and group-aware supervised validation."""

import math
import time
from collections import defaultdict

import torch
from torch.nn import functional as F

from agenticdd.flow.path import conditional_path, sample_time

from agenticdd import discrete_policy
from agenticdd.policy import _matching
from agenticdd.training_validation import VALIDATION_BATCH
from agenticdd.core import field


def active_floor(state, *, refit):
    if refit:
        return 0.0
    profile = state["profile"]
    return max(
        profile["fit_active_min_seconds"],
        state["contract"]["budget"]["wall_seconds"] * profile["fit_active_share_min"],
    )


def synchronized_now(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter()


def clustered_loss(losses, roots):
    """Row-weighted mean and intercept-only cluster-robust standard error."""
    if len(losses) != len(roots) or not losses:
        raise ValueError("Held-out losses and acquisition run identities must align")
    mean = math.fsum(losses) / len(losses)
    if not math.isfinite(mean):
        raise FloatingPointError("Nonfinite held-out loss")
    residuals = defaultdict(float)
    for value, root in zip(losses, roots):
        residuals[root] += value - mean
    count = len(residuals)
    if count < 2:
        raise ValueError(
            "Supervised validation requires at least two held-out acquisition runs"
        )
    se = math.sqrt(
        count / (count - 1) * math.fsum(x * x for x in residuals.values())
    ) / len(roots)
    return mean, se


class HeldOutPaths:
    """Fixed corruption and integration times for each held-out object."""

    def __init__(self, task, held, seed, device):
        self.roots = [r["root"] for r in held]
        if len(set(self.roots)) < 2:
            raise ValueError(
                "Supervised validation requires at least two held-out acquisition runs"
            )
        self.categorical = discrete_policy.alphabet_sizes(task) is not None
        self.batches = []
        rng = torch.Generator(device="cpu").manual_seed(seed)
        for start in range(0, len(held), VALIDATION_BATCH):
            rows = held[start : start + VALIDATION_BATCH]
            seeds = torch.randint(0, 2**63 - 1, (len(rows),), generator=rng).tolist()
            times = sample_time(len(rows), "cpu", generator=rng).to(device)
            clean = field.targets(
                task, (task.encode(r["object"]) for r in rows), device
            )
            if self.categorical:
                path = discrete_policy.get_path()
                prior = path.draw_source(task, seeds, device)
                data = path.interpolate(clean, prior, times, rng)
                target = clean
            else:
                prior = field.targets(task, (task.prior(s) for s in seeds), device)
                if task.symmetry == "set":
                    clean = _matching(prior, clean)
                path = conditional_path(clean, prior, times)
                data, target = path.x_t, path.velocity
            self.batches.append((times, data, target))

    @torch.no_grad()
    def evaluate(self, ema):
        losses = []
        for times, data, target in self.batches:
            output = ema(times, data)
            if self.categorical:
                squared_or_cross_entropy = F.cross_entropy(
                    output.transpose(1, 2), target, reduction="none"
                )
            else:
                squared_or_cross_entropy = (output - target).square()
            losses.append(squared_or_cross_entropy.flatten(1).mean(1))
        return clustered_loss(torch.cat(losses).tolist(), self.roots)


def eligible_checkpoints(candidates):
    """Keep distinct, floor-qualified weights within one SE of the loss minimum."""
    candidates = list({row["checkpoint"]: row for row in candidates}.values())
    if not candidates:
        return []
    best = min(candidates, key=lambda row: (row["validation_loss"], row["updates"]))
    ceiling = best["validation_loss"] + best["validation_se"]
    return [r for r in candidates if r["validation_loss"] <= ceiling]


def select_checkpoint(candidates, gains):
    """Pick only after all eligible weights completed the same held-out reward probe."""
    if not candidates or set(gains) != {r["checkpoint"] for r in candidates}:
        raise ValueError(
            "A complete paired gain is required for every eligible candidate"
        )
    if not all(math.isfinite(g) for g in gains.values()):
        raise ValueError("Checkpoint probe gains must be finite")
    return min(
        candidates,
        key=lambda r: (-gains[r["checkpoint"]], r["validation_loss"], r["updates"]),
    )


class TimedSelection:
    """A single fit's supervised trajectory, active clock and retained candidates."""

    def __init__(self, state, task, settings, held, device, *, refit):
        self.root = state["root"]
        self.device = device
        self.floor = active_floor(state, refit=refit)
        self.milestones = [] if refit else [self.floor * m for m in (1.0, 1.125, 1.25)]
        self.paths = HeldOutPaths(task, held, state["seed"] + 17003, device)
        self.minimum = settings["updates"]
        self.patience = settings["patience"]
        self.relative_tolerance = settings["relative_tolerance"]
        self.refit = refit
        self.active = 0.0
        self.anchor = math.inf
        self.stale = 0
        self.records = []
        self.short = None
        self.saved = []
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

    def validate(self, updates, lr, arch, model, ema, optimizer):
        loss, se = self.paths.evaluate(ema)
        self.records.append(
            dict(step=updates, loss=loss, se=se, lr=lr, active_seconds=self.active)
        )
        if updates < self.minimum:
            return False
        if loss < self.anchor * (1 - self.relative_tolerance):
            self.anchor, self.stale = loss, 0
        else:
            self.stale += 1
        crossed = [t for t in self.milestones if self.active >= t]
        plateau = self.stale >= self.patience
        if updates == self.minimum or crossed or (self.refit and plateau):
            row = dict(
                checkpoint=field.store(
                    self.root, field.pack(arch, model, ema, optimizer)
                ),
                updates=updates,
                validation_loss=loss,
                validation_se=se,
                active_seconds=self.active,
            )
            if updates == self.minimum:
                self.short = row
            if self.refit:
                self.saved.append({**row, "target_active_seconds": self.floor})
            for target in crossed:
                self.saved.append({**row, "target_active_seconds": target})
                self.milestones.remove(target)
        return bool(self.saved) and not self.milestones and plateau

    def receipt(self):
        plateau = self.stale >= self.patience
        # The last two active-time checkpoints are planned comparisons. Only
        # the first milestone and a demonstrated plateau are admission floors.
        complete = plateau and bool(self.saved)
        candidates = eligible_checkpoints(self.saved) if complete else []
        best = min(
            candidates, key=lambda r: (r["validation_loss"], r["updates"]), default=None
        )
        return dict(
            complete=complete,
            plateau=plateau,
            reason=(
                "heldout_plateau" if not self.milestones else "fit_cap_after_plateau"
            )
            if complete
            else "fit_budget",
            checkpoint=best["checkpoint"] if best else None,
            loss_checkpoint=best["checkpoint"] if best else None,
            best_loss=best["validation_loss"] if best else None,
            selected_update=best["updates"] if best else 0,
            validation=self.records,
            validation_roots=len(set(self.paths.roots)),
            short_checkpoint=self.short,
            timed_checkpoints=self.saved,
            selection_candidates=candidates,
            pending_active_seconds=self.milestones,
            active_optimizer_seconds=self.active,
            required_active_seconds=self.floor,
            device=str(self.device),
            peak_cuda_bytes=(
                torch.cuda.max_memory_allocated(self.device)
                if self.device.type == "cuda"
                else 0
            ),
        )
