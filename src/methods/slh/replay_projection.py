"""Velocity interpolation controls and three-anchor feedback in the PoST direction."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .core import predict_cached
from .projection import Anchor


def interpolated_endpoint(start, a: Anchor, b: Anchor, sigmas):
    """Euler sum on a < k < b, with velocities interpolated in sigma.

    Combine the scalar weights first to avoid keeping a tensor per skip.
    """
    sa, sb = sigmas[a.index], sigmas[b.index]
    if sa <= sb:
        raise ValueError("Expected decreasing sigmas.")
    right = sum(
        (sigmas[k + 1] - sigmas[k]) * (sigmas[k] - sa) / (sb - sa) for k in range(a.index + 1, b.index)
    )
    left = sb - sigmas[a.index + 1] - right
    return start.float() + left * a.velocity.float() + right * b.velocity.float()


def project_change(change, d, limit):
    """Coefficient of d to ADD to the original replay. Fall back to zero on small directions."""
    energy = d.square().mean()
    delta = (change * d).mean() / energy.clamp_min(1e-12)
    valid = (energy > 1e-12) & torch.isfinite(delta)
    raw = torch.where(valid, delta, 0.0)
    return raw, raw.clamp(-limit, limit), valid


def future_change(a, b, c, error_b, error_c, sigmas):
    """Quadratic interpolation minus step-linear PoST, integrated only over (a,b).

    Both innovations use residual R_a. The value at a is defined as zero.
    Linear innovation growth gives zero extra displacement, even for unequal gaps.
    """
    if not a + 1 < b < c:
        raise ValueError("Expected a skipped step before b and a later anchor c.")
    gain = sum(
        (sigmas[k + 1] - sigmas[k]) * ((k - a) * (k - b)) / ((c - a) * (c - b)) for k in range(a + 1, b)
    )
    return gain * (error_c.float() - ((c - a) / (b - a)) * error_b.float())


@dataclass
class Pending:
    a: int
    b: int
    direction: torch.Tensor
    # V2 stores an already computed displacement. Future stores the b innovation.
    value: torch.Tensor
    cache: dict[str, torch.Tensor] | None = None


class ReplayProjection:
    modes = ("v2", "v3", "linear", "future")

    def __init__(self, mode, limit):
        self.mode = mode
        self.limit = limit
        self.last = None
        self.pending = None
        self.rows = []

    def _adjust(self, post, d, change, a, b, c):
        raw, delta, valid = project_change(change, d, self.limit)
        self.rows.append((a + 1, b + 1, c + 1, torch.stack((raw, delta, valid.float()))))
        return (post.float() + delta * d).to(post.dtype)

    def advance(self, current, post, start, predicted, old_cache, sigmas, ctx, t):
        # Capture the unmodified replay before applying any delayed change.
        # This prevents a previous interval's feedback from entering the next direction.
        pending = None
        if predicted is not None:
            a, b = self.last.index, current.index
            if self.mode == "future":
                pending = Pending(
                    a,
                    b,
                    post.float() - current.x.float(),
                    current.velocity.float() - predicted.float(),
                    old_cache,
                )
            else:
                ref = interpolated_endpoint(start, self.last, current, sigmas)
                if self.mode == "linear":
                    post = ref.to(post.dtype)
                else:
                    d = post.float() - current.x.float()
                    change = ref - post.float()
                    if self.mode == "v3":
                        post = self._adjust(post, d, change, a, b, b)
                    else:
                        pending = Pending(a, b, d, change)

        # Consume a pending window even when c=b+1, e.g. anchor 50 after 49.
        prev = self.pending
        if prev is not None:
            change = prev.value
            if self.mode == "future":
                # At c the normal PoST prediction uses R_b. Re-evaluate only the
                # light head with R_a to express both innovations in the same cache.
                cached = predict_cached(ctx, current.x, t, prev.cache)
                error_c = current.velocity.float() - cached.float()
                change = future_change(prev.a, prev.b, current.index, prev.value, error_c, sigmas)
            post = self._adjust(post, prev.direction, change, prev.a, prev.b, current.index)
        self.pending = pending
        self.last = current
        return post

    def metrics(self):
        if not self.rows:
            return []
        values = torch.stack([r[-1] for r in self.rows]).cpu().tolist()
        return [
            dict(a=a, b=b, applied_at=c, alpha=1 + raw if valid else None, delta=delta, accepted=bool(valid))
            for (a, b, c, _), (raw, delta, valid) in zip(self.rows, values)
        ]
