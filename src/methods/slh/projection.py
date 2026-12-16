"""Delayed, single-direction correction using three actual FLUX evaluations."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class Anchor:
    index: int
    x: torch.Tensor  # input to the full forward, before any replay
    velocity: torch.Tensor


@dataclass
class Window:
    left: Anchor
    start: torch.Tensor  # committed x_{a+1}, including any earlier delayed adjustment
    direction: torch.Tensor  # ordinary PoST displacement at b, excluding delayed adjustments


@dataclass
class Estimate:
    leverage: torch.Tensor
    slope: torch.Tensor
    alpha: torch.Tensor
    accepted: torch.Tensor
    delta: torch.Tensor

    def apply(self, post: torch.Tensor, direction: torch.Tensor) -> torch.Tensor:
        # Freeze the ordinary b..c replay. Do not apply d_b a second time.
        return (post.float() + self.delta * direction).to(post.dtype)


def estimate(window: Window, b: Anchor, c: Anchor, sigmas: list[float], max_delta: float) -> Estimate:
    """Fit projected velocity y = intercept + time_slope*sigma + slope*z.

    The fitted slope is an effective scalar under this local closure, not an
    identifiable derivative of the full network. All reductions stay on device.
    """
    a = window.left
    if not a.index + 1 < b.index < c.index:
        raise ValueError("Need three ordered anchors and a skipped step before b.")
    sa, sb, sc = (sigmas[i.index] for i in (a, b, c))
    if not sa > sb > sc:
        raise ValueError("Projection requires decreasing sigmas.")
    d = window.direction.float()
    energy = d.square().mean()
    denom = energy.clamp_min(1e-12)

    def project(v):
        return (v * d).mean() / denom

    # Origin at the uncorrected b input: z_b = 0 and the PoST solution z_hat_b = 1.
    xb = b.x.float()
    za = project(a.x.float() - xb)
    zc = project(c.x.float() - xb)
    ya, yb, yc = (project(i.velocity.float()) for i in (a, b, c))
    ratio = (sc - sb) / (sb - sa)
    leverage = zc + ratio * za
    residual = (yc - yb) - ratio * (yb - ya)
    # Reject near-collinear observations or a response exceeding one unit per interval.
    usable = (energy > 1e-12) & (leverage.abs() >= 0.1)
    slope = residual / torch.where(usable, leverage, torch.ones_like(leverage))
    usable = usable & (slope.abs() * max(sa - sb, sb - sc) <= 1.0)
    slope_safe = torch.where(usable, slope, 0.0)

    # Projected Euler solve on the previous interval only. Start *after* the
    # full step at a so that its own replay is not discarded.
    z = project(window.start.float() - xb)
    for k in range(a.index + 1, b.index):
        w = (sigmas[k] - sa) / (sb - sa)
        y = (1 - w) * ya + w * yb + slope_safe * (z - (1 - w) * za)
        z = z + (sigmas[k + 1] - sigmas[k]) * y
    usable = usable & torch.isfinite(z) & torch.isfinite(leverage)
    alpha = torch.where(usable, z, 1.0)
    delta = (alpha - 1.0).clamp(-max_delta, max_delta)
    return Estimate(leverage, torch.where(usable, slope, 0.0), alpha, usable, delta)


class Feedback:
    """One prior interval and the latest full anchor, reset for each image."""

    def __init__(self, mode: str, max_delta: float):
        self.mode = mode
        self.max_delta = max_delta
        self.last: Anchor | None = None
        self.pending: Window | None = None
        self.rows = []

    def advance(self, current: Anchor, post: torch.Tensor, start, replayed: bool, sigmas):
        next_window = None
        if replayed:
            next_window = Window(self.last, start, post.float() - current.x.float())
        result = post
        if self.pending is not None:
            window, b = self.pending, self.last
            fit = estimate(window, b, current, sigmas, self.max_delta)
            self.record(window, b, current, post, fit)
            if self.mode == "apply":
                result = fit.apply(post, window.direction)
        self.pending = next_window
        self.last = current
        return result

    def record(self, window, b, current, post, fit):
        stats = torch.stack((fit.leverage, fit.slope, fit.alpha, fit.accepted.float(), fit.delta))
        self.rows.append((window.left.index + 1, b.index + 1, current.index + 1, stats))

    def metrics(self):
        if not self.rows:
            return []
        values = torch.stack([row[3] for row in self.rows]).cpu().tolist()
        return [
            dict(
                a=a,
                b=b,
                c=c,
                leverage=l,
                slope=j if ok else None,
                alpha=alpha if ok else None,
                accepted=bool(ok),
                delta=delta,
            )
            for (a, b, c, _), (l, j, alpha, ok, delta) in zip(self.rows, values)
        ]
