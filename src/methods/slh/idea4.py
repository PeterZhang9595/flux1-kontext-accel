"""Static, exact-budget shortest path with a penalty on consecutive intervals."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np


def exposure_squared(sigmas: list[float], max_gap: int) -> np.ndarray:
    """Return L[b,h]^2 for the reuse of b's residual until c=b+h."""
    n = len(sigmas) - 1
    result = np.zeros((n, max_gap + 1))
    for b in range(n):
        for h in range(2, min(max_gap, n - 1 - b) + 1):
            exposure = sum(abs(sigmas[k + 1] - sigmas[k]) * (1 - (k - b) / h) for k in range(b + 1, b + h))
            result[b, h] = exposure**2
    return result


def validate_schedule(n: int, gap: int, min_prefix: int, budget: int, prefix: int, stale_lambda: float):
    if not min_prefix <= prefix <= budget <= n or n - prefix > (budget - prefix) * gap:
        raise ValueError(
            f"Infeasible budget={budget}, prefix={prefix}, steps={n}, "
            f"calibrated prefix>={min_prefix}, max_gap={gap}."
        )
    if not math.isfinite(stale_lambda) or stale_lambda < 0:
        raise ValueError("stale_lambda must be finite and nonnegative.")


@dataclass(frozen=True)
class Costs:
    # Incoming gap g=b-a, outgoing gap h=c-b. Each row is centered on b.
    post: np.ndarray  # [T,G+1]  mean squared endpoint error after replay
    stale: np.ndarray  # [T,G+1,G+1]  mean of (squared correction * L^2)
    prefix: int  # minimum dense prefix covered by calibration

    def __post_init__(self):
        if self.post.ndim != 2:
            raise ValueError("Expected a matrix of post-replay costs.")
        n, width = self.post.shape
        if not 1 <= self.prefix <= n or width < 2 or self.stale.shape != (n, width, width):
            raise ValueError("Invalid Idea 4 cost dimensions or prefix.")
        for table in (self.post, self.stale):
            if not np.isfinite(table).all() or (table < 0).any():
                raise ValueError("Cost tables must be finite and nonnegative.")

    @classmethod
    def load(cls, path: str | Path) -> Costs:
        if not Path(path).is_file():
            raise FileNotFoundError(f"{path} missing. Run python -m src.methods.slh.calibrate first.")
        data = json.loads(Path(path).read_text(encoding="utf8"))
        if data.get("format") != "slh_idea4_v1":
            raise ValueError("Need an Idea 4 profile. Old PVR profiles lack replay costs.")
        costs = cls(
            np.asarray(data["post"], float), np.asarray(data["stale"], float), int(data["dense_prefix"])
        )
        if costs.post.shape != (data["num_steps"], data["max_gap"] + 1):
            raise ValueError("Idea 4 profile dimensions disagree with metadata.")
        return costs

    def score(self, anchors: list[int]) -> tuple[float, float]:
        post = sum(self.post[b, b - a] for a, b in zip(anchors, anchors[1:]))
        stale = sum(self.stale[b, b - a, c - b] for a, b, c in zip(anchors, anchors[1:], anchors[2:]))
        return float(post), float(stale)

    def solve(self, budget: int, prefix: int, stale_lambda: float) -> list[int]:
        """Zero-based anchors. Each extension pays C(b,c) + lambda P(a,b,c)."""
        n, width = self.post.shape
        gap = width - 1
        validate_schedule(n, gap, self.prefix, budget, prefix, stale_lambda)

        # Dense steps incur no correction. Incoming gap 0 marks the start sentinel.
        start = tuple(range(prefix))
        states = {(prefix - 1, 0): (0.0, start)}
        for used in range(prefix, budget):
            remaining = budget - used - 1
            following = {}
            for (b, g), (cost, path) in states.items():
                lo = max(b + 1, n - 1 - remaining * gap)
                hi = min(b + gap, n - 1 - remaining)
                for c in range(lo, hi + 1):
                    h = c - b
                    value = cost + self.post[c, h] + stale_lambda * self.stale[b, g, h]
                    key = (c, h)
                    if key not in following or value < following[key][0]:
                        following[key] = (value, path + (c,))
            states = following
        return list(min(states.values())[1])
