from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class PVRProfile:
    """Full-image baseline. Accept both historical and Idea 4 profiles."""

    num_steps: int
    kernel_full: np.ndarray
    sigmas: list[float]

    @classmethod
    def load(cls, path: str | Path) -> PVRProfile:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(int(data["num_steps"]), np.asarray(data["kernel_full"]), data["sigmas"])


def compute_temporal_weights(
    sigmas_full: list[float],
    power: float = 0.5,
    gamma_min: float = 0.5,
    gamma_max: float = 2.0,
    weight_mode: str = "inverse",
) -> np.ndarray:
    """Inverse-spacing weights of the original full-image PVR schedule."""
    s = np.asarray(sigmas_full, dtype=np.float64)
    spacings = np.abs(s[1:] - s[:-1])
    if len(spacings) == 0:
        return np.ones(0, dtype=np.float64)

    mode = str(weight_mode).strip().lower()
    if power == 0.0 or mode == "uniform":
        return np.ones_like(spacings)

    median_spacing = float(np.median(spacings))
    if mode != "inverse":
        raise ValueError("Expected inverse or uniform PVR weights.")
    ratio = median_spacing / (spacings + 1e-12)
    raw = np.power(ratio, float(power))
    raw = raw / max(float(np.mean(raw)), 1e-12)
    clipped = np.clip(raw, float(gamma_min), float(gamma_max))
    return clipped / max(float(np.mean(clipped)), 1e-12)


def default_dense_prefix(budget: int, total_steps: int) -> int:
    """PoSTCache Eq. (94) empirical rule: L_prefix = max(1, floor(budget / 2) - 1)."""
    if budget >= total_steps:
        return total_steps
    return max(1, min(budget - 1, budget // 2 - 1 if budget >= 6 else max(1, budget // 2)))


def select_pvr_anchors(
    kernel: np.ndarray,
    budget: int,
    sigmas_full: list[float],
    *,
    dense_prefix: int | None = None,
    temporal_power: float = 0.5,
    weight_mode: str = "inverse",
    jitter: float = 1e-6,
) -> list[int]:
    """Greedy posterior variance reduction for seapost_base, zero-based indices."""
    total_steps = kernel.shape[0]
    if budget <= 0:
        raise ValueError("budget must be positive.")
    if budget >= total_steps:
        return list(range(total_steps))

    k_mat = np.asarray(kernel, dtype=np.float64)
    k_mat = 0.5 * (k_mat + k_mat.T)
    diag_scale = max(float(np.mean(np.diag(k_mat))), 1e-12)
    k_mat = k_mat + (jitter * diag_scale) * np.eye(total_steps, dtype=np.float64)

    gamma = compute_temporal_weights(sigmas_full, power=temporal_power, weight_mode=weight_mode)
    if len(gamma) != total_steps:
        gamma = np.ones(total_steps, dtype=np.float64)

    prefix = default_dense_prefix(budget, total_steps) if dense_prefix is None else int(dense_prefix)
    selected = list(range(max(1, min(prefix, budget - 1)))) + [total_steps - 1]
    selected_set = set(selected)

    # Maintain conditional covariance C | A via exact rank-one Schur updates.
    idx_a = np.asarray(selected, dtype=np.int64)
    k_aa = k_mat[np.ix_(idx_a, idx_a)]
    k_ta = k_mat[:, idx_a]
    c_cond = k_mat - k_ta @ np.linalg.solve(k_aa, k_ta.T)
    c_cond = 0.5 * (c_cond + c_cond.T)

    while len(selected) < budget:
        best_s = -1
        best_gain = -math.inf
        for s in range(total_steps):
            if s in selected_set:
                continue
            v_s = float(c_cond[s, s])
            if v_s <= 1e-15:
                continue
            col = c_cond[:, s]
            gain = float(np.dot(gamma, (col * col) / v_s))
            if gain > best_gain:
                best_gain = gain
                best_s = s
        if best_s < 0:
            break
        selected.append(best_s)
        selected_set.add(best_s)
        v_best = float(c_cond[best_s, best_s])
        col_best = c_cond[:, best_s : best_s + 1]
        c_cond = c_cond - (col_best @ col_best.T) / v_best
        c_cond = 0.5 * (c_cond + c_cond.T)

    return sorted(selected)
