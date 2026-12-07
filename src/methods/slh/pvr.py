from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class PVRProfile:
    """Compact (~22 KiB) offline cross-timestep dependency profile for PVR anchor selection."""

    num_steps: int
    kernel_edit: np.ndarray  # [T, T] float64 PSD covariance (edit-salience weighted)
    kernel_full: np.ndarray  # [T, T] float64 PSD covariance (uniform)
    sigmas: list[float]  # [T + 1] reference sigma schedule
    sea_edit_dists: list[list[float]]  # [N, T] per-sample edit-weighted SEA distances
    metadata: dict[str, Any]

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "num_steps": int(self.num_steps),
            "kernel_edit": self.kernel_edit.tolist(),
            "kernel_full": self.kernel_full.tolist(),
            "sigmas": [float(s) for s in self.sigmas],
            "sea_edit_dists": [[float(v) for v in row] for row in self.sea_edit_dists],
            "metadata": dict(self.metadata),
        }
        out.write_text(json.dumps(payload), encoding="utf-8")
        return out

    @classmethod
    def load(cls, path: str | Path) -> PVRProfile:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            num_steps=int(data["num_steps"]),
            kernel_edit=np.asarray(data["kernel_edit"], dtype=np.float64),
            kernel_full=np.asarray(data["kernel_full"], dtype=np.float64),
            sigmas=[float(s) for s in data["sigmas"]],
            sea_edit_dists=[[float(v) for v in row] for row in data.get("sea_edit_dists", [])],
            metadata=dict(data.get("metadata", {})),
        )


def build_analytical_kernel(sigmas_full: list[float], length_scale: float = 0.25) -> np.ndarray:
    """
    Fallback analytical covariance kernel in sigma space when no offline profile is provided.
    Produces a smooth PSD kernel K_ij = exp(-|sigma_i - sigma_j| / length_scale).
    """
    t_steps = len(sigmas_full) - 1
    s = np.asarray(sigmas_full[:t_steps], dtype=np.float64)
    dist = np.abs(s[:, None] - s[None, :])
    return np.exp(-dist / max(float(length_scale), 1e-4))


def compute_temporal_weights(
    sigmas_full: list[float],
    power: float = 0.5,
    gamma_min: float = 0.5,
    gamma_max: float = 2.0,
) -> np.ndarray:
    """PoSTCache Eq. (75)-(78): scheduler-aware temporal weights emphasizing finer solver intervals."""
    s = np.asarray(sigmas_full, dtype=np.float64)
    spacings = np.abs(s[1:] - s[:-1])
    if len(spacings) == 0:
        return np.ones(0, dtype=np.float64)
    if power == 0.0:
        return np.ones_like(spacings)

    median_spacing = float(np.median(spacings))
    raw = np.power(median_spacing / (spacings + 1e-12), float(power))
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
    jitter: float = 1e-6,
) -> list[int]:
    """
    PoSTCache Sec. 3.3.2 (Eq. 11-14): Greedy Posterior Variance Reduction anchor selection.

    Returns sorted 0-based anchor step indices in [0, T - 1] of exact length `min(budget, T)`.
    Always includes mandatory prefix [0 .. dense_prefix - 1] and final step T - 1.
    """
    total_steps = kernel.shape[0]
    if budget <= 0:
        raise ValueError("budget must be positive.")
    if budget >= total_steps:
        return list(range(total_steps))

    prefix = default_dense_prefix(budget, total_steps) if dense_prefix is None else int(dense_prefix)
    prefix = max(1, min(prefix, budget - 1))

    k_mat = np.asarray(kernel, dtype=np.float64)
    k_mat = 0.5 * (k_mat + k_mat.T)
    diag_scale = max(float(np.mean(np.diag(k_mat))), 1e-12)
    k_mat = k_mat + (jitter * diag_scale) * np.eye(total_steps, dtype=np.float64)

    gamma = compute_temporal_weights(sigmas_full, power=temporal_power)
    if len(gamma) != total_steps:
        gamma = np.ones(total_steps, dtype=np.float64)

    selected: list[int] = list(range(prefix))
    if (total_steps - 1) not in selected:
        selected.append(total_steps - 1)

    selected_set = set(selected)
    # Maintain conditional covariance matrix C | A via exact rank-one Cholesky/Schur updates.
    # Initialize C_cond = K - K_{:, A} K_{A, A}^{-1} K_{A, :}.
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


def resize_anchors(anchors: list[int], src_steps: int, dst_steps: int) -> list[int]:
    """Map anchor indices cleanly when inference step count differs from calibrated profile."""
    if src_steps == dst_steps:
        return list(anchors)
    mapped = {0, dst_steps - 1}
    scale = (dst_steps - 1) / max(src_steps - 1, 1)
    for idx in anchors:
        mapped.add(max(0, min(dst_steps - 1, int(round(idx * scale)))))
    return sorted(mapped)


def build_sliding_windows(
    anchors: list[int],
    total_steps: int,
    dense_prefix: int,
    radius: int = 2,
) -> tuple[set[int], list[tuple[int, int, int]]]:
    """
    Scheme A2-1: Convert PVR anchors into fixed mandatory anchors (prefix + final step)
    and non-overlapping sliding windows [(lo, center, hi), ...] for interior anchors.
    """
    fixed: set[int] = set(range(min(dense_prefix, total_steps)))
    fixed.add(total_steps - 1)
    interior = [a for a in sorted(anchors) if a not in fixed]
    if not interior or radius <= 0:
        return set(anchors), []

    windows: list[tuple[int, int, int]] = []
    prev_hi = dense_prefix - 1
    for i, center in enumerate(interior):
        next_limit = interior[i + 1] - 1 if i + 1 < len(interior) else total_steps - 2
        # Split midpoint between neighboring centers so consecutive windows never collide.
        left_mid = (interior[i - 1] + center) // 2 + 1 if i > 0 else dense_prefix
        right_mid = (center + interior[i + 1]) // 2 if i + 1 < len(interior) else total_steps - 2
        lo = max(prev_hi + 1, left_mid, center - radius)
        hi = min(next_limit, right_mid, center + radius)
        if lo > hi:
            lo = hi = center
        windows.append((lo, center, hi))
        prev_hi = hi
    return fixed, windows


def calibrate_flex_threshold(
    sea_edit_dists: list[list[float]],
    base_anchors: set[int],
    total_steps: int,
    target_budget: int,
    flex_steps: int,
) -> float:
    """
    Scheme A2-2: Binary-search the edit-weighted SEA threshold delta* on offline calibration
    traces so that average total refreshes (base_anchors + online flex triggers) == target_budget.
    """
    if not sea_edit_dists or flex_steps <= 0 or target_budget <= len(base_anchors):
        return float("inf")

    def avg_total_steps(delta: float) -> float:
        totals = []
        for trace in sea_edit_dists:
            steps_count = len(base_anchors)
            used_flex = 0
            acc = 0.0
            for t in range(1, min(len(trace), total_steps - 1)):
                if t in base_anchors:
                    acc = 0.0
                    continue
                acc += trace[t]
                if used_flex < flex_steps and acc >= delta:
                    steps_count += 1
                    used_flex += 1
                    acc = 0.0
            totals.append(steps_count)
        return float(np.mean(totals)) if totals else float(len(base_anchors))

    lo, hi = 1e-4, 5.0
    while avg_total_steps(hi) > target_budget and hi < 1e4:
        hi *= 2.0
    for _ in range(32):
        mid = 0.5 * (lo + hi)
        if avg_total_steps(mid) > target_budget:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)
