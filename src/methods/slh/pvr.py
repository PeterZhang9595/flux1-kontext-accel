from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class PVRProfile:
    """
    Compact (~22–60 KiB) offline cross-timestep dependency profile for PVR anchor selection
    and M5 dual-region Kriging smoothing gains.
    """

    num_steps: int
    kernel_edit: np.ndarray  # [T, T] float64 PSD velocity covariance (edit-salience weighted)
    kernel_full: np.ndarray  # [T, T] float64 PSD velocity covariance (uniform)
    sigmas: list[float]  # [T + 1] reference sigma schedule
    sea_edit_dists: list[list[float]]  # [N, T] per-sample edit-weighted SEA distances
    metadata: dict[str, Any]
    # Optional extended kernels (backward-compatible with older kontext_pvr.json profiles)
    kernel_bg: np.ndarray | None = None  # [T, T] background-weighted velocity covariance
    kernel_res_edit: np.ndarray | None = None  # [T, T] edit-weighted 3072-d DiT residual covariance
    kernel_res_bg: np.ndarray | None = None  # [T, T] background-weighted 3072-d DiT residual covariance
    kernel_res_full: np.ndarray | None = None  # [T, T] uniform 3072-d DiT residual covariance

    def get_kriging_kernels(self, use_residual: bool = False) -> tuple[np.ndarray, np.ndarray]:
        """
        Return (k_edit, k_bg) for M5 dual-region Kriging smoothing with graceful fallbacks.
        """
        if use_residual and self.kernel_res_edit is not None:
            k_bg = (
                self.kernel_res_bg
                if self.kernel_res_bg is not None
                else (self.kernel_res_full if self.kernel_res_full is not None else self.kernel_res_edit)
            )
            return self.kernel_res_edit, k_bg

        k_bg = self.kernel_bg if self.kernel_bg is not None else self.kernel_full
        return self.kernel_edit, k_bg

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "num_steps": int(self.num_steps),
            "kernel_edit": self.kernel_edit.tolist(),
            "kernel_full": self.kernel_full.tolist(),
            "sigmas": [float(s) for s in self.sigmas],
            "sea_edit_dists": [[float(v) for v in row] for row in self.sea_edit_dists],
            "metadata": dict(self.metadata),
        }
        if self.kernel_bg is not None:
            payload["kernel_bg"] = self.kernel_bg.tolist()
        if self.kernel_res_edit is not None:
            payload["kernel_res_edit"] = self.kernel_res_edit.tolist()
        if self.kernel_res_bg is not None:
            payload["kernel_res_bg"] = self.kernel_res_bg.tolist()
        if self.kernel_res_full is not None:
            payload["kernel_res_full"] = self.kernel_res_full.tolist()
        out.write_text(json.dumps(payload), encoding="utf-8")
        return out

    @classmethod
    def load(cls, path: str | Path) -> PVRProfile:
        data = json.loads(Path(path).read_text(encoding="utf-8"))

        def _opt_arr(key: str) -> np.ndarray | None:
            raw = data.get(key)
            return np.asarray(raw, dtype=np.float64) if raw is not None else None

        return cls(
            num_steps=int(data["num_steps"]),
            kernel_edit=np.asarray(data["kernel_edit"], dtype=np.float64),
            kernel_full=np.asarray(data["kernel_full"], dtype=np.float64),
            sigmas=[float(s) for s in data["sigmas"]],
            sea_edit_dists=[[float(v) for v in row] for row in data.get("sea_edit_dists", [])],
            metadata=dict(data.get("metadata", {})),
            kernel_bg=_opt_arr("kernel_bg"),
            kernel_res_edit=_opt_arr("kernel_res_edit"),
            kernel_res_bg=_opt_arr("kernel_res_bg"),
            kernel_res_full=_opt_arr("kernel_res_full"),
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
    weight_mode: str = "inverse",
) -> np.ndarray:
    """
    Temporal importance weights gamma_t for PVR anchor selection:
    - `inverse` (original PoSTCache Eq. 75-78): gamma_k ~ (median / delta_k)^p, emphasizing dense early steps.
    - `ode`     (M1 Kontext-PVR):               gamma_k ~ (delta_k / median)^p, matching Flow Matching ODE
      error integration magnitude |delta_sigma_k| so mid/late high-delta steps are not starved.
    - `uniform`: all ones.
    """
    s = np.asarray(sigmas_full, dtype=np.float64)
    spacings = np.abs(s[1:] - s[:-1])
    if len(spacings) == 0:
        return np.ones(0, dtype=np.float64)

    mode = str(weight_mode).strip().lower()
    if power == 0.0 or mode == "uniform":
        return np.ones_like(spacings)

    median_spacing = float(np.median(spacings))
    if mode == "ode":
        ratio = (spacings + 1e-12) / max(median_spacing, 1e-12)
    elif mode == "inverse":
        ratio = median_spacing / (spacings + 1e-12)
    else:
        raise ValueError(f"Unsupported temporal weight_mode {weight_mode!r}. Use 'inverse', 'ode', or 'uniform'.")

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
    already_selected: list[int] | None = None,
    min_candidate_step: int = 0,
    temporal_power: float = 0.5,
    weight_mode: str = "inverse",
    jitter: float = 1e-6,
) -> list[int]:
    """
    Greedy Posterior Variance Reduction anchor selection (PoSTCache Sec. 3.3.2, Eq. 11-14)
    extended to support:
    - `weight_mode='ode'` (M1 ODE-consistent temporal weighting), and
    - `already_selected` + `min_candidate_step` (M1 online conditioning after adaptive prefix exit).

    Returns sorted 0-based anchor step indices in [0, T - 1] of exact length `min(budget, T)`.
    """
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

    if already_selected is not None:
        selected = sorted({int(i) for i in already_selected if 0 <= int(i) < total_steps})
        if not selected:
            selected = [0]
    else:
        prefix = default_dense_prefix(budget, total_steps) if dense_prefix is None else int(dense_prefix)
        prefix = max(1, min(prefix, budget - 1))
        selected = list(range(prefix))

    if (total_steps - 1) not in selected and len(selected) < budget:
        selected.append(total_steps - 1)
    elif (total_steps - 1) not in selected:
        selected[-1] = total_steps - 1

    selected = sorted(set(selected))
    selected_set = set(selected)
    cand_start = max(0, int(min_candidate_step))

    # Maintain conditional covariance C | A via exact rank-one Schur updates.
    idx_a = np.asarray(selected, dtype=np.int64)
    k_aa = k_mat[np.ix_(idx_a, idx_a)]
    k_ta = k_mat[:, idx_a]
    c_cond = k_mat - k_ta @ np.linalg.solve(k_aa, k_ta.T)
    c_cond = 0.5 * (c_cond + c_cond.T)

    while len(selected) < budget:
        best_s = -1
        best_gain = -math.inf
        for s in range(cand_start, total_steps):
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


def compute_kriging_gain(
    kernel: np.ndarray,
    anchor_a: int,
    step_k: int,
    anchor_b: int,
    total_steps: int | None = None,
) -> float | None:
    """
    M5 (Kriging-Gain): Exact empirical MMSE two-sided Kriging smoothing gain from covariance K:
        g*_{k|a,b} = argmin_g E[ || (z_k - z_a) - g (z_b - z_a) ||^2 ]
                   = (K_{kb} - K_{ka} - K_{ab} + K_{aa}) / (K_{bb} - 2 K_{ab} + K_{aa}).

    Algebraically invariant to adding any time-constant baseline vector, exact at boundaries
    (g=0 at k=a, g=1 at k=b), and clamped to [0, 1] for stability.
    Returns None if the denominator is degenerate (caller falls back to sigma-progress).
    """
    k_steps = kernel.shape[0]
    if total_steps is not None and total_steps != k_steps and total_steps > 1:
        scale = (k_steps - 1) / float(total_steps - 1)
        a = max(0, min(k_steps - 1, int(round(anchor_a * scale))))
        k = max(0, min(k_steps - 1, int(round(step_k * scale))))
        b = max(0, min(k_steps - 1, int(round(anchor_b * scale))))
    else:
        a, k, b = anchor_a, step_k, anchor_b

    if not (0 <= a < k_steps and 0 <= k < k_steps and 0 <= b < k_steps) or a == b:
        return None

    denom = float(kernel[b, b] - 2.0 * kernel[a, b] + kernel[a, a])
    if denom <= 1e-12:
        return None
    numer = float(kernel[k, b] - kernel[k, a] - kernel[a, b] + kernel[a, a])
    return max(0.0, min(1.0, numer / denom))


def compute_interval_kriging_gains(
    kernel_edit: np.ndarray | None,
    kernel_bg: np.ndarray | None,
    anchor_a: int,
    anchor_b: int,
    step_indices: list[int],
    total_steps: int,
) -> dict[int, tuple[float | None, float | None]]:
    """Precompute (g_edit, g_bg) Kriging gains for every skipped step k in an interval (a, b)."""
    gains: dict[int, tuple[float | None, float | None]] = {}
    for k in step_indices:
        g_e = compute_kriging_gain(kernel_edit, anchor_a, k, anchor_b, total_steps) if kernel_edit is not None else None
        g_b = compute_kriging_gain(kernel_bg, anchor_a, k, anchor_b, total_steps) if kernel_bg is not None else None
        gains[k] = (g_e, g_b)
    return gains


def build_sliding_windows(
    anchors: list[int],
    total_steps: int,
    dense_prefix: int,
    radius: int = 2,
) -> tuple[set[int], list[tuple[int, int, int]]]:
    """
    Convert PVR anchors into fixed mandatory anchors (prefix + final step)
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
    max_flex_steps: int,
    *,
    min_step: int = 1,
) -> float:
    """
    M2 (Elastic-PVR): Binary-search the edit-weighted SEA threshold delta* on offline
    calibration traces so that the *mean* total refreshes across samples equals `target_budget`.

    Unlike the earlier buggy version (where max_flex_steps == target_budget - len(base_anchors)
    capped every sample at target_budget so hard images could never borrow steps), callers now
    pass `max_flex_steps > target_budget - len(base_anchors)` (e.g. base=12, target=16, max_flex=8,
    allowing per-sample steps in [12, 20] with dataset mean == 16.0).
    """
    if not sea_edit_dists or max_flex_steps <= 0 or target_budget <= len(base_anchors):
        return float("inf")

    start_step = max(1, int(min_step))

    def avg_total_steps(delta: float) -> float:
        totals = []
        for trace in sea_edit_dists:
            steps_count = len(base_anchors)
            used_flex = 0
            acc = 0.0
            for t in range(start_step, min(len(trace), total_steps - 1)):
                if t in base_anchors:
                    acc = 0.0
                    continue
                acc += trace[t]
                if used_flex < max_flex_steps and acc >= delta:
                    steps_count += 1
                    used_flex += 1
                    acc = 0.0
            totals.append(steps_count)
        return float(np.mean(totals)) if totals else float(len(base_anchors))

    lo, hi = 1e-4, 5.0
    while avg_total_steps(hi) > target_budget and hi < 1e4:
        hi *= 2.0
    if avg_total_steps(lo) < target_budget:
        return lo

    for _ in range(32):
        mid = 0.5 * (lo + hi)
        if avg_total_steps(mid) > target_budget:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)
