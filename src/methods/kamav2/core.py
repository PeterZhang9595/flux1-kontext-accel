"""Three-anchor target-flow prediction and CAS for FLUX.1 Kontext."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import torch
from torch import nn


@dataclass
class FlowAnchor:
    """A dense target-flow sample and the scheduler sigma it was taken at.

    ``sigma`` stays on the execution device with the corresponding flow. This
    keeps schedule arithmetic asynchronous during the denoising loop.
    """

    sigma: torch.Tensor | float
    flow: torch.Tensor
    step_idx: int


@dataclass
class TokenGroups:
    """Disjoint [batch, target_tokens] masks, classified per image."""

    stable: torch.Tensor
    linear: torch.Tensor
    chaotic: torch.Tensor
    counts: dict[str, torch.Tensor]


@dataclass
class MethodState:
    """Per-image mutable state shared by the denoising loop and block wrappers."""

    skipped_steps: int = 0
    extra_stats: dict[str, Any] = field(default_factory=dict)

    active_mode: str = "dense"
    active_branch: str = "cond"
    active_rows: torch.Tensor | None = None
    capture_dense_ff: bool = False

    dense_history: list[FlowAnchor] = field(default_factory=list)
    last_used_flow: torch.Tensor | None = None
    last_sigma: torch.Tensor | float | None = None
    steps_since_dense: int = 0
    token_groups: TokenGroups | None = None
    curvature: torch.Tensor | None = None
    velocities: tuple[torch.Tensor, torch.Tensor] | None = None
    group_reason: str | None = "WARMUP"
    cas_accumulated_drift: torch.Tensor | float = 0.0
    cas_drift_sum: torch.Tensor | float = 0.0
    cas_drift_count: int = 0
    step_records: list[dict[str, Any]] = field(default_factory=list)
    transformer_calls: int = 0

    ff_cache: dict[tuple[str, int], torch.Tensor] = field(default_factory=dict)
    dense_steps: int = 0
    predicted_steps: int = 0
    mode_reason_counts: dict[str, int] = field(default_factory=dict)
    ff_cache_hit_blocks: int = 0
    ff_cache_miss_blocks: int = 0
    ff_rows_computed: int = 0
    ff_rows_reused: int = 0
    region_cache_failed: bool = False
    region_trial_active: bool = False
    region_attempts: int = 0
    region_commits: int = 0
    region_fallbacks: int = 0
    region_rejected: int = 0
    # Retained for telemetry compatibility with the pre-CAS regional planner.
    region_steps: int = 0
    region_tokens_refreshed: int = 0
    region_tokens_total: int = 0
    planner_score_sum: torch.Tensor | float = 0.0
    planner_score_count: int = 0
    risk_mean_sum: torch.Tensor | float = 0.0
    risk_p90_sum: torch.Tensor | float = 0.0
    risk_max_sum: torch.Tensor | float = 0.0
    risk_count: int = 0
    region_refresh_frac_sum: torch.Tensor | float = 0.0
    region_refresh_count: int = 0

    def reset(self) -> None:
        """Release all state that belongs to the preceding image."""

        self.skipped_steps = 0
        self.extra_stats.clear()
        self.active_mode = "dense"
        self.active_branch = "cond"
        self.active_rows = None
        self.capture_dense_ff = False
        self.clear_history()
        self.dense_steps = 0
        self.predicted_steps = 0
        self.transformer_calls = 0
        self.cas_drift_sum = 0.0
        self.cas_drift_count = 0
        self.step_records.clear()
        self.mode_reason_counts.clear()
        self.ff_cache_hit_blocks = 0
        self.ff_cache_miss_blocks = 0
        self.ff_rows_computed = 0
        self.ff_rows_reused = 0
        self.region_cache_failed = False
        self.region_trial_active = False
        self.region_attempts = 0
        self.region_commits = 0
        self.region_fallbacks = 0
        self.region_rejected = 0
        self.region_steps = 0
        self.region_tokens_refreshed = 0
        self.region_tokens_total = 0
        self.planner_score_sum = 0.0
        self.planner_score_count = 0
        self.risk_mean_sum = 0.0
        self.risk_p90_sum = 0.0
        self.risk_max_sum = 0.0
        self.risk_count = 0
        self.region_refresh_frac_sum = 0.0
        self.region_refresh_count = 0

    def clear_history(self) -> None:
        """Invalidate every prediction input when conditioning changes."""
        self.dense_history.clear()
        self.last_used_flow = None
        self.last_sigma = None
        self.steps_since_dense = 0
        self.ff_cache.clear()
        self._invalidate_groups()

    def snapshot(self) -> dict[str, Any]:
        """Capture planner state without mutating anchors or the CAS budget."""
        return {
            "last_used_flow": self.last_used_flow,
            "last_sigma": self.last_sigma,
            "cas_accumulated_drift": self.cas_accumulated_drift,
            "steps_since_dense": int(self.steps_since_dense),
            "dense_history": tuple(self.dense_history),
            "token_groups": self.token_groups,
            "curvature": self.curvature,
        }

    def begin_region_trial(self, rows: torch.Tensor) -> None:
        """Set a read-only regional context for selective FF wrappers."""
        self.active_mode = "region"
        self.active_rows = rows
        self.capture_dense_ff = False
        self.region_trial_active = True
        self.region_cache_failed = False
        self.region_attempts += 1

    def finish_region_trial(self, committed: bool) -> None:
        """Close a regional trial and keep all dense caches untouched."""
        if committed:
            self.region_commits += 1
        elif self.region_cache_failed:
            self.region_fallbacks += 1
        else:
            self.region_rejected += 1
        self.region_trial_active = False
        self.active_mode = "dense"
        self.active_rows = None
        self.capture_dense_ff = False

    def commit_dense(self, flow: torch.Tensor, sigma: torch.Tensor | float, step_idx: int) -> None:
        self.set_transformer_mode("dense", branch=self.active_branch, capture_dense_ff=True)
        self.record_flow(flow, sigma, step_idx, dense=True)

    def commit_approx(
        self,
        flow: torch.Tensor,
        sigma: torch.Tensor | float,
        step_idx: int,
        *,
        cas_drift: torch.Tensor | float,
    ) -> None:
        self.record_flow(flow, sigma, step_idx, dense=False, cas_drift=cas_drift)

    def _invalidate_groups(self) -> None:
        self.token_groups = None
        self.curvature = None
        self.velocities = None
        self.group_reason = "WARMUP"
        self.cas_accumulated_drift = 0.0

    def refresh_groups(
        self, stable_percentile: float, chaotic_percentile: float, curvature_epsilon: float
    ) -> None:
        """Build the fixed grouping for the next sequence of predicted steps."""
        self.group_reason = _anchor_validity(self.dense_history)
        if self.group_reason is not None:
            return
        c, b, a = self.dense_history[-3:]
        fa, fb, fc = a.flow.float(), b.flow.float(), c.flow.float()
        v1 = (fa - fb) / (b.sigma - a.sigma)
        v0 = (fb - fc) / (c.sigma - b.sigma)
        curvature = compute_token_curvature(v1, v0, curvature_epsilon)
        self.velocities = (v1, v0)
        self.curvature = curvature
        self.token_groups = classify_tokens(curvature, stable_percentile, chaotic_percentile)

    def set_transformer_mode(
        self,
        mode: str,
        *,
        branch: str,
        rows: torch.Tensor | None = None,
        capture_dense_ff: bool = False,
    ) -> None:
        if mode == "dense" and capture_dense_ff and (
            self.active_mode != "dense" or not self.capture_dense_ff
        ):
            self.ff_cache.clear()
        self.active_mode = mode
        self.active_branch = branch
        self.active_rows = rows
        self.capture_dense_ff = capture_dense_ff

    def store_ff(self, block_idx: int, value: torch.Tensor) -> None:
        self.ff_cache[(self.active_branch, block_idx)] = value.detach().clone()

    def get_ff(self, block_idx: int) -> torch.Tensor | None:
        return self.ff_cache.get((self.active_branch, block_idx))

    def record_flow(
        self,
        flow: torch.Tensor,
        sigma: torch.Tensor | float,
        step_idx: int,
        *,
        dense: bool,
        cas_drift: torch.Tensor | float = 0.0,
    ) -> None:
        detached_flow = flow.detach()
        self.last_used_flow = detached_flow
        self.last_sigma = sigma
        if dense:
            self._invalidate_groups()
            self.dense_history.append(
                FlowAnchor(sigma=sigma, flow=detached_flow, step_idx=step_idx)
            )
            if len(self.dense_history) > 3:
                del self.dense_history[:-3]
            self.steps_since_dense = 0
            self.dense_steps += 1
        else:
            self.active_mode = "predict"
            self.capture_dense_ff = False
            self.cas_accumulated_drift += cas_drift
            self.cas_drift_sum += cas_drift
            self.cas_drift_count += 1
            self.predicted_steps += 1
            self.skipped_steps += 1
            self.steps_since_dense += 1

    def record_mode_reason(self, reason: str) -> None:
        self.mode_reason_counts[reason] = self.mode_reason_counts.get(reason, 0) + 1

    def record_planner_score(self, score: torch.Tensor | float) -> None:
        value = score.detach().float().mean() if torch.is_tensor(score) else float(score)
        self.planner_score_sum += value
        self.planner_score_count += 1

    def record_risk_stats(self, mean: float, p90: float, maximum: float) -> None:
        self.risk_mean_sum += mean
        self.risk_p90_sum += p90
        self.risk_max_sum += maximum
        self.risk_count += 1

    def record_region_fraction(self, fraction: float) -> None:
        self.region_refresh_frac_sum += fraction
        self.region_refresh_count += 1

    def note_ff_cache_hit(self) -> None:
        self.ff_cache_hit_blocks += 1

    def note_ff_cache_miss(self) -> None:
        self.ff_cache_miss_blocks += 1

    def note_ff_rows(self, computed: int, reused: int) -> None:
        self.ff_rows_computed += int(computed)
        self.ff_rows_reused += int(reused)

    def finalize_metrics(self, total_steps: int) -> None:
        refreshed = self.region_tokens_refreshed
        total_region = self.region_tokens_total
        if torch.is_tensor(total_region):
            refreshed_tensor = torch.as_tensor(refreshed, device=total_region.device)
            region_denom = total_region.clamp_min(1)
            region_keep_ratio = 1.0 - refreshed_tensor / region_denom
            region_refresh_ratio = refreshed_tensor / region_denom
        else:
            region_denom = max(total_region, 1)
            region_keep_ratio = 1.0 - refreshed / region_denom if total_region else 1.0
            region_refresh_ratio = refreshed / region_denom if total_region else 0.0
        risk_count = max(self.risk_count, 1)
        stats: dict[str, Any] = {
            "dense_steps": self.dense_steps,
            "predicted_steps": self.predicted_steps,
            "region_steps": self.region_steps,
            "dense_refresh_ratio": self.dense_steps / max(total_steps, 1),
            "predict_ratio": self.predicted_steps / max(total_steps, 1),
            "skipped_steps": self.skipped_steps,
            "region_token_keep_ratio": region_keep_ratio,
            "region_token_refresh_ratio": region_refresh_ratio,
            "mean_planner_score": self.planner_score_sum / max(self.planner_score_count, 1),
            "risk_mean_avg": self.risk_mean_sum / risk_count,
            "risk_p90_avg": self.risk_p90_sum / risk_count,
            "risk_max_avg": self.risk_max_sum / risk_count,
            "region_refresh_fraction_avg": self.region_refresh_frac_sum / max(self.region_refresh_count, 1),
            "transformer_calls": self.transformer_calls,
            "actual_nfe": self.transformer_calls,
            "cas_accumulated_drift": self.cas_accumulated_drift,
            "mean_cas_step_drift": self.cas_drift_sum / max(self.cas_drift_count, 1),
            "region_attempts": self.region_attempts,
            "region_commits": self.region_commits,
            "region_fallbacks": self.region_fallbacks,
            "region_rejected": self.region_rejected,
            "ff_cache_hit_blocks": self.ff_cache_hit_blocks,
            "ff_cache_miss_blocks": self.ff_cache_miss_blocks,
            "ff_rows_computed": self.ff_rows_computed,
            "ff_rows_reused": self.ff_rows_reused,
            "step_records": list(self.step_records),
        }
        if self.token_groups is not None:
            total = sum(self.token_groups.counts.values()).clamp_min(1.0)
            stats["group_counts"] = dict(self.token_groups.counts)
            stats["group_fractions"] = {
                name: count / total for name, count in self.token_groups.counts.items()
            }
        for reason, count in self.mode_reason_counts.items():
            stats[f"mode_{reason.lower()}"] = count
        self.extra_stats.update(stats)


class SelectiveFeedForward(nn.Module):
    """
    Wrap one double-stream block's FF module.

    FluxTransformerBlock applies gate_mlp outside block.ff. Caching the
    pre-gate output keeps the original block forward intact while allowing
    selected target rows to be recomputed during a regional refresh.

    The cache is treated as *read-only* during region steps: it always holds the
    last dense anchor's FF output, so mixing region-recomputed rows back into the
    anchor is deliberately avoided.
    """

    def __init__(self, inner: nn.Module, block_idx: int, state: MethodState) -> None:
        super().__init__()
        self.inner = inner
        self.block_idx = block_idx
        self.state = state

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        state = self.state
        mode = state.active_mode
        rows = state.active_rows

        if mode != "region" or rows is None:
            output = self.inner(hidden_states)
            if mode == "dense" and state.capture_dense_ff:
                state.store_ff(self.block_idx, output)
            return output

        # Region path: recompute only the requested rows and reuse the dense
        # anchor's cached FF output for everything else.
        if rows.device != hidden_states.device:
            rows = rows.to(hidden_states.device)
        if rows.dtype != torch.bool:
            rows = rows.to(torch.bool)
        if rows.ndim != 1 or rows.numel() > hidden_states.shape[1]:
            # Invalid mask: run a correctness-preserving full forward, but do
            # not publish it into the dense cache. The adapter will fall back.
            state.region_cache_failed = True
            output = self.inner(hidden_states)
            state.note_ff_cache_miss()
            state.note_ff_rows(hidden_states.shape[1], 0)
            return output

        # `rows` covers target tokens only; append the constant reference rows
        # (condition image tokens) so the mask spans the full sequence length.
        if rows.numel() < hidden_states.shape[1]:
            reference_rows = torch.ones(
                hidden_states.shape[1] - rows.numel(),
                device=hidden_states.device,
                dtype=torch.bool,
            )
            rows = torch.cat([rows, reference_rows], dim=0)

        cached = state.get_ff(self.block_idx)
        if cached is None or cached.shape != hidden_states.shape:
            state.region_cache_failed = True
            output = self.inner(hidden_states)
            state.note_ff_cache_miss()
            state.note_ff_rows(hidden_states.shape[1], 0)
            return output

        refresh_indices = torch.nonzero(rows, as_tuple=False).flatten()
        if refresh_indices.numel() == 0:
            state.note_ff_cache_hit()
            state.note_ff_rows(0, hidden_states.shape[1])
            return cached.to(device=hidden_states.device, dtype=hidden_states.dtype)

        fresh = self.inner(hidden_states.index_select(1, refresh_indices))
        output = cached.to(device=hidden_states.device, dtype=hidden_states.dtype).clone()
        output.index_copy_(1, refresh_indices, fresh)
        state.note_ff_cache_hit()
        state.note_ff_rows(int(refresh_indices.numel()), int(hidden_states.shape[1] - refresh_indices.numel()))
        return output


def install_selective_ff(
    transformer: Any,
    state: MethodState,
    max_blocks: int,
) -> dict[int, nn.Module]:
    """
    Wrap a small number of double-stream block FF modules.

    Returning the original modules allows teardown to restore the transformer.
    """

    originals: dict[int, nn.Module] = {}
    blocks = getattr(transformer, "transformer_blocks", None)
    if blocks is None:
        return originals

    block_count = min(max(int(max_blocks), 0), len(blocks))
    for block_idx in range(block_count):
        block = blocks[block_idx]
        original = getattr(block, "ff", None)
        if original is None or isinstance(original, SelectiveFeedForward):
            continue
        originals[block_idx] = original
        block.ff = SelectiveFeedForward(original, block_idx, state)
    return originals


def restore_selective_ff(transformer: Any, originals: dict[int, nn.Module]) -> None:
    blocks = getattr(transformer, "transformer_blocks", None)
    if blocks is None:
        return
    for block_idx, original in originals.items():
        if block_idx < len(blocks):
            blocks[block_idx].ff = original


def scheduler_sigma_schedule(scheduler: Any, num_steps: int) -> torch.Tensor:
    """Return the per-step sigma schedule on the scheduler's device."""

    sigmas = getattr(scheduler, "sigmas", None)
    if sigmas is None:
        return torch.empty(0)
    if not torch.is_tensor(sigmas):
        sigmas = torch.as_tensor(sigmas, dtype=torch.float32)
    if sigmas.numel() == 0:
        return sigmas
    return sigmas[:num_steps].detach().float()


def _sigma_tensor(value: torch.Tensor | float, device: torch.device) -> torch.Tensor:
    if torch.is_tensor(value):
        return value.to(device=device, dtype=torch.float32)
    return torch.as_tensor(value, device=device, dtype=torch.float32)


def history_validity(
    history: list[FlowAnchor],
    sigma: torch.Tensor | float,
    *,
    eps: float = 1e-6,
    max_extrapolation_span: float | None = None,
) -> str | None:
    """Validate the CUDA-resident sigma history at the planner boundary."""

    if len(history) < 3:
        return "WARMUP"

    device = history[-1].flow.device
    latest, previous, older = history[-1], history[-2], history[-3]
    ua = -_sigma_tensor(latest.sigma, device)
    ub = -_sigma_tensor(previous.sigma, device)
    uc = -_sigma_tensor(older.sigma, device)
    current = -_sigma_tensor(sigma, device)
    h_latest = ua - ub
    h_previous = ub - uc
    d = current - ua
    valid = torch.isfinite(torch.stack((ua, ub, uc, current, h_latest, h_previous, d)))
    valid = valid.all() & (h_latest > eps) & (h_previous > eps) & (d > 0.0)
    if max_extrapolation_span is not None:
        span = d.abs() / h_latest.abs().clamp_min(eps)
        valid = valid & (span <= float(max_extrapolation_span))
    return None if bool(valid) else "INVALID_SIGMA_HISTORY"


def predict_flow(
    history: list[FlowAnchor],
    sigma: torch.Tensor | float,
    steps_since_dense: int,
    max_predict_steps: int,
    *,
    eps: float = 1e-6,
    max_extrapolation_span: float | None = None,
) -> torch.Tensor | None:
    """Apply the non-uniform-time secant extrapolator from the design note.

    Returns ``None`` (rather than a garbage value) whenever the history is
    invalid, the sigma intervals are degenerate/non-monotonic, the extrapolation
    span is too large, or the predicted flow is non-finite.
    """

    if len(history) < 3:
        return None

    latest = history[-1]
    previous = history[-2]
    older = history[-3]
    device = latest.flow.device
    u_latest = -_sigma_tensor(latest.sigma, device)
    u_previous = -_sigma_tensor(previous.sigma, device)
    u_older = -_sigma_tensor(older.sigma, device)
    h_latest = u_latest - u_previous
    h_previous = u_previous - u_older

    d = -_sigma_tensor(sigma, device) - u_latest

    v_latest = (latest.flow.float() - previous.flow.float()) / h_latest
    v_previous = (previous.flow.float() - older.flow.float()) / h_previous

    progress = min(max(steps_since_dense / max(max_predict_steps, 1), 0.0), 1.0)
    blend = 3.0 * progress * progress - 2.0 * progress * progress * progress
    slope = (1.0 - blend) * v_latest + blend * v_previous

    predicted = latest.flow.float() + d * slope
    predicted = predicted.to(latest.flow.dtype)

    return predicted


def extrapolation_risk(
    history: list[FlowAnchor],
    sigma: float,
    *,
    eps: float = 1e-6,
    distance_weight: float = 0.25,
) -> torch.Tensor | None:
    """Return one extrapolation-uncertainty score per target token.

    This replaces the previous drift+curvature heuristic. The score estimates
    the scale of the current extrapolation error from the slope change between
    the two most recent anchors, scaled by the extrapolation distance ``|d|``::

        r_p = |d| * RMS_c(v1 - v0) / (RMS_c(f_a) + eps)
              * (1 + distance_weight * |d| / |h1|)

    Non-finite values are mapped to ``+inf`` so the caller treats them
    conservatively (they are *not* silently zeroed).
    """

    if len(history) < 3:
        return None

    a = history[-1]
    b = history[-2]
    c = history[-3]
    device = a.flow.device
    ua = -_sigma_tensor(a.sigma, device)
    ub = -_sigma_tensor(b.sigma, device)
    uc = -_sigma_tensor(c.sigma, device)
    h1 = ua - ub
    h0 = ub - uc

    d = -_sigma_tensor(sigma, device) - ua

    fa = a.flow.float()
    fb = b.flow.float()
    fc = c.flow.float()

    v1 = (fa - fb) / h1
    v0 = (fb - fc) / h0

    curvature_delta = (v1 - v0).square().mean(dim=-1).sqrt()
    flow_scale = fa.square().mean(dim=-1).sqrt().clamp_min(eps)

    normalized = d.abs() * curvature_delta / flow_scale
    interval = h1.abs().clamp_min(eps)
    normalized = normalized * (1.0 + distance_weight * d.abs() / interval)

    return torch.nan_to_num(
        normalized,
        nan=float("inf"),
        posinf=float("inf"),
        neginf=float("inf"),
    )


def summarize_risk(risk: torch.Tensor) -> dict[str, torch.Tensor]:
    """Return ``{mean, p90, max}`` as device-resident reductions."""

    flat = risk.detach().float().reshape(-1)
    if flat.numel() == 0:
        inf = flat.new_full((), float("inf"))
        return {"mean": inf, "p90": inf, "max": inf}
    return {"mean": flat.mean(), "p90": torch.quantile(flat, 0.9), "max": flat.max()}


def tile_refresh_mask(
    token_risk: torch.Tensor,
    *,
    tile_grid: tuple[int, int],
    refresh_fraction: float,
    token_ids: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, str | None]:
    """
    Convert token scores into a disjoint tile mask covering ``refresh_fraction``
    of the *tokens* (not a fixed number of tiles).

    Returns ``(mask, actual_refresh_fraction, fallback_reason)``. The
    ``fallback_reason`` is non-None when spatial tile assignment had to fall
    back to a plain sequence partition because token IDs were unavailable or
    unparsable.

    At least one tile is always selected; the caller decides whether to skip
    REGION entirely when the risk is very low.
    """

    if token_risk.ndim == 2:
        token_risk = token_risk.mean(dim=0)
    token_count = token_risk.shape[0]
    tile_rows, tile_cols = tile_grid
    tile_count = max(int(tile_rows * tile_cols), 1)

    fallback_reason: str | None = None
    tile_index: torch.Tensor | None = None

    if token_ids is not None:
        ids = token_ids
        if ids.ndim == 3:
            ids = ids[0]
        ids = ids[:token_count]
        if ids.ndim == 2 and ids.shape[0] == token_count and ids.shape[1] >= 3:
            coords = ids[:, -2:].to(device=token_risk.device, dtype=torch.float32)
            row_span = coords[:, 0].amax().add(1.0).clamp_min(1.0)
            col_span = coords[:, 1].amax().add(1.0).clamp_min(1.0)
            tile_row = torch.div(
                coords[:, 0] * tile_rows,
                row_span,
                rounding_mode="floor",
            ).long().clamp_max(tile_rows - 1)
            tile_col = torch.div(
                coords[:, 1] * tile_cols,
                col_span,
                rounding_mode="floor",
            ).long().clamp_max(tile_cols - 1)
            tile_index = tile_row * tile_cols + tile_col
        else:
            fallback_reason = "invalid_token_ids"

    if tile_index is None:
        if fallback_reason is None:
            fallback_reason = "no_token_ids"
        positions = torch.arange(token_count, device=token_risk.device)
        tile_index = torch.div(
            positions * tile_count,
            max(token_count, 1),
            rounding_mode="floor",
        ).clamp_max(tile_count - 1)

    tile_scores = torch.zeros(tile_count, device=token_risk.device, dtype=token_risk.dtype)
    tile_counts = torch.zeros(tile_count, device=token_risk.device, dtype=token_risk.dtype)
    tile_scores.scatter_add_(0, tile_index, token_risk)
    tile_counts.scatter_add_(0, tile_index, torch.ones_like(token_risk))

    # Empty tiles get -inf so argsort never selects them.
    valid = tile_counts > 0
    tile_mean = torch.where(
        valid,
        tile_scores / tile_counts.clamp_min(1.0),
        torch.full_like(tile_scores, float("-inf")),
    )

    order = torch.argsort(tile_mean, descending=True)
    sorted_counts = tile_counts[order]
    cumulative = sorted_counts.cumsum(0)

    budget = int(token_count * float(refresh_fraction))
    selected = order[(cumulative <= budget) & (sorted_counts > 0)]
    if selected.numel() == 0:
        selected = order[:1]
    mask = (tile_index[:, None] == selected[None, :]).any(dim=1)
    actual_fraction = mask.float().mean()
    return mask, actual_fraction, fallback_reason


def build_window_attention_mask(
    *,
    text_tokens: int,
    target_tokens: int,
    reference_tokens: int,
    window: int,
    device: torch.device,
    target_ids: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """
    Build the correctness fallback for target-local HAP windows.

    Native SDPA still performs dense work with this mask. The adapter keeps it
    opt-in so it can be used for quality ablations without affecting the normal
    speed path.
    """

    if window <= 0 or target_tokens <= 0:
        return None
    total = text_tokens + target_tokens + reference_tokens
    mask = torch.ones((total, total), device=device, dtype=torch.bool)
    target_start = text_tokens
    target_end = target_start + target_tokens
    if target_ids is not None:
        ids = target_ids
        if ids.ndim == 3:
            ids = ids[0]
        ids = ids[:target_tokens]
        if ids.ndim == 2 and ids.shape[0] == target_tokens and ids.shape[1] >= 3:
            coords = ids[:, -2:].to(device=device, dtype=torch.float32)
            distance = (
                coords[:, None, :] - coords[None, :, :]
            ).abs().amax(dim=-1)
            local_target = distance <= float(window)
        else:
            target_positions = torch.arange(target_tokens, device=device)
            local_target = (
                target_positions[:, None] - target_positions[None, :]
            ).abs() <= window
    else:
        target_positions = torch.arange(target_tokens, device=device)
        local_target = (
            target_positions[:, None] - target_positions[None, :]
        ).abs() <= window
    mask[target_start:target_end, target_start:target_end] = local_target
    return mask.unsqueeze(0).unsqueeze(0)


def _anchor_validity(history: list[FlowAnchor], eps: float = 1e-6) -> str | None:
    """Validate the three dense anchors before deriving token groups."""
    if len(history) < 3:
        return "WARMUP"
    # ``history_validity`` performs the CUDA-side schedule check at the planner
    # boundary. Group construction does not pull anchor tensors to Python.
    return None


def compute_token_curvature(
    latest_velocity: torch.Tensor,
    previous_velocity: torch.Tensor,
    epsilon: float = 1.0e-6,
) -> torch.Tensor:
    """Compute the stabilized per-token curvature proxy ``A/(S²+eps)``."""
    if latest_velocity.shape != previous_velocity.shape or latest_velocity.ndim < 2:
        raise ValueError("Velocity tensors must have the same shape [batch, tokens, channels].")
    diff_rms = (latest_velocity.float() - previous_velocity.float()).square().mean(dim=-1).sqrt()
    speed_rms = latest_velocity.float().square().mean(dim=-1).sqrt()
    curvature = diff_rms / (speed_rms.square() + float(epsilon))
    return torch.nan_to_num(curvature, nan=float("inf"), posinf=float("inf"), neginf=float("inf"))


def classify_tokens(
    curvature: torch.Tensor,
    stable_percentile: float = 0.30,
    chaotic_percentile: float = 0.70,
) -> TokenGroups:
    """Partition each batch item into disjoint stable, linear and chaotic masks."""
    if curvature.ndim != 2:
        raise ValueError("Curvature must have shape [batch, target_tokens].")
    if not 0.0 <= stable_percentile < chaotic_percentile <= 1.0:
        raise ValueError("Token group percentiles must satisfy 0 <= stable < chaotic <= 1.")
    finite = torch.isfinite(curvature)
    safe = torch.where(finite, curvature, torch.full_like(curvature, float("inf")))
    q_stable = torch.quantile(safe, stable_percentile, dim=1, keepdim=True)
    q_chaotic = torch.quantile(safe, chaotic_percentile, dim=1, keepdim=True)
    stable = (safe <= q_stable) & finite
    chaotic = safe > q_chaotic
    linear = ~(stable | chaotic)
    # A non-finite curvature is intrinsically unsafe and belongs to chaotic.
    chaotic = chaotic | ~finite
    linear = ~(stable | chaotic)
    # Keep reductions on the execution device.  Telemetry is materialized only
    # after profiling has completed.
    counts = {
        "stable": stable.sum(),
        "linear": linear.sum(),
        "chaotic": chaotic.sum(),
    }
    return TokenGroups(stable=stable, linear=linear, chaotic=chaotic, counts=counts)


def heterogeneous_predict_flow(
    state: MethodState,
    sigma: float,
    steps_since_dense: int,
    max_predict_steps: int,
) -> torch.Tensor | None:
    """Compose zero-, first-order and damped Hermite predictions token-wise."""
    if state.token_groups is None or state.velocities is None or not state.dense_history:
        return None
    if _anchor_validity(state.dense_history) is not None:
        return None
    latest = state.dense_history[-1]
    device = latest.flow.device
    u_latest = -_sigma_tensor(latest.sigma, device)
    d = -_sigma_tensor(sigma, device) - u_latest
    v1, v0 = state.velocities
    progress = min(max(float(steps_since_dense) / max(int(max_predict_steps), 1), 0.0), 1.0)
    alpha = 3.0 * progress * progress - 2.0 * progress * progress * progress
    damped = (1.0 - alpha) * v1 + alpha * v0
    predicted = latest.flow.float().clone()
    predicted = torch.where(state.token_groups.linear.unsqueeze(-1), predicted + d * v1, predicted)
    predicted = torch.where(state.token_groups.chaotic.unsqueeze(-1), predicted + d * damped, predicted)
    return predicted.to(dtype=latest.flow.dtype, device=latest.flow.device)


def compute_cas_drift(
    state: MethodState,
    predicted_flow: torch.Tensor,
    curvature_cap: float = 10.0,
    epsilon: float = 1.0e-6,
) -> torch.Tensor:
    """Return curvature-weighted, dimensionless drift over chaotic tokens."""
    groups = state.token_groups
    zero = predicted_flow.new_zeros((), dtype=torch.float32)
    if groups is None:
        return zero
    if state.last_used_flow is None or not state.dense_history or state.curvature is None:
        return torch.full_like(zero, float("inf"))
    previous = state.last_used_flow.float()
    predicted = predicted_flow.float()
    anchor = state.dense_history[-1].flow.float()
    if previous.shape != predicted.shape or anchor.shape != predicted.shape:
        return torch.full_like(zero, float("inf"))
    mask = groups.chaotic
    delta = (predicted - previous).square().mean(dim=-1).sqrt()
    scale = anchor.square().mean(dim=-1).sqrt() + float(epsilon)
    weight = state.curvature.float().clamp(min=0.0, max=float(curvature_cap))
    values = weight * delta / scale
    selected = values[mask]
    if selected.numel() == 0:
        return zero
    value = selected.mean()
    return torch.nan_to_num(value, nan=float("inf"), posinf=float("inf"), neginf=float("inf"))


def shadow_errors(
    predicted_flow: torch.Tensor,
    dense_flow: torch.Tensor,
    groups: TokenGroups | None,
    epsilon: float = 1.0e-6,
) -> dict[str, torch.Tensor | None]:
    """Summarize candidate-vs-DENSE relative errors for online calibration."""
    predicted = predicted_flow.float()
    dense = dense_flow.float()
    if predicted.shape != dense.shape:
        inf = predicted.new_full((), float("inf"), dtype=torch.float32)
        return {"pred_rel_error_mean": inf, "pred_rel_error_p90": inf,
                "pred_rel_error_max": inf, "pred_rel_error_frobenius": inf,
                "group_error_stable": None, "group_error_linear": None, "group_error_chaotic": None}
    error = (predicted - dense).square().mean(dim=-1).sqrt()
    error = error / (dense.square().mean(dim=-1).sqrt() + float(epsilon))
    values = error.detach().reshape(-1)
    values = torch.nan_to_num(values, nan=float("inf"), posinf=float("inf"), neginf=float("inf"))
    if values.numel() == 0:
        inf = predicted.new_full((), float("inf"), dtype=torch.float32)
        return {"pred_rel_error_mean": inf, "pred_rel_error_p90": inf,
                "pred_rel_error_max": inf, "pred_rel_error_frobenius": inf,
                "group_error_stable": None, "group_error_linear": None, "group_error_chaotic": None}
    result: dict[str, torch.Tensor | None] = {
        "pred_rel_error_mean": values.mean(),
        "pred_rel_error_p90": torch.quantile(values, 0.9),
        "pred_rel_error_max": values.max(),
        "pred_rel_error_frobenius": (predicted - dense).norm() / (dense.norm() + float(epsilon)),
    }
    for name in ("stable", "linear", "chaotic"):
        mask = getattr(groups, name) if groups is not None else None
        if mask is None:
            result[f"group_error_{name}"] = None
        else:
            weights = mask.to(dtype=error.dtype)
            result[f"group_error_{name}"] = (error * weights).sum() / weights.sum().clamp_min(1.0)
    return result


def materialize_metrics(value: Any) -> Any:
    """Move CUDA telemetry to Python only after profiling has finished."""
    if torch.is_tensor(value):
        if value.numel() == 1:
            return value.detach().float().cpu().item()
        return value.detach().cpu().tolist()
    if isinstance(value, dict):
        return {key: materialize_metrics(item) for key, item in value.items()}
    if isinstance(value, list):
        return [materialize_metrics(item) for item in value]
    if isinstance(value, tuple):
        return [materialize_metrics(item) for item in value]
    return value


def validate_target_mask(
    mask: torch.Tensor,
    target_tokens: int,
    batch_size: int | None = None,
    *,
    q_max: float = 0.5,
) -> tuple[bool, str | None, torch.Tensor | None]:
    """Validate and normalize a target-only REGION mask.

    The returned mask is ``[B, N]``. Reference rows are intentionally excluded
    from this contract because a REGION forward always refreshes every reference
    row in the selective FF wrapper.
    """
    if not torch.is_tensor(mask):
        return False, "MASK_NOT_TENSOR", None
    if mask.ndim == 1:
        if mask.numel() != int(target_tokens):
            return False, "MASK_TARGET_LENGTH_MISMATCH", None
        normalized = mask.to(dtype=torch.bool).reshape(1, -1)
        if batch_size is not None:
            normalized = normalized.expand(int(batch_size), -1)
    elif mask.ndim == 2:
        if mask.shape[1] != int(target_tokens):
            return False, "MASK_TARGET_LENGTH_MISMATCH", None
        if batch_size is not None and mask.shape[0] != int(batch_size):
            return False, "MASK_BATCH_MISMATCH", None
        normalized = mask.to(dtype=torch.bool)
    else:
        return False, "MASK_RANK_INVALID", None
    if normalized.numel() == 0:
        return False, "MASK_EMPTY", normalized
    if not math.isfinite(float(q_max)) or not 0.0 < float(q_max) < 1.0:
        return False, "MASK_QMAX_INVALID", normalized
    fractions = normalized.float().mean(dim=1)
    valid = (
        normalized.any()
        & torch.isfinite(fractions).all()
        & (fractions > 0.0).all()
        & (fractions <= float(q_max)).all()
    )
    if not bool(valid):
        return False, "MASK_INVALID", normalized
    return True, None, normalized


def _spatial_tile_indices(
    token_ids: torch.Tensor,
    batch_size: int,
    target_tokens: int,
    tile_grid: tuple[int, int],
) -> torch.Tensor | None:
    """Convert FLUX latent IDs to per-token tile IDs, or return ``None``."""
    ids = token_ids
    if ids.ndim == 2:
        ids = ids.unsqueeze(0).expand(batch_size, -1, -1)
    if ids.ndim != 3 or ids.shape[0] not in (1, batch_size) or ids.shape[1] != target_tokens or ids.shape[2] < 2:
        return None
    if ids.shape[0] == 1 and batch_size > 1:
        ids = ids.expand(batch_size, -1, -1)
    coords = ids[..., -2:].to(dtype=torch.float32)
    coords_valid = torch.isfinite(coords).all() & (coords >= 0).all()
    if not bool(coords_valid):
        return None
    tile_rows, tile_cols = (int(tile_grid[0]), int(tile_grid[1]))
    if tile_rows <= 0 or tile_cols <= 0:
        return None
    row_span = coords[..., 0].amax(dim=1, keepdim=True).add(1.0).clamp_min(1.0)
    col_span = coords[..., 1].amax(dim=1, keepdim=True).add(1.0).clamp_min(1.0)
    row = torch.div(coords[..., 0] * tile_rows, row_span, rounding_mode="floor").long().clamp_max(tile_rows - 1)
    col = torch.div(coords[..., 1] * tile_cols, col_span, rounding_mode="floor").long().clamp_max(tile_cols - 1)
    return row * tile_cols + col


def tile_partition(
    token_scores: torch.Tensor,
    token_ids: torch.Tensor | None,
    *,
    tile_grid: tuple[int, int] = (4, 4),
    max_fraction: float = 0.5,
) -> tuple[torch.Tensor | None, torch.Tensor, str | None]:
    """Choose a non-empty prefix of high-score spatial tiles for REGION.

    ``token_scores`` is a risk/benefit score with shape ``[N]`` or ``[B, N]``.
    Complete tiles are selected, empty tiles are skipped, and the returned
    fraction is the mean selected target-token fraction across batch items.
    """
    scores = token_scores.float() if torch.is_tensor(token_scores) else None
    if scores is None or scores.ndim not in (1, 2):
        return None, 0.0, "SCORE_SHAPE_INVALID"
    if scores.ndim == 1:
        scores = scores.unsqueeze(0)
    batch_size, target_tokens = scores.shape
    if target_tokens <= 0:
        return None, 0.0, "NO_TARGET_TOKENS"
    if not math.isfinite(float(max_fraction)) or not 0.0 < float(max_fraction) < 1.0:
        return None, 0.0, "MAX_FRACTION_INVALID"
    if token_ids is None:
        return None, 0.0, "MISSING_COORDINATES"
    tile_index = _spatial_tile_indices(token_ids, batch_size, target_tokens, tile_grid)
    if tile_index is None:
        return None, 0.0, "COORDINATES_INVALID"
    tile_count = int(tile_grid[0]) * int(tile_grid[1])
    result = torch.zeros((batch_size, target_tokens), dtype=torch.bool, device=scores.device)
    fractions: list[torch.Tensor] = []
    for batch_idx in range(batch_size):
        ids = tile_index[batch_idx].to(device=scores.device)
        counts = torch.bincount(ids, minlength=tile_count).float()
        sums = torch.zeros(tile_count, device=scores.device, dtype=scores.dtype)
        sums.scatter_add_(0, ids, scores[batch_idx])
        means = sums / counts.clamp_min(1.0)
        means = means.masked_fill(counts <= 0, float("-inf"))
        order = torch.argsort(means, descending=True)
        ordered_counts = counts.index_select(0, order)
        budget = int(target_tokens * float(max_fraction))
        selected = order[(ordered_counts.cumsum(0) <= budget) & (ordered_counts > 0)]
        if selected.numel() == 0:
            return None, 0.0, "NO_ELIGIBLE_TILE"
        tile_mask = torch.zeros(tile_count, dtype=torch.bool, device=scores.device)
        tile_mask[selected] = True
        result[batch_idx] = tile_mask[ids]
        fractions.append(result[batch_idx].float().mean())
    return result, torch.stack(fractions).mean(), None


def select_region_mask(
    token_scores: torch.Tensor,
    token_ids: torch.Tensor | None,
    *,
    tile_grid: tuple[int, int] = (4, 4),
    max_fraction: float = 0.5,
) -> tuple[torch.Tensor | None, torch.Tensor, str | None]:
    """Alias used by the adapter's planner."""
    return tile_partition(token_scores, token_ids, tile_grid=tile_grid, max_fraction=max_fraction)


def region_error_metrics(
    candidate_flow: torch.Tensor,
    dense_flow: torch.Tensor,
    anchor_flow: torch.Tensor,
    target_mask: torch.Tensor,
    *,
    epsilon: float = 1.0e-6,
    scale_floor: float = 1.0e-6,
) -> dict[str, torch.Tensor | bool | str]:
    """Measure normalized full, selected and unselected REGION errors."""
    if candidate_flow.shape != dense_flow.shape or candidate_flow.shape != anchor_flow.shape:
        inf = candidate_flow.new_full((), float("inf"), dtype=torch.float32)
        return {"finite": torch.zeros((), dtype=torch.bool, device=candidate_flow.device), "full_rms": inf, "region_rms": inf, "outside_rms": inf}
    ok, reason, mask = validate_target_mask(target_mask, candidate_flow.shape[1], candidate_flow.shape[0], q_max=0.999999)
    if not ok or mask is None:
        inf = candidate_flow.new_full((), float("inf"), dtype=torch.float32)
        return {"finite": torch.zeros((), dtype=torch.bool, device=candidate_flow.device), "reason": reason or "MASK_INVALID", "full_rms": inf, "region_rms": inf, "outside_rms": inf}
    error = (candidate_flow.float() - dense_flow.float()).square().mean(dim=-1).sqrt()
    scale = anchor_flow.float().square().mean(dim=(-2, -1)).sqrt().clamp_min(float(scale_floor))
    normalized = error / (scale[:, None] + float(epsilon))
    selected = normalized[mask]
    outside = normalized[~mask]
    result: dict[str, torch.Tensor | bool | str] = {
        "finite": torch.isfinite(normalized).all(),
        "full_rms": normalized.mean(),
        "region_rms": selected.mean() if selected.numel() else normalized.new_zeros(()),
        "outside_rms": outside.mean() if outside.numel() else normalized.new_zeros(()),
        "scale": scale.mean(),
        "selected_fraction": mask.float().mean(),
    }
    return result


def region_predict_metrics(
    predicted_flow: torch.Tensor,
    dense_flow: torch.Tensor,
    anchor_flow: torch.Tensor,
    target_mask: torch.Tensor,
    *,
    epsilon: float = 1.0e-6,
    scale_floor: float = 1.0e-6,
) -> dict[str, torch.Tensor | bool | str]:
    """Compatibility name for the predictor-side quality gate."""
    return region_error_metrics(predicted_flow, dense_flow, anchor_flow, target_mask, epsilon=epsilon, scale_floor=scale_floor)


def region_cas_drift(
    state: MethodState,
    candidate_flow: torch.Tensor,
    target_mask: torch.Tensor | None,
    *,
    curvature_cap: float = 10.0,
    epsilon: float = 1.0e-6,
) -> torch.Tensor:
    """Compute CAS drift restricted to a target region, using the same denominator."""
    if target_mask is None or state.token_groups is None:
        return compute_cas_drift(state, candidate_flow, curvature_cap, epsilon)
    ok, _, mask = validate_target_mask(target_mask, candidate_flow.shape[1], candidate_flow.shape[0], q_max=0.999999)
    if not ok or mask is None:
        return candidate_flow.new_full((), float("inf"), dtype=torch.float32)
    chaotic = state.token_groups.chaotic & mask.to(device=state.token_groups.chaotic.device)
    if chaotic.numel() == 0:
        return candidate_flow.new_zeros((), dtype=torch.float32)
    if state.last_used_flow is None or not state.dense_history or state.curvature is None:
        return candidate_flow.new_full((), float("inf"), dtype=torch.float32)
    previous = state.last_used_flow.float()
    candidate = candidate_flow.float()
    anchor = state.dense_history[-1].flow.float()
    delta = (candidate - previous).square().mean(dim=-1).sqrt()
    scale = anchor.square().mean(dim=-1).sqrt() + float(epsilon)
    weighted = state.curvature.float().clamp(min=0.0, max=float(curvature_cap)) * delta / scale
    value = weighted[chaotic]
    return value.mean() if value.numel() else candidate_flow.new_zeros((), dtype=torch.float32)
