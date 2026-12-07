"""
Core pieces for the kama acceleration adapter.

The implementation follows the three mechanisms described in the accompanying
design note:

* keep three dense target-flow anchors and extrapolate intermediate flows;
* refresh only high-risk token tiles when the extrapolation needs correction;
* reuse the gated MLP input of a few double-stream blocks for those regional
  refreshes.

The engine owns prompt encoding, latent preparation and VAE decoding. This
module therefore only contains denoising state and wrappers installed from the
adapter's setup hook.

This revision rewrites the planner risk into an *extrapolation-uncertainty*
score (rather than the previous ``predicted - last_used`` drift), rejects
invalid sigma histories instead of silently dividing by one, and exposes
per-reason / per-step observability counters.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch
from torch import nn


@dataclass
class FlowAnchor:
    """A dense target-flow sample and the scheduler sigma it was taken at.

    ``sigma`` is stored as a plain Python float on purpose: the schedule is
    known before the loop, so keeping the scalar on the CPU avoids a GPU sync
    for every validity check.
    """

    sigma: float
    flow: torch.Tensor
    step_idx: int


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
    last_sigma: float | None = None
    steps_since_dense: int = 0

    ff_cache: dict[tuple[str, int], torch.Tensor] = field(default_factory=dict)
    dense_steps: int = 0
    predicted_steps: int = 0
    region_steps: int = 0
    region_tokens_refreshed: int = 0
    region_tokens_total: int = 0
    planner_score_sum: float = 0.0
    planner_score_count: int = 0

    # --- per-reason and per-step observability ---------------------------------
    mode_reason_counts: dict[str, int] = field(default_factory=dict)
    risk_mean_sum: float = 0.0
    risk_p90_sum: float = 0.0
    risk_max_sum: float = 0.0
    risk_count: int = 0
    region_refresh_frac_sum: float = 0.0
    region_refresh_count: int = 0
    ff_cache_hit_blocks: int = 0
    ff_cache_miss_blocks: int = 0
    ff_rows_computed: int = 0
    ff_rows_reused: int = 0

    def reset(self) -> None:
        """Release all state that belongs to the preceding image."""

        self.skipped_steps = 0
        self.extra_stats.clear()
        self.active_mode = "dense"
        self.active_branch = "cond"
        self.active_rows = None
        self.capture_dense_ff = False
        self.dense_history.clear()
        self.last_used_flow = None
        self.last_sigma = None
        self.steps_since_dense = 0
        self.ff_cache.clear()
        self.dense_steps = 0
        self.predicted_steps = 0
        self.region_steps = 0
        self.region_tokens_refreshed = 0
        self.region_tokens_total = 0
        self.planner_score_sum = 0.0
        self.planner_score_count = 0
        self.mode_reason_counts.clear()
        self.risk_mean_sum = 0.0
        self.risk_p90_sum = 0.0
        self.risk_max_sum = 0.0
        self.risk_count = 0
        self.region_refresh_frac_sum = 0.0
        self.region_refresh_count = 0
        self.ff_cache_hit_blocks = 0
        self.ff_cache_miss_blocks = 0
        self.ff_rows_computed = 0
        self.ff_rows_reused = 0

    def set_transformer_mode(
        self,
        mode: str,
        *,
        branch: str,
        rows: torch.Tensor | None = None,
        capture_dense_ff: bool = False,
    ) -> None:
        self.active_mode = mode
        self.active_branch = branch
        self.active_rows = rows
        self.capture_dense_ff = capture_dense_ff

    def store_ff(self, block_idx: int, value: torch.Tensor) -> None:
        self.ff_cache[(self.active_branch, block_idx)] = value.detach()

    def get_ff(self, block_idx: int) -> torch.Tensor | None:
        return self.ff_cache.get((self.active_branch, block_idx))

    def record_flow(
        self,
        flow: torch.Tensor,
        sigma: float,
        step_idx: int,
        *,
        dense: bool,
    ) -> None:
        detached_flow = flow.detach()
        self.last_used_flow = detached_flow
        self.last_sigma = float(sigma)
        if dense:
            self.dense_history.append(
                FlowAnchor(sigma=float(sigma), flow=detached_flow, step_idx=step_idx)
            )
            if len(self.dense_history) > 3:
                del self.dense_history[:-3]
            self.steps_since_dense = 0
            self.dense_steps += 1
        else:
            self.steps_since_dense += 1

    def record_planner_score(self, score: torch.Tensor | float) -> None:
        if torch.is_tensor(score):
            value = float(score.detach().float().mean().item())
        else:
            value = float(score)
        self.planner_score_sum += value
        self.planner_score_count += 1

    def record_mode_reason(self, reason: str) -> None:
        self.mode_reason_counts[reason] = self.mode_reason_counts.get(reason, 0) + 1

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
        predicted = self.predicted_steps
        refreshed = self.region_tokens_refreshed
        total_region = self.region_tokens_total
        risk_count = max(self.risk_count, 1)

        stats: dict[str, Any] = {
            "dense_steps": self.dense_steps,
            "predicted_steps": predicted,
            "region_steps": self.region_steps,
            "dense_refresh_ratio": self.dense_steps / max(total_steps, 1),
            "skipped_steps": self.skipped_steps,
            "region_token_keep_ratio": (
                1.0 - refreshed / max(total_region, 1) if total_region else 1.0
            ),
            "region_token_refresh_ratio": (
                refreshed / max(total_region, 1) if total_region else 0.0
            ),
            "mean_planner_score": self.planner_score_sum / max(self.planner_score_count, 1),
            "risk_mean_avg": self.risk_mean_sum / risk_count,
            "risk_p90_avg": self.risk_p90_sum / risk_count,
            "risk_max_avg": self.risk_max_sum / risk_count,
            "region_refresh_fraction_avg": (
                self.region_refresh_frac_sum / max(self.region_refresh_count, 1)
            ),
            "ff_cache_hit_blocks": self.ff_cache_hit_blocks,
            "ff_cache_miss_blocks": self.ff_cache_miss_blocks,
            "ff_rows_computed": self.ff_rows_computed,
            "ff_rows_reused": self.ff_rows_reused,
        }
        # Flatten per-reason counts into `mode_<reason>` keys so a single dense
        # step is attributable to its exact cause (warmup/audit/risk/...).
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
            # Invalid mask: fall back to a full, correct forward pass.
            output = self.inner(hidden_states)
            state.note_ff_cache_miss()
            state.note_ff_rows(hidden_states.shape[1], 0)
            state.store_ff(self.block_idx, output)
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
            output = self.inner(hidden_states)
            state.note_ff_cache_miss()
            state.note_ff_rows(hidden_states.shape[1], 0)
            state.store_ff(self.block_idx, output)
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


def scheduler_sigma_schedule(scheduler: Any, num_steps: int) -> list[float]:
    """Return the per-step sigma schedule as plain floats (one GPU sync total)."""

    sigmas = getattr(scheduler, "sigmas", None)
    if sigmas is None:
        return []
    if not torch.is_tensor(sigmas):
        sigmas = torch.as_tensor(sigmas, dtype=torch.float32)
    if sigmas.numel() == 0:
        return []
    values = sigmas[:num_steps].detach().float().cpu().tolist()
    return [float(value) for value in values]


def history_validity(
    history: list[FlowAnchor],
    sigma: float,
    *,
    eps: float = 1e-6,
    max_extrapolation_span: float | None = None,
) -> str | None:
    """Return a reason string when the anchor history cannot support
    extrapolation to ``sigma``, otherwise ``None``.

    All scalars are plain floats, so this never triggers a GPU sync.
    """

    if len(history) < 3:
        return "WARMUP"

    ua = -float(history[-1].sigma)
    ub = -float(history[-2].sigma)
    uc = -float(history[-3].sigma)
    h_latest = ua - ub
    h_previous = ub - uc

    if abs(h_latest) <= eps or abs(h_previous) <= eps:
        return "INVALID_SIGMA_HISTORY"
    if h_latest <= 0.0 or h_previous <= 0.0:
        # u = -sigma must be monotonically increasing along the sampling direction.
        return "INVALID_SIGMA_HISTORY"

    d = -float(sigma) - ua
    if d <= 0.0:
        return "INVALID_SIGMA_HISTORY"

    if max_extrapolation_span is not None:
        span = abs(d) / max(abs(h_latest), eps)
        if span > float(max_extrapolation_span):
            return "EXTRAPOLATION_SPAN_TOO_LARGE"

    return None


def predict_flow(
    history: list[FlowAnchor],
    sigma: float,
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
    u_latest = -float(latest.sigma)
    u_previous = -float(previous.sigma)
    u_older = -float(older.sigma)
    h_latest = u_latest - u_previous
    h_previous = u_previous - u_older

    if abs(h_latest) <= eps or abs(h_previous) <= eps:
        return None
    if h_latest <= 0.0 or h_previous <= 0.0:
        return None

    d = -float(sigma) - u_latest
    if d <= 0.0:
        return None
    if max_extrapolation_span is not None and abs(d) / max(abs(h_latest), eps) > float(max_extrapolation_span):
        return None

    v_latest = (latest.flow.float() - previous.flow.float()) / h_latest
    v_previous = (previous.flow.float() - older.flow.float()) / h_previous

    progress = min(max(steps_since_dense / max(max_predict_steps, 1), 0.0), 1.0)
    blend = 3.0 * progress * progress - 2.0 * progress * progress * progress
    slope = (1.0 - blend) * v_latest + blend * v_previous

    predicted = latest.flow.float() + float(d) * slope
    predicted = predicted.to(latest.flow.dtype)

    if not bool(torch.isfinite(predicted).all()):
        return None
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
    ua = -float(a.sigma)
    ub = -float(b.sigma)
    uc = -float(c.sigma)
    h1 = ua - ub
    h0 = ub - uc

    if abs(h1) <= eps or abs(h0) <= eps or h1 <= 0.0 or h0 <= 0.0:
        return None

    d = -float(sigma) - ua
    if d <= 0.0:
        return None

    fa = a.flow.float()
    fb = b.flow.float()
    fc = c.flow.float()

    v1 = (fa - fb) / h1
    v0 = (fb - fc) / h0

    curvature_delta = (v1 - v0).square().mean(dim=-1).sqrt()
    flow_scale = fa.square().mean(dim=-1).sqrt().clamp_min(eps)

    normalized = abs(d) * curvature_delta / flow_scale
    interval = max(abs(h1), eps)
    normalized = normalized * (1.0 + distance_weight * abs(d) / interval)

    return torch.nan_to_num(
        normalized,
        nan=float("inf"),
        posinf=float("inf"),
        neginf=float("inf"),
    )


def summarize_risk(risk: torch.Tensor) -> dict[str, float]:
    """Return ``{mean, p90, max}`` of the per-token risk with a single GPU sync."""

    flat = risk.detach().float().reshape(-1)
    if flat.numel() == 0:
        return {"mean": float("inf"), "p90": float("inf"), "max": float("inf")}

    packed = torch.stack(
        [
            flat.mean(),
            torch.quantile(flat, 0.9),
            flat.max(),
        ]
    ).detach().cpu().tolist()
    return {"mean": float(packed[0]), "p90": float(packed[1]), "max": float(packed[2])}


def tile_refresh_mask(
    token_risk: torch.Tensor,
    *,
    tile_grid: tuple[int, int],
    refresh_fraction: float,
    token_ids: torch.Tensor | None = None,
) -> tuple[torch.Tensor, float, str | None]:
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

    target_tokens = max(1, int(round(token_count * refresh_fraction)))
    # First tile whose cumulative token count reaches the target; at least one.
    needed = min(int((cumulative < target_tokens).sum().item()) + 1, tile_count)

    selected = order[:needed]
    mask = (tile_index[:, None] == selected[None, :]).any(dim=1)
    actual_fraction = float(mask.float().mean().item())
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
