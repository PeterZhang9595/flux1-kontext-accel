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
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any

import torch
from torch import nn


@dataclass
class FlowAnchor:
    """A dense target-flow sample and its scheduler sigma."""

    sigma: torch.Tensor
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
    last_sigma: torch.Tensor | None = None
    steps_since_dense: int = 0

    ff_cache: dict[tuple[str, int], torch.Tensor] = field(default_factory=dict)
    dense_steps: int = 0
    predicted_steps: int = 0
    region_steps: int = 0
    region_tokens_refreshed: int = 0
    region_tokens_total: int = 0
    planner_score_sum: float = 0.0
    planner_score_count: int = 0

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

    def update_ff_rows(self, block_idx: int, rows: torch.Tensor, value: torch.Tensor) -> None:
        key = (self.active_branch, block_idx)
        cached = self.ff_cache.get(key)
        if cached is None or cached.shape[0] != value.shape[0] or cached.shape[2] != value.shape[2]:
            self.ff_cache[key] = value.detach()
            return
        updated = cached.clone()
        updated.index_copy_(1, rows, value.detach())
        self.ff_cache[key] = updated

    def record_flow(
        self,
        flow: torch.Tensor,
        sigma: torch.Tensor,
        step_idx: int,
        *,
        dense: bool,
    ) -> None:
        detached_flow = flow.detach()
        detached_sigma = sigma.detach().reshape(())
        self.last_used_flow = detached_flow
        self.last_sigma = detached_sigma
        if dense:
            self.dense_history.append(
                FlowAnchor(
                    sigma=detached_sigma,
                    flow=detached_flow,
                    step_idx=step_idx,
                )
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

    def finalize_metrics(self, total_steps: int) -> None:
        predicted = self.predicted_steps
        refreshed = self.region_tokens_refreshed
        total_region = self.region_tokens_total
        self.extra_stats.update(
            {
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
                "mean_planner_score": (
                    self.planner_score_sum / max(self.planner_score_count, 1)
                ),
            }
        )


class SelectiveFeedForward(nn.Module):
    """
    Wrap one double-stream block's FF module.

    FluxTransformerBlock applies gate_mlp outside block.ff. Caching the
    pre-gate output keeps the original block forward intact while allowing
    selected target rows to be recomputed during a regional refresh.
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

        if rows.device != hidden_states.device:
            rows = rows.to(hidden_states.device)
        if rows.ndim != 1 or rows.numel() > hidden_states.shape[1]:
            return self.inner(hidden_states)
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
            state.store_ff(self.block_idx, output)
            return output

        refresh_indices = torch.nonzero(rows, as_tuple=False).flatten()
        if refresh_indices.numel() == 0:
            return cached.to(device=hidden_states.device, dtype=hidden_states.dtype)

        fresh = self.inner(hidden_states.index_select(1, refresh_indices))
        output = cached.to(device=hidden_states.device, dtype=hidden_states.dtype).clone()
        output.index_copy_(1, refresh_indices, fresh)
        state.update_ff_rows(self.block_idx, refresh_indices, fresh)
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


def scheduler_sigma(
    scheduler: Any,
    step_idx: int,
    timestep: torch.Tensor,
) -> torch.Tensor:
    """Read the sigma aligned with a timestep without assuming t equals sigma."""

    sigmas = getattr(scheduler, "sigmas", None)
    if sigmas is not None:
        if not torch.is_tensor(sigmas):
            sigmas = torch.as_tensor(sigmas, device=timestep.device)
        if sigmas.numel() > 0:
            index = min(step_idx, sigmas.numel() - 1)
            return sigmas[index].to(device=timestep.device, dtype=torch.float32).reshape(())
    return timestep.detach().float().reshape(()) / 1000.0


def _safe_scalar_ratio(numerator: torch.Tensor, denominator: torch.Tensor, eps: float) -> torch.Tensor:
    return numerator / denominator.clamp_min(eps)


def predict_flow(
    history: list[FlowAnchor],
    sigma: torch.Tensor,
    steps_since_dense: int,
    max_predict_steps: int,
) -> torch.Tensor | None:
    """Apply the non-uniform-time secant extrapolator from the design note."""

    if len(history) < 2:
        return None

    latest = history[-1]
    previous = history[-2]
    u_latest = -latest.sigma
    u_previous = -previous.sigma
    h_latest = u_latest - u_previous
    safe_h_latest = torch.where(h_latest.abs() > 1e-6, h_latest, torch.ones_like(h_latest))
    v_latest = (latest.flow - previous.flow) / safe_h_latest

    if len(history) >= 3:
        older = history[-3]
        u_older = -older.sigma
        h_previous = u_previous - u_older
        safe_h_previous = torch.where(h_previous.abs() > 1e-6, h_previous, torch.ones_like(h_previous))
        v_previous = (previous.flow - older.flow) / safe_h_previous
    else:
        v_previous = v_latest

    d = -sigma - u_latest
    progress = min(max(steps_since_dense / max(max_predict_steps, 1), 0.0), 1.0)
    blend = 3.0 * progress * progress - 2.0 * progress * progress * progress
    slope = (1.0 - blend) * v_latest + blend * v_previous
    return latest.flow + d.to(latest.flow.dtype) * slope


def flow_risk(
    history: list[FlowAnchor],
    predicted_flow: torch.Tensor,
    last_used_flow: torch.Tensor | None,
    eps: float = 1e-5,
) -> torch.Tensor:
    """Return one normalized risk value per target token."""

    if last_used_flow is None or last_used_flow.shape != predicted_flow.shape:
        drift = torch.ones(
            predicted_flow.shape[:2],
            device=predicted_flow.device,
            dtype=torch.float32,
        )
    else:
        drift_norm = predicted_flow.float().sub(last_used_flow.float()).square().mean(dim=-1).sqrt()
        base_norm = last_used_flow.float().square().mean(dim=-1).sqrt()
        drift = _safe_scalar_ratio(drift_norm, base_norm, eps)

    if len(history) >= 3:
        latest = history[-1]
        previous = history[-2]
        older = history[-3]
        h_latest = (-latest.sigma) - (-previous.sigma)
        h_previous = (-previous.sigma) - (-older.sigma)
        h_latest = torch.where(h_latest.abs() > 1e-6, h_latest, torch.ones_like(h_latest))
        h_previous = torch.where(h_previous.abs() > 1e-6, h_previous, torch.ones_like(h_previous))
        slope_latest = (latest.flow.float() - previous.flow.float()) / h_latest
        slope_previous = (previous.flow.float() - older.flow.float()) / h_previous
        acceleration = slope_latest - slope_previous
        velocity_norm = slope_latest.square().mean(dim=-1).sqrt()
        curvature = _safe_scalar_ratio(
            acceleration.square().mean(dim=-1).sqrt(),
            velocity_norm,
            eps,
        )
    else:
        curvature = torch.zeros_like(drift)

    return drift + 0.5 * curvature


def tile_refresh_mask(
    token_risk: torch.Tensor,
    *,
    tile_grid: tuple[int, int],
    refresh_fraction: float,
    token_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    Convert token scores into a 4x4-style disjoint tile mask.

    When latent image IDs are available, tile assignment uses their row and
    column coordinates. This preserves spatial regions for non-square buckets.
    A sequence partition is used only when IDs are unavailable.
    """

    if token_risk.ndim == 2:
        token_risk = token_risk.mean(dim=0)
    token_count = token_risk.shape[0]
    tile_count = max(int(tile_grid[0] * tile_grid[1]), 1)
    refresh_count = max(1, min(tile_count, int(math.ceil(tile_count * refresh_fraction))))

    if token_ids is not None:
        ids = token_ids
        if ids.ndim == 3:
            ids = ids[0]
        ids = ids[:token_count]
        if ids.ndim == 2 and ids.shape[0] == token_count and ids.shape[1] >= 3:
            coords = ids[:, -2:].to(device=token_risk.device, dtype=torch.float32)
            row_span = coords[:, 0].amax().add(1.0).clamp_min(1.0)
            col_span = coords[:, 1].amax().add(1.0).clamp_min(1.0)
            tile_rows, tile_cols = tile_grid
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
            token_ids = None

    if token_ids is None:
        positions = torch.arange(token_count, device=token_risk.device)
        tile_index = torch.div(
            positions * tile_count,
            max(token_count, 1),
            rounding_mode="floor",
        ).clamp_max(tile_count - 1)

    tile_scores = torch.zeros(tile_count, device=token_risk.device, dtype=token_risk.dtype)
    tile_counts = torch.zeros_like(tile_scores)
    tile_scores.scatter_add_(0, tile_index, token_risk)
    tile_counts.scatter_add_(0, tile_index, torch.ones_like(token_risk))
    tile_scores = tile_scores / tile_counts.clamp_min(1.0)
    selected = torch.topk(tile_scores, refresh_count, largest=True).indices
    return (tile_index[:, None] == selected[None, :]).any(dim=1)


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
