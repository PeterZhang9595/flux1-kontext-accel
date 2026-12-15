from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class ImageGrid:
    """Dense row-major spatial grid for packed FLUX.1-Kontext image tokens."""

    height: int
    width: int

    @classmethod
    def from_ids(cls, ids: torch.Tensor) -> ImageGrid:
        height, width = (int(coordinate) + 1 for coordinate in ids[-1, 1:].tolist())
        if height < 1 or width < 1 or height * width != len(ids):
            raise ValueError("Expected a dense row-major Kontext image grid.")
        return cls(height, width)

    @property
    def size(self) -> int:
        return self.height * self.width


class SeaFilter:
    """
    Spectral-Evolution-Aware (SEA) Wiener filter for packed 2D image tokens.

    Uses mean-normalized separable gain for scale-stable SeaCache online probing.
    """

    def __init__(self, height: int, width: int, device: torch.device, power_exp: float = 2.0) -> None:
        self.shape = (height, width)
        self.power_exp = float(power_exp)
        row_freq = torch.fft.fftfreq(height, device=device, dtype=torch.float32)
        col_freq = torch.fft.fftfreq(width, device=device, dtype=torch.float32)
        self.row_power = row_freq.abs().pow(self.power_exp)
        self.col_power = col_freq.abs().pow(self.power_exp)

    def __call__(self, tokens: torch.Tensor, sigma: float) -> torch.Tensor:
        """Apply mean-normalized separable SEA filter -> [B, C, H, W] float32."""
        sigma = min(max(float(sigma), 1e-6), 1.0 - 1e-6)
        signal = 1.0 - sigma
        row_gain = (signal**2 + sigma**2 * self.row_power).reciprocal()
        col_gain = (signal**2 + sigma**2 * self.col_power).reciprocal()
        row_gain = row_gain / row_gain.mean()
        col_gain = col_gain / col_gain.mean()
        gain = row_gain[:, None] * col_gain[None, : self.shape[1] // 2 + 1]

        spatial = tokens.transpose(1, 2).reshape(tokens.shape[0], tokens.shape[-1], *self.shape)
        spectrum = torch.fft.rfft2(spatial.float().contiguous())
        return torch.fft.irfft2(spectrum * gain, s=self.shape)


def relative_l1(current: torch.Tensor, previous: torch.Tensor) -> float:
    """Unweighted relative L1 distance between two spatial indicator tensors."""
    distance = (current - previous).abs().mean() / previous.abs().mean().clamp_min(1e-16)
    return float(distance.item())


def weighted_relative_l1(
    current: torch.Tensor,
    previous: torch.Tensor,
    spatial_weights: torch.Tensor | None,
) -> float:
    """
    Spatially weighted relative L1 distance.

    `current`, `previous`: [B, C, H, W] float32.
    `spatial_weights`: [B, 1, H, W] positive float32 weights (or None for unweighted).
    """
    if spatial_weights is None:
        return relative_l1(current, previous)
    num = ((current - previous).abs() * spatial_weights).mean()
    den = (previous.abs() * spatial_weights).mean().clamp_min(1e-16)
    return float((num / den).item())


def align_reference_latents(
    reference_latents: torch.Tensor,
    target_grid: ImageGrid,
    ref_grid: ImageGrid | None = None,
) -> torch.Tensor | None:
    """Resize packed reference latents to match target_grid when aspect/resolution differs."""
    ref = reference_latents.float()
    if ref.shape[1] == target_grid.size:
        return ref
    if ref_grid is None:
        return None
    ref_2d = ref.transpose(1, 2).reshape(ref.shape[0], ref.shape[-1], ref_grid.height, ref_grid.width)
    ref_2d = F.interpolate(ref_2d, size=(target_grid.height, target_grid.width), mode="bilinear", align_corners=False)
    return ref_2d.flatten(2).transpose(1, 2)


def compute_salience_from_clean(
    x0_hat: torch.Tensor,
    ref_aligned: torch.Tensor,
    cos_min: float = 0.08,
    cos_max: float = 0.45,
) -> torch.Tensor:
    """
    Compute absolute edit salience S(h, w) in [0, 1] with shape [B, H*W, 1] float32 via
    reference cosine dissimilarity d_cos = 1 - cos(x0_hat, x_ref).

    Why cosine dissimilarity instead of within-image L2 / q95:
    - In 64-d packed latent space, small background estimation noise r = ||e|| / ||x_ref||
      is quadratically suppressed (1 - cos ~ 0.5 * r^2), preventing background from getting
      pushed above 0.50.
    - Absolute scale naturally separates static local background (S ~ 0) from both local
      edited objects and global/character redraws (S ~ 1).
    """
    cos_sim = F.cosine_similarity(x0_hat.float(), ref_aligned.float(), dim=-1, eps=1e-6)
    d_cos = (1.0 - cos_sim).clamp_min(0.0)
    span = max(float(cos_max) - float(cos_min), 1e-6)
    salience = ((d_cos - float(cos_min)) / span).clamp(0.0, 1.0)
    return salience.unsqueeze(-1)  # [B, H*W, 1]


def compute_edit_salience(
    latents: torch.Tensor,
    velocity: torch.Tensor,
    sigma: float,
    reference_latents: torch.Tensor | None,
    target_grid: ImageGrid,
    ref_grid: ImageGrid | None = None,
    cos_min: float = 0.08,
    cos_max: float = 0.45,
) -> torch.Tensor | None:
    """
    Compute continuous normalized edit salience S(h, w) in [0, 1] with shape [B, H*W, 1] float32
    from one-step Flow Matching clean estimate x0_hat = x_t - sigma * u_t vs reference x_ref.
    """
    if reference_latents is None:
        return None
    x0_hat = latents.float() - float(sigma) * velocity.float()
    ref = align_reference_latents(reference_latents, target_grid, ref_grid)
    if ref is None:
        return None
    return compute_salience_from_clean(x0_hat, ref, cos_min=cos_min, cos_max=cos_max)


def salience_to_spatial_weights(
    salience_tokens: torch.Tensor | None,
    target_grid: ImageGrid,
    bg_floor: float = 0.30,
) -> torch.Tensor | None:
    """Convert token salience [B, H*W, 1] in [0, 1] into probe weights [B, 1, H, W] in [bg_floor, 1 + bg_floor]."""
    if salience_tokens is None:
        return None
    weights = salience_tokens.squeeze(-1) + float(bg_floor)
    return weights.reshape(salience_tokens.shape[0], 1, target_grid.height, target_grid.width)


def compute_edit_weights(
    latents: torch.Tensor,
    velocity: torch.Tensor,
    sigma: float,
    reference_latents: torch.Tensor | None,
    target_grid: ImageGrid,
    ref_grid: ImageGrid | None = None,
    bg_floor: float = 0.30,
    cos_min: float = 0.08,
    cos_max: float = 0.45,
) -> torch.Tensor | None:
    """Convenience wrapper returning [B, 1, H, W] edit-salience spatial weights."""
    salience = compute_edit_salience(
        latents, velocity, sigma, reference_latents, target_grid, ref_grid, cos_min=cos_min, cos_max=cos_max
    )
    return salience_to_spatial_weights(salience, target_grid, bg_floor=bg_floor)


def compute_step_gain(
    k: int,
    anchor_a: int,
    anchor_b: int,
    sigmas: list[float] | None = None,
    *,
    use_sigma_progress: bool = False,
    kriging_gain_edit: float | None = None,
    kriging_gain_bg: float | None = None,
    salience_tokens: torch.Tensor | None = None,
) -> float | torch.Tensor:
    """
    Compute the postdictive interpolation / smoothing weight w_{k|a,b} in [0, 1].

    Priority:
    1. M5 Dual-Region Kriging (when both edit/bg gains and salience_tokens are given):
       w(h, w) = S(h, w) * g_edit + (1 - S(h, w)) * g_bg  (shape [B, H*W, 1] float32).
    2. M5 Single-Region Kriging scalar (when kriging_gain_bg or kriging_gain_edit is given).
    3. Exact Flow Matching sigma-progress s_k = (sigma_k - sigma_a) / (sigma_b - sigma_a).
    4. Original PoSTCache step-index linear progress (k - a) / (b - a).
    """
    if kriging_gain_edit is not None and kriging_gain_bg is not None and salience_tokens is not None:
        g_e = float(kriging_gain_edit)
        g_b = float(kriging_gain_bg)
        return salience_tokens * g_e + (1.0 - salience_tokens) * g_b
    if kriging_gain_bg is not None:
        return float(kriging_gain_bg)
    if kriging_gain_edit is not None:
        return float(kriging_gain_edit)

    if use_sigma_progress and sigmas is not None:
        denom = sigmas[anchor_b] - sigmas[anchor_a]
        if abs(denom) > 1e-12:
            return max(0.0, min(1.0, (sigmas[k] - sigmas[anchor_a]) / denom))

    return (k - anchor_a) / float(max(anchor_b - anchor_a, 1))


def smooth_interval_velocity(
    proposals: list[tuple[int, torch.Tensor]],
    anchor_a: int,
    anchor_b: int,
    innovation_b: torch.Tensor,
    sigmas: list[float] | None = None,
    *,
    use_sigma_progress: bool = False,
    kriging_gains: dict[int, tuple[float | None, float | None]] | None = None,
    salience_tokens: torch.Tensor | None = None,
) -> list[tuple[int, torch.Tensor]]:
    """
    Velocity-space postdictive smoothing:
        u_hat_k = u_tilde_k + w_{k|a,b} * r_b, for a < k < b.

    Supports original step-index linear gain (seapost_base / plan_a), sigma-progress gain,
    and M5 dual-region / scalar Kriging gains.
    """
    smoothed: list[tuple[int, torch.Tensor]] = []
    innov_f32 = innovation_b.float()
    for k, u_tilde_k in proposals:
        g_edit, g_bg = kriging_gains[k] if (kriging_gains is not None and k in kriging_gains) else (None, None)
        w = compute_step_gain(
            k,
            anchor_a,
            anchor_b,
            sigmas,
            use_sigma_progress=use_sigma_progress,
            kriging_gain_edit=g_edit,
            kriging_gain_bg=g_bg,
            salience_tokens=salience_tokens,
        )
        u_hat_k = (u_tilde_k.float() + w * innov_f32).to(u_tilde_k.dtype)
        smoothed.append((k, u_hat_k))
    return smoothed


def smooth_interval_linear(
    proposals: list[tuple[int, torch.Tensor]],
    anchor_a: int,
    anchor_b: int,
    innovation_b: torch.Tensor,
    sigmas: list[float] | None = None,
    use_sigma_progress: bool = False,
) -> list[tuple[int, torch.Tensor]]:
    """Backward-compatible wrapper for scalar linear velocity smoothing."""
    return smooth_interval_velocity(
        proposals,
        anchor_a,
        anchor_b,
        innovation_b,
        sigmas=sigmas,
        use_sigma_progress=use_sigma_progress,
    )


def reintegrate_interval(
    scheduler: Any,
    x_start: torch.Tensor,
    smoothed_steps: list[tuple[int, torch.Tensor]],
    timesteps: torch.Tensor,
    sigmas_full: list[float],
) -> torch.Tensor:
    """
    Open-loop reintegration of smoothed velocity predictions across (a+1 .. b-1) from x_{a+1}.
    """
    if not smoothed_steps:
        return x_start

    sched_name = type(scheduler).__name__
    is_stochastic = bool(getattr(getattr(scheduler, "config", None), "stochastic_sampling", False))
    if sched_name == "FlowMatchEulerDiscreteScheduler" and not is_stochastic:
        x = x_start.float()
        for k, u_hat_k in smoothed_steps:
            dt = sigmas_full[k + 1] - sigmas_full[k]
            x = x + dt * u_hat_k.float()
        return x.to(x_start.dtype)

    saved_step_index = getattr(scheduler, "_step_index", None)
    x = x_start
    try:
        for k, u_hat_k in smoothed_steps:
            if saved_step_index is not None:
                scheduler._step_index = k
            x = scheduler.step(u_hat_k, timesteps[k], x, return_dict=False)[0]
    finally:
        if saved_step_index is not None:
            scheduler._step_index = saved_step_index
    return x


def reintegrate_residual_interval(
    scheduler: Any,
    x_start: torch.Tensor,
    skipped_indices: list[int],
    anchor_a: int,
    anchor_b: int,
    residuals_a: dict[str, torch.Tensor],
    residuals_b: dict[str, torch.Tensor],
    timesteps: torch.Tensor,
    sigmas_full: list[float],
    predict_from_residuals: Callable[[torch.Tensor, dict[str, torch.Tensor], int], torch.Tensor],
    *,
    use_sigma_progress: bool = True,
    kriging_gains: dict[int, tuple[float | None, float | None]] | None = None,
    salience_tokens: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    M3 (Res-PoST): Deep DiT residual-space postdictive smoothing + closed-loop AdaLN reintegration.

    For each skipped step k in (a+1 .. b-1):
      1. Interpolate the 3072-d DiT outer residual:
           R_hat_k = (1 - w_{k|a,b}) * R_a + w_{k|a,b} * R_b
      2. Evaluate the exact lightweight head at the *corrected* state x_hat_k and exact temb_k:
           u_hat_k = proj_out(norm_out(x_embedder(x_hat_k) + R_hat_k, temb_k))
      3. Advance x_hat_{k+1} = S_k(x_hat_k, u_hat_k, tau_k) in closed loop.
    """
    if not skipped_indices:
        return x_start

    sched_name = type(scheduler).__name__
    is_stochastic = bool(getattr(getattr(scheduler, "config", None), "stochastic_sampling", False))
    use_fast_euler = sched_name == "FlowMatchEulerDiscreteScheduler" and not is_stochastic

    branches = [b for b in residuals_a if b in residuals_b]
    x_dtype = x_start.dtype

    if use_fast_euler:
        x_f32 = x_start.float()
        for k in skipped_indices:
            g_edit, g_bg = kriging_gains[k] if (kriging_gains is not None and k in kriging_gains) else (None, None)
            w = compute_step_gain(
                k,
                anchor_a,
                anchor_b,
                sigmas_full,
                use_sigma_progress=use_sigma_progress,
                kriging_gain_edit=g_edit,
                kriging_gain_bg=g_bg,
                salience_tokens=salience_tokens,
            )
            r_hat: dict[str, torch.Tensor] = {}
            for br in branches:
                ra = residuals_a[br]
                rb = residuals_b[br]
                if isinstance(w, torch.Tensor):
                    w_cast = w.to(ra.dtype)
                    r_hat[br] = ra + w_cast * (rb - ra)
                else:
                    r_hat[br] = torch.lerp(ra, rb, float(w))
            u_hat_k = predict_from_residuals(x_f32.to(x_dtype), r_hat, k)
            dt = sigmas_full[k + 1] - sigmas_full[k]
            x_f32 = x_f32 + dt * u_hat_k.float()
        return x_f32.to(x_dtype)

    saved_step_index = getattr(scheduler, "_step_index", None)
    x = x_start
    try:
        for k in skipped_indices:
            g_edit, g_bg = kriging_gains[k] if (kriging_gains is not None and k in kriging_gains) else (None, None)
            w = compute_step_gain(
                k,
                anchor_a,
                anchor_b,
                sigmas_full,
                use_sigma_progress=use_sigma_progress,
                kriging_gain_edit=g_edit,
                kriging_gain_bg=g_bg,
                salience_tokens=salience_tokens,
            )
            r_hat = {}
            for br in branches:
                ra = residuals_a[br]
                rb = residuals_b[br]
                if isinstance(w, torch.Tensor):
                    w_cast = w.to(ra.dtype)
                    r_hat[br] = ra + w_cast * (rb - ra)
                else:
                    r_hat[br] = torch.lerp(ra, rb, float(w))
            u_hat_k = predict_from_residuals(x, r_hat, k)
            if saved_step_index is not None:
                scheduler._step_index = k
            x = scheduler.step(u_hat_k, timesteps[k], x, return_dict=False)[0]
    finally:
        if saved_step_index is not None:
            scheduler._step_index = saved_step_index
    return x


def apply_tweedie_recalibration(
    u_bar_b: torch.Tensor,
    x_tilde_b: torch.Tensor,
    x_hat_b: torch.Tensor,
    sigma_b: float,
    *,
    salience_tokens: torch.Tensor | None = None,
    alpha_bg: float = 0.5,
    alpha_edit: float = 0.15,
    sigma_min: float = 0.15,
    max_ratio: float = 0.25,
) -> torch.Tensor:
    """
    M4 (Tweedie-Recal): Zero-NFE first-order Flow-Matching / Tweedie Jacobian anchor recalibration.

    In Flow Matching, u(x_sigma, sigma) = (x_sigma - E[x_0 | x_sigma]) / sigma, so:
        du / dx_sigma = (1 / sigma) * (I - ((1 - sigma) / sigma^2) Cov(x_0 | x_sigma)).
    After postdictive reintegration moves the drifted state x_tilde_b -> x_hat_b, the stale
    prediction u_bar_b = f_theta(x_tilde_b, sigma_b) still embeds a counter-drift bias
    proportional to (1 - beta) / sigma_b * (x_tilde_b - x_hat_b). Removing it yields:
        u_hat_b = u_bar_b + (alpha(h, w) / max(sigma_b, sigma_min)) * (x_hat_b - x_tilde_b)
    where alpha_bg > alpha_edit because unedited background tokens are pinned to x_ref
    (smaller posterior Cov(x_0 | x_sigma, x_ref)).

    Runs purely on GPU with zero CPU-GPU synchronization.
    """
    if alpha_bg <= 0.0 and alpha_edit <= 0.0:
        return u_bar_b

    dx = x_hat_b.float() - x_tilde_b.float()
    inv_sigma = 1.0 / max(float(sigma_b), float(sigma_min))
    if salience_tokens is not None:
        alpha = (1.0 - salience_tokens) * float(alpha_bg) + salience_tokens * float(alpha_edit)
    else:
        alpha = float(alpha_bg)

    delta_u = (alpha * inv_sigma) * dx
    if max_ratio > 0.0:
        u_norm = u_bar_b.float().norm().clamp_min(1e-6)
        du_norm = delta_u.norm().clamp_min(1e-12)
        scale = (float(max_ratio) * u_norm / du_norm).clamp_max(1.0)
        delta_u = delta_u * scale

    return (u_bar_b.float() + delta_u).to(u_bar_b.dtype)
