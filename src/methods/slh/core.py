from __future__ import annotations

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

    Supports:
    - Mean-normalized separable gain (`__call__`) for scale-stable SeaCache probing.
    - DC-normalized radial passband (`dc_response` & `transfer_ratio`) in [0, 1] for
      non-overshooting spectral-gated postdictive smoothing (Scheme B).
    """

    def __init__(self, height: int, width: int, device: torch.device, power_exp: float = 2.0) -> None:
        self.shape = (height, width)
        self.power_exp = float(power_exp)
        row_freq = torch.fft.fftfreq(height, device=device, dtype=torch.float32)
        col_freq = torch.fft.fftfreq(width, device=device, dtype=torch.float32)
        self.row_power = row_freq.abs().pow(self.power_exp)
        self.col_power = col_freq.abs().pow(self.power_exp)

        col_rfft = torch.fft.rfftfreq(width, device=device, dtype=torch.float32)
        radial_sq = row_freq[:, None].square() + col_rfft[None, :].square()
        self.radial_power = radial_sq.clamp_min(0.0).pow(0.5 * self.power_exp)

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

    def dc_response(self, sigma: float) -> torch.Tensor:
        """DC-normalized radial Wiener passband G_tilde(f) in [0, 1]."""
        sigma = min(max(float(sigma), 1e-6), 1.0 - 1e-6)
        signal_sq = (1.0 - sigma) ** 2
        return signal_sq / (signal_sq + (sigma**2) * self.radial_power)

    def transfer_ratio(self, sigma_k: float, sigma_b: float) -> torch.Tensor:
        """Cross-step spectral transfer ratio G_tilde_{k|b}(f) = min(1, G_k / G_b) in [0, 1]."""
        g_k = self.dc_response(sigma_k)
        g_b = self.dc_response(sigma_b).clamp_min(1e-6)
        return (g_k / g_b).clamp(0.0, 1.0)

    def rfft2_tokens(self, tokens: torch.Tensor) -> torch.Tensor:
        """Transform packed tokens [B, H*W, C] into 2D half-spectrum [B, C, H, W//2+1]."""
        spatial = tokens.transpose(1, 2).reshape(tokens.shape[0], tokens.shape[-1], *self.shape)
        return torch.fft.rfft2(spatial.float().contiguous())

    def irfft2_tokens(self, spectrum: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        """Inverse-transform half-spectrum [B, C, H, W//2+1] back to packed tokens [B, H*W, C]."""
        spatial = torch.fft.irfft2(spectrum, s=self.shape)
        return spatial.flatten(2).transpose(1, 2).to(dtype)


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


def compute_edit_weights(
    latents: torch.Tensor,
    velocity: torch.Tensor,
    sigma: float,
    reference_latents: torch.Tensor | None,
    target_grid: ImageGrid,
    ref_grid: ImageGrid | None = None,
    bg_floor: float = 0.15,
    quantile: float = 0.95,
) -> torch.Tensor | None:
    """
    Build continuous edit-salience spatial weights W(h, w) + bg_floor in [bg_floor, 1 + bg_floor]
    with shape [B, 1, H, W] from one-step Flow Matching clean estimate x0_hat = x_t - sigma * u_t.
    """
    if reference_latents is None:
        return None
    x0_hat = latents.float() - float(sigma) * velocity.float()
    ref = reference_latents.float()
    if ref.shape[1] != x0_hat.shape[1]:
        if ref_grid is None:
            return None
        ref_2d = ref.transpose(1, 2).reshape(ref.shape[0], ref.shape[-1], ref_grid.height, ref_grid.width)
        ref_2d = F.interpolate(ref_2d, size=(target_grid.height, target_grid.width), mode="bilinear", align_corners=False)
        ref = ref_2d.flatten(2).transpose(1, 2)

    diff = (x0_hat - ref).norm(dim=-1)  # [B, H*W]
    scale = torch.quantile(diff, quantile, dim=-1, keepdim=True).clamp_min(1e-6)
    salience = (diff / scale).clamp(0.0, 1.0)
    weights = salience + float(bg_floor)
    return weights.reshape(latents.shape[0], 1, target_grid.height, target_grid.width)


def smooth_interval_linear(
    proposals: list[tuple[int, torch.Tensor]],
    anchor_a: int,
    anchor_b: int,
    innovation_b: torch.Tensor,
    sigmas: list[float] | None = None,
    use_sigma_progress: bool = False,
) -> list[tuple[int, torch.Tensor]]:
    """
    PoSTCache postdictive linear smoothing:
    u_hat_k = u_tilde_k + w_{k|a,b} * r_b, for a < k < b.
    """
    smoothed: list[tuple[int, torch.Tensor]] = []
    if use_sigma_progress and sigmas is not None:
        denom = sigmas[anchor_b] - sigmas[anchor_a]
        use_sigma = abs(denom) > 1e-12
    else:
        denom = 0.0
        use_sigma = False

    step_span = float(anchor_b - anchor_a)
    for k, u_tilde_k in proposals:
        if use_sigma and sigmas is not None:
            w = max(0.0, min(1.0, (sigmas[k] - sigmas[anchor_a]) / denom))
        else:
            w = (k - anchor_a) / step_span
        u_hat_k = (u_tilde_k.float() + w * innovation_b.float()).to(u_tilde_k.dtype)
        smoothed.append((k, u_hat_k))
    return smoothed


def smooth_interval_spectral(
    proposals: list[tuple[int, torch.Tensor]],
    anchor_a: int,
    anchor_b: int,
    innovation_b: torch.Tensor,
    sigmas: list[float],
    sea_filter: SeaFilter,
    spectral_lambda: float = 1.0,
    use_sigma_progress: bool = False,
) -> list[tuple[int, torch.Tensor]]:
    """
    Scheme B: Spectral-evolution-gated postdictive smoothing.

    Modulates the backward innovation r_b in frequency domain via the DC-normalized
    cross-step transfer ratio G_tilde_{k|b}(f) in [0, 1], preventing premature
    high-frequency injection into earlier skipped steps while never overshooting low frequencies.
    """
    lam = max(0.0, min(1.0, float(spectral_lambda)))
    if lam == 0.0:
        return smooth_interval_linear(
            proposals, anchor_a, anchor_b, innovation_b, sigmas=sigmas, use_sigma_progress=use_sigma_progress
        )

    r_spectrum = sea_filter.rfft2_tokens(innovation_b)
    sigma_b = sigmas[anchor_b]
    denom = sigmas[anchor_b] - sigmas[anchor_a]
    use_sigma = use_sigma_progress and abs(denom) > 1e-12
    step_span = float(anchor_b - anchor_a)

    smoothed: list[tuple[int, torch.Tensor]] = []
    for k, u_tilde_k in proposals:
        w = max(0.0, min(1.0, (sigmas[k] - sigmas[anchor_a]) / denom)) if use_sigma else (k - anchor_a) / step_span
        ratio = sea_filter.transfer_ratio(sigmas[k], sigma_b)
        gate = (1.0 - lam) + lam * ratio
        filtered_r = sea_filter.irfft2_tokens(r_spectrum * gate, dtype=torch.float32)
        u_hat_k = (u_tilde_k.float() + w * filtered_r).to(u_tilde_k.dtype)
        smoothed.append((k, u_hat_k))
    return smoothed


def smooth_interval_high_order(
    proposals: list[tuple[int, torch.Tensor]],
    anchor_a: int,
    anchor_b: int,
    innovation_b: torch.Tensor,
    u_anchor_a: torch.Tensor,
    u_anchor_b: torch.Tensor,
    sigmas: list[float],
    prev_anchor_idx: int | None = None,
    u_anchor_prev: torch.Tensor | None = None,
    curvature_damping: float = 0.5,
    clamp_ratio: float = 0.5,
) -> list[tuple[int, torch.Tensor]]:
    """
    Scheme C1: Sigma-progress postdictive smoothing + 3-anchor damped quadratic curvature correction.

    Starts from exact sigma-progress linear smoothing (trapezoidal ODE rule), then adds a
    damped quadratic curvature term estimated from (a_prev, a, b) along the sigma axis with
    per-element overshoot clamping to prevent Runge oscillations on long intervals.
    """
    sigma_a = sigmas[anchor_a]
    sigma_b = sigmas[anchor_b]
    d_ab = sigma_b - sigma_a
    if abs(d_ab) <= 1e-12:
        return smooth_interval_linear(proposals, anchor_a, anchor_b, innovation_b)

    curvature_term: torch.Tensor | None = None
    if (
        prev_anchor_idx is not None
        and u_anchor_prev is not None
        and curvature_damping > 0.0
        and prev_anchor_idx < anchor_a
    ):
        sigma_prev = sigmas[prev_anchor_idx]
        d_prev = sigma_a - sigma_prev
        d_total = sigma_b - sigma_prev
        if abs(d_prev) > 1e-12 and abs(d_total) > 1e-12:
            v_prev = (u_anchor_a.float() - u_anchor_prev.float()) / d_prev
            v_curr = (u_anchor_b.float() - u_anchor_a.float()) / d_ab
            # Exact Lagrange quadratic weight is d_ab / d_total; scale by curvature_damping in [0, 1].
            kappa = float(curvature_damping) * (d_ab / d_total)
            curvature_term = kappa * d_ab * (v_prev - v_curr)
            if clamp_ratio > 0.0:
                bound = (u_anchor_b.float() - u_anchor_a.float()).abs() * float(clamp_ratio)
                curvature_term = curvature_term.clamp(-bound, bound)

    smoothed: list[tuple[int, torch.Tensor]] = []
    for k, u_tilde_k in proposals:
        s_k = max(0.0, min(1.0, (sigmas[k] - sigma_a) / d_ab))
        u_hat_k = u_tilde_k.float() + s_k * innovation_b.float()
        if curvature_term is not None:
            u_hat_k = u_hat_k + (s_k * (1.0 - s_k)) * curvature_term
        smoothed.append((k, u_hat_k.to(u_tilde_k.dtype)))
    return smoothed


def reintegrate_interval(
    scheduler: Any,
    x_start: torch.Tensor,
    smoothed_steps: list[tuple[int, torch.Tensor]],
    timesteps: torch.Tensor,
    sigmas_full: list[float],
) -> torch.Tensor:
    """
    Reintegrate smoothed predictions across skipped steps (a+1 .. b-1) starting from x_{a+1}.

    Uses exact fp32 Euler integration when running deterministic FlowMatchEulerDiscreteScheduler
    (avoiding scheduler state mutation), and falls back to scheduler.step with state save/restore
    for any other deterministic scheduler.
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
