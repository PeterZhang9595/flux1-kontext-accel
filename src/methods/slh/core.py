from __future__ import annotations

from contextlib import ExitStack, nullcontext
from dataclasses import dataclass
from typing import Any

import torch

from src.methods.base import DenoiseContext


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


def embed(
    ctx: DenoiseContext,
    latent_input: torch.Tensor,
    timestep: torch.Tensor,
    pooled_text: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    transformer = ctx.pipe.transformer
    hidden = transformer.x_embedder(latent_input)
    model_timestep = timestep.to(hidden.dtype) * 1000
    if ctx.guidance is None:
        temb = transformer.time_text_embed(model_timestep, pooled_text)
    else:
        temb = transformer.time_text_embed(model_timestep, ctx.guidance.to(hidden.dtype) * 1000, pooled_text)
    return hidden, temb


def _refresh_branch(
    ctx: DenoiseContext,
    noisy_input: torch.Tensor,
    timestep: torch.Tensor,
    prompt: torch.Tensor,
    pooled_text: torch.Tensor,
    text_ids: torch.Tensor,
    branch: str,
    residuals: dict[str, torch.Tensor] | None,
) -> torch.Tensor:
    transformer = ctx.pipe.transformer
    target_length = ctx.latents.shape[1]
    embedded_target: torch.Tensor | None = None

    def capture_embedding(_module: Any, _args: Any, output: torch.Tensor) -> None:
        nonlocal embedded_target
        embedded_target = output[:, :target_length]

    def capture_residual(_module: Any, args: tuple[torch.Tensor, ...]) -> None:
        assert embedded_target is not None and residuals is not None
        residuals[branch] = args[0][:, :target_length] - embedded_target

    with ExitStack() as stack:
        if residuals is not None:
            stack.callback(transformer.x_embedder.register_forward_hook(capture_embedding).remove)
            stack.callback(transformer.norm_out.register_forward_pre_hook(capture_residual).remove)
        velocity = transformer(
            hidden_states=noisy_input,
            timestep=timestep,
            guidance=ctx.guidance,
            pooled_projections=pooled_text,
            encoder_hidden_states=prompt,
            txt_ids=text_ids,
            img_ids=ctx.latent_ids,
            joint_attention_kwargs=ctx.joint_attention_kwargs,
            return_dict=False,
        )[0]
    return velocity[:, :target_length]


def _reuse_head(
    ctx: DenoiseContext,
    embedded: tuple[torch.Tensor, torch.Tensor],
    residual: torch.Tensor,
) -> torch.Tensor:
    transformer = ctx.pipe.transformer
    hidden, temb = embedded
    return transformer.proj_out(transformer.norm_out(hidden + residual, temb))


def predict_cached(
    ctx: DenoiseContext,
    latents: torch.Tensor,
    model_timestep: torch.Tensor,
    residuals: dict[str, torch.Tensor],
    cond_embedding: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    if cond_embedding is None:
        cond_embedding = embed(ctx, latents, model_timestep, ctx.pooled_prompt_embeds)
    velocity = _reuse_head(ctx, cond_embedding, residuals["cond"])
    if ctx.do_true_cfg:
        neg_embed = embed(ctx, latents, model_timestep, ctx.negative_pooled_prompt_embeds)
        neg_velocity = _reuse_head(ctx, neg_embed, residuals["uncond"])
        velocity = neg_velocity + ctx.true_cfg_scale * (velocity - neg_velocity)
    return velocity


def refresh(
    ctx: DenoiseContext,
    latents: torch.Tensor,
    model_timestep: torch.Tensor,
    residuals: dict[str, torch.Tensor] | None,
) -> torch.Tensor:
    noisy = torch.cat([latents, ctx.image_latents], dim=1) if ctx.image_latents is not None else latents

    def branch(label, prompt, pooled, ids):
        stage = f"denoise_dit_{label}_ms" if residuals is not None else "method_partial_refresh_ms"
        timer = (
            ctx.profiler.stage(stage, category="denoise_breakdown")
            if ctx.profiler
            else nullcontext()
        )
        with timer:
            return _refresh_branch(ctx, noisy, model_timestep, prompt, pooled, ids, label, residuals)

    velocity = branch("cond", ctx.prompt_embeds, ctx.pooled_prompt_embeds, ctx.text_ids)
    if ctx.do_true_cfg:
        neg = branch(
            "uncond", ctx.negative_prompt_embeds, ctx.negative_pooled_prompt_embeds, ctx.negative_text_ids
        )
        velocity = neg + ctx.true_cfg_scale * (velocity - neg)
    return velocity


def smooth_endpoint(
    x_next: torch.Tensor,
    proposals: list[tuple[int, torch.Tensor]],
    a: int,
    b: int,
    innovation: torch.Tensor,
    sigmas: list[float],
    observation: tuple[int, float, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Same rounding as SeaPoST: velocities in model dtype, replay accumulator in FP32."""
    x = x_next.float()
    correction = innovation.float()
    if observation is not None:
        m, weight, partial = observation
        # The base interpolation already corrects step m. Add only the remaining
        # discrepancy with a triangular weight that vanishes at both endpoints.
        if not a < m < b or proposals[m - a - 1][0] != m:
            raise ValueError("Partial observation does not match the replay interval.")
        linear = proposals[m - a - 1][1].float() + ((m - a) / (b - a)) * correction
        delta = partial.float() - linear
    for k, proposal in proposals:
        u = proposal.float() + ((k - a) / (b - a)) * correction
        if observation is not None:
            h = min((k - a) / (m - a), (b - k) / (b - m))
            u = u + (weight * h) * delta
        x = x + (sigmas[k + 1] - sigmas[k]) * u.to(proposal.dtype).float()
    return x.to(x_next.dtype)


def get_sigmas(ctx: DenoiseContext) -> list[float]:
    scheduler = ctx.pipe.scheduler
    if type(scheduler).__name__ != "FlowMatchEulerDiscreteScheduler" or getattr(
        scheduler.config, "stochastic_sampling", False
    ):
        raise ValueError("SLH requires deterministic FlowMatchEulerDiscreteScheduler.")
    sigmas = scheduler.sigmas.tolist()
    if len(sigmas) != len(ctx.timesteps) + 1:
        raise ValueError("Expected one more sigma than timesteps.")
    return sigmas
