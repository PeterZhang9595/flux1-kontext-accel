from __future__ import annotations

import json
import math
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Literal

import torch

from src.methods.base import BaseAdapter, DenoiseContext
from src.methods.slh.attention import (
    AttentionPlan, ImageGrid, PooledKVProcessor, PoolingLayout, PoolingState, UniformKVProcessor,
)
from src.methods.slh.core import SeaFilter, relative_l1


class Adapter(BaseAdapter):
    """SeaCache with early uniform K/V pooling and optional late windowed attention."""

    name = "slh"

    def __init__(self, cfg: dict[str, Any]) -> None:
        super().__init__(cfg)
        self.threshold = float(self.params.get("threshold", 0.3))
        self.power_exp = float(self.params.get("power_exp", 2.0))
        self.pool_steps = int(self.params.get("pool_early_steps", 10))
        self.pooling_mode = self.params.get("pooling_mode", "uniform")
        self.pool_reference = bool(self.params.get("pool_reference", False))
        self.window_batch_size = int(self.params.get("window_batch_size", 16))
        if self.window_batch_size < 1:
            raise ValueError("window_batch_size must be positive.")
        if self.pooling_mode not in ("uniform", "windowed"):
            raise ValueError("pooling_mode must be 'uniform' or 'windowed'.")
        force_step = self.params.get("force_refresh_step")
        self.force_step = int(force_step) if force_step is not None else None
        if not math.isfinite(self.threshold) or self.threshold < 0:
            raise ValueError("SeaCache threshold must be finite and nonnegative.")
        if not math.isfinite(self.power_exp) or self.power_exp <= 0:
            raise ValueError("SEA power_exp must be finite and positive.")
        if self.pool_steps < 0 or (self.force_step is not None and self.force_step < 1):
            raise ValueError("pool_early_steps must be nonnegative and force_refresh_step must be positive.")
        if self.pooling_mode == "uniform" and self.pool_steps:
            transition_step = self.pool_steps + 1
            if self.force_step is not None and self.force_step != transition_step:
                raise ValueError("The full-resolution refresh must immediately follow the uniform pooling window.")
            self.force_step = transition_step

        self._replay_rows: dict[str, dict[str, Any]] = {}
        self._replay_log = self.params.get("replay_log")
        if self._replay_log:
            with Path(self._replay_log).open(encoding="utf-8") as stream:
                for line in stream:
                    if line.strip():
                        row = json.loads(line)
                        self._replay_rows[str(row["sample_id"])] = row

        self._pool = PoolingState()
        self._original_processors: dict[str, Any] | None = None
        self._reset_sample()

    def setup(self, pipe: Any, cfg: dict[str, Any]) -> None:
        if getattr(pipe.transformer, "is_cache_enabled", False):
            raise ValueError("Disable the built-in Transformer cache when running this SeaCache adapter.")
        if not self.pool_steps:
            return
        attention_cfg = cfg.get("attention", {})
        if attention_cfg.get("backend", "native") not in ("native", "default") or attention_cfg.get(
            "fuse_qkv_projections", False
        ):
            raise ValueError("This K/V pooling implementation uses native SDPA and unfused projections.")
        originals = dict(pipe.transformer.attn_processors)
        if any(type(p).__name__ not in {"FluxAttnProcessor", "FluxAttnProcessor2_0"} for p in originals.values()):
            raise ValueError("K/V pooling requires the standard FLUX attention processors.")
        processor = UniformKVProcessor if self.pooling_mode == "uniform" else PooledKVProcessor
        pipe.transformer.set_attn_processor(
            {name: processor(original, self._pool) for name, original in originals.items()}
        )
        self._original_processors = originals

    def _reset_sample(self) -> None:
        self._pool.layout = None
        self._pool.plan = None
        self._pool.use_windows = False
        self._pool_plans: dict[str, AttentionPlan] = {}
        self._sample_id: str | None = None
        self._sample_seed: int | None = None
        self._sea_filter: SeaFilter | None = None
        self._sigmas: list[float] = []
        self._replay_steps: set[int] | None = None
        self._indicator: torch.Tensor | None = None
        self._distance = 0.0
        self._residuals: dict[str, torch.Tensor] = {}
        self._refresh_steps: list[int] = []
        self._pooled_steps: list[int] = []
        self._windowed_steps: list[int] = []
        self._skipped_steps = 0
        self._fallback_steps = 0

    def before_sample(self, pipe: Any, sample_meta: dict[str, Any]) -> None:
        super().before_sample(pipe, sample_meta)
        self._reset_sample()
        sample_id = sample_meta.get("sample_id")
        self._sample_id = str(sample_id) if sample_id is not None else None
        self._sample_seed = sample_meta.get("seed")

    def _prepare_sample(self, ctx: DenoiseContext) -> None:
        if self._replay_log and self._sample_id is not None:
            row = self._replay_rows.get(self._sample_id)
            if row is None:
                raise ValueError(f"No SeaCache replay schedule for sample {self._sample_id!r}.")
            if (row["num_inference_steps"], row["seed"], row["height"], row["width"]) != (
                len(ctx.timesteps), self._sample_seed, ctx.height, ctx.width
            ):
                raise ValueError(f"Replay metadata differs for sample {self._sample_id!r}.")
            self._replay_steps = set(row["method_metrics"]["refresh_steps"])
            total_steps = len(ctx.timesteps)
            if not {1, total_steps}.issubset(self._replay_steps) or not self._replay_steps.issubset(
                range(1, total_steps + 1)
            ):
                raise ValueError(f"Invalid refresh steps in replay for sample {self._sample_id!r}.")

        target_ids = ctx.latent_ids[: ctx.latents.shape[1]]
        target = ImageGrid.from_ids(target_ids)
        if self._replay_steps is None:
            self._sigmas = ctx.pipe.scheduler.sigmas[: len(ctx.timesteps)].tolist()
            self._sea_filter = SeaFilter(target.height, target.width, ctx.latents.device, self.power_exp)
        if self.pool_steps:
            reference_ids = ctx.latent_ids[target.size :]
            grids = (target, ImageGrid.from_ids(reference_ids)) if len(reference_ids) else (target,)
            if self.pooling_mode == "windowed" and self.pool_steps + 1 < len(ctx.timesteps):
                self._pool.layout = PoolingLayout.windowed(ctx.latent_ids, grids, self.window_batch_size)
            else:
                pool_reference = self.pooling_mode == "windowed" or self.pool_reference
                self._pool.layout = PoolingLayout.uniform(ctx.latent_ids, grids, pool_reference)

    @staticmethod
    def _embed(
        ctx: DenoiseContext, latent_input: torch.Tensor, timestep: torch.Tensor, pooled_text: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        transformer = ctx.pipe.transformer
        hidden = transformer.x_embedder(latent_input)
        model_timestep = timestep.to(hidden.dtype) * 1000
        if ctx.guidance is None:
            temb = transformer.time_text_embed(model_timestep, pooled_text)
        else:
            temb = transformer.time_text_embed(model_timestep, ctx.guidance.to(hidden.dtype) * 1000, pooled_text)
        return hidden, temb

    def _refresh(
        self,
        ctx: DenoiseContext,
        noisy_input: torch.Tensor,
        timestep: torch.Tensor,
        prompt: torch.Tensor,
        pooled_text: torch.Tensor,
        text_ids: torch.Tensor,
        branch: str,
        attention_mode: Literal["full", "uniform", "windowed"],
    ) -> torch.Tensor:
        transformer = ctx.pipe.transformer
        target_length = ctx.latents.shape[1]
        embedded_target = None

        def capture_embedding(_module: Any, _args: Any, output: torch.Tensor) -> None:
            nonlocal embedded_target
            embedded_target = output[:, :target_length]

        def capture_residual(_module: Any, args: tuple[torch.Tensor, ...]) -> None:
            assert embedded_target is not None
            self._residuals[branch] = args[0][:, :target_length] - embedded_target

        layout = self._pool.layout
        if attention_mode != "full":
            assert layout is not None
            if branch not in self._pool_plans:
                self._pool_plans[branch] = layout.plan(
                    text_ids, transformer.pos_embed,
                    bias_dtype=noisy_input.dtype if self.pooling_mode == "uniform" else None,
                )
            self._pool.plan = self._pool_plans[branch]
            self._pool.use_windows = attention_mode == "windowed"

        embedding_hook = transformer.x_embedder.register_forward_hook(capture_embedding)
        residual_hook = transformer.norm_out.register_forward_pre_hook(capture_residual)
        try:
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
        finally:
            embedding_hook.remove()
            residual_hook.remove()
            self._pool.plan = None
            self._pool.use_windows = False
        return velocity[:, :target_length]

    def _reuse(
        self, ctx: DenoiseContext, embedded: tuple[torch.Tensor, torch.Tensor], branch: str
    ) -> torch.Tensor:
        transformer = ctx.pipe.transformer
        hidden, temb = embedded
        hidden = hidden + self._residuals[branch]
        return transformer.proj_out(transformer.norm_out(hidden, temb))

    def denoise_step(
        self, step_idx: int, timestep: torch.Tensor, ctx: DenoiseContext
    ) -> torch.Tensor | None:
        if ctx.joint_attention_kwargs:
            # Delegate custom attention/LoRA kwargs to the native engine.
            self._fallback_steps += 1
            return None
        if step_idx == 0:
            self._prepare_sample(ctx)

        step = step_idx + 1
        total_steps = len(ctx.timesteps)
        forced = step in (1, total_steps, self.force_step) or not self._residuals
        latents = ctx.latents
        model_timestep = timestep.expand(latents.shape[0]).to(latents.dtype) / 1000

        def profile(name: str) -> Any:
            if ctx.profiler is None:
                return nullcontext()
            return ctx.profiler.stage(name, category="denoise_breakdown")

        cond_embedding = None
        refresh = forced
        if self._replay_steps is not None:
            refresh |= step in self._replay_steps
        elif step < total_steps:
            with profile("slh_seacache_probe_ms"):
                assert self._sea_filter is not None
                cond_embedding = self._embed(ctx, latents, model_timestep, ctx.pooled_prompt_embeds)
                hidden, temb = cond_embedding
                first_block = ctx.pipe.transformer.transformer_blocks[0]
                modulated = first_block.norm1(hidden, emb=temb)[0]
                indicator = self._sea_filter(modulated, self._sigmas[step_idx])
                if not forced and self._indicator is not None:
                    self._distance += relative_l1(indicator, self._indicator)
                    refresh = self._distance >= self.threshold or not math.isfinite(self._distance)
                self._indicator = indicator
                del modulated, hidden, temb

        attention_mode: Literal["full", "uniform", "windowed"] = "full"
        if refresh:
            cond_embedding = None
            self._distance = 0.0
            self._refresh_steps.append(step)
            # The last step always refreshes with full attention.
            if step < total_steps:
                if step <= self.pool_steps:
                    attention_mode = "uniform"
                elif self.pool_steps > 0 and self.pooling_mode == "windowed":
                    attention_mode = "windowed"
                    self._windowed_steps.append(step)
            if attention_mode != "full":
                self._pooled_steps.append(step)
            noisy_input = (
                torch.cat([latents, ctx.image_latents], dim=1) if ctx.image_latents is not None else latents
            )
        else:
            noisy_input = latents
            self._skipped_steps += 1

        with profile("denoise_dit_cond_ms"):
            if refresh:
                velocity = self._refresh(
                    ctx, noisy_input, model_timestep, ctx.prompt_embeds, ctx.pooled_prompt_embeds,
                    ctx.text_ids, "cond", attention_mode,
                )
            else:
                if cond_embedding is None:
                    cond_embedding = self._embed(ctx, latents, model_timestep, ctx.pooled_prompt_embeds)
                velocity = self._reuse(ctx, cond_embedding, "cond")

        if ctx.do_true_cfg:
            with profile("denoise_dit_uncond_ms"):
                if refresh:
                    negative_velocity = self._refresh(
                        ctx, noisy_input, model_timestep, ctx.negative_prompt_embeds,
                        ctx.negative_pooled_prompt_embeds, ctx.negative_text_ids, "uncond", attention_mode,
                    )
                else:
                    negative_embedding = self._embed(ctx, latents, model_timestep, ctx.negative_pooled_prompt_embeds)
                    negative_velocity = self._reuse(ctx, negative_embedding, "uncond")
                velocity = negative_velocity + ctx.true_cfg_scale * (velocity - negative_velocity)

        with profile("denoise_scheduler_ms"):
            return ctx.pipe.scheduler.step(velocity, timestep, latents, return_dict=False)[0]

    def after_sample(self, pipe: Any, sample_meta: dict[str, Any]) -> dict[str, Any]:
        total = len(self._refresh_steps) + self._skipped_steps + self._fallback_steps
        metrics = {
            "refresh_steps": self._refresh_steps,
            "pooled_refresh_steps": self._pooled_steps,
            "windowed_refresh_steps": self._windowed_steps,
            "skipped_steps": self._skipped_steps,
            "refresh_ratio": (len(self._refresh_steps) + self._fallback_steps) / max(total, 1),
            "fallback_steps": self._fallback_steps,
        }
        self._reset_sample()
        return metrics

    def teardown(self, pipe: Any) -> None:
        if self._original_processors is not None:
            pipe.transformer.set_attn_processor(dict(self._original_processors))
            self._original_processors = None
        self._reset_sample()
