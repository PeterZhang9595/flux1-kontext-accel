from __future__ import annotations

import json
import logging
import math
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import torch

from src.methods.base import BaseAdapter, DenoiseContext
from src.methods.slh.core import (
    ImageGrid,
    SeaFilter,
    compute_edit_weights,
    reintegrate_interval,
    relative_l1,
    smooth_interval_high_order,
    smooth_interval_linear,
    smooth_interval_spectral,
    weighted_relative_l1,
)
from src.methods.slh.pvr import (
    PVRProfile,
    build_analytical_kernel,
    build_sliding_windows,
    calibrate_flex_threshold,
    default_dense_prefix,
    resize_anchors,
    select_pvr_anchors,
)

logger = logging.getLogger(__name__)

VALID_VARIANTS = ("seacache", "seapost_base", "plan_a", "plan_b", "plan_c", "plan_abc")
VALID_PLAN_A_MODES = ("sliding", "flex", "static_pvr")


class Adapter(BaseAdapter):
    """
    Unified SeaCache + PoSTCache adapter for FLUX.1-Kontext.

    Variants (set via `method.params.variant`):
    - `seacache`:     Pure forward online SeaCache (no postdictive smoothing).
    - `seapost_base`: Line 2 baseline — online SeaCache anchors + original PoSTCache step-index linear smoothing.
    - `plan_a`:       Scheme A — Edit-salience PVR skeleton + threshold-free online edit-salience adaptive anchors.
    - `plan_b`:       Scheme B — SeaCache + PoSTCache + spectral-evolution-gated smoothing G_tilde_{k|b}(f).
    - `plan_c`:       Scheme C — SeaCache + PoSTCache + sigma-progress 3-anchor high-order smoothing + free residual anchor recalibration.
    - `plan_abc`:     Combined Schemes A + B + C.
    """

    name = "slh"

    def __init__(self, cfg: dict[str, Any]) -> None:
        super().__init__(cfg)
        self.variant = str(self.params.get("variant", "seapost_base")).strip().lower()
        if self.variant not in VALID_VARIANTS:
            raise ValueError(f"Unsupported variant {self.variant!r}. Choose from {VALID_VARIANTS}.")

        # Shared SeaCache parameters
        self.threshold = float(self.params.get("threshold", 0.3))
        self.power_exp = float(self.params.get("power_exp", 2.0))
        if not math.isfinite(self.threshold) or self.threshold < 0:
            raise ValueError("threshold must be finite and nonnegative.")
        if not math.isfinite(self.power_exp) or self.power_exp <= 0:
            raise ValueError("power_exp must be finite and positive.")

        # Scheme A parameters (Edit-Salience PVR + adaptive scheduling)
        self.budget_steps = int(self.params.get("budget_steps", 16))
        if self.budget_steps < 2:
            raise ValueError("budget_steps must be at least 2.")
        dense_prefix = self.params.get("dense_prefix")
        self.dense_prefix = int(dense_prefix) if dense_prefix is not None else None
        self.plan_a_mode = str(self.params.get("plan_a_mode", "sliding")).strip().lower()
        if self.plan_a_mode not in VALID_PLAN_A_MODES:
            raise ValueError(f"plan_a_mode must be one of {VALID_PLAN_A_MODES}.")
        self.profile_path = self.params.get("profile_path")
        self.use_edit_kernel = bool(self.params.get("use_edit_kernel", True))
        self.edit_bg_floor = float(self.params.get("edit_bg_floor", 0.15))
        self.temporal_power = float(self.params.get("temporal_power", 0.5))
        self.slide_radius = int(self.params.get("slide_radius", 2))
        self.surge_ratio = float(self.params.get("surge_ratio", 1.25))
        self.flex_steps = int(self.params.get("flex_steps", 3))

        # Scheme B parameters (Spectral-gated postdictive smoothing)
        self.spectral_lambda = float(self.params.get("spectral_lambda", 1.0))

        # Scheme C parameters (Sigma-progress high-order smoothing + free residual recalibration)
        self.curvature_damping = float(self.params.get("curvature_damping", 0.5))
        self.clamp_ratio = float(self.params.get("clamp_ratio", 0.5))
        self.recalibrate_anchor = bool(self.params.get("recalibrate_anchor", True))

        # Optional deterministic replay log for matched-schedule comparisons
        self._replay_rows: dict[str, dict[str, Any]] = {}
        self._replay_log = self.params.get("replay_log")
        if self._replay_log:
            with Path(self._replay_log).open(encoding="utf-8") as stream:
                for line in stream:
                    if line.strip():
                        row = json.loads(line)
                        self._replay_rows[str(row["sample_id"])] = row

        # Derived capability flags per variant
        # All PoSTCache variants strictly lock `budget_steps` via PVR (matching PoSTCache paper):
        # - seapost_base / plan_b / plan_c: standard static full-image PVR (identical anchor steps!)
        # - plan_a / plan_abc:              edit-salience PVR (K_edit) + adaptive sliding/flex anchors
        # - seacache:                       pure forward online threshold SeaCache
        self._use_smoothing = self.variant != "seacache"
        self._use_pvr = self.variant != "seacache"
        self._effective_pvr_mode = self.plan_a_mode if self.variant in ("plan_a", "plan_abc") else "static_pvr"
        self._effective_edit_kernel = self.use_edit_kernel if self.variant in ("plan_a", "plan_abc") else False
        self._use_edit_weights = self.variant in ("plan_a", "plan_abc") and self._effective_pvr_mode != "static_pvr"
        self._use_spectral_smooth = self.variant in ("plan_b", "plan_abc")
        self._use_high_order = self.variant in ("plan_c", "plan_abc")
        self._use_recalibration = self.variant in ("plan_c", "plan_abc") and self.recalibrate_anchor

        # Load offline PVR profile once if available
        self._profile: PVRProfile | None = None
        self._warned_no_profile = False
        if self._use_pvr and self.profile_path:
            p = Path(str(self.profile_path))
            if p.is_file():
                self._profile = PVRProfile.load(p)
            else:
                logger.warning(
                    "PVR profile not found at %s; falling back to analytical sigma-space kernel. "
                    "Run `python -m src.methods.slh.calibrate` to build an empirical Kontext profile.",
                    p,
                )
                self._warned_no_profile = True

        self._reset_sample()

    def setup(self, pipe: Any, cfg: dict[str, Any]) -> None:
        if getattr(pipe.transformer, "is_cache_enabled", False):
            raise ValueError("Disable the built-in Transformer cache when running the SLH adapter.")

    def _reset_sample(self) -> None:
        self._sample_id: str | None = None
        self._sample_seed: int | None = None
        self._target_grid: ImageGrid | None = None
        self._ref_grid: ImageGrid | None = None
        self._sea_filter: SeaFilter | None = None
        self._sigmas_full: list[float] = []
        self._replay_steps: set[int] | None = None

        # Online SeaCache state
        self._indicator: torch.Tensor | None = None
        self._distance: float = 0.0
        self._residuals: dict[str, torch.Tensor] = {}
        self._edit_weights: torch.Tensor | None = None

        # Scheme A PVR scheduling state
        self._fixed_anchors: set[int] = set()
        self._sliding_windows: list[tuple[int, int, int]] = []
        self._active_win_idx: int = 0
        self._window_dists: list[float] = []
        self._interval_dists: list[float] = []
        self._flex_threshold: float = self.threshold
        self._flex_used: int = 0

        # PoSTCache smoothing & anchor history state
        self._anchor_idx: int | None = None
        self._anchor_u: torch.Tensor | None = None
        self._prev_anchor_idx: int | None = None
        self._prev_anchor_u: torch.Tensor | None = None
        self._anchor_next_latents: torch.Tensor | None = None
        self._skipped_proposals: list[tuple[int, torch.Tensor]] = []

        # Telemetry
        self._refresh_steps: list[int] = []
        self._skipped_steps: int = 0
        self._fallback_steps: int = 0
        self._smoothed_intervals: int = 0
        self._smoothed_steps: int = 0
        self._recalibrated_anchors: int = 0

    def before_sample(self, pipe: Any, sample_meta: dict[str, Any]) -> None:
        super().before_sample(pipe, sample_meta)
        self._reset_sample()
        sample_id = sample_meta.get("sample_id")
        self._sample_id = str(sample_id) if sample_id is not None else None
        self._sample_seed = sample_meta.get("seed")

    def _prepare_sample(self, ctx: DenoiseContext) -> None:
        total_steps = len(ctx.timesteps)
        if self._replay_log and self._sample_id is not None:
            row = self._replay_rows.get(self._sample_id)
            if row is None:
                raise ValueError(f"No replay schedule for sample {self._sample_id!r}.")
            if (row["num_inference_steps"], row["seed"], row["height"], row["width"]) != (
                total_steps,
                self._sample_seed,
                ctx.height,
                ctx.width,
            ):
                raise ValueError(f"Replay metadata differs for sample {self._sample_id!r}.")
            self._replay_steps = set(row["method_metrics"]["refresh_steps"])
            if not {1, total_steps}.issubset(self._replay_steps) or not self._replay_steps.issubset(
                range(1, total_steps + 1)
            ):
                raise ValueError(f"Invalid refresh steps in replay for sample {self._sample_id!r}.")

        target_len = ctx.latents.shape[1]
        self._target_grid = ImageGrid.from_ids(ctx.latent_ids[:target_len])
        ref_ids = ctx.latent_ids[target_len:]
        self._ref_grid = ImageGrid.from_ids(ref_ids) if len(ref_ids) > 0 else None

        raw_sigmas = ctx.pipe.scheduler.sigmas.tolist()
        if len(raw_sigmas) >= total_steps + 1:
            self._sigmas_full = [float(s) for s in raw_sigmas[: total_steps + 1]]
        else:
            self._sigmas_full = [float(s) for s in raw_sigmas[:total_steps]] + [0.0]

        self._sea_filter = SeaFilter(
            self._target_grid.height,
            self._target_grid.width,
            ctx.latents.device,
            self.power_exp,
        )

        if self._use_pvr and self._replay_steps is None:
            self._setup_pvr_schedule(total_steps)

    def _setup_pvr_schedule(self, total_steps: int) -> None:
        if self._profile is not None:
            kernel = self._profile.kernel_edit if self._effective_edit_kernel else self._profile.kernel_full
            prof_steps = self._profile.num_steps
            prof_sigmas = self._profile.sigmas
            traces = self._profile.sea_edit_dists
        else:
            if not self._warned_no_profile:
                logger.warning(
                    "Running %s without an offline PVR profile; using analytical sigma-space kernel.",
                    self.variant,
                )
                self._warned_no_profile = True
            kernel = build_analytical_kernel(self._sigmas_full)
            prof_steps = total_steps
            prof_sigmas = self._sigmas_full
            traces = []

        budget = min(self.budget_steps, total_steps)
        prefix = default_dense_prefix(budget, prof_steps) if self.dense_prefix is None else self.dense_prefix
        prefix = max(1, min(prefix, budget - 1))

        if self._effective_pvr_mode == "flex":
            eff_flex = max(0, min(self.flex_steps, budget - prefix - 1))
            base_budget = budget - eff_flex
            base_anchors = select_pvr_anchors(
                kernel,
                base_budget,
                prof_sigmas,
                dense_prefix=min(prefix, base_budget - 1),
                temporal_power=self.temporal_power,
            )
            base_anchors = resize_anchors(base_anchors, prof_steps, total_steps)
            self._fixed_anchors = set(base_anchors)
            self._sliding_windows = []
            if traces and eff_flex > 0 and prof_steps == total_steps:
                self._flex_threshold = calibrate_flex_threshold(
                    traces, self._fixed_anchors, total_steps, budget, eff_flex
                )
            else:
                self._flex_threshold = self.threshold
        else:
            anchors = select_pvr_anchors(
                kernel,
                budget,
                prof_sigmas,
                dense_prefix=prefix,
                temporal_power=self.temporal_power,
            )
            anchors = resize_anchors(anchors, prof_steps, total_steps)
            if self._effective_pvr_mode == "sliding":
                scaled_prefix = max(1, int(round(prefix * total_steps / max(prof_steps, 1))))
                self._fixed_anchors, self._sliding_windows = build_sliding_windows(
                    anchors, total_steps, scaled_prefix, radius=self.slide_radius
                )
            else:
                self._fixed_anchors = set(anchors)
                self._sliding_windows = []

    @staticmethod
    def _embed(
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
        self,
        ctx: DenoiseContext,
        noisy_input: torch.Tensor,
        timestep: torch.Tensor,
        prompt: torch.Tensor,
        pooled_text: torch.Tensor,
        text_ids: torch.Tensor,
        branch: str,
    ) -> torch.Tensor:
        transformer = ctx.pipe.transformer
        target_length = ctx.latents.shape[1]
        embedded_target: torch.Tensor | None = None

        def capture_embedding(_module: Any, _args: Any, output: torch.Tensor) -> None:
            nonlocal embedded_target
            embedded_target = output[:, :target_length]

        def capture_residual(_module: Any, args: tuple[torch.Tensor, ...]) -> None:
            assert embedded_target is not None
            self._residuals[branch] = args[0][:, :target_length] - embedded_target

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
        return velocity[:, :target_length]

    def _reuse_branch(
        self,
        ctx: DenoiseContext,
        embedded: tuple[torch.Tensor, torch.Tensor],
        branch: str,
    ) -> torch.Tensor:
        transformer = ctx.pipe.transformer
        hidden, temb = embedded
        hidden = hidden + self._residuals[branch]
        return transformer.proj_out(transformer.norm_out(hidden, temb))

    def _predict_reuse_velocity(
        self,
        ctx: DenoiseContext,
        latents: torch.Tensor,
        model_timestep: torch.Tensor,
        cond_embedding: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        if cond_embedding is None:
            cond_embedding = self._embed(ctx, latents, model_timestep, ctx.pooled_prompt_embeds)
        velocity = self._reuse_branch(ctx, cond_embedding, "cond")
        if ctx.do_true_cfg:
            neg_embed = self._embed(ctx, latents, model_timestep, ctx.negative_pooled_prompt_embeds)
            neg_velocity = self._reuse_branch(ctx, neg_embed, "uncond")
            velocity = neg_velocity + ctx.true_cfg_scale * (velocity - neg_velocity)
        return velocity

    def _decide_pvr_refresh(self, step_idx: int, step_dist: float | None) -> bool:
        if step_idx in self._fixed_anchors:
            self._distance = 0.0
            return True

        if self._effective_pvr_mode == "static_pvr":
            return False

        if self._effective_pvr_mode == "sliding":
            # Advance past any expired windows (safety guard)
            while self._active_win_idx < len(self._sliding_windows) and step_idx > self._sliding_windows[self._active_win_idx][2]:
                self._active_win_idx += 1
                self._window_dists.clear()

            if self._active_win_idx >= len(self._sliding_windows):
                if step_dist is not None:
                    self._interval_dists.append(step_dist)
                return False

            lo, _center, hi = self._sliding_windows[self._active_win_idx]
            if step_idx < lo:
                if step_dist is not None:
                    self._interval_dists.append(step_dist)
                return False

            # Inside active sliding window [lo, hi]: guaranteed trigger at hi, or early on edit-salience surge.
            trigger = step_idx >= hi
            if not trigger and step_dist is not None:
                self._window_dists.append(step_dist)
                baseline = (
                    sum(self._interval_dists) / len(self._interval_dists)
                    if self._interval_dists
                    else (sum(self._window_dists) / len(self._window_dists))
                )
                is_surge = baseline > 1e-12 and step_dist >= self.surge_ratio * baseline
                is_post_peak = len(self._window_dists) >= 2 and step_dist < self._window_dists[-2]
                if is_surge or is_post_peak:
                    trigger = True

            if trigger:
                self._active_win_idx += 1
                self._window_dists.clear()
                return True
            return False

        # plan_a_mode == "flex"
        if step_dist is not None:
            self._distance += step_dist
            if self._flex_used < self.flex_steps and self._distance >= self._flex_threshold:
                self._flex_used += 1
                self._distance = 0.0
                return True
        return False

    def _smooth_and_reintegrate(
        self,
        ctx: DenoiseContext,
        step_idx: int,
        u_bar_b: torch.Tensor,
        u_tilde_b: torch.Tensor,
    ) -> torch.Tensor:
        assert self._anchor_idx is not None
        assert self._anchor_u is not None
        assert self._anchor_next_latents is not None
        assert self._sea_filter is not None

        innovation_b = u_bar_b - u_tilde_b
        if self.variant == "plan_b":
            smoothed = smooth_interval_spectral(
                self._skipped_proposals,
                self._anchor_idx,
                step_idx,
                innovation_b,
                sigmas=self._sigmas_full,
                sea_filter=self._sea_filter,
                spectral_lambda=self.spectral_lambda,
                use_sigma_progress=False,
            )
        elif self.variant == "plan_c":
            smoothed = smooth_interval_high_order(
                self._skipped_proposals,
                self._anchor_idx,
                step_idx,
                innovation_b,
                u_anchor_a=self._anchor_u,
                u_anchor_b=u_bar_b,
                sigmas=self._sigmas_full,
                prev_anchor_idx=self._prev_anchor_idx,
                u_anchor_prev=self._prev_anchor_u,
                curvature_damping=self.curvature_damping,
                clamp_ratio=self.clamp_ratio,
            )
        elif self.variant == "plan_abc":
            # Combine spectral-gated innovation (Scheme B) with sigma-progress + damped curvature (Scheme C)
            base_smoothed = smooth_interval_spectral(
                self._skipped_proposals,
                self._anchor_idx,
                step_idx,
                innovation_b,
                sigmas=self._sigmas_full,
                sea_filter=self._sea_filter,
                spectral_lambda=self.spectral_lambda,
                use_sigma_progress=True,
            )
            smoothed = smooth_interval_high_order(
                base_smoothed,
                self._anchor_idx,
                step_idx,
                torch.zeros_like(innovation_b),
                u_anchor_a=self._anchor_u,
                u_anchor_b=u_bar_b,
                sigmas=self._sigmas_full,
                prev_anchor_idx=self._prev_anchor_idx,
                u_anchor_prev=self._prev_anchor_u,
                curvature_damping=self.curvature_damping,
                clamp_ratio=self.clamp_ratio,
            )
        else:
            # seapost_base & plan_a: original PoSTCache step-index linear smoothing
            smoothed = smooth_interval_linear(
                self._skipped_proposals,
                self._anchor_idx,
                step_idx,
                innovation_b,
                sigmas=self._sigmas_full,
                use_sigma_progress=False,
            )

        x_hat_b = reintegrate_interval(
            ctx.pipe.scheduler,
            self._anchor_next_latents,
            smoothed,
            ctx.timesteps,
            self._sigmas_full,
        )
        self._smoothed_intervals += 1
        self._smoothed_steps += len(smoothed)
        return x_hat_b

    def denoise_step(
        self,
        step_idx: int,
        timestep: torch.Tensor,
        ctx: DenoiseContext,
    ) -> torch.Tensor | None:
        if ctx.joint_attention_kwargs:
            self._fallback_steps += 1
            return None
        if step_idx == 0:
            self._prepare_sample(ctx)

        step = step_idx + 1
        total_steps = len(ctx.timesteps)
        forced = step in (1, total_steps) or not self._residuals
        latents = ctx.latents
        model_timestep = timestep.expand(latents.shape[0]).to(latents.dtype) / 1000

        def profile(name: str) -> Any:
            if ctx.profiler is None:
                return nullcontext()
            return ctx.profiler.stage(name, category="denoise_breakdown")

        need_probe = (
            self._replay_steps is None
            and step < total_steps
            and not (self._use_pvr and self._effective_pvr_mode == "static_pvr")
        )
        cond_embedding: tuple[torch.Tensor, torch.Tensor] | None = None
        step_dist: float | None = None

        if need_probe:
            with profile("slh_seacache_probe_ms"):
                assert self._sea_filter is not None
                cond_embedding = self._embed(ctx, latents, model_timestep, ctx.pooled_prompt_embeds)
                hidden, temb = cond_embedding
                first_block = ctx.pipe.transformer.transformer_blocks[0]
                modulated = first_block.norm1(hidden, emb=temb)[0]
                indicator = self._sea_filter(modulated, self._sigmas_full[step_idx])
                if self._indicator is not None:
                    weights = self._edit_weights if self._use_edit_weights else None
                    step_dist = weighted_relative_l1(indicator, self._indicator, weights)
                self._indicator = indicator
                del modulated, hidden, temb

        # Decide refresh vs skip
        if forced:
            refresh = True
        elif self._replay_steps is not None:
            refresh = step in self._replay_steps
        elif self._use_pvr:
            refresh = self._decide_pvr_refresh(step_idx, step_dist)
        else:
            refresh = False
            if step_dist is not None:
                self._distance += step_dist
                refresh = self._distance >= self.threshold or not math.isfinite(self._distance)

        if refresh:
            self._distance = 0.0
            self._refresh_steps.append(step)

            # Capture forward proposal tilde_u_b BEFORE overwriting self._residuals
            tilde_u_b: torch.Tensor | None = None
            if self._use_smoothing and self._skipped_proposals:
                with profile("slh_postdictive_smooth_ms"):
                    tilde_u_b = self._predict_reuse_velocity(ctx, latents, model_timestep, cond_embedding)
            cond_embedding = None

            noisy_input = (
                torch.cat([latents, ctx.image_latents], dim=1) if ctx.image_latents is not None else latents
            )
            with profile("denoise_dit_cond_ms"):
                u_bar_b = self._refresh_branch(
                    ctx,
                    noisy_input,
                    model_timestep,
                    ctx.prompt_embeds,
                    ctx.pooled_prompt_embeds,
                    ctx.text_ids,
                    "cond",
                )
            if ctx.do_true_cfg:
                with profile("denoise_dit_uncond_ms"):
                    neg_u_bar = self._refresh_branch(
                        ctx,
                        noisy_input,
                        model_timestep,
                        ctx.negative_prompt_embeds,
                        ctx.negative_pooled_prompt_embeds,
                        ctx.negative_text_ids,
                        "uncond",
                    )
                    u_bar_b = neg_u_bar + ctx.true_cfg_scale * (u_bar_b - neg_u_bar)

            u_step = u_bar_b
            if self._use_smoothing and self._skipped_proposals and tilde_u_b is not None:
                with profile("slh_postdictive_smooth_ms"):
                    latents = self._smooth_and_reintegrate(ctx, step_idx, u_bar_b, tilde_u_b)
                    if self._use_recalibration:
                        u_step = self._predict_reuse_velocity(ctx, latents, model_timestep)
                        self._recalibrated_anchors += 1

            if self._use_edit_weights and self._target_grid is not None and step < total_steps:
                self._edit_weights = compute_edit_weights(
                    latents,
                    u_step,
                    self._sigmas_full[step_idx],
                    ctx.image_latents,
                    self._target_grid,
                    self._ref_grid,
                    bg_floor=self.edit_bg_floor,
                )

            with profile("denoise_scheduler_ms"):
                next_latents = ctx.pipe.scheduler.step(u_step, timestep, latents, return_dict=False)[0]

            self._prev_anchor_idx, self._prev_anchor_u = self._anchor_idx, self._anchor_u
            self._anchor_idx, self._anchor_u = step_idx, u_step
            self._anchor_next_latents = next_latents
            self._skipped_proposals.clear()
            self._interval_dists.clear()
            return next_latents

        # Skipped step: reuse residual to build forward proposal
        self._skipped_steps += 1
        with profile("denoise_dit_cond_ms"):
            tilde_u = self._predict_reuse_velocity(ctx, latents, model_timestep, cond_embedding)
        if self._use_smoothing:
            self._skipped_proposals.append((step_idx, tilde_u))

        with profile("denoise_scheduler_ms"):
            return ctx.pipe.scheduler.step(tilde_u, timestep, latents, return_dict=False)[0]

    def after_sample(self, pipe: Any, sample_meta: dict[str, Any]) -> dict[str, Any]:
        total = len(self._refresh_steps) + self._skipped_steps + self._fallback_steps
        metrics = {
            "variant": self.variant,
            "refresh_steps": self._refresh_steps,
            "skipped_steps": self._skipped_steps,
            "refresh_ratio": (len(self._refresh_steps) + self._fallback_steps) / max(total, 1),
            "smoothed_intervals": self._smoothed_intervals,
            "smoothed_steps": self._smoothed_steps,
            "recalibrated_anchors": self._recalibrated_anchors,
            "fallback_steps": self._fallback_steps,
        }
        if self._use_pvr and self._effective_pvr_mode == "flex":
            metrics["flex_used"] = self._flex_used
            metrics["flex_threshold"] = self._flex_threshold
        self._reset_sample()
        return metrics

    def teardown(self, pipe: Any) -> None:
        self._reset_sample()
