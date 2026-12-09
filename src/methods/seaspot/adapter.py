"""
SeaSpot Adapter (Route A Fusion):
Combines temporal trajectory caching & postdictive smoothing (SeaCache + PoSTCache v2: M1–M5)
with spatial decoupled Condition-Image KV caching (Cond-Only mode from SpotEdit+).
"""

from __future__ import annotations

import json
import logging
import math
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from diffusers.models.transformers.transformer_flux import FluxAttention

from src.methods.base import BaseAdapter, DenoiseContext
from src.methods.seaspot.attention import (
    CondKVCacheAttnProcessor,
    CondKVCacheState,
    precompute_rotary_embs,
)
from src.methods.seaspot.core import (
    ImageGrid,
    SeaFilter,
    apply_tweedie_recalibration,
    compute_edit_salience,
    reintegrate_interval,
    reintegrate_residual_interval,
    salience_to_spatial_weights,
    smooth_interval_velocity,
    weighted_relative_l1,
)
from src.methods.seaspot.pvr import (
    PVRProfile,
    build_analytical_kernel,
    build_sliding_windows,
    calibrate_flex_threshold,
    compute_interval_kriging_gains,
    default_dense_prefix,
    resize_anchors,
    select_pvr_anchors,
)

logger = logging.getLogger(__name__)

VALID_VARIANTS = ("seacache", "seapost_base", "plan_a", "plan_b", "plan_ab")
PLAN_A_MODE_ALIASES = {
    "strict": "strict",
    "sliding": "strict",
    "elastic": "elastic",
    "flex": "elastic",
    "static_pvr": "static_pvr",
}


class Adapter(BaseAdapter):
    """
    SeaSpot: Orthogonal fusion of temporal SeaCache+PoSTCache (M1–M5) and
    spatial decoupled Condition-Image KV caching (`Cond-Only` anchors).
    """

    name = "seaspot"

    def __init__(self, cfg: dict[str, Any]) -> None:
        super().__init__(cfg)
        self.variant = str(self.params.get("variant", "plan_ab")).strip().lower()
        if self.variant not in VALID_VARIANTS:
            raise ValueError(f"Unsupported variant {self.variant!r}. Choose from {VALID_VARIANTS}.")

        # Shared SeaCache parameters
        self.threshold = float(self.params.get("threshold", 0.45))
        self.power_exp = float(self.params.get("power_exp", 2.0))
        if not math.isfinite(self.threshold) or self.threshold < 0:
            raise ValueError("threshold must be finite and nonnegative.")
        if not math.isfinite(self.power_exp) or self.power_exp <= 0:
            raise ValueError("power_exp must be finite and positive.")

        # Shared PVR budget parameters
        self.budget_steps = int(self.params.get("budget_steps", 16))
        if self.budget_steps < 2:
            raise ValueError("budget_steps must be at least 2.")
        dense_prefix = self.params.get("dense_prefix")
        self.dense_prefix = int(dense_prefix) if dense_prefix is not None else None
        self.profile_path = self.params.get("profile_path", "src/methods/slh/profiles/kontext_pvr.json")
        self.temporal_power = float(self.params.get("temporal_power", 0.5))

        # Evolved Plan A parameters (M1 + M2)
        raw_mode = str(self.params.get("plan_a_mode", "strict")).strip().lower()
        if raw_mode not in PLAN_A_MODE_ALIASES:
            raise ValueError(f"plan_a_mode must be one of {sorted(PLAN_A_MODE_ALIASES.keys())}.")
        self.plan_a_mode = PLAN_A_MODE_ALIASES[raw_mode]
        self.use_edit_kernel = bool(self.params.get("use_edit_kernel", True))
        self.edit_bg_floor = float(self.params.get("edit_bg_floor", 0.30))
        self.plan_a_min_prefix = int(self.params.get("plan_a_min_prefix", 3))
        self.plan_a_max_prefix = int(self.params.get("plan_a_max_prefix", 5))
        self.prefix_converge_tol = float(self.params.get("prefix_converge_tol", 0.08))
        self.ode_weight_power = float(self.params.get("ode_weight_power", 0.25))
        self.ode_weight_mode = str(self.params.get("ode_weight_mode", "ode")).strip().lower()
        self.slide_radius = int(self.params.get("slide_radius", 2))
        self.surge_ratio = float(self.params.get("surge_ratio", 1.25))
        self.quiet_ratio = float(self.params.get("quiet_ratio", 0.85))
        self.flex_reserve = int(self.params.get("flex_reserve", 4))
        self.max_flex_steps = int(self.params.get("max_flex_steps", max(self.flex_reserve * 2, 1)))

        # New Plan B parameters (M3 + M4 + M5)
        self.use_residual_smooth = bool(self.params.get("use_residual_smooth", True))
        self.residual_use_sigma_progress = bool(self.params.get("residual_use_sigma_progress", True))
        self.use_tweedie_recal = bool(self.params.get("use_tweedie_recal", True))
        self.tweedie_alpha_bg = float(self.params.get("tweedie_alpha_bg", 0.50))
        self.tweedie_alpha_edit = float(self.params.get("tweedie_alpha_edit", 0.15))
        self.tweedie_sigma_min = float(self.params.get("tweedie_sigma_min", 0.15))
        self.tweedie_max_ratio = float(self.params.get("tweedie_max_ratio", 0.25))
        self.use_kriging_gain = bool(self.params.get("use_kriging_gain", True))

        # Spatial Condition-Image KV Reuse parameters
        self.enable_cond_kv_reuse = bool(self.params.get("enable_cond_kv_reuse", True))
        self.max_cond_resets = max(0, int(self.params.get("max_cond_resets", 1)))
        raw_sigma_drift = self.params.get("cond_refresh_sigma_drift", 0.42)
        self.cond_refresh_sigma_drift = float(raw_sigma_drift) if raw_sigma_drift is not None else None
        self.cache_only_at_prefix_tail = bool(self.params.get("cache_only_at_prefix_tail", True))
        self.preslice_rope_broadcast = bool(self.params.get("preslice_rope_broadcast", True))

        # Optional deterministic replay log for matched-schedule comparisons
        self._replay_rows: dict[str, dict[str, Any]] = {}
        self._replay_log = self.params.get("replay_log")
        if self._replay_log:
            with Path(self._replay_log).open(encoding="utf-8") as stream:
                for line in stream:
                    if line.strip():
                        row = json.loads(line)
                        self._replay_rows[str(row["sample_id"])] = row

        # Effective capability flags per variant
        self._use_smoothing = self.variant != "seacache"
        self._use_pvr = self.variant != "seacache"
        self._is_plan_a = self.variant in ("plan_a", "plan_ab")
        self._is_plan_b = self.variant in ("plan_b", "plan_ab")
        self._effective_pvr_mode = self.plan_a_mode if self._is_plan_a else "static_pvr"
        self._effective_edit_kernel = self.use_edit_kernel if self._is_plan_a else False
        self._use_edit_probe = self._is_plan_a and self._effective_pvr_mode != "static_pvr"
        self._use_adaptive_prefix = (
            self._is_plan_a
            and self.dense_prefix is None
            and self._effective_pvr_mode != "static_pvr"
            and self.plan_a_max_prefix > self.plan_a_min_prefix
        )
        self._eff_residual_smooth = self._is_plan_b and self.use_residual_smooth
        self._eff_tweedie_recal = self._is_plan_b and self.use_tweedie_recal
        self._eff_kriging_gain = self._is_plan_b and self.use_kriging_gain

        # Load offline PVR profile once if available
        self._profile: PVRProfile | None = None
        self._warned_no_profile = False
        if self._use_pvr and self.profile_path:
            p = Path(str(self.profile_path))
            if p.is_file():
                self._profile = PVRProfile.load(p)
            else:
                logger.warning(
                    "PVR profile not found at %s; falling back to analytical sigma-space kernel.",
                    p,
                )
                self._warned_no_profile = True

        self._cond_state = CondKVCacheState()
        self._orig_processors: dict[str, Any] | None = None
        self._reset_sample()

    def setup(self, pipe: Any, cfg: dict[str, Any]) -> None:
        if getattr(pipe.transformer, "is_cache_enabled", False):
            raise ValueError("Disable the built-in Transformer cache when running the SeaSpot adapter.")

        if self.enable_cond_kv_reuse:
            orig_procs: dict[str, Any] = {}
            cond_procs: list[CondKVCacheAttnProcessor] = []
            for mod_name, module in pipe.transformer.named_modules():
                if isinstance(module, FluxAttention):
                    old_proc = module.processor
                    orig_procs[mod_name] = old_proc
                    new_proc = CondKVCacheAttnProcessor(
                        state=self._cond_state,
                        attention_backend=getattr(old_proc, "_attention_backend", None),
                        parallel_config=getattr(old_proc, "_parallel_config", None),
                    )
                    module.set_processor(new_proc)
                    cond_procs.append(new_proc)
            self._orig_processors = orig_procs
            self._cond_state.processors = cond_procs

    def _reset_sample(self) -> None:
        self._sample_id: str | None = None
        self._sample_seed: int | None = None
        self._target_grid: ImageGrid | None = None
        self._ref_grid: ImageGrid | None = None
        self._sea_filter: SeaFilter | None = None
        self._sigmas_full: list[float] = []
        self._replay_steps: set[int] | None = None
        self._analytical_kernel: np.ndarray | None = None
        self._target_latent_ids: torch.Tensor | None = None

        # Online SeaCache & salience state
        self._indicator: torch.Tensor | None = None
        self._distance: float = 0.0
        self._residuals: dict[str, torch.Tensor] = {}
        self._edit_weights: torch.Tensor | None = None
        self._prev_salience: torch.Tensor | None = None

        # Plan A (M1 + M2) scheduling state
        self._schedule_finalized: bool = False
        self._prefix_used: int = 0
        self._fixed_anchors: set[int] = set()
        self._sliding_windows: list[tuple[int, int, int]] = []
        self._active_win_idx: int = 0
        self._window_dists: list[float] = []
        self._interval_dists: list[float] = []
        self._flex_threshold: float = self.threshold
        self._flex_used: int = 0
        self._eff_max_flex: int = 0

        # PoSTCache / Plan B smoothing state
        self._anchor_idx: int | None = None
        self._anchor_next_latents: torch.Tensor | None = None
        self._skipped_proposals: list[tuple[int, torch.Tensor]] = []
        self._skipped_step_indices: list[int] = []

        # Temporal telemetry
        self._refresh_steps: list[int] = []
        self._skipped_steps: int = 0
        self._fallback_steps: int = 0
        self._smoothed_intervals: int = 0
        self._smoothed_steps: int = 0
        self._recalibrated_anchors: int = 0

        # Spatial Cond-KV state & telemetry
        self._cond_state.reset()
        self._full_anchor_steps: int = 0
        self._cond_only_anchor_steps: int = 0
        self._cond_kv_refreshes: int = 0
        self._cond_resets_used: int = 0
        self._cond_reset_steps: list[int] = []
        self._last_cond_cache_sigma: float | None = None
        self._sum_anchor_seq_tokens: int = 0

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

        target_len = int(ctx.latents.shape[1])
        image_n = int(ctx.image_latents.shape[1]) if ctx.image_latents is not None else 0
        text_n = int(ctx.prompt_embeds.shape[1])

        self._target_latent_ids = ctx.latent_ids[:target_len]
        self._cond_state.text_n = text_n
        self._cond_state.latent_n = target_len
        self._cond_state.image_n = image_n

        if self.enable_cond_kv_reuse and self.preslice_rope_broadcast and image_n > 0:
            full_rotary, cond_only_rotary = precompute_rotary_embs(
                ctx.pipe.transformer,
                ctx.text_ids,
                ctx.latent_ids,
                text_n,
                target_len,
            )
            self._cond_state.full_rotary_emb = full_rotary
            self._cond_state.cond_only_rotary_emb = cond_only_rotary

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
        if self._profile is None and self._use_pvr:
            self._analytical_kernel = build_analytical_kernel(self._sigmas_full)

        if self._use_pvr and self._replay_steps is None and not self._use_adaptive_prefix:
            budget = min(self.budget_steps, total_steps)
            if self.dense_prefix is not None:
                fixed_prefix = self.dense_prefix
            elif self._is_plan_a:
                fixed_prefix = self.plan_a_min_prefix
            else:
                fixed_prefix = default_dense_prefix(budget, total_steps)
            fixed_prefix = max(1, min(fixed_prefix, budget - 1))
            self._finalize_pvr_schedule(total_steps, prefix_len=fixed_prefix)

    def _get_scheduling_kernel(self, total_steps: int) -> tuple[np.ndarray, int, list[float], list[list[float]]]:
        if self._profile is not None:
            kernel = self._profile.kernel_edit if self._effective_edit_kernel else self._profile.kernel_full
            return kernel, self._profile.num_steps, self._profile.sigmas, self._profile.sea_edit_dists
        if not self._warned_no_profile:
            logger.warning(
                "Running %s without an offline PVR profile; using analytical sigma-space kernel.",
                self.variant,
            )
            self._warned_no_profile = True
        if self._analytical_kernel is None:
            self._analytical_kernel = build_analytical_kernel(self._sigmas_full)
        return self._analytical_kernel, total_steps, self._sigmas_full, []

    def _finalize_pvr_schedule(self, total_steps: int, prefix_len: int) -> None:
        """Build the post-prefix PVR schedule (exact budget for strict/static, mean budget for elastic)."""
        kernel, prof_steps, prof_sigmas, traces = self._get_scheduling_kernel(total_steps)
        budget = min(self.budget_steps, total_steps)
        prefix = max(1, min(int(prefix_len), budget - 1))
        self._prefix_used = prefix
        self._schedule_finalized = True

        weight_mode = self.ode_weight_mode if self._is_plan_a else "inverse"
        t_power = self.ode_weight_power if self._is_plan_a else self.temporal_power

        prof_prefix = max(1, min(int(round(prefix * prof_steps / max(total_steps, 1))), budget - 1))
        already_sel = list(range(prof_prefix))

        if self._effective_pvr_mode == "elastic":
            eff_reserve = max(0, min(self.flex_reserve, budget - prefix - 1))
            base_budget = budget - eff_reserve
            base_anchors = select_pvr_anchors(
                kernel,
                base_budget,
                prof_sigmas,
                already_selected=already_sel[: min(len(already_sel), base_budget - 1)],
                min_candidate_step=prof_prefix,
                temporal_power=t_power,
                weight_mode=weight_mode,
            )
            base_anchors = resize_anchors(base_anchors, prof_steps, total_steps)
            base_set = set(base_anchors) | set(range(prefix))
            base_set.add(total_steps - 1)
            self._fixed_anchors = base_set
            self._sliding_windows = []
            self._eff_max_flex = max(eff_reserve * 2, self.max_flex_steps) if eff_reserve > 0 else 0
            if traces and self._eff_max_flex > 0 and prof_steps == total_steps:
                self._flex_threshold = calibrate_flex_threshold(
                    traces,
                    self._fixed_anchors,
                    total_steps,
                    target_budget=budget,
                    max_flex_steps=self._eff_max_flex,
                    min_step=prefix,
                )
            else:
                self._flex_threshold = self.threshold
            return

        anchors = select_pvr_anchors(
            kernel,
            budget,
            prof_sigmas,
            already_selected=already_sel,
            min_candidate_step=prof_prefix,
            temporal_power=t_power,
            weight_mode=weight_mode,
        )
        if prof_steps != total_steps:
            anchors = resize_anchors(anchors, prof_steps, total_steps)
            for idx in range(prefix):
                if idx not in anchors:
                    anchors.append(idx)
            anchors = sorted(set(anchors))

        if self._effective_pvr_mode == "strict":
            self._fixed_anchors, self._sliding_windows = build_sliding_windows(
                anchors, total_steps, prefix, radius=self.slide_radius
            )
        else:
            self._fixed_anchors = set(anchors)
            self._sliding_windows = []

    def _select_anchor_exec_mode(
        self,
        ctx: DenoiseContext,
        step_idx: int,
        total_steps: int,
    ) -> tuple[Literal["full", "cond_only"], bool]:
        """
        Decide whether the current anchor runs `"full"` (with optional Cond-KV caching)
        or `"cond_only"` (reusing cached condition KV while evolving all target tokens freely).
        """
        if (
            not self.enable_cond_kv_reuse
            or ctx.image_latents is None
            or self._cond_state.image_n <= 0
            or not self._cond_state.processors
        ):
            return ("full", False)

        req_branches = ("cond", "uncond") if ctx.do_true_cfg else ("cond",)

        if self._replay_steps is not None:
            raw_min = (
                self.plan_a_min_prefix
                if self._is_plan_a
                else default_dense_prefix(min(self.budget_steps, total_steps), total_steps)
            )
            min_p = max(1, min(raw_min, self.budget_steps - 1))
            in_prefix = len(self._refresh_steps) <= min_p
            should_cache = (not self.cache_only_at_prefix_tail) or (len(self._refresh_steps) >= min_p)
        elif not self._schedule_finalized:
            min_p = max(1, min(self.plan_a_min_prefix, self.budget_steps - 1))
            in_prefix = True
            should_cache = (not self.cache_only_at_prefix_tail) or ((step_idx + 1) >= min_p)
        else:
            eff_prefix = max(1, self._prefix_used)
            in_prefix = step_idx < eff_prefix
            should_cache = (not self.cache_only_at_prefix_tail) or ((step_idx + 1) >= eff_prefix)

        if in_prefix:
            return ("full", should_cache)

        if not self._cond_state.has_cache(req_branches):
            return ("full", True)

        sigma_cur = self._sigmas_full[step_idx]
        if (
            self._cond_resets_used < self.max_cond_resets
            and self.cond_refresh_sigma_drift is not None
            and step_idx < total_steps - 2
            and self._last_cond_cache_sigma is not None
            and (self._last_cond_cache_sigma - sigma_cur) >= self.cond_refresh_sigma_drift
        ):
            self._cond_resets_used += 1
            self._cond_reset_steps.append(step_idx + 1)
            return ("full", True)

        return ("cond_only", False)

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
        dit_input: torch.Tensor,
        dit_img_ids: torch.Tensor,
        timestep: torch.Tensor,
        prompt: torch.Tensor,
        pooled_text: torch.Tensor,
        text_ids: torch.Tensor,
        branch: str,
    ) -> torch.Tensor:
        transformer = ctx.pipe.transformer
        target_length = ctx.latents.shape[1]
        embedded_target: torch.Tensor | None = None
        self._cond_state.active_branch = branch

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
                hidden_states=dit_input,
                timestep=timestep,
                guidance=ctx.guidance,
                pooled_projections=pooled_text,
                encoder_hidden_states=prompt,
                txt_ids=text_ids,
                img_ids=dit_img_ids,
                joint_attention_kwargs=ctx.joint_attention_kwargs,
                return_dict=False,
            )[0]
        finally:
            embedding_hook.remove()
            residual_hook.remove()
        return velocity[:, :target_length]

    @staticmethod
    def _reuse_head(
        ctx: DenoiseContext,
        embedded: tuple[torch.Tensor, torch.Tensor],
        residual: torch.Tensor,
    ) -> torch.Tensor:
        transformer = ctx.pipe.transformer
        hidden, temb = embedded
        return transformer.proj_out(transformer.norm_out(hidden + residual, temb))

    def _predict_velocity_from_residuals(
        self,
        ctx: DenoiseContext,
        latents: torch.Tensor,
        model_timestep: torch.Tensor,
        residuals: dict[str, torch.Tensor],
        cond_embedding: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        if cond_embedding is None:
            cond_embedding = self._embed(ctx, latents, model_timestep, ctx.pooled_prompt_embeds)
        velocity = self._reuse_head(ctx, cond_embedding, residuals["cond"])
        if ctx.do_true_cfg:
            neg_embed = self._embed(ctx, latents, model_timestep, ctx.negative_pooled_prompt_embeds)
            neg_velocity = self._reuse_head(ctx, neg_embed, residuals["uncond"])
            velocity = neg_velocity + ctx.true_cfg_scale * (velocity - neg_velocity)
        return velocity

    def _decide_pvr_refresh(self, step_idx: int, step_dist: float | None) -> bool:
        if not self._schedule_finalized:
            self._distance = 0.0
            return True

        if step_idx in self._fixed_anchors:
            self._distance = 0.0
            return True

        if self._effective_pvr_mode == "static_pvr":
            return False

        if self._effective_pvr_mode == "strict":
            while (
                self._active_win_idx < len(self._sliding_windows)
                and step_idx > self._sliding_windows[self._active_win_idx][2]
            ):
                self._active_win_idx += 1
                self._window_dists.clear()

            if self._active_win_idx >= len(self._sliding_windows):
                if step_dist is not None:
                    self._interval_dists.append(step_dist)
                return False

            lo, center, hi = self._sliding_windows[self._active_win_idx]
            if step_idx < lo:
                if step_dist is not None:
                    self._interval_dists.append(step_dist)
                return False

            trigger = step_idx >= hi
            if not trigger and step_dist is not None:
                self._window_dists.append(step_dist)
                baseline = (
                    sum(self._interval_dists) / len(self._interval_dists)
                    if self._interval_dists
                    else (sum(self._window_dists) / len(self._window_dists))
                )
                if step_idx < center:
                    is_rising = len(self._window_dists) < 2 or step_dist >= self._window_dists[-2]
                    if baseline > 1e-12 and step_dist >= self.surge_ratio * baseline and is_rising:
                        trigger = True
                elif step_idx == center:
                    if baseline <= 1e-12 or step_dist >= self.quiet_ratio * baseline:
                        trigger = True
                else:
                    if baseline <= 1e-12 or step_dist >= baseline:
                        trigger = True

            if trigger:
                self._active_win_idx += 1
                self._window_dists.clear()
                return True
            return False

        # plan_a_mode == "elastic" (M2 cross-sample elastic budget)
        if step_dist is not None:
            self._distance += step_dist
            if self._flex_used < self._eff_max_flex and self._distance >= self._flex_threshold:
                self._flex_used += 1
                self._distance = 0.0
                return True
        return False

    def _get_interval_kriging_gains(
        self,
        anchor_a: int,
        anchor_b: int,
        step_indices: list[int],
        total_steps: int,
    ) -> dict[int, tuple[float | None, float | None]] | None:
        if not self._eff_kriging_gain:
            return None
        if self._profile is not None:
            k_edit, k_bg = self._profile.get_kriging_kernels(use_residual=self._eff_residual_smooth)
        else:
            if self._analytical_kernel is None:
                self._analytical_kernel = build_analytical_kernel(self._sigmas_full)
            k_edit = k_bg = self._analytical_kernel
        return compute_interval_kriging_gains(k_edit, k_bg, anchor_a, anchor_b, step_indices, total_steps)

    def _smooth_and_reintegrate(
        self,
        ctx: DenoiseContext,
        step_idx: int,
        u_bar_b: torch.Tensor,
        tilde_u_b: torch.Tensor | None,
        residuals_a: dict[str, torch.Tensor],
        salience_tokens: torch.Tensor | None,
    ) -> torch.Tensor:
        assert self._anchor_idx is not None
        assert self._anchor_next_latents is not None
        total_steps = len(ctx.timesteps)

        if self._eff_residual_smooth:
            skipped_indices = self._skipped_step_indices
            kriging_gains = self._get_interval_kriging_gains(self._anchor_idx, step_idx, skipped_indices, total_steps)

            def _predict_step(x_k: torch.Tensor, r_hat_k: dict[str, torch.Tensor], k: int) -> torch.Tensor:
                t_k = ctx.timesteps[k].expand(x_k.shape[0]).to(x_k.dtype) / 1000
                return self._predict_velocity_from_residuals(ctx, x_k, t_k, r_hat_k)

            x_hat_b = reintegrate_residual_interval(
                ctx.pipe.scheduler,
                self._anchor_next_latents,
                skipped_indices,
                self._anchor_idx,
                step_idx,
                residuals_a,
                self._residuals,
                ctx.timesteps,
                self._sigmas_full,
                _predict_step,
                use_sigma_progress=self.residual_use_sigma_progress,
                kriging_gains=kriging_gains,
                salience_tokens=salience_tokens,
            )
            self._smoothed_intervals += 1
            self._smoothed_steps += len(skipped_indices)
            return x_hat_b

        assert tilde_u_b is not None
        innovation_b = u_bar_b - tilde_u_b
        skipped_indices = [k for k, _ in self._skipped_proposals]
        kriging_gains = self._get_interval_kriging_gains(self._anchor_idx, step_idx, skipped_indices, total_steps)
        smoothed = smooth_interval_velocity(
            self._skipped_proposals,
            self._anchor_idx,
            step_idx,
            innovation_b,
            sigmas=self._sigmas_full,
            use_sigma_progress=False,
            kriging_gains=kriging_gains,
            salience_tokens=salience_tokens,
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
            self._cond_state.clear_step_control()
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
            with profile("method_seacache_probe_ms"):
                assert self._sea_filter is not None
                cond_embedding = self._embed(ctx, latents, model_timestep, ctx.pooled_prompt_embeds)
                hidden, temb = cond_embedding
                first_block = ctx.pipe.transformer.transformer_blocks[0]
                modulated = first_block.norm1(hidden, emb=temb)[0]
                indicator = self._sea_filter(modulated, self._sigmas_full[step_idx])
                if self._indicator is not None:
                    weights = self._edit_weights if self._use_edit_probe else None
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

            has_skipped = bool(self._skipped_step_indices)
            residuals_a = dict(self._residuals) if (self._use_smoothing and has_skipped) else {}

            tilde_u_b: torch.Tensor | None = None
            if self._use_smoothing and has_skipped and not self._eff_residual_smooth:
                with profile("method_postdictive_smooth_ms"):
                    tilde_u_b = self._predict_velocity_from_residuals(
                        ctx, latents, model_timestep, self._residuals, cond_embedding
                    )
            cond_embedding = None

            exec_mode, cache_kv = self._select_anchor_exec_mode(ctx, step_idx, total_steps)
            self._cond_state.step_mode = exec_mode
            self._cond_state.cache_cond_kv = cache_kv

            if exec_mode == "cond_only":
                dit_input = latents
                dit_img_ids = self._target_latent_ids if self._target_latent_ids is not None else ctx.latent_ids
                self._cond_only_anchor_steps += 1
                active_seq = self._cond_state.text_n + self._cond_state.latent_n
            else:
                dit_input = (
                    torch.cat([latents, ctx.image_latents], dim=1) if ctx.image_latents is not None else latents
                )
                dit_img_ids = ctx.latent_ids
                self._full_anchor_steps += 1
                active_seq = self._cond_state.text_n + self._cond_state.latent_n + self._cond_state.image_n
                if cache_kv:
                    self._cond_kv_refreshes += 1
                    self._last_cond_cache_sigma = self._sigmas_full[step_idx]
            self._sum_anchor_seq_tokens += active_seq

            try:
                with profile("denoise_dit_cond_ms"):
                    u_bar_b = self._refresh_branch(
                        ctx,
                        dit_input,
                        dit_img_ids,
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
                            dit_input,
                            dit_img_ids,
                            model_timestep,
                            ctx.negative_prompt_embeds,
                            ctx.negative_pooled_prompt_embeds,
                            ctx.negative_text_ids,
                            "uncond",
                        )
                        u_bar_b = neg_u_bar + ctx.true_cfg_scale * (u_bar_b - neg_u_bar)
            finally:
                self._cond_state.clear_step_control()

            # Compute normalized edit salience S(h, w) in [0, 1] once when needed
            x_tilde_b = latents
            need_salience = (
                self._target_grid is not None
                and ctx.image_latents is not None
                and (
                    (self._use_edit_probe and step < total_steps)
                    or (self._use_adaptive_prefix and not self._schedule_finalized)
                    or (has_skipped and (self._eff_tweedie_recal or self._eff_kriging_gain))
                )
            )
            salience_tokens: torch.Tensor | None = None
            if need_salience and self._target_grid is not None:
                salience_tokens = compute_edit_salience(
                    x_tilde_b,
                    u_bar_b,
                    self._sigmas_full[step_idx],
                    ctx.image_latents,
                    self._target_grid,
                    self._ref_grid,
                )

            u_step = u_bar_b
            if self._use_smoothing and has_skipped:
                with profile("method_postdictive_smooth_ms"):
                    latents = self._smooth_and_reintegrate(
                        ctx, step_idx, u_bar_b, tilde_u_b, residuals_a, salience_tokens
                    )
                    if self._eff_tweedie_recal:
                        u_step = apply_tweedie_recalibration(
                            u_bar_b,
                            x_tilde_b,
                            latents,
                            self._sigmas_full[step_idx],
                            salience_tokens=salience_tokens,
                            alpha_bg=self.tweedie_alpha_bg,
                            alpha_edit=self.tweedie_alpha_edit,
                            sigma_min=self.tweedie_sigma_min,
                            max_ratio=self.tweedie_max_ratio,
                        )
                        self._recalibrated_anchors += 1

            # Update online edit probe weights & check M1 adaptive prefix convergence
            if self._use_edit_probe and self._target_grid is not None and step < total_steps:
                self._edit_weights = salience_to_spatial_weights(
                    salience_tokens, self._target_grid, bg_floor=self.edit_bg_floor
                )

            if self._use_adaptive_prefix and not self._schedule_finalized:
                cur_prefix = step_idx + 1
                min_p = max(1, min(self.plan_a_min_prefix, self.budget_steps - 1))
                max_p = max(min_p, min(self.plan_a_max_prefix, self.budget_steps - 1))
                converged = False
                if cur_prefix >= min_p and salience_tokens is not None and self._prev_salience is not None:
                    delta_s = (
                        (salience_tokens - self._prev_salience).abs().mean()
                        / self._prev_salience.abs().mean().clamp_min(1e-6)
                    )
                    converged = float(delta_s.item()) <= self.prefix_converge_tol
                self._prev_salience = salience_tokens
                if cur_prefix >= max_p or (cur_prefix >= min_p and (converged or salience_tokens is None)):
                    self._finalize_pvr_schedule(total_steps, prefix_len=cur_prefix)
            elif self._use_adaptive_prefix:
                self._prev_salience = None

            with profile("denoise_scheduler_ms"):
                next_latents = ctx.pipe.scheduler.step(u_step, timestep, latents, return_dict=False)[0]

            self._anchor_idx = step_idx
            self._anchor_next_latents = next_latents
            self._skipped_proposals.clear()
            self._skipped_step_indices.clear()
            self._interval_dists.clear()
            return next_latents

        # Skipped step: reuse residual to build forward proposal
        self._skipped_steps += 1
        with profile("denoise_dit_cond_ms"):
            tilde_u = self._predict_velocity_from_residuals(
                ctx, latents, model_timestep, self._residuals, cond_embedding
            )
        if self._use_smoothing:
            self._skipped_step_indices.append(step_idx)
            if not self._eff_residual_smooth:
                self._skipped_proposals.append((step_idx, tilde_u))

        with profile("denoise_scheduler_ms"):
            return ctx.pipe.scheduler.step(tilde_u, timestep, latents, return_dict=False)[0]

    def after_sample(self, pipe: Any, sample_meta: dict[str, Any]) -> dict[str, Any]:
        anchor_count = max(1, len(self._refresh_steps))
        total_steps_count = max(1, len(self._refresh_steps) + self._skipped_steps + self._fallback_steps)
        full_seq_len = max(1, self._cond_state.text_n + self._cond_state.latent_n + self._cond_state.image_n)

        metrics: dict[str, Any] = {
            "variant": self.variant,
            "refresh_steps": self._refresh_steps,
            "skipped_steps": self._skipped_steps,
            "refresh_ratio": (len(self._refresh_steps) + self._fallback_steps) / total_steps_count,
            "prefix_used": self._prefix_used,
            "smoothed_intervals": self._smoothed_intervals,
            "smoothed_steps": self._smoothed_steps,
            "recalibrated_anchors": self._recalibrated_anchors,
            "fallback_steps": self._fallback_steps,
            "enable_cond_kv_reuse": self.enable_cond_kv_reuse,
            "full_anchor_steps": self._full_anchor_steps,
            "cond_only_anchor_steps": self._cond_only_anchor_steps,
            "cond_kv_refreshes": self._cond_kv_refreshes,
            "cond_reset_steps": list(self._cond_reset_steps),
            "anchor_seq_keep_ratio": round(self._sum_anchor_seq_tokens / (anchor_count * full_seq_len), 4),
            "total_seq_keep_ratio": round(
                (self._sum_anchor_seq_tokens + self._fallback_steps * full_seq_len)
                / (total_steps_count * full_seq_len),
                4,
            ),
        }
        if self._is_plan_a:
            metrics["plan_a_mode"] = self._effective_pvr_mode
            if self._effective_pvr_mode == "elastic":
                metrics["flex_used"] = self._flex_used
                metrics["flex_threshold"] = self._flex_threshold
        if self._is_plan_b:
            metrics["use_residual_smooth"] = self._eff_residual_smooth
            metrics["use_tweedie_recal"] = self._eff_tweedie_recal
            metrics["use_kriging_gain"] = self._eff_kriging_gain
        self._reset_sample()
        return metrics

    def teardown(self, pipe: Any) -> None:
        self._reset_sample()
        if self._orig_processors is not None:
            for mod_name, proc in self._orig_processors.items():
                pipe.transformer.get_submodule(mod_name).set_processor(proc)
            self._orig_processors = None
        self._cond_state.processors.clear()
