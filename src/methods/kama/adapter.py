from __future__ import annotations

from contextlib import nullcontext
import inspect
import logging
import math
from typing import Any

import torch

from src.methods.base import BaseAdapter, DenoiseContext
from src.methods.kama.core import (
    MethodState,
    compute_cas_drift,
    heterogeneous_predict_flow,
    history_validity,
    materialize_metrics,
    scheduler_sigma_schedule,
    shadow_errors,
)

logger = logging.getLogger("kama")


class Adapter(BaseAdapter):
    """Predict target-image flow between dense FLUX anchors using a CAS drift budget."""

    name = "kama"

    def __init__(self, cfg: dict[str, Any]) -> None:
        super().__init__(cfg)
        self.state = MethodState()
        self._sample_cfg: tuple[bool, float] | None = None
        self._cache_ctx_accepts_timestep: bool | None = None
        self.warmup_steps = int(self.params.get("dense_warmup_steps", 3))
        self.max_predict_steps = int(self.params.get("max_predict_steps", 3))
        self.audit_interval = int(self.params.get("dense_audit_interval", 8))
        self.max_span = float(self.params.get("max_extrapolation_span", 4.0))
        self.stable_percentile = float(self.params.get("stable_percentile", 0.30))
        self.chaotic_percentile = float(self.params.get("chaotic_percentile", 0.70))
        self.curvature_epsilon = float(self.params.get("curvature_epsilon", 1.0e-6))
        self.cas_threshold = float(self.params.get("cas_threshold", 0.6))
        self.curvature_cap = float(self.params.get("cas_curvature_cap", 10.0))
        self.cas_epsilon = float(self.params.get("cas_epsilon", 1.0e-6))
        self.shadow_eval = self._bool_param("shadow_eval", True)
        self.verbose_log = self._bool_param("verbose_log", True)

        if self.params.get("chaotic_predictor", "hermite_damped") != "hermite_damped":
            raise ValueError("KAMA supports chaotic_predictor='hermite_damped'.")
        if min(self.warmup_steps, self.max_predict_steps, self.audit_interval) < 0:
            raise ValueError("KAMA step counts and audit interval must be nonnegative.")
        if not 0 <= self.stable_percentile < self.chaotic_percentile <= 1:
            raise ValueError("Expected 0 <= stable_percentile < chaotic_percentile <= 1.")
        for name, value in (
            ("max_extrapolation_span", self.max_span),
            ("curvature_epsilon", self.curvature_epsilon),
            ("cas_epsilon", self.cas_epsilon),
        ):
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be positive and finite.")
        for name, value in (("cas_threshold", self.cas_threshold), ("cas_curvature_cap", self.curvature_cap)):
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be nonnegative and finite.")
        if (self._bool_param("enable_region_refresh", False)
                or self._bool_param("enable_region_mlp_cache", False)
                or int(self.params.get("hap_window", 0)) != 0):
            raise ValueError("KAMA WorldCache requires REGION, selective FF caching and HAP to be disabled.")

    def _bool_param(self, name: str, default: bool) -> bool:
        value = self.params.get(name, default)
        if isinstance(value, str):
            return value.strip().lower() in {"1", "true", "yes", "on"}
        return bool(value)

    def before_sample(self, pipe: Any, sample_meta: dict[str, Any]) -> None:
        super().before_sample(pipe, sample_meta)
        self.state.reset()
        self._sample_cfg = None

    def _cache_context(self, pipe: Any, name: str, timestep: torch.Tensor) -> Any:
        cache_fn = getattr(pipe.transformer, "cache_context", None)
        if cache_fn is None:
            return nullcontext()
        if self._cache_ctx_accepts_timestep is None:
            try:
                parameters = inspect.signature(cache_fn).parameters
                self._cache_ctx_accepts_timestep = "timestep" in parameters or any(
                    parameter.kind == inspect.Parameter.VAR_KEYWORD
                    for parameter in parameters.values()
                )
            except (TypeError, ValueError):
                self._cache_ctx_accepts_timestep = False
        if self._cache_ctx_accepts_timestep:
            return cache_fn(name, timestep=timestep)
        return cache_fn(name)

    @staticmethod
    def _stage(ctx: DenoiseContext, name: str):
        if ctx.profiler is None:
            return nullcontext()
        return ctx.profiler.stage(name, category="denoise_breakdown")

    def _transformer_flow(
        self, ctx: DenoiseContext, timestep: torch.Tensor, branch: str,
    ) -> torch.Tensor:
        latents = ctx.latents
        hidden_states = (
            torch.cat([latents, ctx.image_latents], dim=1)
            if ctx.image_latents is not None else latents
        )
        is_cond = branch == "cond"
        with self._stage(ctx, f"denoise_dit_{branch}_ms"):
            with self._cache_context(ctx.pipe, branch, timestep):
                output = ctx.pipe.transformer(
                    hidden_states=hidden_states,
                    timestep=timestep.expand(latents.shape[0]).to(latents.dtype) / 1000,
                    guidance=ctx.guidance,
                    pooled_projections=ctx.pooled_prompt_embeds if is_cond else ctx.negative_pooled_prompt_embeds,
                    encoder_hidden_states=ctx.prompt_embeds if is_cond else ctx.negative_prompt_embeds,
                    txt_ids=ctx.text_ids if is_cond else ctx.negative_text_ids,
                    img_ids=ctx.latent_ids,
                    joint_attention_kwargs=ctx.joint_attention_kwargs,
                    return_dict=False,
                )[0]
                self.state.transformer_calls += 1
        if output.shape[1] == latents.size(1):
            return output
        # Retaining a view would also keep the reference tokens' storage alive.
        return output[:, :latents.size(1)].clone()

    def _flow_for_mode(self, ctx: DenoiseContext, timestep: torch.Tensor) -> torch.Tensor:
        conditional = self._transformer_flow(ctx, timestep, "cond")
        if not ctx.do_true_cfg:
            return conditional
        unconditional = self._transformer_flow(ctx, timestep, "uncond")
        return unconditional + ctx.true_cfg_scale * (conditional - unconditional)

    def _choose_mode(
        self, step_idx: int, sigma: torch.Tensor, ctx: DenoiseContext,
    ) -> tuple[str, str, dict[str, Any], torch.Tensor | None]:
        state = self.state
        groups = state.token_groups
        counts = groups.counts if groups is not None else {}
        total = sum(counts.values()) if counts else 0
        diag = {
            "step": step_idx,
            "sigma": sigma,
            "history_len": len(state.dense_history),
            "steps_since_dense": state.steps_since_dense,
            "cas_threshold": self.cas_threshold,
            "cas_step_drift": None,
            "cas_accumulated_drift": state.cas_accumulated_drift,
            "pred_rel_error_mean": None,
            "pred_rel_error_p90": None,
            "pred_rel_error_max": None,
            "pred_rel_error_frobenius": None,
        }
        for name in ("stable", "linear", "chaotic"):
            count = counts.get(name, 0)
            diag[f"{name}_count"] = count
            diag[f"{name}_fraction"] = count / total.clamp_min(1.0) if torch.is_tensor(total) else 0.0
            diag[f"group_error_{name}"] = None

        invalid = history_validity(state.dense_history, sigma, max_extrapolation_span=self.max_span)
        if invalid is not None:
            return "dense", invalid, diag, None
        if groups is None:
            return "dense", state.group_reason, diag, None

        forced = None
        if step_idx < self.warmup_steps:
            forced = "WARMUP"
        elif state.steps_since_dense >= self.max_predict_steps:
            forced = "MAX_APPROX_STEPS"
        elif self.audit_interval and step_idx % self.audit_interval == 0:
            forced = "AUDIT"
        if forced and not self.shadow_eval:
            return "dense", forced, diag, None

        try:
            predicted = heterogeneous_predict_flow(
                state, sigma, state.steps_since_dense, self.max_predict_steps
            )
        except (ValueError, RuntimeError, FloatingPointError):
            return "dense", "INVALID_PREDICTION", diag, None
        if predicted is None:
            return "dense", "INVALID_PREDICTION", diag, None
        predicted = predicted.to(device=ctx.latents.device, dtype=ctx.latents.dtype)
        if predicted.shape != ctx.latents.shape:
            return "dense", "PREDICTION_SHAPE_MISMATCH", diag, None
        prediction_finite = torch.isfinite(predicted).all()
        drift = compute_cas_drift(state, predicted, self.curvature_cap, self.cas_epsilon)
        trial_drift = state.cas_accumulated_drift + drift
        diag["cas_step_drift"] = drift
        # Log the budget tested on this step, including candidates rejected by CAS.
        diag["cas_accumulated_drift"] = trial_drift
        candidate_ok = prediction_finite & torch.isfinite(trial_drift) & (trial_drift < self.cas_threshold)
        # This is the planner's only host decision. All candidate arithmetic and
        # telemetry remain device-resident until after the sample completes.
        if not bool(candidate_ok):
            return "dense", "CAS_OR_PREDICTION_INVALID", diag, predicted
        if forced:
            return "dense", forced, diag, predicted
        return "predict", "CAS_WITHIN_BUDGET", diag, predicted

    def denoise_loop(self, ctx: DenoiseContext) -> torch.Tensor:
        scheduler = ctx.pipe.scheduler
        if hasattr(scheduler, "set_begin_index"):
            scheduler.set_begin_index(0)
        sigmas = scheduler_sigma_schedule(scheduler, len(ctx.timesteps))
        if sigmas.numel() < len(ctx.timesteps):
            sigmas = ctx.timesteps.detach().float() / 1000.0
        if not sigmas.is_cuda or not ctx.latents.is_cuda or not ctx.timesteps.is_cuda:
            raise RuntimeError("kama requires CUDA latents, timesteps, and scheduler sigmas.")
        state = self.state

        try:
            for idx, timestep in enumerate(ctx.timesteps):
                if getattr(ctx.pipe, "interrupt", False):
                    continue
                ctx.pipe._current_timestep = timestep
                step_stage = ctx.profiler.step(idx) if ctx.profiler is not None else nullcontext()
                with step_stage:
                    with self._stage(ctx, "method_kama_planner_ms"):
                        # The composed CFG flow is valid only for a fixed pair of branches and scale.
                        cfg_key = (ctx.do_true_cfg, float(ctx.true_cfg_scale) if ctx.do_true_cfg else 1.0)
                        if self._sample_cfg is not None and self._sample_cfg != cfg_key:
                            state.clear_history()
                        self._sample_cfg = cfg_key
                        sigma = sigmas[idx]
                        mode, reason, diag, predicted = self._choose_mode(idx, sigma, ctx)

                    calls_before = state.transformer_calls
                    if mode == "dense":
                        flow = self._flow_for_mode(ctx, timestep)
                    else:
                        assert predicted is not None
                        flow = predicted
                    with self._stage(ctx, "denoise_scheduler_ms"):
                        ctx.latents = scheduler.step(flow, timestep, ctx.latents, return_dict=False)[0]

                    with self._stage(ctx, "method_kama_update_ms"):
                        if mode == "dense":
                            if self.shadow_eval and predicted is not None:
                                diag.update(shadow_errors(predicted, flow, state.token_groups, self.cas_epsilon))
                            state.record_flow(flow, sigma, idx, dense=True)
                            state.refresh_groups(self.stable_percentile, self.chaotic_percentile, self.curvature_epsilon)
                        else:
                            state.record_flow(flow, sigma, idx, dense=False, cas_drift=diag["cas_step_drift"])
                        diag.update(mode=mode, reason=reason, transformer_calls=state.transformer_calls - calls_before)
                        state.record_mode_reason(reason)
                        state.step_records.append(diag)
                        if self.verbose_log:
                            logger.info("KAMA step=%s mode=%s reason=%s", idx, mode, reason)
        finally:
            ctx.pipe._current_timestep = None
        state.finalize_metrics(len(ctx.timesteps))
        return ctx.latents

    def after_sample(self, pipe: Any, sample_meta: dict[str, Any]) -> dict[str, Any]:
        return materialize_metrics(dict(self.state.extra_stats))

    def teardown(self, pipe: Any) -> None:
        self.state.reset()
        self._sample_cfg = None
