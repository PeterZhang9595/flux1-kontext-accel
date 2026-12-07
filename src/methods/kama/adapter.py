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
    build_window_attention_mask,
    extrapolation_risk,
    history_validity,
    install_selective_ff,
    predict_flow,
    restore_selective_ff,
    scheduler_sigma_schedule,
    summarize_risk,
    tile_refresh_mask,
)

logger = logging.getLogger("kama")


class Adapter(BaseAdapter):
    """
    kama flow-prediction and regional-refresh adapter.

    The adapter keeps the engine's prompt, latent and decode stages unchanged.
    It replaces only the denoising loop. Three initial dense steps establish
    target-flow anchors. Later steps use non-uniform-time secant prediction,
    with dense or regional refreshes selected from per-token extrapolation risk.

    Every step now emits an explicit ``(mode, reason, diagnostics)`` triple so
    the cause of each dense step (warmup / audit / risk / ...) is observable.
    """

    name = "kama"

    def __init__(self, cfg: dict[str, Any]) -> None:
        super().__init__(cfg)
        self.state = MethodState()
        self._orig_ff: dict[int, torch.nn.Module] = {}
        self._window_mask: torch.Tensor | None = None
        self._window_mask_key: tuple[Any, ...] | None = None
        self._hap_enabled = False
        self._hap_disabled_backend: str | None = None
        self._sample_cfg_scale: float | None = None

    def _int_param(self, name: str, default: int) -> int:
        try:
            return int(self.params.get(name, default))
        except (TypeError, ValueError):
            return default

    def _float_param(self, name: str, default: float) -> float:
        try:
            return float(self.params.get(name, default))
        except (TypeError, ValueError):
            return default

    def _bool_param(self, name: str, default: bool) -> bool:
        value = self.params.get(name, default)
        if isinstance(value, str):
            return value.strip().lower() in {"1", "true", "yes", "on"}
        return bool(value)

    def setup(self, pipe: Any, cfg: dict[str, Any]) -> None:
        max_ff_blocks = self._int_param("mlp_cache_blocks", 1)
        if self._bool_param("enable_region_mlp_cache", False):
            self._orig_ff = install_selective_ff(
                getattr(pipe, "transformer", None),
                self.state,
                max_blocks=max_ff_blocks,
            )

        requested_window = self._int_param("hap_window", 0)
        backend = str((cfg.get("attention") or {}).get("backend", "native")).lower()
        self._hap_enabled = requested_window > 0 and backend in {"native", "default"}
        if requested_window > 0 and not self._hap_enabled:
            self._hap_disabled_backend = backend

    def before_sample(self, pipe: Any, sample_meta: dict[str, Any]) -> None:
        super().before_sample(pipe, sample_meta)
        self.state.reset()
        self._window_mask = None
        self._window_mask_key = None
        self._sample_cfg_scale = None

    def denoise_step(self, step_idx: int, timestep: Any, ctx: DenoiseContext) -> Any | None:
        # The complete loop is implemented below so it can observe dense flow
        # outputs and update the three-anchor history after every step.
        return None

    def _cache_context(self, pipe: Any, name: str, timestep: torch.Tensor) -> Any:
        cache_fn = getattr(getattr(pipe, "transformer", None), "cache_context", None)
        if cache_fn is None:
            return nullcontext()
        try:
            parameters = inspect.signature(cache_fn).parameters
            accepts_timestep = "timestep" in parameters or any(
                parameter.kind == inspect.Parameter.VAR_KEYWORD
                for parameter in parameters.values()
            )
        except (TypeError, ValueError):
            accepts_timestep = False
        if accepts_timestep:
            return cache_fn(name, timestep=timestep)
        return cache_fn(name)

    def _attention_mask(self, ctx: DenoiseContext) -> torch.Tensor | None:
        if not self._hap_enabled:
            return None
        window = self._int_param("hap_window", 0)
        text_tokens = int(ctx.text_ids.shape[-2])
        target_tokens = int(ctx.latents.shape[1])
        reference_tokens = int(ctx.image_latents.shape[1]) if ctx.image_latents is not None else 0
        key = (
            text_tokens,
            target_tokens,
            reference_tokens,
            window,
            str(ctx.latents.device),
        )
        if self._window_mask_key != key:
            self._window_mask = build_window_attention_mask(
                text_tokens=text_tokens,
                target_tokens=target_tokens,
                reference_tokens=reference_tokens,
                window=window,
                device=ctx.latents.device,
                target_ids=ctx.latent_ids[:target_tokens],
            )
            self._window_mask_key = key
        return self._window_mask

    def _transformer_flow(
        self,
        ctx: DenoiseContext,
        timestep: torch.Tensor,
        *,
        branch: str,
        mode: str,
        rows: torch.Tensor | None,
    ) -> torch.Tensor:
        latents = ctx.latents
        if ctx.image_latents is not None:
            latent_model_input = torch.cat([latents, ctx.image_latents], dim=1)
        else:
            latent_model_input = latents

        self.state.set_transformer_mode(
            mode,
            branch=branch,
            rows=rows,
            capture_dense_ff=mode == "dense",
        )
        t_batch = timestep.expand(latents.shape[0]).to(latents.dtype)
        joint_attention_kwargs = dict(ctx.joint_attention_kwargs)
        if "attention_mask" not in joint_attention_kwargs:
            attention_mask = self._attention_mask(ctx)
            if attention_mask is not None:
                joint_attention_kwargs["attention_mask"] = attention_mask

        if branch == "cond":
            pooled = ctx.pooled_prompt_embeds
            prompt_embeds = ctx.prompt_embeds
            text_ids = ctx.text_ids
            stage_name = "denoise_dit_cond_ms"
        else:
            pooled = ctx.negative_pooled_prompt_embeds
            prompt_embeds = ctx.negative_prompt_embeds
            text_ids = ctx.negative_text_ids
            stage_name = "denoise_dit_uncond_ms"

        profiler = ctx.profiler
        stage = (
            profiler.stage(stage_name, category="denoise_breakdown")
            if profiler is not None
            else nullcontext()
        )
        with stage:
            with self._cache_context(ctx.pipe, branch, timestep):
                output = ctx.pipe.transformer(
                    hidden_states=latent_model_input,
                    timestep=t_batch / 1000,
                    guidance=ctx.guidance,
                    pooled_projections=pooled,
                    encoder_hidden_states=prompt_embeds,
                    txt_ids=text_ids,
                    img_ids=ctx.latent_ids,
                    joint_attention_kwargs=joint_attention_kwargs,
                    return_dict=False,
                )[0]
        return output[:, : latents.size(1)]

    def _flow_for_mode(
        self,
        ctx: DenoiseContext,
        timestep: torch.Tensor,
        *,
        mode: str,
        rows: torch.Tensor | None,
    ) -> torch.Tensor:
        conditional = self._transformer_flow(
            ctx,
            timestep,
            branch="cond",
            mode=mode,
            rows=rows,
        )
        if not ctx.do_true_cfg:
            return conditional

        unconditional = self._transformer_flow(
            ctx,
            timestep,
            branch="uncond",
            mode=mode,
            rows=rows,
        )
        return unconditional + ctx.true_cfg_scale * (conditional - unconditional)

    def _scheduler_step(
        self,
        ctx: DenoiseContext,
        flow: torch.Tensor,
        timestep: torch.Tensor,
    ) -> torch.Tensor:
        profiler = ctx.profiler
        stage = (
            profiler.stage("denoise_scheduler_ms", category="denoise_breakdown")
            if profiler is not None
            else nullcontext()
        )
        with stage:
            return ctx.pipe.scheduler.step(
                flow,
                timestep,
                ctx.latents,
                return_dict=False,
            )[0]

    def _choose_mode(
        self,
        *,
        step_idx: int,
        sigma: float,
        predicted_flow: torch.Tensor | None,
        risk: torch.Tensor | None,
        ctx: DenoiseContext,
    ) -> tuple[str, str, dict[str, Any], torch.Tensor | None]:
        """Route the current step to ``dense``/``predict``/``region``.

        Returns ``(mode, reason, diagnostics, rows)``. ``rows`` is only non-None
        when ``region`` was selected. Diagnostics carry enough information to
        attribute every dense step to its exact cause.
        """

        warmup_steps = max(self._int_param("dense_warmup_steps", 3), 0)
        max_predict_steps = max(self._int_param("max_predict_steps", 3), 1)
        audit_interval = max(self._int_param("dense_audit_interval", 8), 0)

        diag: dict[str, Any] = {
            "history_len": len(self.state.dense_history),
            "steps_since_dense": self.state.steps_since_dense,
            "audit_due": False,
            "branch_cfg_scale": float(ctx.true_cfg_scale) if ctx.do_true_cfg else 0.0,
            "risk_mean": None,
            "risk_p90": None,
            "risk_max": None,
            "risk_finite": None,
            "selected_refresh_fraction": None,
            "tile_fallback": None,
            "mode": None,
            "reason": None,
        }

        # 1. Safe startup: need `warmup_steps` dense anchors before any
        #    extrapolation can be considered.
        if step_idx < warmup_steps or len(self.state.dense_history) < 3:
            return self._finalize_choice(diag, "dense", "WARMUP", None)

        # 2. History legality: degenerate / non-monotonic sigma intervals and
        #    over-long extrapolation spans are refused outright.
        invalid = history_validity(
            self.state.dense_history,
            sigma,
            max_extrapolation_span=self._float_param("max_extrapolation_span", 4.0),
        )
        if invalid is not None:
            return self._finalize_choice(diag, "dense", invalid, None)

        if predicted_flow is None:
            return self._finalize_choice(diag, "dense", "INVALID_SIGMA_HISTORY", None)

        # 3. Forced audit / maximum consecutive approximate steps.
        if self.state.steps_since_dense >= max_predict_steps:
            return self._finalize_choice(diag, "dense", "MAX_APPROX_STEPS", None)

        audit_due = bool(
            audit_interval
            and step_idx > warmup_steps
            and step_idx % audit_interval == 0
        )
        diag["audit_due"] = audit_due
        if audit_due:
            return self._finalize_choice(diag, "dense", "AUDIT", None)

        # 4. Risk validity. Non-finite risk is mapped to +inf upstream, so a
        #    single finite-check on the summarized stats is sufficient.
        if risk is None:
            return self._finalize_choice(diag, "dense", "NONFINITE_RISK", None)

        stats = summarize_risk(risk)
        diag["risk_mean"] = stats["mean"]
        diag["risk_p90"] = stats["p90"]
        diag["risk_max"] = stats["max"]
        diag["risk_finite"] = (
            math.isfinite(stats["mean"])
            and math.isfinite(stats["p90"])
            and math.isfinite(stats["max"])
        )
        if not diag["risk_finite"]:
            return self._finalize_choice(diag, "dense", "NONFINITE_RISK", None)

        # 5. Whole-image extrapolation is safe when both the mean and the 90th
        #    percentile are under their thresholds (plus a hard max cap).
        predict_mean_thr = self._float_param("risk_mean_predict_threshold", 0.10)
        predict_p90_thr = self._float_param("risk_p90_predict_threshold", 0.30)
        dense_max_thr = self._float_param("risk_dense_threshold", 1.0)
        if (
            stats["mean"] <= predict_mean_thr
            and stats["p90"] <= predict_p90_thr
            and stats["max"] <= dense_max_thr
        ):
            return self._finalize_choice(diag, "predict", "PREDICT_SAFE", None)

        # 6. Regional fallback: pick the highest-risk tiles and refresh them
        #    only when the actual refreshed-token fraction stays bounded.
        if self._bool_param("enable_region_refresh", False):
            tile_rows = max(self._int_param("tile_rows", 4), 1)
            tile_cols = max(self._int_param("tile_cols", 4), 1)
            refresh_fraction = min(
                max(self._float_param("region_refresh_fraction", 0.25), 0.01),
                1.0,
            )
            region_max_fraction = min(
                max(self._float_param("region_max_refresh_fraction", 0.5), 0.01),
                1.0,
            )
            rows, actual_fraction, fallback = tile_refresh_mask(
                risk,
                tile_grid=(tile_rows, tile_cols),
                refresh_fraction=refresh_fraction,
                token_ids=ctx.latent_ids[: ctx.latents.shape[1]],
            )
            diag["selected_refresh_fraction"] = actual_fraction
            diag["tile_fallback"] = fallback
            if actual_fraction <= region_max_fraction:
                return self._finalize_choice(diag, "region", "REGION_SELECTED", rows)
            return self._finalize_choice(diag, "dense", "REGION_COST_TOO_HIGH", None)

        return self._finalize_choice(diag, "dense", "RISK_TOO_HIGH", None)

    def _finalize_choice(
        self,
        diag: dict[str, Any],
        mode: str,
        reason: str,
        rows: torch.Tensor | None,
    ) -> tuple[str, str, dict[str, Any], torch.Tensor | None]:
        diag["mode"] = mode
        diag["reason"] = reason
        return mode, reason, diag, rows

    def _log_step(self, step_idx: int, mode: str, reason: str, diag: dict[str, Any]) -> None:
        if not self._bool_param("verbose_log", False):
            return
        risk_mean = diag.get("risk_mean")
        risk_p90 = diag.get("risk_p90")
        risk_max = diag.get("risk_max")
        refresh_fraction = diag.get("selected_refresh_fraction")
        logger.info(
            "step=%02d mode=%s reason=%s history=%d age=%d cfg=%.3g "
            "risk_mean=%s risk_p90=%s risk_max=%s refresh_fraction=%s",
            step_idx,
            mode,
            reason,
            diag.get("history_len", 0),
            diag.get("steps_since_dense", 0),
            diag.get("branch_cfg_scale", 0.0),
            f"{risk_mean:.5f}" if risk_mean is not None else "n/a",
            f"{risk_p90:.5f}" if risk_p90 is not None else "n/a",
            f"{risk_max:.5f}" if risk_max is not None else "n/a",
            f"{refresh_fraction:.4f}" if refresh_fraction is not None else "n/a",
        )

    def _record_planner_score(self, ctx: DenoiseContext, diag: dict[str, Any]) -> None:
        profiler = ctx.profiler
        stage = (
            profiler.stage("method_kama_planner_ms", category="denoise_breakdown")
            if profiler is not None
            else nullcontext()
        )
        with stage:
            mean_risk = diag.get("risk_mean")
            if mean_risk is None:
                self.state.record_planner_score(0.0)
            else:
                self.state.record_planner_score(float(mean_risk))

    def denoise_loop(self, ctx: DenoiseContext) -> Any | None:
        scheduler = ctx.pipe.scheduler
        if hasattr(scheduler, "set_begin_index"):
            scheduler.set_begin_index(0)

        num_steps = len(ctx.timesteps)
        sigma_schedule = scheduler_sigma_schedule(scheduler, num_steps)
        if not sigma_schedule:
            sigma_schedule = [
                float(timestep.detach().float().cpu()) / 1000.0
                for timestep in ctx.timesteps
            ]

        max_predict_steps = max(self._int_param("max_predict_steps", 3), 1)

        for step_idx, timestep in enumerate(ctx.timesteps):
            if getattr(ctx.pipe, "interrupt", False):
                continue

            ctx.pipe._current_timestep = timestep
            profiler = ctx.profiler
            step_stage = profiler.step(step_idx) if profiler is not None else nullcontext()
            with step_stage:
                sigma = sigma_schedule[min(step_idx, len(sigma_schedule) - 1)]

                # true-CFG scale must stay constant within one sample; if it
                # changes, the stored composed flow no longer corresponds to a
                # fixed linear combination, so rebuild history from scratch.
                if ctx.do_true_cfg:
                    cfg_scale = float(ctx.true_cfg_scale)
                    if self._sample_cfg_scale is None:
                        self._sample_cfg_scale = cfg_scale
                    elif cfg_scale != self._sample_cfg_scale:
                        self.state.dense_history.clear()
                        self.state.steps_since_dense = 0
                        self.state.ff_cache.clear()
                        self._sample_cfg_scale = cfg_scale

                predicted = predict_flow(
                    self.state.dense_history,
                    sigma,
                    self.state.steps_since_dense,
                    max_predict_steps,
                    max_extrapolation_span=self._float_param("max_extrapolation_span", 4.0),
                )
                risk = (
                    extrapolation_risk(self.state.dense_history, sigma)
                    if predicted is not None
                    else None
                )

                mode, reason, diag, rows = self._choose_mode(
                    step_idx=step_idx,
                    sigma=sigma,
                    predicted_flow=predicted,
                    risk=risk,
                    ctx=ctx,
                )

                self.state.record_mode_reason(reason)
                if diag.get("risk_mean") is not None:
                    self.state.record_risk_stats(
                        diag["risk_mean"],
                        diag["risk_p90"],
                        diag["risk_max"],
                    )
                if reason == "REGION_SELECTED":
                    self.state.record_region_fraction(diag["selected_refresh_fraction"])
                self._log_step(step_idx, mode, reason, diag)

                if mode == "dense":
                    flow = self._flow_for_mode(
                        ctx,
                        timestep,
                        mode="dense",
                        rows=None,
                    )
                    next_latents = self._scheduler_step(ctx, flow, timestep)
                    self.state.record_flow(flow, sigma, step_idx, dense=True)
                elif mode == "predict":
                    self._record_planner_score(ctx, diag)
                    flow = predicted
                    next_latents = self._scheduler_step(ctx, flow, timestep)
                    self.state.record_flow(flow, sigma, step_idx, dense=False)
                    self.state.predicted_steps += 1
                    self.state.skipped_steps += 1
                else:
                    self._record_planner_score(ctx, diag)
                    refreshed_flow = self._flow_for_mode(
                        ctx,
                        timestep,
                        mode="region",
                        rows=rows,
                    )
                    profiler_region = ctx.profiler
                    region_stage = (
                        profiler_region.stage("method_kama_region_ms", category="denoise_breakdown")
                        if profiler_region is not None
                        else nullcontext()
                    )
                    with region_stage:
                        keep_predicted = (~rows).view(1, -1, 1)
                        flow = torch.where(keep_predicted, predicted, refreshed_flow)
                    next_latents = self._scheduler_step(ctx, flow, timestep)
                    self.state.record_flow(flow, sigma, step_idx, dense=False)
                    self.state.region_steps += 1
                    refreshed_count = int(rows.sum().item())
                    self.state.region_tokens_refreshed += refreshed_count
                    self.state.region_tokens_total += int(rows.numel())

                ctx.latents = next_latents

        ctx.pipe._current_timestep = None
        self.state.finalize_metrics(num_steps)
        return ctx.latents

    def after_sample(self, pipe: Any, sample_meta: dict[str, Any]) -> dict[str, Any]:
        return {
            "skipped_steps": self.state.skipped_steps,
            **(
                {"hap_disabled_backend": self._hap_disabled_backend}
                if self._hap_disabled_backend is not None
                else {}
            ),
            **self.state.extra_stats,
        }

    def teardown(self, pipe: Any) -> None:
        restore_selective_ff(getattr(pipe, "transformer", None), self._orig_ff)
        self._orig_ff = {}
        self._window_mask = None
        self._window_mask_key = None
