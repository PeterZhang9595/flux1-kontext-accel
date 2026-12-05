from __future__ import annotations

from contextlib import nullcontext
import inspect
from typing import Any

import torch

from src.methods.base import BaseAdapter, DenoiseContext
from src.methods.kama.core import (
    MethodState,
    build_window_attention_mask,
    flow_risk,
    install_selective_ff,
    predict_flow,
    restore_selective_ff,
    scheduler_sigma,
    tile_refresh_mask,
)


class Adapter(BaseAdapter):
    """
    kama flow-prediction and regional-refresh adapter.

    The adapter keeps the engine's prompt, latent and decode stages unchanged.
    It replaces only the denoising loop. Three initial dense steps establish
    target-flow anchors. Later steps use non-uniform-time secant prediction,
    with dense or regional refreshes selected from token risk scores.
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
        self._last_risk_value: float | None = None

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
        max_ff_blocks = self._int_param("mlp_cache_blocks", 4)
        if self._bool_param("enable_region_mlp_cache", True):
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
        self._last_risk_value = None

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

    def _dense_threshold(self) -> float:
        return max(self._float_param("dense_risk_threshold", 0.35), 0.0)

    def _region_threshold(self) -> float:
        return max(self._float_param("region_risk_threshold", 0.10), 0.0)

    def _choose_mode(
        self,
        *,
        step_idx: int,
        predicted_flow: torch.Tensor | None,
        risk: torch.Tensor | None,
    ) -> str:
        self._last_risk_value = None
        warmup_steps = max(self._int_param("dense_warmup_steps", 3), 0)
        max_predict_steps = max(self._int_param("max_predict_steps", 2), 1)
        audit_interval = max(self._int_param("dense_audit_interval", 5), 0)

        if step_idx < warmup_steps or predicted_flow is None:
            return "dense"
        if self.state.steps_since_dense >= max_predict_steps:
            return "dense"
        if audit_interval and step_idx > warmup_steps and step_idx % audit_interval == 0:
            return "dense"
        if risk is None:
            return "predict"

        mean_risk = float(risk.float().mean().detach().item())
        self._last_risk_value = mean_risk
        if mean_risk >= self._dense_threshold():
            return "dense"
        if (
            self._bool_param("enable_region_refresh", True)
            and self._orig_ff
            and mean_risk >= self._region_threshold()
        ):
            return "region"
        return "predict"

    def denoise_loop(self, ctx: DenoiseContext) -> Any | None:
        scheduler = ctx.pipe.scheduler
        if hasattr(scheduler, "set_begin_index"):
            scheduler.set_begin_index(0)

        max_predict_steps = max(self._int_param("max_predict_steps", 2), 1)
        tile_rows = max(self._int_param("tile_rows", 4), 1)
        tile_cols = max(self._int_param("tile_cols", 4), 1)
        refresh_fraction = min(
            max(self._float_param("region_refresh_fraction", 0.25), 0.01),
            1.0,
        )

        for step_idx, timestep in enumerate(ctx.timesteps):
            if getattr(ctx.pipe, "interrupt", False):
                continue

            ctx.pipe._current_timestep = timestep
            profiler = ctx.profiler
            step_stage = profiler.step(step_idx) if profiler is not None else nullcontext()
            with step_stage:
                sigma = scheduler_sigma(scheduler, step_idx, timestep)
                predicted = predict_flow(
                    self.state.dense_history,
                    sigma,
                    self.state.steps_since_dense,
                    max_predict_steps,
                )
                risk = (
                    flow_risk(self.state.dense_history, predicted, self.state.last_used_flow)
                    if predicted is not None
                    else None
                )
                mode = self._choose_mode(
                    step_idx=step_idx,
                    predicted_flow=predicted,
                    risk=risk,
                )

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
                    with (
                        profiler.stage("method_kama_planner_ms", category="denoise_breakdown")
                        if profiler is not None
                        else nullcontext()
                    ):
                        self.state.record_planner_score(
                            self._last_risk_value if self._last_risk_value is not None else risk
                        )
                    flow = predicted
                    next_latents = self._scheduler_step(ctx, flow, timestep)
                    self.state.record_flow(flow, sigma, step_idx, dense=False)
                    self.state.predicted_steps += 1
                    self.state.skipped_steps += 1
                else:
                    with (
                        profiler.stage("method_kama_planner_ms", category="denoise_breakdown")
                        if profiler is not None
                        else nullcontext()
                    ):
                        self.state.record_planner_score(
                            self._last_risk_value if self._last_risk_value is not None else risk
                        )
                        rows = tile_refresh_mask(
                            risk,
                            tile_grid=(tile_rows, tile_cols),
                            refresh_fraction=refresh_fraction,
                            token_ids=ctx.latent_ids[: ctx.latents.shape[1]],
                        )
                    refreshed_flow = self._flow_for_mode(
                        ctx,
                        timestep,
                        mode="region",
                        rows=rows,
                    )
                    with (
                        profiler.stage("method_kama_region_ms", category="denoise_breakdown")
                        if profiler is not None
                        else nullcontext()
                    ):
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
        self.state.finalize_metrics(len(ctx.timesteps))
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
