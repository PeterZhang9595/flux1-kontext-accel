"""Three-mode KAMA-WC adapter for FLUX.1 Kontext."""

from __future__ import annotations

from contextlib import nullcontext
import inspect
import logging
import math
from typing import Any

import torch

from src.methods.base import BaseAdapter, DenoiseContext
from src.methods.kamav2.core import (
    MethodState,
    compute_cas_drift,
    heterogeneous_predict_flow,
    history_validity,
    install_selective_ff,
    materialize_metrics,
    restore_selective_ff,
    scheduler_sigma_schedule,
    select_region_mask,
    shadow_errors,
    validate_target_mask,
)

logger = logging.getLogger("kamav2")


class Adapter(BaseAdapter):
    """DENSE/REGION/PREDICT KAMA-WC scheduler.

    A REGION attempt remains a trial until its final mixed flow passes all
    checks. The scheduler is called exactly once after the chosen action.
    """

    name = "kamav2"

    def __init__(self, cfg: dict[str, Any]) -> None:
        super().__init__(cfg)
        self.state = MethodState()
        self._original_ff: dict[int, torch.nn.Module] = {}
        self._cache_ctx_accepts_timestep: bool | None = None
        self._sample_cfg: tuple[bool, float] | None = None
        self._region_available = False

        self.policy = str(self.params.get("policy", "wc_three")).lower()
        if self.policy not in {"wc_two", "wc_three"}:
            raise ValueError("kamav2 policy must be 'wc_two' or 'wc_three'.")
        self.warmup_steps = self._int("dense_warmup_steps", 3)
        self.max_predict_steps = self._int("max_predict_steps", 3)
        self.audit_interval = self._int("dense_audit_interval", 8)
        self.max_span = self._float("max_extrapolation_span", 4.0)
        self.stable_percentile = self._float("stable_percentile", 0.30)
        self.chaotic_percentile = self._float("chaotic_percentile", 0.70)
        self.curvature_epsilon = self._float("curvature_epsilon", 1.0e-6)
        self.cas_threshold = self._float("cas_threshold", 0.6)
        self.curvature_cap = self._float("cas_curvature_cap", 10.0)
        self.cas_epsilon = self._float("cas_epsilon", 1.0e-6)
        self.shadow_eval = self._bool("shadow_eval", True)
        self.verbose_log = self._bool("verbose_log", True)

        self.tile_grid = (self._int("tile_rows", 4), self._int("tile_cols", 4))
        self.region_max_fraction = self._float("region_max_fraction", 0.5)
        self.region_min_fraction = self._float("region_min_fraction", 1.0e-6)
        self.region_margin = self._float("region_margin", 0.05)
        self.cache_blocks = self._int("mlp_cache_blocks", 1)
        self.image_error_threshold = self._float("image_error_threshold", 0.05)
        self.key_error_threshold = self._float("key_block_error_threshold", self.image_error_threshold)
        self.key_blocks = tuple(self.params.get("key_blocks", ()) or ())
        self.profile_required = self._bool("profile_required", True)
        self.profile_calibrated = self._bool("profile_calibrated", False)
        self.profile_min_samples = self._int("profile_min_samples", 1)
        self.quality_profile = self.params.get("quality_profile") or {}
        self.cost_profile = self.params.get("cost_profile") or {}
        self.quality_profile_signature = str(self.params.get("quality_profile_signature", ""))
        self.cost_profile_signature = str(self.params.get("cost_profile_signature", ""))
        self._validate_params()

    def _int(self, name: str, default: int) -> int:
        try:
            return int(self.params.get(name, default))
        except (TypeError, ValueError):
            return default

    def _float(self, name: str, default: float) -> float:
        try:
            return float(self.params.get(name, default))
        except (TypeError, ValueError):
            return default

    def _bool(self, name: str, default: bool) -> bool:
        value = self.params.get(name, default)
        if isinstance(value, str):
            return value.strip().lower() in {"1", "true", "yes", "on"}
        return bool(value)

    def _validate_params(self) -> None:
        if self.params.get("chaotic_predictor", "hermite_damped") != "hermite_damped":
            raise ValueError("kamav2 supports chaotic_predictor='hermite_damped'.")
        if min(self.warmup_steps, self.max_predict_steps, self.audit_interval) < 0:
            raise ValueError("KAMA step counts must be nonnegative.")
        if not 0.0 <= self.stable_percentile < self.chaotic_percentile <= 1.0:
            raise ValueError("stable_percentile must be below chaotic_percentile.")
        for name, value in {
            "max_extrapolation_span": self.max_span,
            "curvature_epsilon": self.curvature_epsilon,
            "cas_epsilon": self.cas_epsilon,
            "region_min_fraction": self.region_min_fraction,
        }.items():
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive.")
        if not math.isfinite(self.region_max_fraction) or not 0.0 < self.region_max_fraction < 1.0:
            raise ValueError("region_max_fraction must be in (0, 1).")
        if self.region_min_fraction >= self.region_max_fraction:
            raise ValueError("region_min_fraction must be below region_max_fraction.")
        if self.curvature_cap < 0.0 or not math.isfinite(self.curvature_cap):
            raise ValueError("cas_curvature_cap must be finite and nonnegative.")
        if self.cas_threshold < 0.0 or not math.isfinite(self.cas_threshold):
            raise ValueError("cas_threshold must be finite and nonnegative.")
        if int(self.params.get("hap_window", 0)) != 0:
            raise ValueError("kamav2 requires hap_window=0.")
        if self.profile_min_samples < 1:
            raise ValueError("profile_min_samples must be at least one.")
        if self.profile_calibrated:
            self._validate_profile(self.quality_profile, "quality_profile")
            self._validate_profile(self.cost_profile, "cost_profile")
        if self.policy == "wc_three":
            if not self._bool("enable_region_refresh", True):
                raise ValueError("wc_three requires enable_region_refresh=true.")
            if not self._bool("enable_region_mlp_cache", True):
                raise ValueError("wc_three requires enable_region_mlp_cache=true.")

    def _validate_profile(self, profile: Any, name: str) -> None:
        if not isinstance(profile, dict) or not profile.get("version"):
            raise ValueError(f"{name} must include an inline versioned mapping.")
        if str(profile.get("device", "")).lower() != "cuda":
            raise ValueError(f"{name}.device must be 'cuda'.")
        samples = profile.get("samples", profile.get("min_samples", 0))
        try:
            samples = int(samples)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name}.min_samples must be an integer.") from exc
        if samples < self.profile_min_samples:
            raise ValueError(f"{name} has fewer than profile_min_samples samples.")
        expected_signature = (
            self.quality_profile_signature if name == "quality_profile" else self.cost_profile_signature
        )
        if expected_signature and str(profile.get("version")) != expected_signature:
            raise ValueError(f"{name} version does not match its profile signature.")

    def setup(self, pipe: Any, cfg: dict[str, Any]) -> None:
        if self.policy != "wc_three":
            return
        self._original_ff = install_selective_ff(
            getattr(pipe, "transformer", None), self.state, self.cache_blocks
        )
        self._region_available = bool(self._original_ff)
        if not self._region_available:
            logger.warning("kamav2 REGION disabled because no selectable FF block was found")

    def before_sample(self, pipe: Any, sample_meta: dict[str, Any]) -> None:
        super().before_sample(pipe, sample_meta)
        self.state.reset()
        self._sample_cfg = None

    def _cache_context(self, pipe: Any, name: str, timestep: torch.Tensor) -> Any:
        cache_fn = getattr(getattr(pipe, "transformer", None), "cache_context", None)
        if cache_fn is None:
            return nullcontext()
        if self._cache_ctx_accepts_timestep is None:
            try:
                params = inspect.signature(cache_fn).parameters
                self._cache_ctx_accepts_timestep = "timestep" in params or any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
                )
            except (TypeError, ValueError):
                self._cache_ctx_accepts_timestep = False
        if self._cache_ctx_accepts_timestep:
            return cache_fn(name, timestep=timestep)
        return cache_fn(name)

    @staticmethod
    def _stage(ctx: DenoiseContext, name: str):
        return (
            ctx.profiler.stage(name, category="denoise_breakdown")
            if ctx.profiler is not None else nullcontext()
        )

    def _transformer_flow(
        self, ctx: DenoiseContext, timestep: torch.Tensor, *, branch: str,
        mode: str, rows: torch.Tensor | None = None,
    ) -> torch.Tensor:
        latents = ctx.latents
        hidden_states = torch.cat([latents, ctx.image_latents], dim=1) if ctx.image_latents is not None else latents
        self.state.set_transformer_mode(mode, branch=branch, rows=rows, capture_dense_ff=mode == "dense")
        cond = branch == "cond"
        with self._stage(ctx, "denoise_dit_cond_ms" if cond else "denoise_dit_uncond_ms"):
            with self._cache_context(ctx.pipe, branch, timestep):
                output = ctx.pipe.transformer(
                    hidden_states=hidden_states,
                    timestep=timestep.expand(latents.shape[0]).to(latents.dtype) / 1000,
                    guidance=ctx.guidance,
                    pooled_projections=ctx.pooled_prompt_embeds if cond else ctx.negative_pooled_prompt_embeds,
                    encoder_hidden_states=ctx.prompt_embeds if cond else ctx.negative_prompt_embeds,
                    txt_ids=ctx.text_ids if cond else ctx.negative_text_ids,
                    img_ids=ctx.latent_ids,
                    joint_attention_kwargs=ctx.joint_attention_kwargs,
                    return_dict=False,
                )[0]
        self.state.transformer_calls += 1
        if output.shape[1] < latents.shape[1]:
            raise RuntimeError("Flux transformer returned fewer target tokens than latents.")
        return output[:, : latents.shape[1]].clone()

    def _model_flow(self, ctx: DenoiseContext, timestep: torch.Tensor, *, mode: str, rows: torch.Tensor | None = None) -> torch.Tensor:
        cond = self._transformer_flow(ctx, timestep, branch="cond", mode=mode, rows=rows)
        if not ctx.do_true_cfg:
            return cond
        uncond = self._transformer_flow(ctx, timestep, branch="uncond", mode=mode, rows=rows)
        return uncond + ctx.true_cfg_scale * (cond - uncond)

    def _profile(self, profile: dict[str, Any], section: str, key: str, default: float) -> float:
        if not isinstance(profile, dict):
            return default
        source = profile if not section else profile.get(section, {})
        value: Any = source.get(key, default) if isinstance(source, dict) else default
        try:
            return float(value)
        except (TypeError, ValueError):
            return default

    def _cost_allows_region(self) -> bool:
        if not self.profile_required or not self.profile_calibrated:
            return True
        dense = self._profile(self.cost_profile, "", "dense_ms", math.nan)
        region = self._profile(self.cost_profile, "", "region_ms", math.nan)
        planner = self._profile(self.cost_profile, "", "planner_ms", 0.0)
        retry = max(0.0, self._profile(self.cost_profile, "", "retry_fraction", 0.0))
        margin = max(0.0, self._profile(self.cost_profile, "", "min_savings_fraction", 0.0))
        if not all(math.isfinite(v) for v in (dense, region, planner, retry, margin)) or dense <= 0.0:
            return False
        return region + planner + retry * dense < dense * (1.0 - margin)

    def _predict_quality_allows(self) -> bool:
        if not self.profile_calibrated:
            return False
        estimate = self._profile(self.quality_profile, "prediction", "error_p95", math.nan)
        return math.isfinite(estimate) and estimate <= self.image_error_threshold

    def _region_quality_allows(self) -> bool:
        if not self.profile_calibrated:
            return False
        estimate = self._profile(self.quality_profile, "region", "error_p95", math.nan)
        if not math.isfinite(estimate) or estimate > self.image_error_threshold + self.region_margin:
            return False
        if self.key_blocks:
            key_estimate = self._profile(self.quality_profile, "region", "key_error_p95", math.nan)
            if not math.isfinite(key_estimate) or key_estimate > self.key_error_threshold + self.region_margin:
                return False
        return True

    def _shared_rows(self, mask: torch.Tensor) -> torch.Tensor | None:
        if mask.ndim != 2 or mask.shape[0] == 0:
            return None
        first = mask[0]
        if not bool(torch.equal(mask, first.unsqueeze(0).expand_as(mask))):
            return None
        return first

    def _candidate_mask(
        self, ctx: DenoiseContext
    ) -> tuple[torch.Tensor | None, torch.Tensor | float, str | None]:
        if not self._region_available or self.state.curvature is None:
            return None, 0.0, "REGION_NO_CACHE"
        target_tokens = int(ctx.latents.shape[1])
        ids = ctx.latent_ids[:target_tokens]
        scores = self.state.curvature.float()
        if self.state.velocities is not None:
            scores = scores + 0.05 * self.state.velocities[0].float().square().mean(dim=-1).sqrt()
        mask, fraction, reason = select_region_mask(scores, ids, tile_grid=self.tile_grid, max_fraction=self.region_max_fraction)
        if mask is None:
            return None, fraction, reason or "REGION_NO_MASK"
        ok, reason, normalized = validate_target_mask(mask, target_tokens, ctx.latents.shape[0], q_max=self.region_max_fraction)
        if not ok or normalized is None:
            return None, fraction, reason or "REGION_MASK_INVALID"
        if fraction < self.region_min_fraction:
            return None, fraction, "REGION_FRACTION_TOO_SMALL"
        shared = self._shared_rows(normalized)
        return (shared, fraction, None) if shared is not None else (None, fraction, "REGION_BATCH_MASK_MISMATCH")

    def _plan(self, ctx: DenoiseContext, step_idx: int, sigma: torch.Tensor):
        state = self.state
        groups = state.token_groups
        counts = groups.counts if groups is not None else {}
        total = sum(counts.values()) if counts else 0
        diag: dict[str, Any] = {
            "step": step_idx, "sigma": sigma,
            "history_len": len(state.dense_history), "steps_since_dense": state.steps_since_dense,
            "cas_threshold": self.cas_threshold, "cas_accumulated_drift": state.cas_accumulated_drift,
            "cas_step_drift": None, "region_fraction": 0.0, "region_reason": None,
            "predict_error_p95": self._profile(self.quality_profile, "prediction", "error_p95", math.nan),
            "region_error_p95": self._profile(self.quality_profile, "region", "error_p95", math.nan),
        }
        for name in ("stable", "linear", "chaotic"):
            diag[f"{name}_count"] = counts.get(name, 0)
            count = counts.get(name, 0)
            diag[f"{name}_fraction"] = count / total.clamp_min(1.0) if torch.is_tensor(total) else 0.0
        invalid = history_validity(state.dense_history, sigma, max_extrapolation_span=self.max_span)
        if invalid is not None:
            return "dense", invalid, diag, None, None
        if groups is None:
            return "dense", state.group_reason or "WARMUP", diag, None, None
        forced = None
        if step_idx < self.warmup_steps:
            forced = "WARMUP"
        elif state.steps_since_dense >= self.max_predict_steps:
            forced = "MAX_AGE"
        elif self.audit_interval and step_idx % self.audit_interval == 0:
            forced = "AUDIT"
        predicted = heterogeneous_predict_flow(state, sigma, state.steps_since_dense, self.max_predict_steps)
        if predicted is None:
            return "dense", "NONFINITE_PREDICTION", diag, None, None
        predicted = predicted.to(device=ctx.latents.device, dtype=ctx.latents.dtype)
        if predicted.shape != ctx.latents.shape:
            return "dense", "NONFINITE_PREDICTION", diag, None, None
        drift = compute_cas_drift(state, predicted, self.curvature_cap, self.cas_epsilon)
        diag["cas_step_drift"] = drift
        diag["cas_accumulated_drift"] = state.cas_accumulated_drift + drift
        if forced is not None and not self.shadow_eval:
            return "dense", forced, diag, None, None
        candidate_ok = torch.isfinite(predicted).all() & torch.isfinite(drift) & (
            state.cas_accumulated_drift + drift < self.cas_threshold
        )
        # Mode selection is the planner boundary. Keep every candidate tensor
        # on CUDA and synchronize only to select the Python control-flow branch.
        p_ok = bool(candidate_ok) and self._predict_quality_allows()
        if forced is None and p_ok:
            return "predict", "PREDICT_PASS", diag, predicted, None
        if self.policy != "wc_three" or forced is not None:
            reason = forced or "PREDICT_OR_CAS_REJECT"
            return "dense", reason, diag, predicted, None
        if not self._region_quality_allows():
            return "dense", "REGION_QUALITY_REJECT", diag, predicted, None
        if not self._cost_allows_region():
            return "dense", "REGION_COST_REJECT", diag, predicted, None
        rows, fraction, mask_reason = self._candidate_mask(ctx)
        diag["region_fraction"] = fraction
        diag["region_reason"] = mask_reason
        if rows is None:
            return "dense", mask_reason or "REGION_NO_CANDIDATE", diag, predicted, None
        return "region", "REGION_TRIAL", diag, predicted, rows

    def _record(self, mode: str, reason: str, diag: dict[str, Any], calls: int) -> None:
        diag.update(mode=mode, reason=reason, transformer_calls=calls)
        self.state.record_mode_reason(reason)
        self.state.step_records.append(diag)
        if self.verbose_log:
            logger.info("KAMA-WC step=%s mode=%s reason=%s", diag["step"], mode, reason)

    def denoise_loop(self, ctx: DenoiseContext) -> torch.Tensor:
        scheduler = ctx.pipe.scheduler
        if hasattr(scheduler, "set_begin_index"):
            scheduler.set_begin_index(0)
        sigmas = scheduler_sigma_schedule(scheduler, len(ctx.timesteps))
        if sigmas.numel() < len(ctx.timesteps):
            sigmas = ctx.timesteps.detach().float() / 1000.0
        if not sigmas.is_cuda or not ctx.latents.is_cuda or not ctx.timesteps.is_cuda:
            raise RuntimeError("kamav2 requires CUDA latents, timesteps, and scheduler sigmas.")
        try:
            for step_idx, timestep in enumerate(ctx.timesteps):
                if getattr(ctx.pipe, "interrupt", False):
                    continue
                ctx.pipe._current_timestep = timestep
                with (ctx.profiler.step(step_idx) if ctx.profiler is not None else nullcontext()):
                    with self._stage(ctx, "method_kama_planner_ms"):
                        cfg_key = (ctx.do_true_cfg, float(ctx.true_cfg_scale) if ctx.do_true_cfg else 1.0)
                        changed = self._sample_cfg is not None and self._sample_cfg != cfg_key
                        if changed:
                            self.state.clear_history()
                        self._sample_cfg = cfg_key
                        sigma = sigmas[step_idx]
                        mode, reason, diag, predicted, rows = self._plan(ctx, step_idx, sigma)
                        if changed:
                            mode, reason, predicted, rows = "dense", "CONTEXT_CHANGED", None, None
                    calls_before = self.state.transformer_calls
                    committed_mode = mode
                    if mode == "predict":
                        assert predicted is not None
                        flow = predicted
                    elif mode == "region":
                        assert predicted is not None and rows is not None
                        with self._stage(ctx, "method_kama_region_ms"):
                            self.state.begin_region_trial(rows)
                            try:
                                regional = self._model_flow(ctx, timestep, mode="region", rows=rows)
                                mask = rows.view(1, -1, 1).expand(ctx.latents.shape[0], -1, -1)
                                candidate = torch.where(mask, regional, predicted)
                                drift = compute_cas_drift(self.state, candidate, self.curvature_cap, self.cas_epsilon)
                                ok_tensor = torch.isfinite(candidate).all() & torch.isfinite(drift) & (
                                    self.state.cas_accumulated_drift + drift < self.cas_threshold
                                )
                                # The trial must commit or fall back before the
                                # scheduler step, so this is a single boundary check.
                                ok = bool(ok_tensor) and not self.state.region_cache_failed
                                if ok:
                                    flow = candidate
                                    diag["cas_step_drift"] = drift
                                    diag["cas_accumulated_drift"] = self.state.cas_accumulated_drift + drift
                                    self.state.finish_region_trial(True)
                                else:
                                    self.state.finish_region_trial(False)
                                    committed_mode = "dense"
                                    reason = "REGION_REJECT"
                                    flow = self._model_flow(ctx, timestep, mode="dense")
                            except Exception:
                                self.state.finish_region_trial(False)
                                raise
                    else:
                        with self._stage(ctx, "method_kama_dense_ms"):
                            flow = self._model_flow(ctx, timestep, mode="dense")
                    with self._stage(ctx, "denoise_scheduler_ms"):
                        ctx.latents = scheduler.step(flow, timestep, ctx.latents, return_dict=False)[0]
                    with self._stage(ctx, "method_kama_update_ms"):
                        if committed_mode == "dense":
                            if self.shadow_eval and predicted is not None:
                                diag.update(shadow_errors(predicted, flow, self.state.token_groups, self.cas_epsilon))
                            self.state.commit_dense(flow, sigma, step_idx)
                            self.state.refresh_groups(self.stable_percentile, self.chaotic_percentile, self.curvature_epsilon)
                        else:
                            assert diag["cas_step_drift"] is not None
                            self.state.commit_approx(
                                flow,
                                sigma,
                                step_idx,
                                cas_drift=diag["cas_step_drift"],
                            )
                            self.state.region_steps += 1
                            if rows is not None:
                                self.state.region_tokens_refreshed += rows.sum()
                            self.state.region_tokens_total += int(rows.numel()) if rows is not None else 0
                        self._record(committed_mode, reason, diag, self.state.transformer_calls - calls_before)
        finally:
            ctx.pipe._current_timestep = None
        self.state.finalize_metrics(len(ctx.timesteps))
        return ctx.latents

    def after_sample(self, pipe: Any, sample_meta: dict[str, Any]) -> dict[str, Any]:
        metrics = materialize_metrics(dict(self.state.extra_stats))
        metrics.update({
            "policy": self.policy,
            "region_available": self._region_available,
            "profile_calibrated": self.profile_calibrated,
            "quality_profile_version": self.quality_profile.get("version") if isinstance(self.quality_profile, dict) else None,
            "cost_profile_version": self.cost_profile.get("version") if isinstance(self.cost_profile, dict) else None,
        })
        return metrics

    def teardown(self, pipe: Any) -> None:
        restore_selective_ff(getattr(pipe, "transformer", None), self._original_ff)
        self._original_ff = {}
        self._region_available = False
        self.state.reset()

