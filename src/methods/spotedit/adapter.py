"""
SpotEdit / SpotEdit+ 推理加速方法适配器：
- `configs/methods/spotedit.yaml`      -> 运行 Phase 1 论文纯净基线（所有增强开关默认关闭）；
- `configs/methods/spotedit_plus.yaml` -> 按需挂载 `plus.py` 中的两项轻量增强（与基线完全解耦）。
"""

from __future__ import annotations

from contextlib import nullcontext
import inspect
from typing import Any

import torch
from diffusers.models.transformers.transformer_flux import FluxAttention

from src.methods.base import BaseAdapter, DenoiseContext
from src.methods.spotedit.attention import SpotFusionAttnProcessor
from src.methods.spotedit.core import SpotEditConfig, SpotEditState
from src.methods.spotedit.plus import (
    IntervalExecPlan,
    build_interval_exec_plan,
    precompute_full_rotary_emb,
    should_recompute_mask,
)
from src.methods.spotedit.selector import (
    FluxVAETokenJudge,
    boundary_aware_smoothing,
    select_reuse_tokens_with_scores,
)


class Adapter(BaseAdapter):
    """SpotEdit / SpotEdit+ 动态 Token 裁剪与 KV 融合适配器。"""

    name = "spotedit"

    def __init__(self, cfg: dict[str, Any]) -> None:
        super().__init__(cfg)
        self.spot_cfg = SpotEditConfig.from_params(self.params)
        self.state = SpotEditState()
        self._orig_processors: dict[str, Any] | None = None
        self._cache_ctx_accepts_timestep: bool | None = None

    def setup(self, pipe: Any, cfg: dict[str, Any]) -> None:
        self.spot_cfg = SpotEditConfig.from_params(self.params)
        self.state.judge = FluxVAETokenJudge(
            vae=pipe.vae,
            layers=self.spot_cfg.vae_layers,
            patch_size=self.spot_cfg.patch_size,
        )

        orig_procs: dict[str, Any] = {}
        spot_procs: list[SpotFusionAttnProcessor] = []
        for mod_name, module in pipe.transformer.named_modules():
            if isinstance(module, FluxAttention):
                old_proc = module.processor
                orig_procs[mod_name] = old_proc
                new_proc = SpotFusionAttnProcessor(
                    state=self.state,
                    attention_backend=getattr(old_proc, "_attention_backend", None),
                    parallel_config=getattr(old_proc, "_parallel_config", None),
                )
                module.set_processor(new_proc)
                spot_procs.append(new_proc)

        self._orig_processors = orig_procs
        self.state.processors = spot_procs

    def before_sample(self, pipe: Any, sample_meta: dict[str, Any]) -> None:
        super().before_sample(pipe, sample_meta)
        self.state.reset()

    def _transformer_cache_context(self, pipe: Any, name: str, timestep: torch.Tensor) -> Any:
        cache_fn = getattr(pipe.transformer, "cache_context", None)
        if cache_fn is None:
            return nullcontext()
        if self._cache_ctx_accepts_timestep is None:
            params = inspect.signature(cache_fn).parameters
            self._cache_ctx_accepts_timestep = "timestep" in params or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
            )
        if self._cache_ctx_accepts_timestep:
            return cache_fn(name, timestep=timestep)
        return cache_fn(name)

    def denoise_loop(self, ctx: DenoiseContext) -> torch.Tensor:
        if ctx.do_true_cfg:
            raise NotImplementedError(
                "SpotEdit runs a single guidance-distilled forward pass per step and does not support "
                "`true_cfg_scale > 1.0` with `negative_prompt`."
            )

        pipe = ctx.pipe
        scfg = self.spot_cfg
        state = self.state
        profiler = ctx.profiler

        latents = ctx.latents
        image_latents = ctx.image_latents
        timesteps = ctx.timesteps
        total_steps = len(timesteps)
        device = latents.device

        vae_scale = int(pipe.vae_scale_factor)
        h_tok = (2 * (int(ctx.height) // (vae_scale * 2))) // scfg.patch_size
        w_tok = (2 * (int(ctx.width) // (vae_scale * 2))) // scfg.patch_size

        text_n = int(ctx.prompt_embeds.shape[1])
        latent_n = int(latents.shape[1])
        image_n = int(image_latents.shape[1]) if image_latents is not None else 0
        full_seq_len = text_n + latent_n + image_n

        state.text_n = text_n
        state.latent_n = latent_n
        state.image_n = image_n
        state.skip_cond_tokens = scfg.skip_cond_tokens
        state.spotfusion_enabled = scfg.spotfusion_enabled

        reset_set = scfg.resolve_reset_steps(total_steps)
        # 在循环开始前一次性提取全时间步对应的标量 sigma 列表，彻底消除循环内 `t.item()` 同步
        sigmas_cpu: list[float] = (timesteps.detach().float() / 1000.0).cpu().tolist()
        text_rope_idx = torch.arange(text_n, device=device, dtype=torch.long)
        cond_rope_idx = (
            torch.arange(text_n + latent_n, full_seq_len, device=device, dtype=torch.long)
            if image_n > 0
            else None
        )
        # SpotEdit+ 预切 RoPE：在循环外一次性算好全长 2D RoPE，供区间首步直接切片广播
        full_rotary_emb = (
            precompute_full_rotary_emb(pipe.transformer, ctx.text_ids, ctx.latent_ids)
            if scfg.preslice_rope_broadcast
            else None
        )

        last_x0_pred: torch.Tensor | None = None
        last_noise_pred: torch.Tensor | None = None
        final_reuse_mask: torch.Tensor | None = None
        current_plan: IntervalExecPlan | None = None

        sum_active_latent_tokens = 0
        sum_reused_on_sparse_tokens = 0
        sum_active_total_seq_tokens = 0

        for step_idx, t in enumerate(timesteps):
            if getattr(pipe, "interrupt", False):
                continue

            pipe._current_timestep = t
            sigma = sigmas_cpu[step_idx]
            step_prof = profiler.step(step_idx) if profiler is not None else nullcontext()

            with step_prof:
                is_reset_step = step_idx in reset_set
                force_full = (
                    step_idx < scfg.initial_steps
                    or is_reset_step
                    or last_x0_pred is None
                    or image_latents is None
                )

                if force_full:
                    current_plan = None
                    state.clear_step_tensors()
                    state.active_latent_n = latent_n
                    state.active_image_n = image_n
                    if is_reset_step:
                        state.reset_steps_executed += 1
                else:
                    need_select = should_recompute_mask(
                        step_idx,
                        initial_steps=scfg.initial_steps,
                        reset_set=reset_set,
                        current_plan=current_plan,
                        reset_synced_select=scfg.reset_synced_select,
                    )
                    if need_select:
                        sel_prof = (
                            profiler.stage("method_spot_select_ms", category="denoise_breakdown")
                            if profiler is not None
                            else nullcontext()
                        )
                        with sel_prof:
                            state.selector_evals += 1
                            reuse_mask, uncached_idx, scores = select_reuse_tokens_with_scores(
                                last_x0_pred,
                                image_latents,
                                h_tok=h_tok,
                                w_tok=w_tok,
                                height=ctx.height,
                                width=ctx.width,
                                vae_scale_factor=vae_scale,
                                threshold=scfg.threshold,
                                method=scfg.judge_method,
                                judge=state.judge,
                                dilation_radius=scfg.dilation_radius,
                                min_threshold=scfg.min_threshold,
                                threshold_decay=scfg.threshold_decay,
                            )
                            current_plan = build_interval_exec_plan(
                                reuse_mask=reuse_mask,
                                uncached_idx=uncached_idx,
                                scores=scores,
                                text_n=text_n,
                                latent_n=latent_n,
                                image_n=image_n,
                                text_rope_idx=text_rope_idx,
                                cond_rope_idx=cond_rope_idx,
                                skip_cond_tokens=scfg.skip_cond_tokens,
                                decouple_cond_reuse=scfg.decouple_cond_reuse,
                                global_edit_gate=scfg.global_edit_gate,
                                judge_method=scfg.judge_method,
                                max_edit_ratio=scfg.max_edit_ratio,
                                global_gate_quantile=scfg.global_gate_quantile,
                                global_gate_tau=scfg.global_gate_tau,
                                preslice_rope_broadcast=scfg.preslice_rope_broadcast,
                                full_rotary_emb=full_rotary_emb,
                            )
                            if current_plan.gate_triggered:
                                state.global_gate_triggers += 1
                            if current_plan.reuse_mask is not None:
                                final_reuse_mask = current_plan.reuse_mask

                    assert current_plan is not None
                    if current_plan.mode == "full":
                        state.clear_step_tensors()
                        state.active_latent_n = latent_n
                        state.active_image_n = image_n
                    elif current_plan.mode == "cond_only":
                        state.step_mode = "cond_only"
                        state.is_sparse_step = False
                        state.active_latent_n = latent_n
                        state.active_image_n = 0
                        state.uncached_latent_idx = None
                        state.query_rope_idx = None
                        state.step_query_rotary_emb = current_plan.query_rotary_emb
                    else:
                        state.step_mode = "sparse"
                        state.is_sparse_step = True
                        state.active_latent_n = current_plan.active_latent_n
                        state.active_image_n = current_plan.active_image_n
                        state.uncached_latent_idx = current_plan.uncached_latent_idx
                        state.query_rope_idx = current_plan.query_rope_idx
                        state.step_query_rotary_emb = current_plan.query_rotary_emb
                        state.fusion_alpha = scfg.compute_fusion_alpha(sigma)

                # 构造送入 DiT 的输入序列
                if state.step_mode == "sparse":
                    uncached_latents = latents.index_select(1, state.uncached_latent_idx)
                    if state.active_image_n > 0 and image_latents is not None:
                        latent_model_input = torch.cat([uncached_latents, image_latents], dim=1)
                    else:
                        latent_model_input = uncached_latents
                    state.sparse_steps += 1
                    sum_reused_on_sparse_tokens += latent_n - state.active_latent_n
                elif state.step_mode == "cond_only":
                    latent_model_input = latents
                    state.cond_only_steps += 1
                else:
                    latent_model_input = (
                        torch.cat([latents, image_latents], dim=1) if image_latents is not None else latents
                    )
                    state.full_steps += 1

                sum_active_latent_tokens += state.active_latent_n
                sum_active_total_seq_tokens += text_n + state.active_latent_n + state.active_image_n

                t_batch = t.expand(latents.shape[0]).to(latents.dtype)
                cache_ctx = self._transformer_cache_context(pipe, "cond", t)
                dit_prof = (
                    profiler.stage("denoise_dit_cond_ms", category="denoise_breakdown")
                    if profiler is not None
                    else nullcontext()
                )
                with dit_prof:
                    with cache_ctx:
                        noise_pred = pipe.transformer(
                            hidden_states=latent_model_input,
                            timestep=t_batch / 1000,
                            guidance=ctx.guidance,
                            pooled_projections=ctx.pooled_prompt_embeds,
                            encoder_hidden_states=ctx.prompt_embeds,
                            txt_ids=ctx.text_ids,
                            img_ids=ctx.latent_ids,
                            joint_attention_kwargs=ctx.joint_attention_kwargs,
                            return_dict=False,
                        )[0]
                    # 若未开启循环外预切 RoPE，但开启了区间掩码复用，缓存首层懒切片供区间后续步直接复用
                    if (
                        scfg.reset_synced_select
                        and current_plan is not None
                        and current_plan.query_rotary_emb is None
                        and state.step_query_rotary_emb is not None
                    ):
                        current_plan.query_rotary_emb = state.step_query_rotary_emb

                wb_prof = (
                    profiler.stage("method_spot_writeback_ms", category="denoise_breakdown")
                    if profiler is not None
                    else nullcontext()
                )
                with wb_prof:
                    if state.step_mode == "sparse":
                        pred_edit = noise_pred[:, : state.active_latent_n]
                        if scfg.reuse_mode == "velocity" and image_latents is not None:
                            safe_sigma = max(sigma, scfg.sigma_eps)
                            full_pred = (latents - image_latents) / safe_sigma
                        else:
                            full_pred = last_noise_pred.clone() if last_noise_pred is not None else torch.zeros_like(latents)
                        full_pred.index_copy_(1, state.uncached_latent_idx, pred_edit)
                        noise_pred = full_pred
                    else:
                        noise_pred = noise_pred[:, :latent_n]

                    last_noise_pred = noise_pred
                    last_x0_pred = latents - sigma * noise_pred

                sched_prof = (
                    profiler.stage("denoise_scheduler_ms", category="denoise_breakdown")
                    if profiler is not None
                    else nullcontext()
                )
                with sched_prof:
                    latents = pipe.scheduler.step(noise_pred, t, latents, return_dict=False)[0]

        pipe._current_timestep = None
        state.clear_step_tensors()

        # 若使用 overwrite 模式，在循环结束后执行源图潜变量覆盖与可选边界平滑
        if scfg.reuse_mode == "overwrite" and final_reuse_mask is not None and image_latents is not None:
            reused_idx = torch.nonzero(final_reuse_mask, as_tuple=False).squeeze(-1)
            if reused_idx.numel() > 0:
                latents.index_copy_(1, reused_idx, image_latents.index_select(1, reused_idx))
                if scfg.boundary_smoothing:
                    latents = boundary_aware_smoothing(
                        latents,
                        image_latents,
                        final_reuse_mask,
                        hw=(h_tok, w_tok),
                        lambda0=scfg.boundary_smoothing_lambda,
                    )

        total_lat_budget = max(1, total_steps * latent_n)
        total_seq_budget = max(1, total_steps * full_seq_len)
        sparse_lat_budget = max(1, state.sparse_steps * latent_n)
        state.extra_stats.update(
            {
                "full_steps": state.full_steps,
                "sparse_steps": state.sparse_steps,
                "cond_only_steps": state.cond_only_steps,
                "reset_steps_executed": state.reset_steps_executed,
                "selector_evals": state.selector_evals,
                "global_gate_triggers": state.global_gate_triggers,
                "token_keep_ratio": round(sum_active_latent_tokens / total_lat_budget, 4),
                "sparse_latent_reuse_ratio": (
                    round(sum_reused_on_sparse_tokens / sparse_lat_budget, 4) if state.sparse_steps > 0 else 0.0
                ),
                "total_seq_keep_ratio": round(sum_active_total_seq_tokens / total_seq_budget, 4),
            }
        )
        ctx.latents = latents
        return latents

    def after_sample(self, pipe: Any, sample_meta: dict[str, Any]) -> dict[str, Any]:
        return {
            "skipped_steps": self.state.skipped_steps,
            **self.state.extra_stats,
        }

    def teardown(self, pipe: Any) -> None:
        self.state.reset()
        if self._orig_processors is not None:
            for mod_name, proc in self._orig_processors.items():
                pipe.transformer.get_submodule(mod_name).set_processor(proc)
            self._orig_processors = None
        self.state.processors.clear()
        self.state.judge = None
