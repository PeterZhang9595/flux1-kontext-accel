from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass, field
import inspect
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from src.config import load_config
from src.engine.builder import (
    PREFERRED_KONTEXT_RESOLUTIONS,
    build_base_pipeline,
    maybe_compile_transformer,
)
from src.engine.profiler import StageProfiler
from src.methods.base import BaseAdapter, DenoiseContext, load_adapter


def calculate_shift(
    image_seq_len: int,
    base_seq_len: int = 256,
    max_seq_len: int = 4096,
    base_shift: float = 0.5,
    max_shift: float = 1.15,
) -> float:
    m = (max_shift - base_shift) / (max_seq_len - base_seq_len)
    b = base_shift - m * base_seq_len
    return image_seq_len * m + b


@dataclass
class InferenceResult:
    """Standardized output returned by `KontextEngine.generate`."""

    image: Any
    height: int
    width: int
    num_inference_steps: int
    seed: int
    timings_ms: dict[str, float] = field(default_factory=dict)
    denoise_breakdown_ms: dict[str, float] = field(default_factory=dict)
    step_timings_ms: list[float] = field(default_factory=list)
    peak_vram_gb: float = 0.0
    method_metrics: dict[str, Any] = field(default_factory=dict)


class KontextEngine:
    """
    Modular, transparent inference runner built around `diffusers.FluxKontextPipeline`.

    Decomposes `FluxKontextPipeline.__call__` into 4 cleanly timed & hookable stages:
    1. `encode_prompt`   (CLIP + T5 text encoding)
    2. `prepare_latents` (Condition image bucketing + VAE encode + initial Gaussian noise)
    3. `denoise`         (DiT Flow-Matching loop, delegating to `BaseAdapter` hooks when overridden)
    4. `vae_decode`      (Latent unpacking + VAE decode + postprocess)
    """

    def __init__(self, pipe: Any, adapter: BaseAdapter, cfg: dict[str, Any]) -> None:
        self.pipe = pipe
        self.adapter = adapter
        self.cfg = cfg
        self._cache_ctx_accepts_timestep: bool | None = None

    def _transformer_cache_context(self, name: str, timestep: torch.Tensor) -> Any:
        cache_fn = getattr(self.pipe.transformer, "cache_context", None)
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

    @classmethod
    def from_config(
        cls,
        config_source: str | Path | dict[str, Any],
        overrides: dict[str, Any] | list[str] | None = None,
    ) -> "KontextEngine":
        cfg = load_config(config_source, overrides=overrides)
        pipe = build_base_pipeline(cfg)
        adapter = load_adapter(cfg)
        adapter.setup(pipe, cfg)
        maybe_compile_transformer(pipe, cfg.get("transformer", {}))
        return cls(pipe=pipe, adapter=adapter, cfg=cfg)

    @property
    def execution_device(self) -> torch.device:
        model_cfg = self.cfg.get("model", {})
        if model_cfg.get("offload_mode", "none") == "preencode_offload_text":
            return next(self.pipe.transformer.parameters()).device
        return self.pipe._execution_device

    def make_generator(self, sample_idx: int = 0, seed_override: int | None = None) -> tuple[torch.Generator, int]:
        runtime_cfg = self.cfg.get("runtime", {})
        base_seed = int(runtime_cfg.get("seed", 42))
        per_sample = bool(runtime_cfg.get("deterministic_per_sample", True))
        gen_device = runtime_cfg.get("generator_device", "cpu")

        if gen_device == "cuda" and not torch.cuda.is_available():
            gen_device = "cpu"

        actual_seed = int(seed_override) if seed_override is not None else (base_seed + sample_idx if per_sample else base_seed)
        generator = torch.Generator(device=gen_device).manual_seed(actual_seed)
        return generator, actual_seed

    def _load_image_if_path(self, image: Any) -> Any:
        if isinstance(image, (str, Path)):
            return Image.open(image).convert("RGB")
        return image

    def resolve_target_resolution(
        self,
        image: Any | None,
        height: int | None = None,
        width: int | None = None,
    ) -> tuple[int, int]:
        """Resolve `(height, width)` avoiding the fixed 1024x1024 aspect-ratio squash bug."""
        pipe_cfg = self.cfg.get("pipeline", {})
        max_area = int(pipe_cfg.get("max_area", 1024**2))
        mode = pipe_cfg.get("resolution_mode", "match_input_bucket")
        multiple_of = self.pipe.vae_scale_factor * 2

        if height is not None and width is not None:
            aspect_ratio = width / height
        elif image is not None and mode in ("match_input_bucket", "match_input_aspect"):
            img_sample = image[0] if isinstance(image, list) else image
            if isinstance(img_sample, torch.Tensor) and img_sample.ndim == 4 and img_sample.size(1) == self.pipe.latent_channels:
                in_h, in_w = img_sample.shape[2] * self.pipe.vae_scale_factor, img_sample.shape[3] * self.pipe.vae_scale_factor
            else:
                in_h, in_w = self.pipe.image_processor.get_default_height_width(img_sample)
            aspect_ratio = in_w / in_h

            if mode == "match_input_bucket":
                _, bucket_w, bucket_h = min(
                    (abs(aspect_ratio - w / h), w, h) for w, h in PREFERRED_KONTEXT_RESOLUTIONS
                )
                scale = (max_area / (1024 * 1024)) ** 0.5
                out_w = int(round(bucket_w * scale)) // multiple_of * multiple_of
                out_h = int(round(bucket_h * scale)) // multiple_of * multiple_of
                return out_h, out_w
        else:
            aspect_ratio = 1.0

        out_w = int(round((max_area * aspect_ratio) ** 0.5)) // multiple_of * multiple_of
        out_h = int(round((max_area / aspect_ratio) ** 0.5)) // multiple_of * multiple_of
        return out_h, out_w

    def _encode_prompts_stage(
        self,
        prompt: str | list[str],
        negative_prompt: str | list[str] | None,
        do_true_cfg: bool,
        max_sequence_length: int,
        lora_scale: float | None,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        offload_text = self.cfg.get("model", {}).get("offload_mode") == "preencode_offload_text"
        if offload_text:
            if getattr(self.pipe, "text_encoder", None) is not None:
                self.pipe.text_encoder.to(device)
            if getattr(self.pipe, "text_encoder_2", None) is not None:
                self.pipe.text_encoder_2.to(device)

        try:
            prompt_embeds, pooled_prompt_embeds, text_ids = self.pipe.encode_prompt(
                prompt=prompt,
                prompt_2=None,
                device=device,
                num_images_per_prompt=1,
                max_sequence_length=max_sequence_length,
                lora_scale=lora_scale,
            )
            neg_embeds = neg_pooled = neg_text_ids = None
            if do_true_cfg:
                neg_embeds, neg_pooled, neg_text_ids = self.pipe.encode_prompt(
                    prompt=negative_prompt,
                    prompt_2=None,
                    device=device,
                    num_images_per_prompt=1,
                    max_sequence_length=max_sequence_length,
                    lora_scale=lora_scale,
                )
        finally:
            if offload_text:
                if getattr(self.pipe, "text_encoder", None) is not None:
                    self.pipe.text_encoder.to("cpu")
                if getattr(self.pipe, "text_encoder_2", None) is not None:
                    self.pipe.text_encoder_2.to("cpu")
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        return prompt_embeds, pooled_prompt_embeds, text_ids, neg_embeds, neg_pooled, neg_text_ids

    def default_denoise_step(self, step_idx: int, timestep: torch.Tensor, ctx: DenoiseContext) -> torch.Tensor:
        """Standard single Flow-Matching Euler step matching `FluxKontextPipeline`."""
        latents = ctx.latents
        latent_model_input = (
            torch.cat([latents, ctx.image_latents], dim=1) if ctx.image_latents is not None else latents
        )
        t_batch = timestep.expand(latents.shape[0]).to(latents.dtype)
        profiler = ctx.profiler

        cache_ctx = self._transformer_cache_context("cond", timestep)
        cond_prof = (
            profiler.stage("denoise_dit_cond_ms", category="denoise_breakdown")
            if profiler is not None
            else nullcontext()
        )
        with cond_prof:
            with cache_ctx:
                noise_pred = self.pipe.transformer(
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
            noise_pred = noise_pred[:, : latents.size(1)]

        if ctx.do_true_cfg:
            uncond_ctx = self._transformer_cache_context("uncond", timestep)
            uncond_prof = (
                profiler.stage("denoise_dit_uncond_ms", category="denoise_breakdown")
                if profiler is not None
                else nullcontext()
            )
            with uncond_prof:
                with uncond_ctx:
                    neg_noise_pred = self.pipe.transformer(
                        hidden_states=latent_model_input,
                        timestep=t_batch / 1000,
                        guidance=ctx.guidance,
                        pooled_projections=ctx.negative_pooled_prompt_embeds,
                        encoder_hidden_states=ctx.negative_prompt_embeds,
                        txt_ids=ctx.negative_text_ids,
                        img_ids=ctx.latent_ids,
                        joint_attention_kwargs=ctx.joint_attention_kwargs,
                        return_dict=False,
                    )[0]
                neg_noise_pred = neg_noise_pred[:, : latents.size(1)]
                noise_pred = neg_noise_pred + ctx.true_cfg_scale * (noise_pred - neg_noise_pred)

        sched_prof = (
            profiler.stage("denoise_scheduler_ms", category="denoise_breakdown")
            if profiler is not None
            else nullcontext()
        )
        with sched_prof:
            return self.pipe.scheduler.step(noise_pred, timestep, latents, return_dict=False)[0]

    def default_denoise_loop(self, ctx: DenoiseContext) -> torch.Tensor:
        if hasattr(self.pipe.scheduler, "set_begin_index"):
            self.pipe.scheduler.set_begin_index(0)
        profiler = ctx.profiler
        for step_idx, t in enumerate(ctx.timesteps):
            if getattr(self.pipe, "interrupt", False):
                continue
            self.pipe._current_timestep = t
            step_prof = profiler.step(step_idx) if profiler is not None else nullcontext()
            with step_prof:
                step_out = self.adapter.denoise_step(step_idx, t, ctx)
                ctx.latents = step_out if step_out is not None else self.default_denoise_step(step_idx, t, ctx)
        self.pipe._current_timestep = None
        return ctx.latents

    @torch.no_grad()
    def generate(
        self,
        image: Any | None,
        prompt: str | list[str],
        *,
        sample_idx: int = 0,
        seed: int | None = None,
        height: int | None = None,
        width: int | None = None,
        num_inference_steps: int | None = None,
        guidance_scale: float | None = None,
        negative_prompt: str | list[str] | None = None,
        joint_attention_kwargs: dict[str, Any] | None = None,
        output_type: str | None = None,
        enable_profiling: bool | None = None,
        denoise_breakdown_timing: bool | None = None,
        step_level_timing: bool | None = None,
        sample_meta: dict[str, Any] | None = None,
    ) -> InferenceResult:
        from diffusers.pipelines.flux.pipeline_flux_kontext import retrieve_timesteps

        pipe_cfg = self.cfg.get("pipeline", {})
        sched_cfg = self.cfg.get("scheduler", {})
        bench_cfg = self.cfg.get("benchmark", {})

        image = self._load_image_if_path(image)
        steps = int(num_inference_steps if num_inference_steps is not None else pipe_cfg.get("num_inference_steps", 50))
        g_scale = float(guidance_scale if guidance_scale is not None else pipe_cfg.get("guidance_scale", 2.5))
        true_cfg_scale = float(pipe_cfg.get("true_cfg_scale", 1.0))
        neg_prompt = negative_prompt if negative_prompt is not None else pipe_cfg.get("negative_prompt")
        max_seq_len = int(pipe_cfg.get("max_sequence_length", 512))
        auto_resize = bool(pipe_cfg.get("auto_resize", True))
        out_type = output_type if output_type is not None else pipe_cfg.get("output_type", "pil")
        profile_on = bool(bench_cfg.get("stage_level_timing", True) if enable_profiling is None else enable_profiling)
        breakdown_on = bool(
            bench_cfg.get("denoise_breakdown_timing", False)
            if denoise_breakdown_timing is None
            else denoise_breakdown_timing
        )
        step_timing_on = bool(
            bench_cfg.get("step_level_timing", False) if step_level_timing is None else step_level_timing
        )
        measure_vram = bool(bench_cfg.get("measure_peak_vram", True))

        generator, actual_seed = self.make_generator(sample_idx=sample_idx, seed_override=seed)
        meta = dict(sample_meta or {})
        meta.update({"sample_idx": sample_idx, "seed": actual_seed})

        self.adapter.before_sample(self.pipe, meta)

        # Optional full-pipeline override
        custom_out = self.adapter.custom_generate(
            self,
            image=image,
            prompt=prompt,
            generator=generator,
            seed=actual_seed,
            height=height,
            width=width,
            num_inference_steps=steps,
            guidance_scale=g_scale,
            negative_prompt=neg_prompt,
            joint_attention_kwargs=joint_attention_kwargs,
            output_type=out_type,
            sample_meta=meta,
        )
        if custom_out is not None:
            return custom_out

        device = self.execution_device
        profiler = StageProfiler(
            enabled=profile_on,
            measure_vram=measure_vram,
            device=device,
            denoise_breakdown_timing=breakdown_on,
            step_level_timing=step_timing_on,
        )

        target_h, target_w = self.resolve_target_resolution(image=image, height=height, width=width)
        multiple_of = self.pipe.vae_scale_factor * 2
        batch_size = 1 if isinstance(prompt, str) else len(prompt)
        do_true_cfg = true_cfg_scale > 1.0 and neg_prompt is not None
        attn_kwargs = dict(joint_attention_kwargs or {})
        lora_scale = attn_kwargs.get("scale", None)

        self.pipe._guidance_scale = g_scale
        self.pipe._joint_attention_kwargs = attn_kwargs
        self.pipe._current_timestep = None
        self.pipe._interrupt = False

        with profiler.stage("total_ms"):
            # Stage 1: Encode text prompt(s)
            with profiler.stage("encode_prompt_ms"):
                (
                    prompt_embeds,
                    pooled_prompt_embeds,
                    text_ids,
                    neg_embeds,
                    neg_pooled,
                    neg_text_ids,
                ) = self._encode_prompts_stage(
                    prompt=prompt,
                    negative_prompt=neg_prompt,
                    do_true_cfg=do_true_cfg,
                    max_sequence_length=max_seq_len,
                    lora_scale=lora_scale,
                    device=device,
                )

            # Stage 2: Preprocess condition image & encode/pack latents
            with profiler.stage("prepare_latents_ms"):
                image_tensor = image
                if image is not None and not (
                    isinstance(image, torch.Tensor) and image.ndim == 4 and image.size(1) == self.pipe.latent_channels
                ):
                    img_first = image[0] if isinstance(image, list) else image
                    img_h, img_w = self.pipe.image_processor.get_default_height_width(img_first)
                    aspect = img_w / img_h
                    if auto_resize:
                        _, img_w, img_h = min(
                            (abs(aspect - w / h), w, h) for w, h in PREFERRED_KONTEXT_RESOLUTIONS
                        )
                    img_w = img_w // multiple_of * multiple_of
                    img_h = img_h // multiple_of * multiple_of
                    image_tensor = self.pipe.image_processor.resize(image, img_h, img_w)
                    image_tensor = self.pipe.image_processor.preprocess(image_tensor, img_h, img_w)

                num_channels_latents = self.pipe.transformer.config.in_channels // 4
                latents, image_latents, latent_ids, image_ids = self.pipe.prepare_latents(
                    image_tensor,
                    batch_size,
                    num_channels_latents,
                    target_h,
                    target_w,
                    prompt_embeds.dtype,
                    device,
                    generator,
                    None,
                )
                if image_ids is not None:
                    latent_ids = torch.cat([latent_ids, image_ids], dim=0)

            # Stage 3: Prepare timesteps & run Flow-Matching DiT denoising loop
            with profiler.stage("denoise_ms"):
                with profiler.stage("denoise_setup_ms", category="denoise_breakdown"):
                    image_seq_len = latents.shape[1]
                    custom_schedule = self.adapter.prepare_timesteps(self.pipe, image_seq_len, steps, device)
                    if custom_schedule is not None:
                        timesteps, effective_steps = custom_schedule
                    else:
                        custom_sigmas = sched_cfg.get("custom_sigmas")
                        sigmas = (
                            np.linspace(1.0, 1.0 / steps, steps).tolist()
                            if custom_sigmas is None
                            else list(custom_sigmas)
                        )
                        if self.pipe.scheduler.config.get("use_dynamic_shifting", False):
                            mu = calculate_shift(
                                image_seq_len,
                                self.pipe.scheduler.config.get("base_image_seq_len", 256),
                                self.pipe.scheduler.config.get("max_image_seq_len", 4096),
                                self.pipe.scheduler.config.get("base_shift", 0.5),
                                self.pipe.scheduler.config.get("max_shift", 1.15),
                            )
                            timesteps, effective_steps = retrieve_timesteps(
                                self.pipe.scheduler, steps, device, sigmas=sigmas, mu=mu
                            )
                        else:
                            timesteps, effective_steps = retrieve_timesteps(
                                self.pipe.scheduler, steps, device, sigmas=sigmas
                            )

                    self.pipe._num_timesteps = len(timesteps)
                    if self.pipe.transformer.config.guidance_embeds:
                        guidance = torch.full([1], g_scale, device=device, dtype=torch.float32).expand(latents.shape[0])
                    else:
                        guidance = None

                ctx = DenoiseContext(
                    pipe=self.pipe,
                    cfg=self.cfg,
                    timesteps=timesteps,
                    num_inference_steps=effective_steps,
                    latents=latents,
                    image_latents=image_latents,
                    latent_ids=latent_ids,
                    prompt_embeds=prompt_embeds,
                    pooled_prompt_embeds=pooled_prompt_embeds,
                    text_ids=text_ids,
                    guidance=guidance,
                    do_true_cfg=do_true_cfg,
                    true_cfg_scale=true_cfg_scale,
                    negative_prompt_embeds=neg_embeds,
                    negative_pooled_prompt_embeds=neg_pooled,
                    negative_text_ids=neg_text_ids,
                    joint_attention_kwargs=attn_kwargs,
                    height=target_h,
                    width=target_w,
                    profiler=profiler,
                )

                if hasattr(self.pipe.scheduler, "set_begin_index"):
                    self.pipe.scheduler.set_begin_index(0)
                loop_out = self.adapter.denoise_loop(ctx)
                latents = loop_out if loop_out is not None else self.default_denoise_loop(ctx)

            # Stage 4: Unpack latents & VAE decode
            with profiler.stage("vae_decode_ms"):
                if out_type == "latent":
                    output_images = latents
                else:
                    unpacked = self.pipe._unpack_latents(latents, target_h, target_w, self.pipe.vae_scale_factor)
                    unpacked = (unpacked / self.pipe.vae.config.scaling_factor) + self.pipe.vae.config.shift_factor
                    decoded = self.pipe.vae.decode(unpacked.to(self.pipe.vae.dtype), return_dict=False)[0]
                    output_images = self.pipe.image_processor.postprocess(decoded, output_type=out_type)

        timings_ms, denoise_breakdown_ms, step_timings_ms, peak_vram_gb = profiler.finalize_detailed(
            num_steps=effective_steps
        )
        method_metrics = self.adapter.after_sample(self.pipe, meta)
        self.pipe.maybe_free_model_hooks()

        final_image = output_images[0] if isinstance(output_images, list) and len(output_images) == 1 else output_images
        return InferenceResult(
            image=final_image,
            height=target_h,
            width=target_w,
            num_inference_steps=effective_steps,
            seed=actual_seed,
            timings_ms=timings_ms,
            denoise_breakdown_ms=denoise_breakdown_ms,
            step_timings_ms=step_timings_ms,
            peak_vram_gb=peak_vram_gb,
            method_metrics=method_metrics,
        )

    def warmup(
        self,
        image: Any | None = None,
        prompt: str = "Make the scene warm sunset lighting",
        num_runs: int | None = None,
    ) -> None:
        """Run untimed warmup iterations to stabilize CUDA kernels, SDPA autotuning, and `torch.compile`."""
        runs = int(
            num_runs
            if num_runs is not None
            else self.cfg.get("benchmark", {}).get("warmup_runs", 3)
        )
        if runs <= 0:
            return

        dummy_img = image if image is not None else Image.new("RGB", (1024, 1024), color=(128, 128, 128))
        for i in range(runs):
            self.generate(image=dummy_img, prompt=prompt, sample_idx=i, enable_profiling=False)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
