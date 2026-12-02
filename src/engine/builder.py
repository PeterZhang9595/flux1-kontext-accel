from __future__ import annotations

import os
from typing import Any

import torch


# Official FLUX.1 Kontext training aspect-ratio buckets (width, height)
PREFERRED_KONTEXT_RESOLUTIONS: list[tuple[int, int]] = [
    (672, 1568),
    (688, 1504),
    (720, 1456),
    (752, 1392),
    (800, 1328),
    (832, 1248),
    (880, 1184),
    (944, 1104),
    (1024, 1024),
    (1104, 944),
    (1184, 880),
    (1248, 832),
    (1328, 800),
    (1392, 752),
    (1456, 720),
    (1504, 688),
    (1568, 672),
]

_DTYPE_MAP: dict[str, torch.dtype] = {
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
    "float16": torch.float16,
    "fp16": torch.float16,
    "float32": torch.float32,
    "fp32": torch.float32,
}


def resolve_dtype(dtype_name: str) -> torch.dtype:
    key = dtype_name.lower().strip()
    if key not in _DTYPE_MAP:
        raise ValueError(f"Unsupported torch_dtype '{dtype_name}'. Choose from {list(_DTYPE_MAP.keys())}.")
    return _DTYPE_MAP[key]


def configure_scheduler(pipe: Any, sched_cfg: dict[str, Any]) -> None:
    """Configure FlowMatchEulerDiscreteScheduler from YAML `scheduler` section."""
    if not sched_cfg:
        return

    from diffusers.schedulers import FlowMatchEulerDiscreteScheduler

    merged = dict(pipe.scheduler.config)
    override_keys = [
        "use_dynamic_shifting",
        "time_shift_type",
        "base_shift",
        "max_shift",
        "base_image_seq_len",
        "max_image_seq_len",
        "shift",
        "shift_terminal",
        "use_karras_sigmas",
        "use_exponential_sigmas",
        "use_beta_sigmas",
        "stochastic_sampling",
    ]
    for k in override_keys:
        if k in sched_cfg:
            merged[k] = sched_cfg[k]

    pipe.scheduler = FlowMatchEulerDiscreteScheduler.from_config(merged)


def configure_vae(pipe: Any, vae_cfg: dict[str, Any]) -> None:
    if not vae_cfg or getattr(pipe, "vae", None) is None:
        return

    if vae_cfg.get("use_slicing", False):
        pipe.vae.enable_slicing()
    elif hasattr(pipe.vae, "disable_slicing"):
        pipe.vae.disable_slicing()

    if vae_cfg.get("use_tiling", False):
        pipe.vae.enable_tiling()
    elif hasattr(pipe.vae, "disable_tiling"):
        pipe.vae.disable_tiling()


def configure_attention(pipe: Any, attn_cfg: dict[str, Any]) -> None:
    if not attn_cfg or getattr(pipe, "transformer", None) is None:
        return

    backend = attn_cfg.get("backend", "native")
    if backend and backend not in ("default", "native"):
        if not hasattr(pipe.transformer, "set_attention_backend"):
            raise RuntimeError(
                f"Installed diffusers version does not support `transformer.set_attention_backend('{backend}')`."
            )
        pipe.transformer.set_attention_backend(backend)
    elif backend == "native" and hasattr(pipe.transformer, "set_attention_backend"):
        pipe.transformer.set_attention_backend("native")

    if attn_cfg.get("fuse_qkv_projections", False):
        pipe.transformer.fuse_qkv_projections()


def configure_builtin_cache(pipe: Any, cache_cfg: dict[str, Any]) -> None:
    """Enable built-in diffusers CacheMixin hooks when `cache.enabled` is true and not `custom`."""
    if not cache_cfg or not cache_cfg.get("enabled", False):
        return

    cache_type = cache_cfg.get("type", "none")
    if cache_type in (None, "none", "custom"):
        return

    import diffusers.hooks as dhooks

    config_cls_name = f"{cache_type}Config" if not cache_type.endswith("Config") else cache_type
    config_cls = getattr(dhooks, config_cls_name, None)
    if config_cls is None:
        raise ValueError(
            f"Cache config '{config_cls_name}' not found in `diffusers.hooks`. "
            "Use `cache.type: custom` if implementing your own cache inside `src/methods/<name>/`."
        )

    params = cache_cfg.get("params") or {}
    if getattr(pipe.transformer, "is_cache_enabled", False):
        pipe.transformer.disable_cache()
    pipe.transformer.enable_cache(config_cls(**params))


def configure_quantization(pipe: Any, trans_cfg: dict[str, Any], compute_dtype: torch.dtype) -> None:
    quant_mode = (trans_cfg or {}).get("quantization", "none")
    if quant_mode in (None, "none"):
        return
    if quant_mode == "fp8_layerwise":
        pipe.transformer.enable_layerwise_casting(
            storage_dtype=torch.float8_e4m3fn,
            compute_dtype=compute_dtype,
        )
    else:
        raise ValueError(
            f"Unknown built-in quantization mode '{quant_mode}'. "
            "Implement custom quantization inside your method adapter's `setup(pipe, cfg)`."
        )


def place_pipeline_on_device(pipe: Any, model_cfg: dict[str, Any]) -> None:
    device = model_cfg.get("device", "cuda")
    offload_mode = model_cfg.get("offload_mode", "none")

    if offload_mode == "none":
        pipe.to(device)
    elif offload_mode == "model_cpu_offload":
        pipe.enable_model_cpu_offload()
    elif offload_mode == "sequential_cpu_offload":
        pipe.enable_sequential_cpu_offload()
    elif offload_mode == "preencode_offload_text":
        # Keep DiT + VAE permanently on GPU for clean denoising timing; move text encoders only when encoding
        pipe.transformer.to(device)
        pipe.vae.to(device)
        if getattr(pipe, "text_encoder", None) is not None:
            pipe.text_encoder.to("cpu")
        if getattr(pipe, "text_encoder_2", None) is not None:
            pipe.text_encoder_2.to("cpu")
    else:
        raise ValueError(f"Unsupported offload_mode: '{offload_mode}'.")


def maybe_compile_transformer(pipe: Any, trans_cfg: dict[str, Any]) -> None:
    """Apply `torch.compile` AFTER adapter.setup() so custom processors/patches are compiled together."""
    compile_cfg = (trans_cfg or {}).get("compile") or {}
    if not compile_cfg.get("enabled", False):
        return

    pipe.transformer = torch.compile(
        pipe.transformer,
        mode=compile_cfg.get("mode", "default"),
        dynamic=compile_cfg.get("dynamic", False),
        fullgraph=compile_cfg.get("fullgraph", False),
    )


def build_base_pipeline(cfg: dict[str, Any]) -> Any:
    """Instantiate `FluxKontextPipeline` and apply all base YAML settings prior to method adapter attachment."""
    # Must be set BEFORE importing diffusers so `diffusers.utils.constants.DIFFUSERS_ATTN_CHECKS` picks it up
    if (cfg.get("attention") or {}).get("disable_attn_checks", False):
        os.environ["DIFFUSERS_ATTN_CHECKS"] = "0"

    from diffusers import FluxKontextPipeline

    model_cfg = cfg.get("model", {})
    model_path = os.environ.get("FLUX_KONTEXT_MODEL_PATH") or model_cfg.get(
        "pretrained_model_name_or_path", "black-forest-labs/FLUX.1-Kontext-dev"
    )
    dtype = resolve_dtype(model_cfg.get("torch_dtype", "bfloat16"))

    pipe = FluxKontextPipeline.from_pretrained(model_path, torch_dtype=dtype)

    configure_scheduler(pipe, cfg.get("scheduler", {}))
    configure_vae(pipe, cfg.get("vae", {}))
    configure_attention(pipe, cfg.get("attention", {}))
    configure_builtin_cache(pipe, cfg.get("cache", {}))
    configure_quantization(pipe, cfg.get("transformer", {}), compute_dtype=dtype)
    place_pipeline_on_device(pipe, model_cfg)

    return pipe
