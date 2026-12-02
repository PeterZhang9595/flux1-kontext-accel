from __future__ import annotations

import importlib
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import torch

if TYPE_CHECKING:
    from src.engine.kontext_runner import KontextEngine


@dataclass
class DenoiseContext:
    """
    Structured state passed to `adapter.denoise_loop` and `adapter.denoise_step`.

    Allows any method to read/modify latents, conditioning embeddings, RoPE token ids,
    or store per-sample intermediate states inside `extra` without modifying engine code.
    """

    pipe: Any
    cfg: dict[str, Any]
    timesteps: torch.Tensor
    num_inference_steps: int
    latents: torch.Tensor
    image_latents: torch.Tensor | None
    latent_ids: torch.Tensor
    prompt_embeds: torch.Tensor
    pooled_prompt_embeds: torch.Tensor
    text_ids: torch.Tensor
    guidance: torch.Tensor | None
    do_true_cfg: bool = False
    true_cfg_scale: float = 1.0
    negative_prompt_embeds: torch.Tensor | None = None
    negative_pooled_prompt_embeds: torch.Tensor | None = None
    negative_text_ids: torch.Tensor | None = None
    joint_attention_kwargs: dict[str, Any] = field(default_factory=dict)
    height: int = 1024
    width: int = 1024
    profiler: Any | None = None
    extra: dict[str, Any] = field(default_factory=dict)


class BaseAdapter:
    """
    Unified, low-coupling adapter interface between personal acceleration methods and `KontextEngine`.

    Teammates ONLY need to override the hooks relevant to their method:
    1. Component replacement (`attention`, `transformer`, `scheduler`, `cache`):
       -> Override `setup(pipe, cfg)` (and `before_sample` if stateful cache needs per-image reset).
    2. Custom timestep / sigma schedule:
       -> Override `prepare_timesteps(...)`.
    3. Single denoising step customization:
       -> Override `denoise_step(step_idx, t, ctx)`.
    4. Full denoising loop customization (e.g., dynamic token pruning / slicing / early exit):
       -> Override `denoise_loop(ctx)`.
    """

    name: str = "base"

    def __init__(self, cfg: dict[str, Any]) -> None:
        self.cfg = cfg
        self.params: dict[str, Any] = cfg.get("method", {}).get("params") or {}

    def setup(self, pipe: Any, cfg: dict[str, Any]) -> None:
        """Called ONCE right after base `FluxKontextPipeline` is loaded."""

    def before_sample(self, pipe: Any, sample_meta: dict[str, Any]) -> None:
        """
        Called before EVERY image generation.
        Resets built-in diffusers stateful caches automatically; override (calling `super()`)
        to clear your own per-image KV caches, masks, or counters.
        """
        transformer = getattr(pipe, "transformer", None)
        if transformer is not None and getattr(transformer, "is_cache_enabled", False):
            if hasattr(transformer, "_reset_stateful_cache"):
                transformer._reset_stateful_cache()

    def prepare_timesteps(
        self,
        pipe: Any,
        image_seq_len: int,
        num_inference_steps: int,
        device: torch.device,
    ) -> tuple[torch.Tensor, int] | None:
        """Return `(timesteps, num_steps)` to override standard schedule, or `None` for default."""
        return None

    def denoise_step(
        self,
        step_idx: int,
        timestep: torch.Tensor,
        ctx: DenoiseContext,
    ) -> torch.Tensor | None:
        """Return updated `latents` for step `step_idx`, or `None` to run default Kontext step."""
        return None

    def denoise_loop(self, ctx: DenoiseContext) -> torch.Tensor | None:
        """Return final denoised `latents` to replace the entire loop, or `None` for default loop."""
        return None

    def custom_generate(self, engine: "KontextEngine", **call_kwargs: Any) -> Any | None:
        """Optional full-pipeline escape hatch; return `None` to use `KontextEngine` standard stages."""
        return None

    def after_sample(self, pipe: Any, sample_meta: dict[str, Any]) -> dict[str, Any]:
        """Return method-specific telemetry (e.g., `{'skipped_steps': 12, 'token_keep_ratio': 0.55}`)."""
        return {}

    def teardown(self, pipe: Any) -> None:
        """Restore patched modules/hooks if needed when unloading the adapter."""


def load_adapter(cfg: dict[str, Any]) -> BaseAdapter:
    """
    Dynamically load `src.methods.<method.name>.adapter` without any central registry file,
    guaranteeing zero Git merge conflicts when teammates merge branches into `main`.
    """
    method_name = (cfg.get("method") or {}).get("name", "baseline")
    if not method_name or not method_name.replace("_", "").isalnum():
        raise ValueError(f"Invalid `method.name`: '{method_name}'.")

    module_path = f"src.methods.{method_name}.adapter"
    try:
        module = importlib.import_module(module_path)
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            f"Could not find method module '{module_path}'. "
            f"Make sure `src/methods/{method_name}/adapter.py` exists."
        ) from exc

    if hasattr(module, "build_adapter") and callable(module.build_adapter):
        adapter = module.build_adapter(cfg)
    elif hasattr(module, "Adapter") and isinstance(module.Adapter, type) and issubclass(module.Adapter, BaseAdapter):
        adapter = module.Adapter(cfg)
    else:
        raise AttributeError(
            f"Module '{module_path}' must define either an `Adapter(BaseAdapter)` class "
            "or a `build_adapter(cfg) -> BaseAdapter` factory function."
        )

    return adapter
