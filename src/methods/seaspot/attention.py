"""
Decoupled Condition-Image KV-Cache attention processor for SeaSpot (Route A fusion).

During prefix-tail or periodic refresh anchors ("full"), each layer caches only the
post-RoPE condition-image Key and Value slices (`image_latents`), keeping the
cache compact via `.clone()` / in-place `.copy_()`. On post-prefix anchors
("cond_only"), only `[Text | TargetLatents]` enter the 57 DiT blocks, while
attention attends over `[Text | TargetLatents | CachedCondImage]`.
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass, field
from typing import Any, Literal

import torch
import torch.nn.functional as F
from diffusers.models.embeddings import apply_rotary_emb
from diffusers.models.transformers.transformer_flux import (
    FluxAttention,
    _get_qkv_projections,
)

try:
    from diffusers.models.attention_dispatch import dispatch_attention_fn
except ImportError:  # pragma: no cover - fallback for older diffusers
    from diffusers.models.transformers.transformer_flux import dispatch_attention_fn

StepAttnMode = Literal["passthrough", "full", "cond_only"]

_DISPATCH_PARAMS = inspect.signature(dispatch_attention_fn).parameters
_DISPATCH_SUPPORTS_PARALLEL = "parallel_config" in _DISPATCH_PARAMS or any(
    p.kind == inspect.Parameter.VAR_KEYWORD for p in _DISPATCH_PARAMS.values()
)


@torch.no_grad()
def precompute_rotary_embs(
    transformer: Any,
    text_ids: torch.Tensor,
    latent_ids: torch.Tensor,
    text_n: int,
    latent_n: int,
) -> tuple[tuple[torch.Tensor, ...] | None, tuple[torch.Tensor, ...] | None]:
    """
    Precompute full `[Text | TargetLatents | CondImage]` 2D RoPE `(cos, sin)` once per sample
    and pre-slice the `cond_only` view `[:text_n + latent_n]`.
    """
    pos_embed = getattr(transformer, "pos_embed", None)
    if pos_embed is None or not callable(pos_embed):
        return None, None

    try:
        t_ids = text_ids[0] if text_ids.ndim == 3 else text_ids
        l_ids = latent_ids[0] if latent_ids.ndim == 3 else latent_ids
        full_ids = torch.cat((t_ids, l_ids), dim=0)
        rotary = pos_embed(full_ids)
    except Exception:
        return None, None

    if not isinstance(rotary, (tuple, list)):
        return None, None
    full_rotary = tuple(rotary)
    keep_n = text_n + latent_n
    cond_only_rotary = tuple(each[:keep_n] for each in full_rotary)
    return full_rotary, cond_only_rotary


@dataclass
class CondKVCacheState:
    """Per-sample shared control & RoPE state across all 57 FluxAttention processors."""

    processors: list["CondKVCacheAttnProcessor"] = field(default_factory=list)
    step_mode: StepAttnMode = "passthrough"
    active_branch: str = "cond"
    cache_cond_kv: bool = False

    text_n: int = 0
    latent_n: int = 0
    image_n: int = 0

    full_rotary_emb: tuple[torch.Tensor, ...] | None = None
    cond_only_rotary_emb: tuple[torch.Tensor, ...] | None = None

    def has_cache(self, branches: tuple[str, ...] = ("cond",)) -> bool:
        """Check whether all requested CFG branches have populated condition KV caches."""
        if not self.processors:
            return False
        first_proc = self.processors[0]
        return all(first_proc.has_branch_cache(br) for br in branches)

    def clear_step_control(self) -> None:
        """Reset transient per-step routing flags without clearing the stored condition KV."""
        self.step_mode = "passthrough"
        self.active_branch = "cond"
        self.cache_cond_kv = False

    def reset(self) -> None:
        """Clear all per-sample control flags, rotary embeddings, and layer KV buffers."""
        self.clear_step_control()
        self.text_n = 0
        self.latent_n = 0
        self.image_n = 0
        self.full_rotary_emb = None
        self.cond_only_rotary_emb = None
        for proc in self.processors:
            proc.reset_cache()


class CondKVCacheAttnProcessor:
    """FluxAttention processor supporting decoupled Condition-Image KV caching."""

    _attention_backend = None
    _parallel_config = None

    def __init__(
        self,
        state: CondKVCacheState,
        attention_backend: Any = None,
        parallel_config: Any = None,
    ) -> None:
        if not hasattr(F, "scaled_dot_product_attention"):
            raise ImportError(f"{self.__class__.__name__} requires PyTorch >= 2.0.")
        self.state = state
        self._attention_backend = attention_backend
        self._parallel_config = parallel_config
        self._cond_k_rot: dict[str, torch.Tensor] = {}
        self._cond_v: dict[str, torch.Tensor] = {}

    def has_branch_cache(self, branch: str) -> bool:
        return branch in self._cond_k_rot and branch in self._cond_v

    def reset_cache(self) -> None:
        self._cond_k_rot.clear()
        self._cond_v.clear()

    def __call__(
        self,
        attn: FluxAttention,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        image_rotary_emb: tuple[torch.Tensor, ...] | None = None,
        ip_adapter_image_embeds: Any = None,
        **kwargs: Any,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        query, key, value, encoder_query, encoder_key, encoder_value = _get_qkv_projections(
            attn, hidden_states, encoder_hidden_states
        )

        query = attn.norm_q(query.unflatten(-1, (attn.heads, -1)))
        key = attn.norm_k(key.unflatten(-1, (attn.heads, -1)))
        value = value.unflatten(-1, (attn.heads, -1))

        if attn.added_kv_proj_dim is not None and encoder_hidden_states is not None:
            encoder_query = attn.norm_added_q(encoder_query.unflatten(-1, (attn.heads, -1)))
            encoder_key = attn.norm_added_k(encoder_key.unflatten(-1, (attn.heads, -1)))
            encoder_value = encoder_value.unflatten(-1, (attn.heads, -1))

            query = torch.cat([encoder_query, query], dim=1)
            key = torch.cat([encoder_key, key], dim=1)
            value = torch.cat([encoder_value, value], dim=1)

        state = self.state
        mode = state.step_mode

        if mode == "cond_only":
            keep_n = state.text_n + state.latent_n
            rotary = state.cond_only_rotary_emb
            if rotary is None and image_rotary_emb is not None:
                rotary = (
                    tuple(each[:keep_n] for each in image_rotary_emb)
                    if image_rotary_emb[0].shape[0] != keep_n
                    else image_rotary_emb
                )
            if rotary is not None:
                query = apply_rotary_emb(query, rotary, sequence_dim=1)
                key = apply_rotary_emb(key, rotary, sequence_dim=1)

            if state.image_n > 0:
                br = state.active_branch
                cond_k = self._cond_k_rot.get(br)
                cond_v = self._cond_v.get(br)
                if cond_k is None or cond_v is None:
                    raise RuntimeError(
                        f"CondKVCacheAttnProcessor missing cached condition KV for branch '{br}' on cond_only step."
                    )
                key = torch.cat([key, cond_k], dim=1)
                value = torch.cat([value, cond_v], dim=1)

        elif mode == "full":
            rotary = image_rotary_emb
            if state.full_rotary_emb is not None and state.full_rotary_emb[0].shape[0] == key.shape[1]:
                rotary = state.full_rotary_emb
            if rotary is not None:
                query = apply_rotary_emb(query, rotary, sequence_dim=1)
                key = apply_rotary_emb(key, rotary, sequence_dim=1)

            if state.cache_cond_kv and state.image_n > 0:
                keep_n = state.text_n + state.latent_n
                k_slice = key[:, keep_n:]
                v_slice = value[:, keep_n:]
                br = state.active_branch
                existing_k = self._cond_k_rot.get(br)
                existing_v = self._cond_v.get(br)
                # Copy in-place when buffer shape matches; clone on first fill so we don't pin the full tensor storage.
                if (
                    existing_k is not None
                    and existing_v is not None
                    and existing_k.shape == k_slice.shape
                    and existing_k.dtype == k_slice.dtype
                    and existing_k.device == k_slice.device
                ):
                    existing_k.copy_(k_slice)
                    existing_v.copy_(v_slice)
                else:
                    self._cond_k_rot[br] = k_slice.clone()
                    self._cond_v[br] = v_slice.clone()

        else:
            if image_rotary_emb is not None:
                query = apply_rotary_emb(query, image_rotary_emb, sequence_dim=1)
                key = apply_rotary_emb(key, image_rotary_emb, sequence_dim=1)

        if _DISPATCH_SUPPORTS_PARALLEL:
            hidden_states = dispatch_attention_fn(
                query,
                key,
                value,
                attn_mask=attention_mask,
                backend=self._attention_backend,
                parallel_config=self._parallel_config,
            )
        else:
            hidden_states = dispatch_attention_fn(
                query,
                key,
                value,
                attn_mask=attention_mask,
                backend=self._attention_backend,
            )

        hidden_states = hidden_states.flatten(2, 3).to(query.dtype)

        if encoder_hidden_states is not None:
            txt_len = encoder_hidden_states.shape[1]
            encoder_hidden_states, hidden_states = hidden_states.split_with_sizes(
                [txt_len, hidden_states.shape[1] - txt_len],
                dim=1,
            )
            hidden_states = attn.to_out[0](hidden_states)
            hidden_states = attn.to_out[1](hidden_states)
            if getattr(attn, "to_add_out", None) is not None:
                encoder_hidden_states = attn.to_add_out(encoder_hidden_states)
            return hidden_states, encoder_hidden_states

        return hidden_states
