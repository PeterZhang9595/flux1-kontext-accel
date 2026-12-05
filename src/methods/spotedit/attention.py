"""
SpotFusion 注意力处理器：统一接管 FLUX.1-Kontext 的 19 层双流与 38 层单流 `FluxAttention`。
实现「稀疏活跃 Query × 全长动态融合 Cached KV」非对称注意力，全程零 `.item()` / `.any()` CPU-GPU 同步。
"""

from __future__ import annotations

import inspect
from typing import TYPE_CHECKING, Any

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

if TYPE_CHECKING:
    from src.methods.spotedit.core import SpotEditState

_DISPATCH_PARAMS = inspect.signature(dispatch_attention_fn).parameters
_DISPATCH_SUPPORTS_PARALLEL = "parallel_config" in _DISPATCH_PARAMS or any(
    p.kind == inspect.Parameter.VAR_KEYWORD for p in _DISPATCH_PARAMS.values()
)


class SpotFusionAttnProcessor:
    """
    SpotEdit KV-Cache & SpotFusion 注意力处理器（兼容双流与单流块）：
    - 全量步（Initial / Reset）：计算完整 `[Text | Latents | CondImage]` 序列，并在 RoPE 前缓存整层 K/V。
    - 稀疏步（SpotEdit）：QKV 投影仅作用于 `[Text | EditedLatents]`；K/V 在缓存上原位更新编辑位，
      并对未编辑位按论文公式 `alpha(t) = cos^2(pi/2 * sigma_t)` 动态融合条件图 KV 与生成缓存 KV。
    """

    _attention_backend = None
    _parallel_config = None

    def __init__(
        self,
        state: "SpotEditState",
        attention_backend: Any = None,
        parallel_config: Any = None,
    ) -> None:
        if not hasattr(F, "scaled_dot_product_attention"):
            raise ImportError(f"{self.__class__.__name__} requires PyTorch >= 2.0.")
        self.state = state
        self._attention_backend = attention_backend
        self._parallel_config = parallel_config
        self._cached_keys: torch.Tensor | None = None
        self._cached_values: torch.Tensor | None = None

    def reset_cache(self) -> None:
        """清空本层跨步 KV 缓存。"""
        self._cached_keys = None
        self._cached_values = None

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
        query_rotary_emb = image_rotary_emb

        if state.is_sparse_step:
            if self._cached_keys is None or self._cached_values is None:
                raise RuntimeError(
                    "SpotFusionAttnProcessor encountered an empty KV cache on a sparse step. "
                    "Ensure `initial_steps >= 1` so full-step KV states are cached first."
                )

            text_n = state.text_n
            latent_n = state.latent_n
            image_n = state.image_n
            n_edit = state.active_latent_n
            uncached_idx = state.uncached_latent_idx

            text_k = key[:, :text_n]
            text_v = value[:, :text_n]
            edit_lat_k = key[:, text_n : text_n + n_edit]
            edit_lat_v = value[:, text_n : text_n + n_edit]

            lat_k_cache = self._cached_keys[:, text_n : text_n + latent_n]
            lat_v_cache = self._cached_values[:, text_n : text_n + latent_n]
            cond_k_cache = self._cached_keys[:, text_n + latent_n :]
            cond_v_cache = self._cached_values[:, text_n + latent_n :]

            if not state.skip_cond_tokens and image_n > 0:
                cond_k_fresh = key[:, text_n + n_edit :]
                cond_v_fresh = value[:, text_n + n_edit :]
                cond_k_cache.copy_(cond_k_fresh)
                cond_v_cache.copy_(cond_v_fresh)

            # 1) 将本步新计算的活跃编辑区 Token KV 写回运行缓存
            lat_k_cache.index_copy_(1, uncached_idx, edit_lat_k)
            lat_v_cache.index_copy_(1, uncached_idx, edit_lat_v)

            # 2) SpotFusion：对非编辑区按 alpha(sigma_t) = cos^2(pi/2 * sigma_t) 融合条件图 KV 与生成缓存 KV
            alpha = state.fusion_alpha
            if state.spotfusion_enabled and image_n == latent_n and alpha < 1.0:
                fused_lat_k = torch.lerp(cond_k_cache, lat_k_cache, alpha)
                fused_lat_v = torch.lerp(cond_v_cache, lat_v_cache, alpha)
                fused_lat_k.index_copy_(1, uncached_idx, edit_lat_k)
                fused_lat_v.index_copy_(1, uncached_idx, edit_lat_v)
            else:
                fused_lat_k = lat_k_cache
                fused_lat_v = lat_v_cache

            if image_n > 0:
                key = torch.cat([text_k, fused_lat_k, cond_k_cache], dim=1)
                value = torch.cat([text_v, fused_lat_v, cond_v_cache], dim=1)
            else:
                key = torch.cat([text_k, fused_lat_k], dim=1)
                value = torch.cat([text_v, fused_lat_v], dim=1)

            if image_rotary_emb is not None:
                if state.step_query_rotary_emb is None:
                    state.step_query_rotary_emb = tuple(
                        each.index_select(0, state.query_rope_idx) for each in image_rotary_emb
                    )
                query_rotary_emb = state.step_query_rotary_emb
        else:
            # 全量计算步（Initial / Reset）：在施加 RoPE 之前保存全序列 K/V
            self._cached_keys = key
            self._cached_values = value

        if image_rotary_emb is not None:
            query = apply_rotary_emb(query, query_rotary_emb, sequence_dim=1)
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
