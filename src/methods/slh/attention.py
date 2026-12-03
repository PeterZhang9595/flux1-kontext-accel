from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class ImageGrid:
    height: int
    width: int

    @classmethod
    def from_ids(cls, ids: torch.Tensor) -> ImageGrid:
        # Kontext uses independent, row-major coordinates for both images.
        height, width = (int(coordinate) + 1 for coordinate in ids[-1, 1:].tolist())
        if height < 1 or width < 1 or height * width != len(ids):
            raise ValueError("Expected a dense row-major Kontext image grid.")
        return cls(height, width)

    @property
    def size(self) -> int:
        return self.height * self.width

    def pool(self, tokens: torch.Tensor) -> torch.Tensor:
        # [B, S, C] -> [B, C, H, W]. Keep the channel axis contiguous
        # when the projections arrive in token-major layout.
        spatial = tokens.unflatten(1, (self.height, self.width)).permute(0, 3, 1, 2)
        pooled = F.avg_pool2d(
            spatial, kernel_size=2, stride=2, ceil_mode=True, count_include_pad=False
        )
        return pooled.permute(0, 2, 3, 1).flatten(1, 2)


@dataclass(frozen=True)
class PoolingLayout:
    grids: tuple[ImageGrid, ...]
    pooled_grids: tuple[bool, ...]
    image_key_ids: torch.Tensor

    @classmethod
    def create(
        cls, ids: torch.Tensor, grids: tuple[ImageGrid, ...], pool_reference: bool
    ) -> PoolingLayout:
        pooled_grids = (True,) + (pool_reference,) * (len(grids) - 1)
        parts = ids.split([grid.size for grid in grids], dim=0)
        key_ids = [
            grid.pool(part.float().unsqueeze(0)).squeeze(0) if pool else part.float()
            for part, grid, pool in zip(parts, grids, pooled_grids)
        ]
        return cls(grids, pooled_grids, torch.cat(key_ids))

    @property
    def image_tokens(self) -> int:
        return sum(grid.size for grid in self.grids)

    def pool(self, tokens: torch.Tensor, text_length: int) -> torch.Tensor:
        parts = tokens.split([text_length, *(grid.size for grid in self.grids)], dim=1)
        pooled = [
            grid.pool(part) if pool else part
            for part, grid, pool in zip(parts[1:], self.grids, self.pooled_grids)
        ]
        return torch.cat([parts[0], *pooled], dim=1)


@dataclass
class PoolingState:
    layout: PoolingLayout | None = None
    key_rotary: tuple[torch.Tensor, torch.Tensor] | None = None
    text_length: int = 0


class PooledKVProcessor:
    def __init__(self, original: Any, state: PoolingState) -> None:
        self.original = original
        self.state = state

    def __call__(
        self,
        attn: Any,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        image_rotary_emb: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        state = self.state
        if state.key_rotary is None or attention_mask is not None or image_rotary_emb is None:
            return self.original(
                attn, hidden_states, encoder_hidden_states=encoder_hidden_states,
                attention_mask=attention_mask, image_rotary_emb=image_rotary_emb,
            )

        from diffusers.models.embeddings import apply_rotary_emb

        layout = state.layout
        assert layout is not None
        text_length = state.text_length
        query = attn.norm_q(attn.to_q(hidden_states).unflatten(-1, (attn.heads, -1)))
        key = attn.norm_k(attn.to_k(hidden_states).unflatten(-1, (attn.heads, -1))).flatten(2)
        value = attn.to_v(hidden_states)

        # Double-stream blocks project text separately. In single-stream
        # blocks, the caller has already concatenated [text, target, reference].
        if encoder_hidden_states is not None:
            text_query = attn.norm_added_q(attn.add_q_proj(encoder_hidden_states).unflatten(-1, (attn.heads, -1)))
            text_key = attn.norm_added_k(attn.add_k_proj(encoder_hidden_states).unflatten(-1, (attn.heads, -1)))
            query = torch.cat([text_query, query], dim=1)
            key = torch.cat([text_key.flatten(2), key], dim=1)
            value = torch.cat([attn.add_v_proj(encoder_hidden_states), value], dim=1)

        key = layout.pool(key, text_length).unflatten(-1, (attn.heads, -1)).transpose(1, 2)
        value = layout.pool(value, text_length).unflatten(-1, (attn.heads, -1)).transpose(1, 2)
        query = apply_rotary_emb(query.transpose(1, 2), image_rotary_emb)
        key = apply_rotary_emb(key, state.key_rotary)
        output = F.scaled_dot_product_attention(query, key, value)
        output = output.transpose(1, 2).flatten(2).to(query.dtype)

        if encoder_hidden_states is None:
            return output
        text_output, image_output = output.split([text_length, layout.image_tokens], dim=1)
        return attn.to_out[1](attn.to_out[0](image_output.contiguous())), attn.to_add_out(text_output.contiguous())
