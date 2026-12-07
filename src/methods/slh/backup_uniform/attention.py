from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F

from .rotary import rotate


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

    def downsampled(self, factor: int) -> ImageGrid:
        return ImageGrid((self.height + factor - 1) // factor, (self.width + factor - 1) // factor)

    def pool(self, tokens: torch.Tensor, factor: int) -> torch.Tensor:
        # [B, S, C] -> [B, C, H, W]. Keep token channels contiguous.
        spatial = tokens.unflatten(1, (self.height, self.width)).permute(0, 3, 1, 2)
        pooled = F.avg_pool2d(
            spatial, kernel_size=factor, stride=factor, ceil_mode=True, count_include_pad=False
        )
        return pooled.permute(0, 2, 3, 1).flatten(1, 2)


@dataclass
class AttentionPlan:
    text_length: int
    pooled_rotary: tuple[torch.Tensor, torch.Tensor]
    key_log_counts: torch.Tensor | None = None
    uniform_rotary: tuple[torch.Tensor, torch.Tensor] | None = None


@dataclass(frozen=True)
class PoolingLayout:
    grids: tuple[ImageGrid, ...]
    image_key_ids: torch.Tensor
    factors: tuple[int, ...]

    @classmethod
    def uniform(
        cls, ids: torch.Tensor, grids: tuple[ImageGrid, ...], pool_reference: bool
    ) -> PoolingLayout:
        factors = (2,) + (2 if pool_reference else 1,) * (len(grids) - 1)
        key_ids = cls._pool_images(ids.float().unsqueeze(0), grids, factors)[0]
        return cls(grids, key_ids, factors)

    @property
    def image_tokens(self) -> int:
        return sum(grid.size for grid in self.grids)

    def pool(self, tokens: torch.Tensor, text: torch.Tensor | None = None) -> torch.Tensor:
        return self._pool_images(tokens, self.grids, self.factors, text)

    @staticmethod
    def _pool_images(
        tokens: torch.Tensor, grids: tuple[ImageGrid, ...], factors: tuple[int, ...], text: torch.Tensor | None = None
    ) -> torch.Tensor:
        images = tokens.split([grid.size for grid in grids], dim=1)
        parts = [] if text is None else [text]
        for grid, image, factor in zip(grids, images, factors):
            parts.append(grid.pool(image, factor) if factor > 1 else image)
        return parts[0] if len(parts) == 1 else torch.cat(parts, dim=1)

    def plan(
        self, text_ids: torch.Tensor, pos_embed: Any, *, bias_dtype: torch.dtype | None = None
    ) -> AttentionPlan:
        text_length = len(text_ids)
        text_indices = torch.arange(text_length, device=text_ids.device)
        key_ids = torch.cat([text_ids.float(), self.image_key_ids], dim=0)
        key_log_counts = None
        if bias_dtype is not None:
            # One merged key stands for all source tokens in its pooling cell.
            # Partial cells on odd-sized grids cover fewer than factor**2 tokens.
            counts = [torch.ones_like(text_indices)]
            for grid, factor in zip(self.grids, self.factors):
                rows = torch.arange(0, grid.height, factor, device=text_ids.device)
                cols = torch.arange(0, grid.width, factor, device=text_ids.device)
                heights = (grid.height - rows).clamp_max(factor)
                widths = (grid.width - cols).clamp_max(factor)
                counts.append(torch.outer(heights, widths).flatten())
            key_log_counts = torch.cat(counts).float().log().to(bias_dtype).view(1, 1, 1, -1)
        return AttentionPlan(text_length, pos_embed(key_ids), key_log_counts)


@dataclass
class PoolingState:
    layout: PoolingLayout | None = None
    plan: AttentionPlan | None = None


class UniformKVProcessor:
    """Uniform early K/V pooling with pooled value projection and fused BF16 rotary embedding."""

    def __init__(self, original: Any, state: PoolingState) -> None:
        self.original = original
        self.state = state

    @staticmethod
    def _complex_frequencies(rotary: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        # FLUX repeats each angle for the two adjacent channels it rotates.
        cos, sin = rotary
        return torch.complex(cos[..., ::2].float(), sin[..., ::2].float())

    def __call__(
        self,
        attn: Any,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        image_rotary_emb: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        plan = self.state.plan
        if plan is None or attention_mask is not None or image_rotary_emb is None:
            return self.original(
                attn, hidden_states, encoder_hidden_states=encoder_hidden_states,
                attention_mask=attention_mask, image_rotary_emb=image_rotary_emb,
            )

        layout = self.state.layout
        assert layout is not None
        text_length = plan.text_length
        output = self._attention(attn, hidden_states, encoder_hidden_states, layout, plan, image_rotary_emb)
        output = output.flatten(2)
        if encoder_hidden_states is None:
            return output
        text_output, image_output = output.split([text_length, layout.image_tokens], dim=1)
        return attn.to_out[1](attn.to_out[0](image_output.contiguous())), attn.to_add_out(text_output.contiguous())

    def _attention(
        self, attn: Any, hidden_states: torch.Tensor, encoder_hidden_states: torch.Tensor | None,
        layout: PoolingLayout, plan: AttentionPlan, image_rotary_emb: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        def heads(tokens: torch.Tensor) -> torch.Tensor:
            return tokens.unflatten(-1, (attn.heads, -1))

        query = attn.norm_q(heads(attn.to_q(hidden_states)))
        # K normalization is per original token and must precede spatial averaging.
        key = attn.norm_k(heads(attn.to_k(hidden_states))).flatten(2)
        # V is affine, so mean(Wx + b) = W mean(x) + b, including at partial cells.
        if encoder_hidden_states is None:
            text_length = plan.text_length
            key = layout.pool(key[:, text_length:], key[:, :text_length])
            value = attn.to_v(layout.pool(hidden_states[:, text_length:], hidden_states[:, :text_length]))
        else:
            text_query = attn.norm_added_q(heads(attn.add_q_proj(encoder_hidden_states)))
            query = torch.cat((text_query, query), dim=1)
            text_key = attn.norm_added_k(heads(attn.add_k_proj(encoder_hidden_states)))
            key = layout.pool(key, text_key.flatten(2))
            image_value = attn.to_v(layout.pool(hidden_states))
            value = torch.cat((attn.add_v_proj(encoder_hidden_states), image_value), dim=1)

        if plan.uniform_rotary is None:
            plan.uniform_rotary = (
                self._complex_frequencies(image_rotary_emb), self._complex_frequencies(plan.pooled_rotary)
            )
        query_freqs, key_freqs = plan.uniform_rotary
        query = rotate(query, query_freqs)
        key = rotate(heads(key), key_freqs)
        output = F.scaled_dot_product_attention(
            query, key, heads(value).transpose(1, 2), attn_mask=plan.key_log_counts
        ).transpose(1, 2)
        return output.to(query.dtype)
