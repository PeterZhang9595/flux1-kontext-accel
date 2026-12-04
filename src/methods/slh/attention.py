from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F


WINDOW_SIZE = 8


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

    def window_tokens(self, row: int, col: int, stride: int, offset: int) -> list[int]:
        return [
            offset + y * self.width + x
            for y in range(row * stride, min((row + 1) * stride, self.height))
            for x in range(col * stride, min((col + 1) * stride, self.width))
        ]


@dataclass(frozen=True)
class WindowBatch:
    query_indices: torch.Tensor
    key_indices: torch.Tensor


@dataclass(frozen=True)
class AttentionPlan:
    text_length: int
    pooled_rotary: tuple[torch.Tensor, torch.Tensor]
    batches: tuple[WindowBatch, ...]


@dataclass(frozen=True)
class PoolingLayout:
    grids: tuple[ImageGrid, ...]
    image_key_ids: torch.Tensor
    batches: tuple[WindowBatch, ...]
    factors: tuple[int, ...]

    @classmethod
    def uniform(
        cls, ids: torch.Tensor, grids: tuple[ImageGrid, ...], pool_reference: bool
    ) -> PoolingLayout:
        factors = (2,) + (2 if pool_reference else 1,) * (len(grids) - 1)
        key_ids = cls._pool_images(ids.float().unsqueeze(0), grids, factors)[0]
        return cls(grids, key_ids, (), factors)

    @classmethod
    def windowed(
        cls, ids: torch.Tensor, grids: tuple[ImageGrid, ...], window_batch_size: int
    ) -> PoolingLayout:
        uniform = cls.uniform(ids, grids, pool_reference=True)
        window_grids = [grid.downsampled(WINDOW_SIZE) for grid in grids]

        # The image key bank is [2x2 pooled, original]. Each spatial tile
        # owns disjoint tokens at both resolutions.
        offset = 0
        tokens_by_level: dict[int, list[dict[tuple[int, int], list[int]]]] = {}
        for factor in (2, 1):
            level = []
            for grid, windows in zip(grids, window_grids):
                scaled = grid.downsampled(factor)
                stride = WINDOW_SIZE // factor
                level.append(
                    {
                        (row, col): scaled.window_tokens(row, col, stride, offset)
                        for row in range(windows.height)
                        for col in range(windows.width)
                    }
                )
                offset += scaled.size
            tokens_by_level[factor] = level

        raw_offset = len(uniform.image_key_ids)

        # Merge target/reference queries with identical key selections.
        # For different image sizes, align the center of each query window
        # by its relative position in the other image.
        queries_by_center: dict[tuple[tuple[int, int], ...], list[int]] = {}
        for image_idx, (grid, windows) in enumerate(zip(grids, window_grids)):
            for row in range(windows.height):
                for col in range(windows.width):
                    y = (row * WINDOW_SIZE + min((row + 1) * WINDOW_SIZE, grid.height)) / (2 * grid.height)
                    x = (col * WINDOW_SIZE + min((col + 1) * WINDOW_SIZE, grid.width)) / (2 * grid.width)
                    centers = tuple(
                        (int(y * other.height) // WINDOW_SIZE, int(x * other.width) // WINDOW_SIZE)
                        for other in grids
                    )
                    query_tokens = tokens_by_level[1][image_idx][row, col]
                    queries_by_center.setdefault(centers, []).extend(i - raw_offset for i in query_tokens)

        # Group equal lengths before limiting the number of windows per
        # SDPA call. This avoids padding and bounds the gathered K/V size.
        groups: dict[tuple[int, int], tuple[list[list[int]], list[list[int]]]] = {}
        for centers, queries in queries_by_center.items():
            keys = []
            for image_idx, (center_row, center_col) in enumerate(centers):
                for row, col in tokens_by_level[1][image_idx]:
                    distance = max(abs(row - center_row), abs(col - center_col))
                    factor = 1 if distance <= 1 else 2
                    keys.extend(tokens_by_level[factor][image_idx][row, col])
            query_rows, key_rows = groups.setdefault((len(queries), len(keys)), ([], []))
            query_rows.append(queries)
            key_rows.append(keys)

        batches = []
        for query_rows, key_rows in groups.values():
            for start in range(0, len(query_rows), window_batch_size):
                end = start + window_batch_size
                batches.append(
                    WindowBatch(
                        torch.tensor(query_rows[start:end], dtype=torch.long, device=ids.device),
                        torch.tensor(key_rows[start:end], dtype=torch.long, device=ids.device),
                    )
                )
        return cls(grids, uniform.image_key_ids, tuple(batches), uniform.factors)

    @property
    def image_tokens(self) -> int:
        return sum(grid.size for grid in self.grids)

    def pool(self, tokens: torch.Tensor) -> torch.Tensor:
        return self._pool_images(tokens, self.grids, self.factors)

    @staticmethod
    def _pool_images(
        tokens: torch.Tensor, grids: tuple[ImageGrid, ...], factors: tuple[int, ...]
    ) -> torch.Tensor:
        images = tokens.split([grid.size for grid in grids], dim=1)
        return torch.cat(
            [grid.pool(image, factor) if factor > 1 else image for grid, image, factor in zip(grids, images, factors)],
            dim=1,
        )

    def plan(self, text_ids: torch.Tensor, pos_embed: Any) -> AttentionPlan:
        text_length = len(text_ids)
        text_indices = torch.arange(text_length, device=text_ids.device)
        batches = tuple(
            WindowBatch(
                batch.query_indices,
                torch.cat(
                    [text_indices.expand(batch.key_indices.shape[0], -1), batch.key_indices + text_length],
                    dim=1,
                ),
            )
            for batch in self.batches
        )
        key_ids = torch.cat([text_ids.float(), self.image_key_ids], dim=0)
        return AttentionPlan(text_length, pos_embed(key_ids), batches)


@dataclass
class PoolingState:
    layout: PoolingLayout | None = None
    plan: AttentionPlan | None = None
    use_windows: bool = False


def _attend_windows(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, batches: tuple[WindowBatch, ...]
) -> torch.Tensor:
    # Fold the window dimension into the batch dimension. SDPA processes
    # every window of a given shape in parallel on the GPU.
    batch_size, _, heads, head_dim = query.shape
    output = torch.empty(query.shape, device=query.device, dtype=query.dtype)
    for batch in batches:
        _, query_length = batch.query_indices.shape
        key_length = batch.key_indices.shape[1]
        query_indices = batch.query_indices.flatten()
        key_indices = batch.key_indices.flatten()
        window_q = query.index_select(1, query_indices).reshape(-1, query_length, heads, head_dim).transpose(1, 2)
        window_k = key.index_select(1, key_indices).reshape(-1, key_length, heads, head_dim).transpose(1, 2)
        window_v = value.index_select(1, key_indices).reshape(-1, key_length, heads, head_dim).transpose(1, 2)
        window_out = F.scaled_dot_product_attention(window_q, window_k, window_v)
        del window_k, window_v  # Release the gathered K/V before the next batch.
        output.index_copy_(1, query_indices, window_out.transpose(1, 2).reshape(batch_size, -1, heads, head_dim))
    return output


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
        plan = self.state.plan
        if plan is None or attention_mask is not None or image_rotary_emb is None:
            return self.original(
                attn, hidden_states, encoder_hidden_states=encoder_hidden_states,
                attention_mask=attention_mask, image_rotary_emb=image_rotary_emb,
            )

        from diffusers.models.embeddings import apply_rotary_emb

        layout = self.state.layout
        assert layout is not None
        text_length = plan.text_length
        query = attn.norm_q(attn.to_q(hidden_states).unflatten(-1, (attn.heads, -1)))
        key = attn.norm_k(attn.to_k(hidden_states).unflatten(-1, (attn.heads, -1))).flatten(2)
        value = attn.to_v(hidden_states)

        # Single-stream blocks already concatenate [text, target, reference].
        if encoder_hidden_states is not None:
            text_query = attn.norm_added_q(attn.add_q_proj(encoder_hidden_states).unflatten(-1, (attn.heads, -1)))
            text_key = attn.norm_added_k(attn.add_k_proj(encoder_hidden_states).unflatten(-1, (attn.heads, -1)))
            query = torch.cat([text_query, query], dim=1)
            key = torch.cat([text_key.flatten(2), key], dim=1)
            value = torch.cat([attn.add_v_proj(encoder_hidden_states), value], dim=1)

        def split_heads(tokens: torch.Tensor) -> torch.Tensor:
            return tokens.unflatten(-1, (attn.heads, -1)).transpose(1, 2)

        coarse_key = torch.cat([key[:, :text_length], layout.pool(key[:, text_length:])], dim=1)
        coarse_value = torch.cat([value[:, :text_length], layout.pool(value[:, text_length:])], dim=1)
        coarse_key = apply_rotary_emb(split_heads(coarse_key), plan.pooled_rotary)
        coarse_value = split_heads(coarse_value)
        query = apply_rotary_emb(query.transpose(1, 2), image_rotary_emb)

        if self.state.use_windows:
            # Text queries keep the shared 2x2 view. Image queries read
            # original K/V for local tiles and pooled K/V for distant tiles.
            text_output = F.scaled_dot_product_attention(query[:, :, :text_length], coarse_key, coarse_value)
            image_rotary = tuple(part[text_length:] for part in image_rotary_emb)
            raw_key = apply_rotary_emb(split_heads(key[:, text_length:]), image_rotary)
            key_bank = torch.cat([coarse_key.transpose(1, 2), raw_key.transpose(1, 2)], dim=1)
            raw_value = value[:, text_length:].unflatten(-1, (attn.heads, -1))
            value_bank = torch.cat([coarse_value.transpose(1, 2), raw_value], dim=1)
            image_output = _attend_windows(query[:, :, text_length:].transpose(1, 2), key_bank, value_bank, plan.batches)
            output = torch.cat([text_output.transpose(1, 2), image_output], dim=1)
        else:
            output = F.scaled_dot_product_attention(query, coarse_key, coarse_value).transpose(1, 2)

        output = output.flatten(2).to(query.dtype)
        if encoder_hidden_states is None:
            return output
        text_output, image_output = output.split([text_length, layout.image_tokens], dim=1)
        return attn.to_out[1](attn.to_out[0](image_output.contiguous())), attn.to_add_out(text_output.contiguous())
