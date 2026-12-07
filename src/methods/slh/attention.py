from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F

from .rotary import rotate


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
    target_windows: torch.Tensor
    remote_windows: torch.Tensor


@dataclass(frozen=True)
class ReferenceTiles:
    raw_keys: torch.Tensor
    pooled_keys: torch.Tensor
    padded: bool


@dataclass
class AttentionPlan:
    text_length: int
    pooled_rotary: tuple[torch.Tensor, torch.Tensor]
    batches: tuple[WindowBatch, ...]
    key_log_counts: torch.Tensor | None = None
    uniform_rotary: tuple[torch.Tensor, torch.Tensor] | None = None


@dataclass(frozen=True)
class PoolingLayout:
    grids: tuple[ImageGrid, ...]
    image_key_ids: torch.Tensor
    batches: tuple[WindowBatch, ...]
    factors: tuple[int, ...]
    reference: ReferenceTiles | None = None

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

        # For different image sizes, align the center of each query window
        # by its relative position in the other image.
        groups: dict[tuple[int, int, int], list] = {}
        reference = None
        if len(grids) > 1:
            tables = []
            padded = False
            for factor in (1, 2):
                rows = list(tokens_by_level[factor][1].values())
                width = max(map(len, rows))
                padded |= any(len(row) < width for row in rows)
                tables.append(torch.tensor(
                    [row + [-1] * (width - len(row)) for row in rows], device=ids.device
                ))
            reference = ReferenceTiles(*tables, padded=padded)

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
                    queries = [i - raw_offset for i in query_tokens]
                    keys, remote = [], []
                    for key_image, (cy, cx) in enumerate(centers):
                        for tile_id, (ty, tx) in enumerate(tokens_by_level[1][key_image]):
                            local = max(abs(ty - cy), abs(tx - cx)) <= 1
                            if image_idx == 0 and key_image == 1 and not local:
                                remote.append(tile_id)
                            else:
                                keys.extend(tokens_by_level[1 if local else 2][key_image][ty, tx])
                    if 0 < len(remote) <= 2:
                        for tile_id in remote:
                            pos = divmod(tile_id, window_grids[1].width)
                            keys.extend(tokens_by_level[1][1][pos])
                        remote = []
                    shape = (len(queries), len(keys), len(remote))
                    groups.setdefault(shape, []).append((queries, keys, row * windows.width + col, remote))

        batches = []
        for rows in groups.values():
            for start in range(0, len(rows), window_batch_size):
                fields = zip(*rows[start:start + window_batch_size])
                batches.append(WindowBatch(*(
                    torch.tensor(field, dtype=torch.long, device=ids.device) for field in fields
                )))
        return cls(grids, uniform.image_key_ids, tuple(batches), uniform.factors, reference)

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
        batches = tuple(
            WindowBatch(
                batch.query_indices,
                torch.cat(
                    [text_indices.expand(batch.key_indices.shape[0], -1), batch.key_indices + text_length],
                    dim=1,
                ),
                batch.target_windows,
                batch.remote_windows,
            )
            for batch in self.batches
        )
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
        return AttentionPlan(text_length, pos_embed(key_ids), batches, key_log_counts)


@dataclass
class PoolingState:
    layout: PoolingLayout | None = None
    plan: AttentionPlan | None = None
    use_windows: bool = False


def _route_reference(
    scores: torch.Tensor, batch: WindowBatch, reference: ReferenceTiles, text_length: int
) -> tuple[torch.Tensor, torch.Tensor | None]:
    candidates = batch.remote_windows
    scores = scores[:, batch.target_windows[:, None], candidates]
    best = scores.topk(2, dim=-1).indices.sort(dim=-1).values
    # Skip both winners when indexing the remaining (pooled) tiles.
    rest = torch.arange(candidates.size(1) - 2, device=scores.device)
    rest = rest + (rest >= best[..., :1]).long()
    rest = rest + (rest >= best[..., 1:]).long()
    candidates = candidates.expand(scores.size(0), -1, -1)
    raw = reference.raw_keys[candidates.gather(2, best)].flatten(2)
    pooled = reference.pooled_keys[candidates.gather(2, rest)].flatten(2)
    remote = torch.cat((raw, pooled), dim=-1)
    fixed = batch.key_indices.expand(scores.size(0), -1, -1)
    mask = None
    if reference.padded:
        valid = torch.cat((torch.ones_like(fixed, dtype=torch.bool), remote >= 0), dim=-1)
        mask = valid.flatten(0, 1)[:, None, None, :]
        remote = remote.clamp_min(0)
    return torch.cat((fixed, remote + text_length), dim=-1), mask


def _attend_windows(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, plan: AttentionPlan,
    scores: torch.Tensor | None, reference: ReferenceTiles | None,
) -> torch.Tensor:
    # Fold the window dimension into the batch dimension. SDPA processes
    # every window of a given shape in parallel on the GPU.
    batch_size, _, heads, head_dim = query.shape
    output = torch.empty(query.shape, device=query.device, dtype=query.dtype)
    for batch in plan.batches:
        _, query_length = batch.query_indices.shape
        query_indices = batch.query_indices.flatten()
        window_q = query.index_select(1, query_indices).reshape(-1, query_length, heads, head_dim).transpose(1, 2)
        mask = None
        if batch.remote_windows.size(1):
            assert scores is not None and reference is not None
            indices, mask = _route_reference(scores, batch, reference, plan.text_length)
            sample = torch.arange(batch_size, device=query.device)[:, None, None]
            window_k = key[sample, indices].flatten(0, 1).transpose(1, 2)
            window_v = value[sample, indices].flatten(0, 1).transpose(1, 2)
        else:
            indices = batch.key_indices.flatten()
            length = batch.key_indices.size(1)
            window_k = key.index_select(1, indices).reshape(-1, length, heads, head_dim).transpose(1, 2)
            window_v = value.index_select(1, indices).reshape(-1, length, heads, head_dim).transpose(1, 2)
        window_out = F.scaled_dot_product_attention(window_q, window_k, window_v, attn_mask=mask)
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
        from diffusers.models.embeddings import apply_rotary_emb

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

        scores = None
        if self.state.use_windows and layout.reference is not None:
            target, reference = layout.grids
            boundary = text_length + target.size
            mean_q = target.pool(query[:, text_length:boundary].flatten(2), WINDOW_SIZE)
            mean_k = reference.pool(key[:, boundary:], WINDOW_SIZE)
            scores = mean_q @ mean_k.transpose(1, 2)

        coarse_key = torch.cat([key[:, :text_length], layout.pool(key[:, text_length:])], dim=1)
        coarse_value = torch.cat([value[:, :text_length], layout.pool(value[:, text_length:])], dim=1)
        coarse_key = apply_rotary_emb(split_heads(coarse_key), plan.pooled_rotary)
        coarse_value = split_heads(coarse_value)
        query = apply_rotary_emb(query.transpose(1, 2), image_rotary_emb)

        if self.state.use_windows:
            # Text queries keep the shared 2x2 view.
            text_output = F.scaled_dot_product_attention(query[:, :, :text_length], coarse_key, coarse_value)
            image_rotary = tuple(part[text_length:] for part in image_rotary_emb)
            raw_key = apply_rotary_emb(split_heads(key[:, text_length:]), image_rotary)
            key_bank = torch.cat([coarse_key.transpose(1, 2), raw_key.transpose(1, 2)], dim=1)
            raw_value = value[:, text_length:].unflatten(-1, (attn.heads, -1))
            value_bank = torch.cat([coarse_value.transpose(1, 2), raw_value], dim=1)
            image_output = _attend_windows(
                query[:, :, text_length:].transpose(1, 2), key_bank, value_bank, plan, scores, layout.reference
            )
            output = torch.cat([text_output.transpose(1, 2), image_output], dim=1)
        else:
            output = F.scaled_dot_product_attention(
                query, coarse_key, coarse_value, attn_mask=plan.key_log_counts
            ).transpose(1, 2)

        return output.to(query.dtype)


class UniformKVProcessor(PooledKVProcessor):
    """Scheme one uses a shorter V projection and never constructs a full joint K/V bank."""

    @staticmethod
    def _complex_frequencies(rotary: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        # FLUX repeats each angle for the two adjacent channels it rotates.
        cos, sin = rotary
        return torch.complex(cos[..., ::2].float(), sin[..., ::2].float())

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
        return F.scaled_dot_product_attention(
            query, key, heads(value).transpose(1, 2), attn_mask=plan.key_log_counts
        ).transpose(1, 2)
