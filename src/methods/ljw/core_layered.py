"""
src/methods/ljw/core_layered.py

Layered TGATE: 分别控制 double-stream 和 single-stream 的缓存策略。

对应 TGATE 论文两条加速来源：
  1. 4.1 节（cross-attention 后段冗余）：
     FLUX 没有独立 cross-attention，用 double-stream joint attention
     的"后段整体缓存"作为折中（TgateDoubleStreamProcessor）。
  2. 4.2 节（self-attention 前段冗余）：
     FLUX 的 single-stream（38 层，纯 self-attention）天然落点。
     前段按 interval 间隔重算、后段全量计算（TgateSingleStreamProcessor）。

通过 `_tgate_kind` 类属性让 Adapter.after_sample 汇总命中数时区分
double-stream / single-stream，无需显式 import 类型。
"""
from __future__ import annotations

from typing import Optional

import torch

from src.methods.ljw.core import _FluxAttnBase


class TgateDoubleStreamProcessor(_FluxAttnBase):
    """Double-stream joint attention：后段整体缓存。

    与 core.py 的 TgateFluxAttnProcessor 行为相同，仅命名上区分；
    `_tgate_kind = "double_stream"` 供 after_sample 汇总使用。
    """

    _tgate_kind = "double_stream"

    def __init__(self, gate_step: int) -> None:
        super().__init__()
        self.gate_step = max(1, int(gate_step))
        self._cache: Optional[tuple[torch.Tensor, torch.Tensor] | torch.Tensor] = None
        self._step: int = 0
        self._cache_hits: int = 0

    def reset(self) -> None:
        self._cache = None
        self._step = 0
        self._cache_hits = 0

    def __call__(
        self,
        attn,
        hidden_states,
        encoder_hidden_states=None,
        attention_mask=None,
        image_rotary_emb=None,
        **kwargs,
    ):
        # 防御：若误注入到 single-stream（encoder_hidden_states 为 None），走原生
        if encoder_hidden_states is None:
            return super().__call__(
                attn, hidden_states, encoder_hidden_states,
                attention_mask, image_rotary_emb, **kwargs,
            )

        if self._step >= self.gate_step and self._cache is not None:
            self._cache_hits += 1
            self._step += 1
            return self._cache

        out = super().__call__(
            attn, hidden_states, encoder_hidden_states,
            attention_mask, image_rotary_emb, **kwargs,
        )

        if self._step == self.gate_step - 1:
            if isinstance(out, tuple):
                self._cache = tuple(o.detach().clone() for o in out)
            else:
                self._cache = out.detach().clone()

        self._step += 1
        return out


class TgateSingleStreamProcessor(_FluxAttnBase):
    """Single-stream self-attention：前段按 interval 缓存，后段全量。

    对应 TGATE 论文 4.2 节：
      - [0, warmup)：正常计算并缓存（建立初始缓存）
      - [warmup, gate_step)：每 interval 步重算一次，其余步复用缓存
      - [gate_step, ∞)：全量计算（后段 self-attention 对保真度关键）

    例：warmup=2, interval=2, gate_step=12
      step 0:  计算并缓存（warmup 内）
      step 1:  计算并缓存（warmup 内）
      step 2:  (2-2)%2=0 → 重算并更新缓存
      step 3:  (3-2)%2=1 → 复用缓存（hit）
      step 4:  (4-2)%2=0 → 重算并更新缓存
      step 5:  复用（hit）
      ...
      step 11: 复用（hit）
      step 12+: 全量计算（后段）
    在 gate_step=12 前段里，hits 约 (12-2)/2 = 5 次。
    """

    _tgate_kind = "single_stream"

    def __init__(
        self,
        warmup: int = 2,
        interval: int = 2,
        gate_step: int = 12,
    ) -> None:
        super().__init__()
        self.warmup = max(0, int(warmup))
        self.interval = max(1, int(interval))
        self.gate_step = max(self.warmup, int(gate_step))
        self._cache: Optional[torch.Tensor | tuple] = None
        self._step: int = 0
        self._cache_hits: int = 0

    def reset(self) -> None:
        self._cache = None
        self._step = 0
        self._cache_hits = 0

    def __call__(
        self,
        attn,
        hidden_states,
        encoder_hidden_states=None,
        attention_mask=None,
        image_rotary_emb=None,
        **kwargs,
    ):
        # 防御：误注入到 double-stream（encoder_hidden_states 非 None）时走原生
        if encoder_hidden_states is not None:
            return super().__call__(
                attn, hidden_states, encoder_hidden_states,
                attention_mask, image_rotary_emb, **kwargs,
            )

        in_early = self._step < self.gate_step
        past_warmup = self._step >= self.warmup

        # 前段、过了 warmup、且非重算步 → 复用缓存
        if in_early and past_warmup and self._cache is not None:
            if (self._step - self.warmup) % self.interval != 0:
                self._cache_hits += 1
                self._step += 1
                return self._cache

        # 计算
        out = super().__call__(
            attn, hidden_states, encoder_hidden_states,
            attention_mask, image_rotary_emb, **kwargs,
        )

        # 前段每次计算后更新缓存
        if in_early:
            if isinstance(out, tuple):
                self._cache = tuple(o.detach().clone() for o in out)
            else:
                self._cache = out.detach().clone()

        self._step += 1
        return out