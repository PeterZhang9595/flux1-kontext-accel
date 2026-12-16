from __future__ import annotations

from typing import Optional

import torch
import diffusers.models.attention_processor as _ap


def _resolve_flux_attn_base() -> type:
    """
    解析 FLUX attention processor 基类。

    diffusers 0.41 里 `FluxAttnProcessor2_0` 是 `FluxAttnProcessor` 的兼容 shim：
    `__new__` 直接 `return FluxAttnProcessor(*args, **kwargs)`。直接继承 shim 会
    导致我们 `__init__(gate_step=...)` 参数被转发到 `FluxAttnProcessor.__init__`
    报 TypeError；而 `FluxAttnProcessor` 又不能从模块顶层 `import` 拿到。

    解法：无参实例化 `FluxAttnProcessor2_0()` 一次，`type(probe)` 就是真实类。
    旧版 diffusers（`FluxAttnProcessor2_0` 是真类）下 `type(probe)` 就是
    `FluxAttnProcessor2_0`，一样能用。
    """
    # 优先用新 API
    cls = getattr(_ap, "FluxAttnProcessor", None)
    if isinstance(cls, type):
        return cls

    legacy = getattr(_ap, "FluxAttnProcessor2_0", None)
    if isinstance(legacy, type):
        try:
            probe = legacy()
            actual = type(probe)
            del probe
            if actual is not legacy:
                return actual
        except Exception:
            pass
        return legacy

    raise RuntimeError(
        "Cannot locate FLUX attention processor class in "
        "`diffusers.models.attention_processor` (neither `FluxAttnProcessor` "
        "nor `FluxAttnProcessor2_0`)."
    )


_FluxAttnBase = _resolve_flux_attn_base()


class TgateFluxAttnProcessor(_FluxAttnBase):
    """
    TGATE-style attention processor for FLUX double-stream blocks.

    - Double-stream block（`encoder_hidden_states is not None`）：
      `_step >= gate_step` 后返回缓存的 (hidden_states, encoder_hidden_states)。
    - Single-stream block（`encoder_hidden_states is None`）：
      始终正常计算，不缓存（防御性分支，setup 已过滤）。
    """
    _tgate_kind = "double_stream"   # ← 新增这一行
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
        if encoder_hidden_states is None:
            return super().__call__(
                attn,
                hidden_states,
                encoder_hidden_states,
                attention_mask,
                image_rotary_emb,
                **kwargs,
            )

        if self._step >= self.gate_step and self._cache is not None:
            self._cache_hits += 1
            self._step += 1
            return self._cache

        out = super().__call__(
            attn,
            hidden_states,
            encoder_hidden_states,
            attention_mask,
            image_rotary_emb,
            **kwargs,
        )

        if self._step == self.gate_step - 1:
            if isinstance(out, tuple):
                self._cache = tuple(o.detach().clone() for o in out)
            else:
                self._cache = out.detach().clone()

        self._step += 1
        return out