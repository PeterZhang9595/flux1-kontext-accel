from __future__ import annotations

from typing import Any

from src.methods.base import BaseAdapter, DenoiseContext
from src.methods.lzx.core import MethodState


class Adapter(BaseAdapter):
    """
    lzx 推理加速方法适配器（对应配置 `configs/methods/lzx.yaml` 中的 `method.name: "lzx"`）。

    按需选择你要重写的钩子（未重写的钩子会自动走 Baseline 标准逻辑）：
    - 替换 Attention / Transformer / Scheduler / Cache 组件 -> 重写 `setup(self, pipe, cfg)`
    - 每张图推理前清空跨步缓存状态 -> 重写 `before_sample(self, pipe, sample_meta)`
    - 自定义单步去噪计算 -> 重写 `denoise_step(self, step_idx, timestep, ctx)`
    - 深度改造整个去噪循环（如动态裁剪未缓存 Token） -> 重写 `denoise_loop(self, ctx)`
    """

    name = "lzx"

    def __init__(self, cfg: dict[str, Any]) -> None:
        super().__init__(cfg)
        self.state = MethodState()
        self._orig_processors: dict[str, Any] | None = None

    def setup(self, pipe: Any, cfg: dict[str, Any]) -> None:
        pass

    def before_sample(self, pipe: Any, sample_meta: dict[str, Any]) -> None:
        super().before_sample(pipe, sample_meta)
        self.state.reset()

    def denoise_step(self, step_idx: int, timestep: Any, ctx: DenoiseContext) -> Any | None:
        return None

    def denoise_loop(self, ctx: DenoiseContext) -> Any | None:
        return None

    def after_sample(self, pipe: Any, sample_meta: dict[str, Any]) -> dict[str, Any]:
        return {
            "skipped_steps": self.state.skipped_steps,
            **self.state.extra_stats,
        }

    def teardown(self, pipe: Any) -> None:
        if self._orig_processors is not None:
            pipe.transformer.set_attn_processor(dict(self._orig_processors))
            self._orig_processors = None
