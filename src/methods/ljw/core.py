"""
ljw 核心加速算法实现模块。
请将你自定义的 AttentionProcessor、Cache 管理器、Transformer Block 包装器或采样求解器写在本目录内，
并通过同目录的 `adapter.py` 挂载到 `KontextEngine` 上，不要直接修改 `src/engine/` 公共代码。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class MethodState:
    """单张图片推理生命周期内的可变状态容器（每张新图开始前在 before_sample 中重置）。"""

    skipped_steps: int = 0
    extra_stats: dict[str, Any] = field(default_factory=dict)

    def reset(self) -> None:
        self.skipped_steps = 0
        self.extra_stats.clear()
