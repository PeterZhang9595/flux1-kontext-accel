"""
SpotEdit 核心配置与单样本运行态容器（Phase 1：严格对齐 SpotEdit 论文 arXiv:2512.22323）。
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any

import torch


@dataclass
class SpotEditConfig:
    """SpotEdit 算法超参数结构（从 `configs/methods/spotedit.yaml` 的 `method.params` 解析）。"""

    # --- 1. SpotSelector（编辑区感知路由） ---
    judge_method: str = "LPIPS"  # "LPIPS" | "LPIPS_kmeans" | "L4" | "cosine"
    threshold: float = 0.20
    vae_layers: tuple[str, ...] = ("conv_in", "mid_block", "up_blocks.0")
    patch_size: int = 2
    dilation_radius: int = 0
    min_threshold: float = 1.0e-4
    threshold_decay: float = 0.5

    # --- 2. 步态路由与周期重置（Initial Warmup & Periodic KV Reset） ---
    initial_steps: int = 4
    reset_steps: tuple[int, ...] | None = (13, 22, 31)
    reset_interval: int | None = None

    # --- 3. 双重序列裁剪与 SpotFusion（动态条件引导 KV 融合） ---
    skip_cond_tokens: bool = True
    spotfusion_enabled: bool = True
    fusion_schedule: str = "cosine_sq"  # "cosine_sq": cos^2(pi/2 * sigma_t) | "linear": 1 - sigma_t | "cache_only"

    # --- 4. 非编辑区流场写回（Velocity Writeback / Overwrite） ---
    reuse_mode: str = "velocity"  # "velocity" | "overwrite"
    boundary_smoothing: bool = False
    boundary_smoothing_lambda: float = 0.80
    sigma_eps: float = 1.0e-5

    @classmethod
    def from_params(cls, params: dict[str, Any] | None) -> "SpotEditConfig":
        p = dict(params or {})
        raw_layers = p.get("vae_layers", ("conv_in", "mid_block", "up_blocks.0"))
        raw_resets = p.get("reset_steps", (13, 22, 31))
        reset_steps = tuple(int(x) for x in raw_resets) if raw_resets is not None else None
        reset_interval = int(p["reset_interval"]) if p.get("reset_interval") is not None else None

        cfg = cls(
            judge_method=str(p.get("judge_method", "LPIPS")),
            threshold=float(p.get("threshold", 0.20)),
            vae_layers=tuple(str(x) for x in raw_layers),
            patch_size=int(p.get("patch_size", 2)),
            dilation_radius=int(p.get("dilation_radius", 0)),
            min_threshold=float(p.get("min_threshold", 1.0e-4)),
            threshold_decay=float(p.get("threshold_decay", 0.5)),
            initial_steps=max(1, int(p.get("initial_steps", 4))),
            reset_steps=reset_steps,
            reset_interval=reset_interval,
            skip_cond_tokens=bool(p.get("skip_cond_tokens", True)),
            spotfusion_enabled=bool(p.get("spotfusion_enabled", True)),
            fusion_schedule=str(p.get("fusion_schedule", "cosine_sq")),
            reuse_mode=str(p.get("reuse_mode", "velocity")),
            boundary_smoothing=bool(p.get("boundary_smoothing", False)),
            boundary_smoothing_lambda=float(p.get("boundary_smoothing_lambda", 0.80)),
            sigma_eps=float(p.get("sigma_eps", 1.0e-5)),
        )
        cfg._validate()
        return cfg

    def _validate(self) -> None:
        valid_judges = {"LPIPS", "LPIPS_kmeans", "L4", "cosine"}
        if self.judge_method not in valid_judges:
            raise ValueError(f"Unsupported judge_method '{self.judge_method}'. Choose from {sorted(valid_judges)}.")
        valid_schedules = {"cosine_sq", "linear", "cache_only"}
        if self.fusion_schedule not in valid_schedules:
            raise ValueError(
                f"Unsupported fusion_schedule '{self.fusion_schedule}'. Choose from {sorted(valid_schedules)}."
            )
        valid_reuse = {"velocity", "overwrite"}
        if self.reuse_mode not in valid_reuse:
            raise ValueError(f"Unsupported reuse_mode '{self.reuse_mode}'. Choose from {sorted(valid_reuse)}.")
        if not (0.0 < self.threshold_decay < 1.0):
            raise ValueError(f"threshold_decay must be in (0, 1), got {self.threshold_decay}.")

    def resolve_reset_steps(self, total_steps: int) -> set[int]:
        """解析当前总步数下的全量重置步索引集合。"""
        if self.reset_steps is not None:
            return {s for s in self.reset_steps if self.initial_steps <= s < total_steps}
        if self.reset_interval is not None and self.reset_interval > 0:
            return set(range(self.initial_steps + self.reset_interval, total_steps, self.reset_interval))
        return set()

    def compute_fusion_alpha(self, sigma_t: float) -> float:
        """
        计算 SpotFusion 论文中的时间步动态融合权重 alpha(t)，其中 t = sigma_t in [0, 1]：
        - 高噪早期 (t -> 1): alpha(t) -> 0，偏向干净条件图特征 K_cond / V_cond；
        - 低噪后期 (t -> 0): alpha(t) -> 1，偏向近期 Reset 步缓存的生成轨迹特征 K_cache / V_cache。
        """
        if not self.spotfusion_enabled or self.fusion_schedule == "cache_only":
            return 1.0
        t_clamped = min(max(float(sigma_t), 0.0), 1.0)
        if self.fusion_schedule == "cosine_sq":
            c = math.cos(0.5 * math.pi * t_clamped)
            return c * c
        if self.fusion_schedule == "linear":
            return 1.0 - t_clamped
        return 1.0


@dataclass
class SpotEditState:
    """
    单张图像推理生命周期内的共享状态容器（在 Adapter 与全部 57 层 SpotFusionAttnProcessor 间共享）。
    每次 `before_sample` 时彻底清空，杜绝跨样本 KV 缓存残留或分辨率串扰。
    """

    processors: list[Any] = field(default_factory=list)
    judge: Any | None = None

    # --- 当前去噪步控制信号（每步在 denoise_loop 顶层统一写入，57 层只读无同步） ---
    is_sparse_step: bool = False
    skip_cond_tokens: bool = True
    spotfusion_enabled: bool = True
    fusion_alpha: float = 1.0

    text_n: int = 0
    latent_n: int = 0
    image_n: int = 0
    active_latent_n: int = 0
    active_image_n: int = 0

    uncached_latent_idx: torch.Tensor | None = None
    query_rope_idx: torch.Tensor | None = None
    step_query_rotary_emb: tuple[torch.Tensor, ...] | None = None

    # --- 单图性能与稀疏度统计（供 after_sample 上报） ---
    skipped_steps: int = 0
    full_steps: int = 0
    sparse_steps: int = 0
    reset_steps_executed: int = 0
    extra_stats: dict[str, Any] = field(default_factory=dict)

    def clear_step_tensors(self) -> None:
        self.is_sparse_step = False
        self.uncached_latent_idx = None
        self.query_rope_idx = None
        self.step_query_rotary_emb = None

    def reset(self) -> None:
        """每张图开始前彻底释放 KV 缓存、源图浅层 VAE 特征缓存与统计计数器。"""
        self.clear_step_tensors()
        self.text_n = 0
        self.latent_n = 0
        self.image_n = 0
        self.active_latent_n = 0
        self.active_image_n = 0
        self.fusion_alpha = 1.0

        self.skipped_steps = 0
        self.full_steps = 0
        self.sparse_steps = 0
        self.reset_steps_executed = 0
        self.extra_stats.clear()

        for proc in self.processors:
            proc.reset_cache()
        if self.judge is not None:
            self.judge.reset_cache()
