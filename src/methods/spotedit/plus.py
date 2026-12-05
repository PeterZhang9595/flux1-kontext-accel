"""
SpotEdit+ 轻量增强模块（与 Phase 1 论文基线逻辑解耦，由 `SpotEditConfig` 中的增强开关按需激活）：

1. 改进一：生成区裁剪与条件图 KV 复用解耦 + 全局编辑自适应门控（Global-Edit Gate -> Cond-Only Cache Mode）
   - 门控判据：`edit_ratio > max_edit_ratio` 或 `quantile(scores, q) > global_gate_tau`
   - 触发行为：全量保留 4096 个生成区 Latent 自由演化（不向原图拉回速度场、不混入旧缓存），
     同时继续跳过 4096 个静态条件图 `image_latents` 的 QKV 投影与 FFN（直接读取 KV Cache）。

2. 改进二：Reset-Synced 区间级掩码复用 + 循环外预切片 RoPE 跨步广播
   - 仅在 `initial_steps` 结束步与每次 `reset_step` 后的首步运行 VAE-LPIPS 评估（50 步仅算 5 次）；
   - 在区间首步一次性生成活跃索引并预切好 `query_rotary_emb`，区间内所有步与 57 层 Attention 零重切复用。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import torch

StepExecMode = Literal["full", "sparse", "cond_only"]


@dataclass
class IntervalExecPlan:
    """单个 Reset 区间内跨步复用的稀疏执行计划。"""

    mode: StepExecMode
    active_latent_n: int
    active_image_n: int
    reuse_mask: torch.Tensor | None = None
    uncached_latent_idx: torch.Tensor | None = None
    query_rope_idx: torch.Tensor | None = None
    query_rotary_emb: tuple[torch.Tensor, ...] | None = None
    gate_triggered: bool = False
    edit_ratio: float = 1.0
    quantile_score: float = 0.0


def should_recompute_mask(
    step_idx: int,
    *,
    initial_steps: int,
    reset_set: set[int],
    current_plan: IntervalExecPlan | None,
    reset_synced_select: bool,
) -> bool:
    """
    判断当前非全量步是否需要调用 SpotSelector (VAE-LPIPS) 重新计算掩码：
    - Phase 1 基线 (`reset_synced_select=False`)：每个非全量步都重算。
    - SpotEdit+ (`reset_synced_select=True`)：仅在首个稀疏步 (`step_idx == initial_steps`)
      或刚完成全量 Reset 后的下一步 (`(step_idx - 1) in reset_set`) 重算，区间中间步直接复用。
    """
    if not reset_synced_select:
        return True
    if current_plan is None:
        return True
    if step_idx == initial_steps:
        return True
    if (step_idx - 1) in reset_set:
        return True
    return False


@torch.no_grad()
def evaluate_global_edit_gate(
    scores_1d: torch.Tensor,
    n_edit: int,
    latent_n: int,
    *,
    method: str,
    max_edit_ratio: float = 0.65,
    quantile: float = 0.25,
    tau_global: float = 0.12,
) -> tuple[bool, float, float]:
    """
    纯 GPU 计算全局/参考类编辑门控（返回 `(triggered, edit_ratio, q_score)`）：
    - 判据 A（面积占比）：活跃编辑 Token 占比 `edit_ratio > max_edit_ratio`；
    - 判据 B（背景底噪分位数）：全图分数低分位数 `q_val > tau_global`（cosine 方法则反向比较），
      即使在 `LPIPS_kmeans` 强行二分类时也能准确识别全图风格迁移或大范围光照/参考生成。
    """
    edit_ratio = float(n_edit) / float(max(1, latent_n))
    if edit_ratio > max_edit_ratio:
        return True, edit_ratio, -1.0

    q_clamped = min(max(float(quantile), 0.0), 1.0)
    if method == "cosine":
        # cosine 相似度越高越接近原图；对应检查高分位 (1 - q) 是否仍低于阈值
        q_tensor = torch.quantile(scores_1d.float(), 1.0 - q_clamped)
        q_val = float(q_tensor.item())
        triggered = q_val < tau_global
    else:
        q_tensor = torch.quantile(scores_1d.float(), q_clamped)
        q_val = float(q_tensor.item())
        triggered = q_val > tau_global

    return triggered, edit_ratio, q_val


@torch.no_grad()
def precompute_full_rotary_emb(
    transformer: Any,
    text_ids: torch.Tensor,
    latent_ids: torch.Tensor,
) -> tuple[torch.Tensor, ...] | None:
    """
    在去噪循环开始前一次性调用 `transformer.pos_embed(ids)` 预计算完整 `[Text | Latents | CondImage]`
    的 2D RoPE `(cos, sin)` 元组，供区间首步在循环外直接预切 `query_rotary_emb`。
    """
    pos_embed = getattr(transformer, "pos_embed", None)
    if pos_embed is None or not callable(pos_embed):
        return None

    try:
        t_ids = text_ids[0] if text_ids.ndim == 3 else text_ids
        l_ids = latent_ids[0] if latent_ids.ndim == 3 else latent_ids
        full_ids = torch.cat((t_ids, l_ids), dim=0)
        rotary = pos_embed(full_ids)
    except Exception:
        return None
    if isinstance(rotary, (tuple, list)):
        return tuple(rotary)
    return None


@torch.no_grad()
def preslice_query_rotary_emb(
    full_rotary_emb: tuple[torch.Tensor, ...] | None,
    *,
    mode: StepExecMode,
    text_n: int,
    latent_n: int,
    query_rope_idx: torch.Tensor | None,
) -> tuple[torch.Tensor, ...] | None:
    """根据稀疏执行模式一次性预切好 Query 侧的 RoPE 位置编码。"""
    if full_rotary_emb is None:
        return None
    if mode == "full":
        return full_rotary_emb
    if mode == "cond_only":
        keep_n = text_n + latent_n
        return tuple(each[:keep_n] for each in full_rotary_emb)
    if mode == "sparse" and query_rope_idx is not None:
        return tuple(each.index_select(0, query_rope_idx) for each in full_rotary_emb)
    return None


@torch.no_grad()
def build_interval_exec_plan(
    *,
    reuse_mask: torch.Tensor,
    uncached_idx: torch.Tensor,
    scores: torch.Tensor,
    text_n: int,
    latent_n: int,
    image_n: int,
    text_rope_idx: torch.Tensor,
    cond_rope_idx: torch.Tensor | None,
    skip_cond_tokens: bool,
    decouple_cond_reuse: bool,
    global_edit_gate: bool,
    judge_method: str,
    max_edit_ratio: float,
    global_gate_quantile: float,
    global_gate_tau: float,
    preslice_rope_broadcast: bool,
    full_rotary_emb: tuple[torch.Tensor, ...] | None,
) -> IntervalExecPlan:
    """
    综合 SpotSelector 判定结果与 SpotEdit+ 解耦/门控配置，生成当前区间的 `IntervalExecPlan`：
    - 若开启 `global_edit_gate` 且触发全局编辑门控（或 `n_edit == latent_n`）：
      - 当 `decouple_cond_reuse=True` 且 `skip_cond_tokens=True` 且存在条件图时 -> 降级为 `"cond_only"` 模式；
      - 否则 -> 回退为 `"full"` 全量步（与 Phase 1 基线行为严格一致）。
    - 否则 (`n_edit < latent_n`) -> 进入 `"sparse"` 局部裁剪模式。
    """
    n_edit = int(uncached_idx.numel())
    gate_triggered = False
    edit_ratio = float(n_edit) / float(max(1, latent_n))
    q_score = 0.0

    if global_edit_gate and n_edit < latent_n:
        gate_triggered, edit_ratio, q_score = evaluate_global_edit_gate(
            scores,
            n_edit=n_edit,
            latent_n=latent_n,
            method=judge_method,
            max_edit_ratio=max_edit_ratio,
            quantile=global_gate_quantile,
            tau_global=global_gate_tau,
        )

    need_all_latents = (n_edit >= latent_n) or gate_triggered

    if need_all_latents:
        if decouple_cond_reuse and skip_cond_tokens and image_n > 0:
            q_rope = (
                preslice_query_rotary_emb(
                    full_rotary_emb,
                    mode="cond_only",
                    text_n=text_n,
                    latent_n=latent_n,
                    query_rope_idx=None,
                )
                if preslice_rope_broadcast
                else None
            )
            return IntervalExecPlan(
                mode="cond_only",
                active_latent_n=latent_n,
                active_image_n=0,
                reuse_mask=None,
                uncached_latent_idx=None,
                query_rope_idx=None,
                query_rotary_emb=q_rope,
                gate_triggered=gate_triggered,
                edit_ratio=edit_ratio,
                quantile_score=q_score,
            )
        return IntervalExecPlan(
            mode="full",
            active_latent_n=latent_n,
            active_image_n=image_n,
            reuse_mask=None,
            uncached_latent_idx=None,
            query_rope_idx=None,
            query_rotary_emb=None,
            gate_triggered=gate_triggered,
            edit_ratio=edit_ratio,
            quantile_score=q_score,
        )

    active_img_n = 0 if skip_cond_tokens else image_n
    lat_rope_idx = uncached_idx + text_n
    if active_img_n > 0 and cond_rope_idx is not None:
        query_rope_idx = torch.cat([text_rope_idx, lat_rope_idx, cond_rope_idx], dim=0)
    else:
        query_rope_idx = torch.cat([text_rope_idx, lat_rope_idx], dim=0)

    q_rope = (
        preslice_query_rotary_emb(
            full_rotary_emb,
            mode="sparse",
            text_n=text_n,
            latent_n=latent_n,
            query_rope_idx=query_rope_idx,
        )
        if preslice_rope_broadcast
        else None
    )

    return IntervalExecPlan(
        mode="sparse",
        active_latent_n=n_edit,
        active_image_n=active_img_n,
        reuse_mask=reuse_mask,
        uncached_latent_idx=uncached_idx,
        query_rope_idx=query_rope_idx,
        query_rotary_emb=q_rope,
        gate_triggered=False,
        edit_ratio=edit_ratio,
        quantile_score=q_score,
    )
