"""
SpotSelector 模块：基于 FLUX VAE Decoder 浅层特征的 Token 级感知差异评估与非编辑区判定。
严格遵循 SpotEdit 论文 (arXiv:2512.22323)，并修复参考图特征缓存与多长宽比网格支持。
"""

from __future__ import annotations

from typing import Any, Sequence

import torch
import torch.nn.functional as F


class FluxVAETokenJudge:
    """
    利用 FLUX `AutoencoderKL.decoder` 前 3 层（`conv_in`, `mid_block`, `up_blocks.0`）
    计算一步去噪估计 `x0_pred` 与条件源图潜变量 `image_latents` 的逐 Token LPIPS 型感知分数。
    """

    def __init__(
        self,
        vae: Any,
        layers: Sequence[str] = ("conv_in", "mid_block", "up_blocks.0"),
        patch_size: int = 2,
    ) -> None:
        self.vae = vae
        self.layers = tuple(layers)
        self.patch_size = int(patch_size)
        self._ref_norm_feats: dict[str, torch.Tensor] | None = None
        self._ref_hw: tuple[int, int] | None = None

    def reset_cache(self) -> None:
        """清空当前样本缓存的源图 VAE 浅层特征（在 `before_sample` 中调用）。"""
        self._ref_norm_feats = None
        self._ref_hw = None

    def _unpack_and_unscale(
        self,
        z_tokens: torch.Tensor,
        height: int,
        width: int,
        vae_scale_factor: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        bsz, num_tokens, c_tok = z_tokens.shape
        h_lat = 2 * (int(height) // (int(vae_scale_factor) * 2))
        w_lat = 2 * (int(width) // (int(vae_scale_factor) * 2))
        h_tok = h_lat // self.patch_size
        w_tok = w_lat // self.patch_size

        expected_n = h_tok * w_tok
        div = self.patch_size * self.patch_size
        if num_tokens != expected_n:
            raise ValueError(
                f"Token count mismatch in FluxVAETokenJudge: got N={num_tokens}, "
                f"expected {expected_n} for resolution ({height}, {width})."
            )
        if c_tok % div != 0:
            raise ValueError(f"Packed channel dim C_tok={c_tok} is not divisible by {div}.")

        c_lat = c_tok // div
        z = z_tokens.view(bsz, h_tok, w_tok, c_lat, self.patch_size, self.patch_size)
        z = z.permute(0, 3, 1, 4, 2, 5).contiguous().view(bsz, c_lat, h_lat, w_lat)

        scaling = float(getattr(self.vae.config, "scaling_factor", 1.0))
        shift = float(getattr(self.vae.config, "shift_factor", 0.0) or 0.0)
        z = (z / scaling) + shift
        return z.to(device=device, dtype=dtype)

    @torch.no_grad()
    def _forward_early_decoder(self, z_latent: torch.Tensor) -> dict[str, torch.Tensor]:
        dec = self.vae.decoder
        wanted = set(self.layers)
        feats: dict[str, torch.Tensor] = {}

        x = dec.conv_in(z_latent)
        if "conv_in" in wanted:
            feats["conv_in"] = x
        if wanted == {"conv_in"}:
            return feats

        x = dec.mid_block(x)
        if "mid_block" in wanted:
            feats["mid_block"] = x
        if wanted.issubset({"conv_in", "mid_block"}):
            return feats

        x = dec.up_blocks[0](x)
        if "up_blocks.0" in wanted:
            feats["up_blocks.0"] = x
        return feats

    @torch.no_grad()
    def ensure_reference_cached(
        self,
        z_ref_tokens: torch.Tensor,
        height: int,
        width: int,
        vae_scale_factor: int,
    ) -> dict[str, torch.Tensor]:
        if self._ref_norm_feats is not None and self._ref_hw == (height, width):
            return self._ref_norm_feats

        dec_param = next(self.vae.decoder.parameters())
        z_ref = self._unpack_and_unscale(
            z_ref_tokens,
            height=height,
            width=width,
            vae_scale_factor=vae_scale_factor,
            device=dec_param.device,
            dtype=dec_param.dtype,
        )
        raw_feats = self._forward_early_decoder(z_ref)
        self._ref_norm_feats = {name: F.normalize(raw_feats[name], dim=1) for name in self.layers}
        self._ref_hw = (height, width)
        return self._ref_norm_feats

    @torch.no_grad()
    def score_tokens(
        self,
        x0_pred_tokens: torch.Tensor,
        z_ref_tokens: torch.Tensor,
        height: int,
        width: int,
        vae_scale_factor: int = 8,
    ) -> torch.Tensor:
        """返回每个 Latent Token 的感知编辑分数，形状为 `[N]`（分数越低越接近原图）。"""
        dec_param = next(self.vae.decoder.parameters())
        ref_norm_feats = self.ensure_reference_cached(
            z_ref_tokens,
            height=height,
            width=width,
            vae_scale_factor=vae_scale_factor,
        )
        z_pred = self._unpack_and_unscale(
            x0_pred_tokens,
            height=height,
            width=width,
            vae_scale_factor=vae_scale_factor,
            device=dec_param.device,
            dtype=dec_param.dtype,
        )
        pred_feats = self._forward_early_decoder(z_pred)

        _, _, h_lat, w_lat = z_pred.shape
        target_hw = (h_lat, w_lat)
        diffs: list[torch.Tensor] = []
        for name in self.layers:
            f_pred = F.normalize(pred_feats[name], dim=1)
            f_ref = ref_norm_feats[name]
            d = (f_pred - f_ref).square().sum(dim=1, keepdim=True)
            if d.shape[-2:] != target_hw:
                d = F.interpolate(d, size=target_hw, mode="bilinear", align_corners=False)
            diffs.append(d)

        score_map = torch.stack(diffs, dim=0).mean(dim=0)  # [B, 1, H_lat, W_lat]
        pooled = F.avg_pool2d(score_map, kernel_size=self.patch_size, stride=self.patch_size)
        token_scores = pooled.flatten(start_dim=1)  # [B, N]
        return token_scores.mean(dim=0)


def _kmeans2_reuse_gpu(scores_1d: torch.Tensor) -> torch.Tensor:
    """纯 GPU 向量化 1D k-means (k=2, 最小组内平方误差 SSE 分割)，低分簇判为复用。"""
    n = scores_1d.numel()
    if n < 2:
        return torch.zeros_like(scores_1d, dtype=torch.bool)
    s, _ = torch.sort(scores_1d.to(torch.float64))
    if bool((s[-1] <= s[0]).item()):
        return torch.zeros_like(scores_1d, dtype=torch.bool)

    pre = torch.cumsum(s, dim=0)
    pre2 = torch.cumsum(s.square(), dim=0)
    n_l = torch.arange(1, n, device=s.device, dtype=torch.float64)
    n_r = float(n) - n_l
    s_l, q_l = pre[:-1], pre2[:-1]
    s_r, q_r = pre[-1] - s_l, pre2[-1] - q_l
    sse = (q_l - s_l.square() / n_l) + (q_r - s_r.square() / n_r)
    best_idx = int(torch.argmin(sse).item()) + 1
    cutoff = 0.5 * (s[best_idx - 1] + s[best_idx])
    return scores_1d <= cutoff.to(scores_1d.dtype)


def dilate_edit_mask(
    reuse_mask_1d: torch.Tensor,
    h_tok: int,
    w_tok: int,
    dilation_radius: int = 1,
) -> torch.Tensor:
    """对编辑区（`~reuse_mask`）做形态学膨胀，再取反回复用掩码（True = 复用背景）。"""
    if dilation_radius <= 0:
        return reuse_mask_1d
    edit_2d = (~reuse_mask_1d).float().view(1, 1, h_tok, w_tok)
    k = 2 * int(dilation_radius) + 1
    dilated_edit = F.max_pool2d(edit_2d, kernel_size=k, stride=1, padding=int(dilation_radius))
    return ~(dilated_edit.view(-1) > 0.5)


@torch.no_grad()
def compute_token_edit_scores(
    x0_pred: torch.Tensor,
    image_latents: torch.Tensor,
    *,
    method: str,
    judge: FluxVAETokenJudge | None,
    height: int,
    width: int,
    vae_scale_factor: int = 8,
) -> torch.Tensor:
    """计算 1D 逐 Token 分数：LPIPS/LPIPS_kmeans/L4 越低越稳定，cosine 越高越稳定。"""
    if method in ("LPIPS", "LPIPS_kmeans"):
        if judge is None:
            raise RuntimeError("FluxVAETokenJudge must be initialized when judge_method uses LPIPS.")
        return judge.score_tokens(
            x0_pred,
            image_latents,
            height=height,
            width=width,
            vae_scale_factor=vae_scale_factor,
        )
    if method == "L4":
        delta = (x0_pred.float() - image_latents.float()).abs().pow(4)
        return delta.mean(dim=-1).mean(dim=0)
    if method == "cosine":
        sim = F.cosine_similarity(x0_pred.float(), image_latents.float(), dim=-1)
        return sim.mean(dim=0)
    raise NotImplementedError(f"Unsupported SpotSelector method: '{method}'.")


@torch.no_grad()
def select_reuse_tokens_with_scores(
    x0_pred: torch.Tensor,
    image_latents: torch.Tensor,
    *,
    h_tok: int,
    w_tok: int,
    height: int,
    width: int,
    vae_scale_factor: int,
    threshold: float,
    method: str,
    judge: FluxVAETokenJudge | None,
    dilation_radius: int = 0,
    min_threshold: float = 1.0e-4,
    threshold_decay: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    执行 SpotSelector 判定并返回 `(reuse_mask, uncached_idx, scores)`：
    - `reuse_mask`: `[N]` bool，True 表示未编辑背景 Token（复用跳过）
    - `uncached_idx`: `[N_edit]` long，需送入 DiT 重算的活跃编辑区 Token 下标（含防全复用保护）
    - `scores`: `[N]` float，每个 Token 的原始感知差异分数（供 SpotEdit+ 全局门控直接复用）
    """
    scores = compute_token_edit_scores(
        x0_pred,
        image_latents,
        method=method,
        judge=judge,
        height=height,
        width=width,
        vae_scale_factor=vae_scale_factor,
    )

    def _build_mask(thr: float) -> torch.Tensor:
        if method == "LPIPS_kmeans":
            m = _kmeans2_reuse_gpu(scores)
        elif method == "cosine":
            m = scores > thr
        else:
            m = scores < thr
        if dilation_radius > 0:
            m = dilate_edit_mask(m, h_tok=h_tok, w_tok=w_tok, dilation_radius=dilation_radius)
        return m

    thr = float(threshold)
    reuse_mask = _build_mask(thr)
    uncached_idx = torch.nonzero(~reuse_mask, as_tuple=False).squeeze(-1)

    # 防全复用保护：不重跑 VAE，直接在已算出的 scores 上衰减阈值，确保至少有活跃 Query 进入 DiT
    if uncached_idx.numel() == 0 and method != "LPIPS_kmeans":
        if method == "cosine":
            while uncached_idx.numel() == 0 and (1.0 - thr) > min_threshold:
                thr = 1.0 - (1.0 - thr) * threshold_decay
                reuse_mask = _build_mask(thr)
                uncached_idx = torch.nonzero(~reuse_mask, as_tuple=False).squeeze(-1)
        else:
            while uncached_idx.numel() == 0 and thr > min_threshold:
                thr *= threshold_decay
                reuse_mask = _build_mask(thr)
                uncached_idx = torch.nonzero(~reuse_mask, as_tuple=False).squeeze(-1)

    if uncached_idx.numel() == 0:
        reuse_mask = torch.zeros_like(reuse_mask, dtype=torch.bool)
        uncached_idx = torch.arange(scores.numel(), device=scores.device, dtype=torch.long)

    return reuse_mask, uncached_idx, scores


@torch.no_grad()
def select_reuse_tokens(
    x0_pred: torch.Tensor,
    image_latents: torch.Tensor,
    *,
    h_tok: int,
    w_tok: int,
    height: int,
    width: int,
    vae_scale_factor: int,
    threshold: float,
    method: str,
    judge: FluxVAETokenJudge | None,
    dilation_radius: int = 0,
    min_threshold: float = 1.0e-4,
    threshold_decay: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Phase 1 基线兼容入口：返回 `(reuse_mask, uncached_idx)`。"""
    reuse_mask, uncached_idx, _ = select_reuse_tokens_with_scores(
        x0_pred,
        image_latents,
        h_tok=h_tok,
        w_tok=w_tok,
        height=height,
        width=width,
        vae_scale_factor=vae_scale_factor,
        threshold=threshold,
        method=method,
        judge=judge,
        dilation_radius=dilation_radius,
        min_threshold=min_threshold,
        threshold_decay=threshold_decay,
    )
    return reuse_mask, uncached_idx


def boundary_aware_smoothing(
    x_gen: torch.Tensor,
    y_latent: torch.Tensor,
    non_edit_mask: torch.Tensor,
    *,
    hw: tuple[int, int],
    lambda0: float = 0.8,
) -> torch.Tensor:
    """支持任意长宽比网格 `(h_tok, w_tok)` 的边界感知平滑（仅 `reuse_mode='overwrite'` 可选使用）。"""
    bsz, num_tokens, channels = x_gen.shape
    h_tok, w_tok = hw
    if h_tok * w_tok != num_tokens:
        raise ValueError(f"Grid {hw} does not match token length {num_tokens}.")

    x_gen_2d = x_gen.view(bsz, h_tok, w_tok, channels).permute(0, 3, 1, 2).contiguous()
    y_2d = y_latent.view(bsz, h_tok, w_tok, channels).permute(0, 3, 1, 2).contiguous()

    mask_2d = non_edit_mask.view(1, 1, h_tok, w_tok).expand(bsz, 1, h_tok, w_tok).bool()
    edited_dilated = F.max_pool2d((~mask_2d).float(), kernel_size=3, stride=1, padding=1) > 0

    boundary_2d = mask_2d & edited_dilated
    interior_2d = mask_2d & (~boundary_2d)

    out_2d = x_gen_2d.clone()
    out_2d = torch.where(interior_2d, y_2d, out_2d)
    blended = lambda0 * y_2d + (1.0 - lambda0) * x_gen_2d
    out_2d = torch.where(boundary_2d, blended.to(out_2d.dtype), out_2d)
    return out_2d.permute(0, 2, 3, 1).contiguous().view(bsz, num_tokens, channels)
