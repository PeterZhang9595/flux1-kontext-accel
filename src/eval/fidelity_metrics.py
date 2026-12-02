from __future__ import annotations

import math
from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image

from src.eval.backbones import EvalBackbones


def load_rgb_float01(image: Image.Image | str | Path, target_size: tuple[int, int] | None = None) -> np.ndarray:
    """Load an image as float32 numpy array `(H, W, 3)` in `[0, 1]`."""
    if isinstance(image, Image.Image):
        im = image.convert("RGB")
    else:
        with Image.open(image) as opened:
            im = opened.convert("RGB")
    if target_size is not None and im.size != target_size:
        im = im.resize(target_size, Image.Resampling.BICUBIC)
    return np.asarray(im, dtype=np.float32) / 255.0


def compute_psnr(
    img_a: np.ndarray,
    img_b: np.ndarray,
    mask: np.ndarray | None = None,
    perfect_cap: float = 100.0,
) -> float | None:
    """
    Compute PSNR (dB) on float32 `[0, 1]` RGB images.
    When `mask` (`{0, 1}` 2D array) is provided, MSE is computed strictly on pixels where `mask > 0`.
    Returns `None` if `mask` has zero active pixels.
    """
    diff_sq = (img_a - img_b) ** 2
    if mask is not None:
        m = mask > 0
        active = int(m.sum())
        if active == 0:
            return None
        mse = float(diff_sq[m].mean())
    else:
        mse = float(diff_sq.mean())

    if mse <= 1e-10:
        return perfect_cap
    return float(10.0 * math.log10(1.0 / mse))


def compute_ssim(
    img_a: np.ndarray,
    img_b: np.ndarray,
    mask: np.ndarray | None = None,
) -> float | None:
    """
    Compute RGB SSIM (`data_range=1.0`, `win_size<=11`).
    When `mask` (`{0, 1}` 2D array) is provided, averages the local SSIM map over `mask > 0`
    so zeroed-out edited pixels never artificially inflate background SSIM.
    """
    from skimage.metrics import structural_similarity

    min_side = min(img_a.shape[0], img_a.shape[1])
    win_size = min(11, min_side if min_side % 2 == 1 else min_side - 1)
    win_size = max(3, win_size)

    if mask is not None:
        m = mask > 0
        if int(m.sum()) == 0:
            return None
        _, ssim_map = structural_similarity(
            img_a,
            img_b,
            channel_axis=-1,
            data_range=1.0,
            win_size=win_size,
            full=True,
        )
        return float(ssim_map[m].mean())

    score = structural_similarity(
        img_a,
        img_b,
        channel_axis=-1,
        data_range=1.0,
        win_size=win_size,
    )
    return float(score)


def compute_fidelity_vs_baseline(
    accel_image_paths: Sequence[Path],
    baseline_image_paths: Sequence[Path],
    backbones: EvalBackbones,
    batch_size: int = 32,
) -> list[dict[str, float]]:
    """
    Compute Group A (Accel vs. Baseline) fidelity metrics at native output resolution:
    `psnr`, `ssim`, `lpips`, `clip_i` (CLIP ViT-L/14), `dino_v2` (DINOv2 ViT-B/14).
    """
    if len(accel_image_paths) != len(baseline_image_paths):
        raise ValueError(
            f"Sample count mismatch: accel={len(accel_image_paths)} vs baseline={len(baseline_image_paths)}."
        )

    n = len(accel_image_paths)
    results: list[dict[str, float]] = [{} for _ in range(n)]

    # Process in chunks to keep RAM bounded while fully batching CLIP & DINOv2 on GPU
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        accel_pils: list[Image.Image] = []
        base_pils: list[Image.Image] = []

        for idx in range(start, end):
            with Image.open(accel_image_paths[idx]) as im_a:
                pil_a = im_a.convert("RGB")
            with Image.open(baseline_image_paths[idx]) as im_b:
                pil_b = im_b.convert("RGB")

            if pil_a.size != pil_b.size:
                pil_a = pil_a.resize(pil_b.size, Image.Resampling.BICUBIC)

            arr_a = np.asarray(pil_a, dtype=np.float32) / 255.0
            arr_b = np.asarray(pil_b, dtype=np.float32) / 255.0

            results[idx]["psnr"] = compute_psnr(arr_a, arr_b) or 0.0
            results[idx]["ssim"] = compute_ssim(arr_a, arr_b) or 0.0
            results[idx]["lpips"] = backbones.compute_lpips_pair(arr_a, arr_b)

            accel_pils.append(pil_a)
            base_pils.append(pil_b)

        clip_a = backbones.encode_clip_images(accel_pils, batch_size=batch_size)
        clip_b = backbones.encode_clip_images(base_pils, batch_size=batch_size)
        clip_cos = (clip_a * clip_b).sum(dim=-1).tolist()

        dino_a = backbones.encode_dino_images(accel_pils, batch_size=batch_size)
        dino_b = backbones.encode_dino_images(base_pils, batch_size=batch_size)
        dino_cos = (dino_a * dino_b).sum(dim=-1).tolist()

        for offset in range(end - start):
            results[start + offset]["clip_i"] = float(clip_cos[offset])
            results[start + offset]["dino_v2"] = float(dino_cos[offset])

    return results
