from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from PIL import Image

from benchmarks.dataset import BenchmarkSample, decode_rle_mask
from src.eval.backbones import EvalBackbones
from src.eval.fidelity_metrics import compute_psnr, compute_ssim, load_rgb_float01


def _resolve_record_path(exp_dir: Path, raw_path: str | None) -> Path | None:
    if not raw_path:
        return None
    p = Path(raw_path)
    return p if p.is_absolute() else (exp_dir / p)


def compute_pie_metrics(
    records: Sequence[dict[str, Any]],
    manifest_by_id: dict[str, BenchmarkSample],
    exp_dir: Path,
    backbones: EvalBackbones,
    batch_size: int = 32,
) -> list[dict[str, float | None]]:
    """
    Compute PIE-Bench++ Group B & C metrics (see `docs/EVAL_METRICS.md` & arXiv:2406.00985v3):
    - Group B (CLIP ViT-L/14): `clip_t`, `d_clip`, `aspacc_clip`
    - Group C (512x512 aligned `1 - mask` background): `bg_psnr`, `bg_ssim`, `bg_lpips`
    """
    n = len(records)
    results: list[dict[str, float | None]] = [{} for _ in range(n)]

    # Pre-encode unique prompts once in large batches for speed
    src_prompts: list[str] = []
    tgt_prompts: list[str] = []
    reverted_flat: list[str] = []
    reverted_slices: list[tuple[int, int]] = []

    for rec in records:
        sample = manifest_by_id[str(rec["sample_id"])]
        p_src = sample.original_prompt or ""
        p_tgt = sample.editing_prompt or sample.instruction
        src_prompts.append(p_src)
        tgt_prompts.append(p_tgt)

        rev_list = sample.reverted_prompts or ([p_src] if p_src else [])
        start_r = len(reverted_flat)
        reverted_flat.extend(rev_list)
        reverted_slices.append((start_r, len(reverted_flat)))

    src_text_embs = backbones.encode_clip_texts(src_prompts, batch_size=max(batch_size * 2, 64))
    tgt_text_embs = backbones.encode_clip_texts(tgt_prompts, batch_size=max(batch_size * 2, 64))
    rev_text_embs = (
        backbones.encode_clip_texts(reverted_flat, batch_size=max(batch_size * 2, 64))
        if reverted_flat
        else torch.empty((0, tgt_text_embs.shape[-1]))
    )

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        edt_pils: list[Image.Image] = []
        src_pils: list[Image.Image] = []

        for idx in range(start, end):
            rec = records[idx]
            sample = manifest_by_id[str(rec["sample_id"])]

            gen_path = _resolve_record_path(exp_dir, rec["gen_image_path"])
            if gen_path is None or not gen_path.exists():
                raise FileNotFoundError(f"Generated image missing: {gen_path}")
            src_path = sample.abs_image_path

            with Image.open(gen_path) as im_e:
                edt_pils.append(im_e.convert("RGB"))
            with Image.open(src_path) as im_s:
                src_pils.append(im_s.convert("RGB"))

            # Group C: 512x512 aligned non-edited background preservation (1 - mask)
            gen_512_path = _resolve_record_path(exp_dir, rec.get("gen_image_512_path"))
            edt_512 = load_rgb_float01(
                gen_512_path if (gen_512_path is not None and gen_512_path.exists()) else gen_path,
                target_size=(512, 512),
            )
            src_512 = load_rgb_float01(src_path, target_size=(512, 512))

            edit_mask = decode_rle_mask(sample.mask_rle, height=512, width=512)
            if edit_mask is None:
                results[idx]["bg_psnr"] = None
                results[idx]["bg_ssim"] = None
                results[idx]["bg_lpips"] = None
            else:
                bg_mask = (1 - (edit_mask > 0).astype(np.uint8))
                if int(bg_mask.sum()) == 0:
                    results[idx]["bg_psnr"] = None
                    results[idx]["bg_ssim"] = None
                    results[idx]["bg_lpips"] = None
                else:
                    results[idx]["bg_psnr"] = compute_psnr(edt_512, src_512, mask=bg_mask)
                    results[idx]["bg_ssim"] = compute_ssim(edt_512, src_512, mask=bg_mask)
                    bg_3c = bg_mask[..., None].astype(np.float32)
                    results[idx]["bg_lpips"] = backbones.compute_lpips_pair(edt_512 * bg_3c, src_512 * bg_3c)

        edt_img_embs = backbones.encode_clip_images(edt_pils, batch_size=batch_size)
        src_img_embs = backbones.encode_clip_images(src_pils, batch_size=batch_size)

        for offset in range(end - start):
            idx = start + offset
            e_img_edt = edt_img_embs[offset]
            e_img_src = src_img_embs[offset]
            e_txt_tgt = tgt_text_embs[idx]
            e_txt_src = src_text_embs[idx]

            # CLIP-T: cos(E_I(I_edt), E_T(P_tgt))
            s_tgt = float(torch.dot(e_img_edt, e_txt_tgt).item())
            results[idx]["clip_t"] = s_tgt

            # D-CLIP: cos(E_I(I_edt) - E_I(I_src), E_T(P_tgt) - E_T(P_src))
            delta_img = e_img_edt - e_img_src
            delta_txt = e_txt_tgt - e_txt_src
            denom = float(delta_img.norm().item() * delta_txt.norm().item())
            results[idx]["d_clip"] = float(torch.dot(delta_img, delta_txt).item() / denom) if denom > 1e-8 else 0.0

            # AspAcc-CLIP (arXiv:2406.00985v3): fraction of aspects where s1 > s2
            r_start, r_end = reverted_slices[idx]
            if r_end > r_start:
                rev_embs = rev_text_embs[r_start:r_end]
                s_reverted = torch.mv(rev_embs, e_img_edt)
                successes = int((s_tgt > s_reverted).sum().item())
                results[idx]["aspacc_clip"] = float(successes) / float(r_end - r_start)
            else:
                results[idx]["aspacc_clip"] = None

    return results
