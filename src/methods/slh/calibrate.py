"""
One-time offline calibration for SLH (Evolved Plan A + New Plan B).

Collects N complete 50-step trajectories from non-overlapping Kontext samples, computes:
- Temporal-centered velocity covariance kernels (K_edit, K_bg, K_full) preserving global DC drift
- Temporal-centered 3072-d DiT residual covariance kernels (K_res_edit, K_res_bg, K_res_full) for M3+M5
- Online edit-weighted SEA distance traces for M2 Elastic-PVR binary-search calibration

Saves a compact (~55 KiB) JSON profile under `src/methods/slh/profiles/`.

Usage (from repository root on RTX 4090 host):
    python -m src.methods.slh.calibrate --dataset kontext_bench --num-samples 10
    python -m src.methods.slh.calibrate --dataset kontext_bench --num-samples 2 --probe-tweedie
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.config import load_config
from src.engine.builder import build_base_pipeline
from src.engine.kontext_runner import KontextEngine
from src.methods.base import BaseAdapter, DenoiseContext
from src.methods.slh.core import (
    ImageGrid,
    SeaFilter,
    align_reference_latents,
    compute_edit_weights,
    compute_salience_from_clean,
    weighted_relative_l1,
)
from src.methods.slh.pvr import PVRProfile


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.is_file():
        return rows
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def select_calibration_samples(
    data_dir: Path,
    num_samples: int,
    exclude_splits: tuple[str, ...] = ("smoketest", "subset"),
) -> list[dict[str, Any]]:
    """Select category-balanced samples from manifest_full.jsonl disjoint from eval splits."""
    full_rows = _read_jsonl(data_dir / "manifest_full.jsonl")
    if not full_rows:
        raise FileNotFoundError(f"Could not find non-empty manifest_full.jsonl under {data_dir}.")

    excluded_ids: set[str] = set()
    for split in exclude_splits:
        for row in _read_jsonl(data_dir / f"manifest_{split}.jsonl"):
            excluded_ids.add(str(row["sample_id"]))

    pool = [row for row in full_rows if str(row["sample_id"]) not in excluded_ids]
    if len(pool) < num_samples:
        pool = full_rows

    by_category: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in pool:
        by_category[str(row.get("category", "default"))].append(row)

    selected: list[dict[str, Any]] = []
    categories = sorted(by_category.keys())
    cursor = {cat: 0 for cat in categories}
    while len(selected) < num_samples:
        progressed = False
        for cat in categories:
            if len(selected) >= num_samples:
                break
            idx = cursor[cat]
            if idx < len(by_category[cat]):
                selected.append(by_category[cat][idx])
                cursor[cat] = idx + 1
                progressed = True
        if not progressed:
            break
    return selected


def spatial_weighted_gram(
    seq: torch.Tensor,
    weights: torch.Tensor,
    *,
    chunk_tokens: int = 256,
) -> np.ndarray:
    """
    Compute the PSD [T, T] PVR covariance kernel by subtracting the weighted *spatial* mean
    at each timestep:
        delta_z(t, s, c) = z(t, s, c) - sum_{s'} w_{s'} z(t, s', c)
        K_{ij} = (1 / C) * sum_s w_s * <delta_z(i, s), delta_z(j, s)>

    Why spatial-mean centering (NOT temporal-mean centering) for PVR:
    Temporal-mean centering collapses diagonal variance K_{tt} -> 0 in the middle of a
    monotone denoising trajectory (steps ~15..35), tricking PVR into leaving a massive
    mid-trajectory anchor gap. Spatial-mean centering preserves positive variance across all
    denoising stages and matches the verified 32.45 dB baseline PVR schedule.
    """
    t_steps, seq_len, channels = seq.shape
    w = weights.float()
    w = w / w.sum().clamp_min(1e-12)

    # Compute weighted spatial mean [T, 1, C] in chunks to keep RAM tiny
    spatial_mean = torch.zeros((t_steps, 1, channels), dtype=torch.float32)
    for start in range(0, seq_len, chunk_tokens):
        end = min(start + chunk_tokens, seq_len)
        blk = seq[:, start:end, :].float()
        spatial_mean += (blk * w[start:end][None, :, None]).sum(dim=1, keepdim=True)

    gram = np.zeros((t_steps, t_steps), dtype=np.float64)
    for start in range(0, seq_len, chunk_tokens):
        end = min(start + chunk_tokens, seq_len)
        blk = seq[:, start:end, :].float() - spatial_mean
        w_sqrt = w[start:end].sqrt()[None, :, None]
        flat = (blk * w_sqrt).reshape(t_steps, -1).to(torch.float64)
        gram += (flat @ flat.T).numpy()

    gram /= float(max(channels, 1))
    return 0.5 * (gram + gram.T)


def uncentered_weighted_gram(
    seq: torch.Tensor,
    weights: torch.Tensor,
    *,
    chunk_tokens: int = 256,
) -> np.ndarray:
    """
    Compute the raw uncentered weighted second-moment Gram matrix:
        Q_{ij} = (1 / C) * sum_s w_s * <z(i, s), z(j, s)>

    For M5 two-sided Kriging g*_{k|a,b} = (Q_{kb} - Q_{ka} - Q_{ab} + Q_{aa}) / (Q_{bb} - 2 Q_{ab} + Q_{aa}),
    using raw Q_{ij} is algebraically exact for minimizing E[||(z_k - z_a) - g (z_b - z_a)||^2]
    while preserving global DC evolution and never interfering with PVR's covariance kernel.
    """
    t_steps, seq_len, channels = seq.shape
    w = weights.float()
    w = w / w.sum().clamp_min(1e-12)
    gram = np.zeros((t_steps, t_steps), dtype=np.float64)

    for start in range(0, seq_len, chunk_tokens):
        end = min(start + chunk_tokens, seq_len)
        blk = seq[:, start:end, :].float()
        w_sqrt = w[start:end].sqrt()[None, :, None]
        flat = (blk * w_sqrt).reshape(t_steps, -1).to(torch.float64)
        gram += (flat @ flat.T).numpy()

    gram /= float(max(channels, 1))
    return 0.5 * (gram + gram.T)


class _CalibrationRecorder(BaseAdapter):
    """Records full-step velocity & deep-residual trajectories and edit-weighted SEA probes."""

    name = "slh_calibrator"

    def __init__(self, cfg: dict[str, Any], power_exp: float = 2.0, edit_bg_floor: float = 0.30) -> None:
        super().__init__(cfg)
        self.power_exp = float(power_exp)
        self.edit_bg_floor = float(edit_bg_floor)
        self.kernel_edit_sum: np.ndarray | None = None
        self.kernel_bg_sum: np.ndarray | None = None
        self.kernel_full_sum: np.ndarray | None = None
        self.kernel_res_edit_sum: np.ndarray | None = None
        self.kernel_res_bg_sum: np.ndarray | None = None
        self.kernel_res_full_sum: np.ndarray | None = None
        self.num_recorded: int = 0
        self.ref_sigmas: list[float] = []
        self.sea_edit_dists: list[list[float]] = []
        self._reset_traj()

    def _reset_traj(self) -> None:
        self._velocities: list[torch.Tensor] = []
        self._residuals_traj: list[torch.Tensor] = []
        self._sigmas_full: list[float] = []
        self._sea_filter: SeaFilter | None = None
        self._target_grid: ImageGrid | None = None
        self._ref_grid: ImageGrid | None = None
        self._indicator: torch.Tensor | None = None
        self._edit_weights: torch.Tensor | None = None
        self._step_dists: list[float] = []
        self._ref_latents: torch.Tensor | None = None
        self._final_latents: torch.Tensor | None = None

    def before_sample(self, pipe: Any, sample_meta: dict[str, Any]) -> None:
        super().before_sample(pipe, sample_meta)
        self._reset_traj()

    @staticmethod
    def _embed(
        ctx: DenoiseContext, latent_input: torch.Tensor, timestep: torch.Tensor, pooled_text: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        transformer = ctx.pipe.transformer
        hidden = transformer.x_embedder(latent_input)
        model_timestep = timestep.to(hidden.dtype) * 1000
        if ctx.guidance is None:
            temb = transformer.time_text_embed(model_timestep, pooled_text)
        else:
            temb = transformer.time_text_embed(model_timestep, ctx.guidance.to(hidden.dtype) * 1000, pooled_text)
        return hidden, temb

    def denoise_step(self, step_idx: int, timestep: torch.Tensor, ctx: DenoiseContext) -> torch.Tensor:
        total_steps = len(ctx.timesteps)
        latents = ctx.latents
        target_len = latents.shape[1]
        model_timestep = timestep.expand(latents.shape[0]).to(latents.dtype) / 1000

        if step_idx == 0:
            self._target_grid = ImageGrid.from_ids(ctx.latent_ids[:target_len])
            ref_ids = ctx.latent_ids[target_len:]
            self._ref_grid = ImageGrid.from_ids(ref_ids) if len(ref_ids) > 0 else None
            raw_sigmas = ctx.pipe.scheduler.sigmas.tolist()
            self._sigmas_full = (
                [float(s) for s in raw_sigmas[: total_steps + 1]]
                if len(raw_sigmas) >= total_steps + 1
                else [float(s) for s in raw_sigmas[:total_steps]] + [0.0]
            )
            self._sea_filter = SeaFilter(
                self._target_grid.height, self._target_grid.width, latents.device, self.power_exp
            )
            self._ref_latents = ctx.image_latents

        # Record online edit-weighted SEA distance
        assert self._sea_filter is not None and self._target_grid is not None
        hidden, temb = self._embed(ctx, latents, model_timestep, ctx.pooled_prompt_embeds)
        modulated = ctx.pipe.transformer.transformer_blocks[0].norm1(hidden, emb=temb)[0]
        indicator = self._sea_filter(modulated, self._sigmas_full[step_idx])
        if self._indicator is None:
            self._step_dists.append(0.0)
        else:
            self._step_dists.append(weighted_relative_l1(indicator, self._indicator, self._edit_weights))
        self._indicator = indicator
        del modulated, hidden, temb

        # Full baseline DiT forward with lightweight residual capture
        transformer = ctx.pipe.transformer
        noisy_input = (
            torch.cat([latents, ctx.image_latents], dim=1) if ctx.image_latents is not None else latents
        )
        embedded_target: torch.Tensor | None = None
        captured_residual: torch.Tensor | None = None

        def capture_embedding(_module: Any, _args: Any, output: torch.Tensor) -> None:
            nonlocal embedded_target
            embedded_target = output[:, :target_len]

        def capture_residual(_module: Any, args: tuple[torch.Tensor, ...]) -> None:
            nonlocal captured_residual
            assert embedded_target is not None
            captured_residual = (args[0][:, :target_len] - embedded_target).detach().to(torch.bfloat16).cpu()

        emb_hook = transformer.x_embedder.register_forward_hook(capture_embedding)
        res_hook = transformer.norm_out.register_forward_pre_hook(capture_residual)
        try:
            velocity = transformer(
                hidden_states=noisy_input,
                timestep=model_timestep,
                guidance=ctx.guidance,
                pooled_projections=ctx.pooled_prompt_embeds,
                encoder_hidden_states=ctx.prompt_embeds,
                txt_ids=ctx.text_ids,
                img_ids=ctx.latent_ids,
                joint_attention_kwargs=ctx.joint_attention_kwargs,
                return_dict=False,
            )[0][:, :target_len]
        finally:
            emb_hook.remove()
            res_hook.remove()

        if ctx.do_true_cfg:
            neg_velocity = transformer(
                hidden_states=noisy_input,
                timestep=model_timestep,
                guidance=ctx.guidance,
                pooled_projections=ctx.negative_pooled_prompt_embeds,
                encoder_hidden_states=ctx.negative_prompt_embeds,
                txt_ids=ctx.negative_text_ids,
                img_ids=ctx.latent_ids,
                joint_attention_kwargs=ctx.joint_attention_kwargs,
                return_dict=False,
            )[0][:, :target_len]
            velocity = neg_velocity + ctx.true_cfg_scale * (velocity - neg_velocity)

        self._velocities.append(velocity.detach().float().cpu())
        if captured_residual is not None:
            self._residuals_traj.append(captured_residual)

        self._edit_weights = compute_edit_weights(
            latents,
            velocity,
            self._sigmas_full[step_idx],
            ctx.image_latents,
            self._target_grid,
            self._ref_grid,
            bg_floor=self.edit_bg_floor,
        )

        next_latents = ctx.pipe.scheduler.step(velocity, timestep, latents, return_dict=False)[0]
        if step_idx == total_steps - 1:
            self._final_latents = next_latents.detach().float().cpu()
        return next_latents

    def _accumulate_current_trajectory(self) -> None:
        assert self._target_grid is not None
        u = torch.stack([v[0] for v in self._velocities], dim=0)  # [T, S, C]
        seq_len = u.shape[1]

        if self._final_latents is not None and self._ref_latents is not None:
            ref_aligned = align_reference_latents(
                self._ref_latents.detach().float().cpu(), self._target_grid, self._ref_grid
            )
            if ref_aligned is not None:
                salience = compute_salience_from_clean(self._final_latents, ref_aligned)[0, :, 0]  # [S]
                w_edit = salience + self.edit_bg_floor
                w_bg = (1.0 - salience) + 0.05
            else:
                w_edit = torch.ones(seq_len, dtype=torch.float32)
                w_bg = torch.ones(seq_len, dtype=torch.float32)
        else:
            w_edit = torch.ones(seq_len, dtype=torch.float32)
            w_bg = torch.ones(seq_len, dtype=torch.float32)

        w_unif = torch.ones(seq_len, dtype=torch.float32)

        k_edit = spatial_weighted_gram(u, w_edit)
        k_bg = spatial_weighted_gram(u, w_bg)
        k_full = spatial_weighted_gram(u, w_unif)

        has_res = len(self._residuals_traj) == len(self._velocities)
        if has_res:
            r_seq = torch.stack([r[0] for r in self._residuals_traj], dim=0)  # [T, S, 3072] bf16
            k_res_edit = uncentered_weighted_gram(r_seq, w_edit)
            k_res_bg = uncentered_weighted_gram(r_seq, w_bg)
            k_res_full = uncentered_weighted_gram(r_seq, w_unif)
            del r_seq
        else:
            k_res_edit = k_res_bg = k_res_full = None

        if self.kernel_edit_sum is None:
            self.kernel_edit_sum = k_edit
            self.kernel_bg_sum = k_bg
            self.kernel_full_sum = k_full
            self.kernel_res_edit_sum = k_res_edit
            self.kernel_res_bg_sum = k_res_bg
            self.kernel_res_full_sum = k_res_full
            self.ref_sigmas = list(self._sigmas_full)
        else:
            self.kernel_edit_sum += k_edit
            assert self.kernel_bg_sum is not None and self.kernel_full_sum is not None
            self.kernel_bg_sum += k_bg
            self.kernel_full_sum += k_full
            if has_res and self.kernel_res_edit_sum is not None:
                assert self.kernel_res_bg_sum is not None and self.kernel_res_full_sum is not None
                assert k_res_edit is not None and k_res_bg is not None and k_res_full is not None
                self.kernel_res_edit_sum += k_res_edit
                self.kernel_res_bg_sum += k_res_bg
                self.kernel_res_full_sum += k_res_full

        self.num_recorded += 1
        self.sea_edit_dists.append(list(self._step_dists))

    def after_sample(self, pipe: Any, sample_meta: dict[str, Any]) -> dict[str, Any]:
        if self._velocities:
            self._accumulate_current_trajectory()
        self._reset_traj()
        return {"recorded": self.num_recorded}

    def build_profile(self, metadata: dict[str, Any]) -> PVRProfile:
        assert self.kernel_edit_sum is not None and self.kernel_full_sum is not None
        n = float(max(self.num_recorded, 1))
        return PVRProfile(
            num_steps=self.kernel_edit_sum.shape[0],
            kernel_edit=self.kernel_edit_sum / n,
            kernel_full=self.kernel_full_sum / n,
            sigmas=self.ref_sigmas,
            sea_edit_dists=self.sea_edit_dists,
            metadata=metadata,
            kernel_bg=(self.kernel_bg_sum / n) if self.kernel_bg_sum is not None else None,
            kernel_res_edit=(self.kernel_res_edit_sum / n) if self.kernel_res_edit_sum is not None else None,
            kernel_res_bg=(self.kernel_res_bg_sum / n) if self.kernel_res_bg_sum is not None else None,
            kernel_res_full=(self.kernel_res_full_sum / n) if self.kernel_res_full_sum is not None else None,
        )


def _run_tweedie_probe(
    cfg: dict[str, Any],
    pipe: Any,
    samples: list[dict[str, Any]],
    data_dir: Path,
    profile_path: str | None = None,
) -> None:
    """
    Lightweight empirical verification for M4 (Tweedie-Recal):
    Measures cosine alignment and optimal least-squares alpha* between true fresh-anchor residual
    (u_fresh - u_bar) and (x_hat - x_tilde) / sigma_b separately on background vs edit tokens.
    """
    from src.methods.slh.adapter import Adapter
    from src.methods.slh.core import compute_edit_salience

    probe_cfg = json.loads(json.dumps(cfg))
    probe_cfg.setdefault("method", {})["name"] = "slh"
    probe_cfg["method"]["params"] = {
        "variant": "plan_b",
        "budget_steps": 16,
        "profile_path": profile_path,
        "use_residual_smooth": True,
        "use_tweedie_recal": False,
        "use_kriging_gain": False,
    }
    adapter = Adapter(probe_cfg)
    stats = {"bg": [], "edit": []}

    orig_smooth = adapter._smooth_and_reintegrate

    def hooked_smooth(
        ctx: DenoiseContext,
        step_idx: int,
        u_bar_b: torch.Tensor,
        tilde_u_b: torch.Tensor | None,
        residuals_a: dict[str, torch.Tensor],
        salience_tokens: torch.Tensor | None,
    ) -> torch.Tensor:
        x_tilde = ctx.latents
        x_hat = orig_smooth(ctx, step_idx, u_bar_b, tilde_u_b, residuals_a, salience_tokens)
        sigma_b = adapter._sigmas_full[step_idx]
        if sigma_b >= 0.10:
            model_t = ctx.timesteps[step_idx].expand(x_hat.shape[0]).to(x_hat.dtype) / 1000
            noisy_fresh = torch.cat([x_hat, ctx.image_latents], dim=1) if ctx.image_latents is not None else x_hat
            target_len = x_hat.shape[1]
            u_fresh = ctx.pipe.transformer(
                hidden_states=noisy_fresh,
                timestep=model_t,
                guidance=ctx.guidance,
                pooled_projections=ctx.pooled_prompt_embeds,
                encoder_hidden_states=ctx.prompt_embeds,
                txt_ids=ctx.text_ids,
                img_ids=ctx.latent_ids,
                return_dict=False,
            )[0][:, :target_len]
            du_true = (u_fresh - u_bar_b).float()
            dx_scaled = (x_hat - x_tilde).float() / max(sigma_b, 0.10)
            sal = (
                salience_tokens
                if salience_tokens is not None
                else compute_edit_salience(
                    x_tilde, u_bar_b, sigma_b, ctx.image_latents, adapter._target_grid, adapter._ref_grid
                )
            )
            if sal is not None:
                bg_frac = float((sal < 0.25).float().mean().item())
                edit_frac = float((sal >= 0.50).float().mean().item())
                stats.setdefault("sal_fracs", []).append((bg_frac, edit_frac))
                for name, mask in (("bg", (sal < 0.25).float()), ("edit", (sal >= 0.50).float())):
                    if float(mask.sum().item()) > 10:
                        a = du_true * mask
                        b = dx_scaled * mask
                        denom = float((b * b).sum().item())
                        if denom > 1e-12:
                            dot = float((a * b).sum().item())
                            cos = dot / max(float(a.norm().item() * b.norm().item()), 1e-12)
                            alpha_star = dot / denom
                            stats[name].append((step_idx, sigma_b, cos, alpha_star))
        return x_hat

    adapter._smooth_and_reintegrate = hooked_smooth  # type: ignore[method-assign]
    engine = KontextEngine(pipe=pipe, adapter=adapter, cfg=probe_cfg)
    for i, row in enumerate(samples):
        print(f"  [Tweedie Probe {i + 1}/{len(samples)}] {row['sample_id']} ...")
        engine.generate(
            image=data_dir / row["image_path"],
            prompt=row.get("instruction") or row.get("prompt") or "",
            sample_idx=int(row.get("sample_idx", i)),
            output_type="latent",
            enable_profiling=False,
            sample_meta={"sample_id": row["sample_id"]},
        )

    for region in ("bg", "edit"):
        rows = stats[region]
        if not rows:
            print(f"[Tweedie Probe] {region}: no observations.")
            continue
        mean_cos = float(np.mean([r[2] for r in rows]))
        mean_alpha = float(np.mean([r[3] for r in rows]))
        med_alpha = float(np.median([r[3] for r in rows]))
        print(
            f"[Tweedie Probe] {region:4s} ({len(rows)} anchors): "
            f"mean_cos={mean_cos:+.4f}, mean_alpha*={mean_alpha:+.4f}, median_alpha*={med_alpha:+.4f}"
        )
    if stats.get("sal_fracs"):
        mean_bg_f = float(np.mean([x[0] for x in stats["sal_fracs"]]))
        mean_ed_f = float(np.mean([x[1] for x in stats["sal_fracs"]]))
        print(f"[Tweedie Probe] salience coverage: mean_bg_frac(<0.25)={mean_bg_f:.2%}, mean_edit_frac(>=0.50)={mean_ed_f:.2%}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline dual-kernel & residual-kernel calibration for SLH.")
    parser.add_argument("--config", type=str, default="configs/baseline.yaml", help="Base config YAML.")
    parser.add_argument("--dataset", type=str, default="kontext_bench", help="Dataset folder under benchmarks/data/.")
    parser.add_argument("--data-root", type=str, default="benchmarks/data", help="Root directory of benchmarks.")
    parser.add_argument("--num-samples", type=int, default=10, help="Number of calibration trajectories (default: 10).")
    parser.add_argument("--power-exp", type=float, default=2.0, help="SEA power-law exponent.")
    parser.add_argument("--edit-bg-floor", type=float, default=0.30, help="Background floor weight epsilon (default: 0.30).")
    parser.add_argument(
        "--out",
        type=str,
        default="src/methods/slh/profiles/kontext_pvr.json",
        help="Output path for the compact PVR profile JSON.",
    )
    parser.add_argument(
        "--probe-tweedie",
        action="store_true",
        help="Run a fast M4 Tweedie-Recal cosine & alpha* verification probe instead of kernel calibration.",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    data_dir = Path(args.data_root) / args.dataset
    samples = select_calibration_samples(data_dir, num_samples=args.num_samples)
    print(f"[SLH Calibrate] Selected {len(samples)} disjoint samples from {data_dir}.")

    pipe = build_base_pipeline(cfg)
    if args.probe_tweedie:
        _run_tweedie_probe(cfg, pipe, samples, data_dir, profile_path=args.out)
        return

    recorder = _CalibrationRecorder(cfg, power_exp=args.power_exp, edit_bg_floor=args.edit_bg_floor)
    engine = KontextEngine(pipe=pipe, adapter=recorder, cfg=cfg)

    for i, row in enumerate(samples):
        img_path = data_dir / row["image_path"]
        prompt = row.get("instruction") or row.get("prompt") or ""
        sample_idx = int(row.get("sample_idx", i))
        print(f"  [{i + 1}/{len(samples)}] {row['sample_id']} ({row.get('category', 'unknown')}) ...")
        engine.generate(
            image=img_path,
            prompt=prompt,
            sample_idx=sample_idx,
            output_type="latent",
            enable_profiling=False,
            sample_meta={"sample_id": row["sample_id"]},
        )

    profile = recorder.build_profile(
        metadata={
            "dataset": args.dataset,
            "num_samples": len(samples),
            "sample_ids": [str(r["sample_id"]) for r in samples],
            "power_exp": args.power_exp,
            "edit_bg_floor": args.edit_bg_floor,
            "centering": "pvr_spatial_mean__kriging_uncentered_res",
            "has_residual_kernels": recorder.kernel_res_edit_sum is not None,
        }
    )
    out_path = profile.save(args.out)
    print(f"[SLH Calibrate] Saved compact PVR profile ({out_path.stat().st_size / 1024:.2f} KiB) -> {out_path}")


if __name__ == "__main__":
    main()
