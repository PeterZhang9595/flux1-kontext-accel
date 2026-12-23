"""Fit a per-image spatial gate on disjoint sources, using only the dense prefix.

Run from the repository root: python -m src.methods.slh.probe_spatial
Use the printed YAML as --config for the normal inference scripts.
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime
from pathlib import Path
from statistics import mean, median

import torch
import yaml

from src.config import load_config
from src.methods.base import BaseAdapter
from .calibrate import select_calibration_samples
from .core import ImageGrid, get_sigmas, refresh
from .sea_risk import align_reference, spatial_correspondence

# Exact integral weights, distance scales, seed and memory mode of the 100-image run.
BLEND = Path(
    "results/slh/20261217_153048__slh__sea_blend_integral_nfe15_b0p5_p5_none_sub"
    "__kontext_bench__subset/config_resolved.yaml"
)


class PrefixProbe(BaseAdapter):
    """Stop after step five of the original schedule. No VAE decoding or cache decisions."""

    def before_sample(self, pipe, sample_meta):
        super().before_sample(pipe, sample_meta)
        self.scores = []

    def denoise_loop(self, ctx):
        sigmas = get_sigmas(ctx)
        grid = ImageGrid.from_ids(ctx.latent_ids[:ctx.latents.shape[1]])
        ref = align_reference(ctx, grid)
        try:
            for i in range(self.params["sea_prefix"]):
                timestep = ctx.timesteps[i]
                ctx.pipe._current_timestep = timestep
                x = ctx.latents
                t = timestep.expand(x.shape[0]).to(x.dtype) / 1000
                velocity = refresh(ctx, x, t, None)
                self.scores.append(spatial_correspondence(x, velocity, sigmas[i], ref))
                ctx.latents = ctx.pipe.scheduler.step(velocity, timestep, x, return_dict=False)[0]
        finally:
            ctx.pipe._current_timestep = None
        return ctx.latents

    def after_sample(self, pipe, sample_meta):
        return {"scores": torch.stack(self.scores).tolist()}


def summarize(rows):
    # Labels are used only for calibration and evaluating separability.
    groups = {}
    for row in rows:
        groups.setdefault(row["category"], []).append(mean(row["scores"]))
    style = groups.get("style_ref", [])
    other = [c for k, values in groups.items() if k != "style_ref" for c in values]
    if not style or not other:
        raise ValueError("Need both style_ref and other calibration samples.")
    auc = mean(float(a < b) + 0.5 * (a == b) for a in style for b in other)
    low, high = median(style), median(other)
    return {
        "median_by_category": {k: median(v) for k, v in groups.items()},
        "style_low_score_auc": auc,
        "bounds": [low, high] if low < high and auc > 0.5 else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-samples", type=int, default=20)
    parser.add_argument("--data-dir", type=Path, default=Path("benchmarks/data/kontext_bench"))
    parser.add_argument("--config", type=Path, default=BLEND)
    args = parser.parse_args()
    if args.num_samples < 5:
        parser.error("Use at least five samples to cover all categories.")
    cfg = load_config(args.config)
    p = cfg["method"]["params"]
    if (
        p.get("variant") != "seacache" or p.get("sea_mode") != "blend"
        or p.get("sea_prefix") != 5 or not p.get("sea_step_weights")
        or cfg["pipeline"]["num_inference_steps"] != 50
    ):
        parser.error("Expected 50-step Integral Blend + Prefix5.")
    selected = select_calibration_samples(args.data_dir, args.num_samples)
    for row in selected:
        path = args.data_dir / row["image_path"]
        if not path.is_file():
            parser.error(f"Missing image: {path}")
    from src.engine.builder import build_base_pipeline
    from src.engine.kontext_runner import KontextEngine

    pipe = build_base_pipeline(cfg)
    if getattr(pipe.transformer, "is_cache_enabled", False):
        raise ValueError("Disable internal transformer caching for this diagnostic.")
    engine = KontextEngine(pipe=pipe, adapter=PrefixProbe(cfg), cfg=cfg)
    out = Path("outputs") / f"sea_spatial_{datetime.now():%Y%m%d_%H%M%S_%f}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    report = {"config": str(args.config), "samples": rows}
    print(f"Prefix probe: {out}, offload={cfg['model']['offload_mode']}", flush=True)
    for i, row in enumerate(selected, 1):
        result = engine.generate(
            image=args.data_dir / row["image_path"], prompt=row["instruction"],
            sample_idx=int(row["sample_idx"]), output_type="latent", enable_profiling=False,
            sample_meta={"sample_id": row["sample_id"]},
        )
        scores = result.method_metrics["scores"]
        if not all(map(math.isfinite, scores)):
            raise ValueError(f"Non-finite correspondence for {row['sample_id']}")
        rows.append(dict(sample_id=row["sample_id"], category=row["category"], seed=result.seed, scores=scores))
        out.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")
        print(f"[{i}/{len(selected)}] {row['sample_id']} {row['category']:<14} "
              f"C={mean(scores):.4f}  " + " ".join(f"{c:.4f}" for c in scores), flush=True)

    summary = summarize(rows)
    report["summary"] = summary
    out.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")
    print(json.dumps(summary, indent=2))
    if summary["bounds"] is None:
        print("Low correspondence did not separate style_ref in the expected direction. No YAML generated.")
        return
    p["sea_spatial_bounds"] = summary["bounds"]
    cfg["benchmark"]["data_root"] = str(args.data_dir.parent)
    candidate = out.with_suffix(".yaml")
    candidate.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf8")
    print(f"Candidate config: {candidate}")
    print("Calibration AUC measures style separation only. Check actual NFE and quality on held-out images.")


if __name__ == "__main__":
    main()
