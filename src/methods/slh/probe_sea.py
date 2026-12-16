"""Diagnose whether past SeaCache refresh errors predict future reuse errors.

All methods see the same refresh schedule. This is not a latency benchmark.
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime
from pathlib import Path
from statistics import mean

import numpy as np
import torch
import torch.nn.functional as F

from src.config import load_config
from src.methods.base import BaseAdapter
from .calibrate import select_calibration_samples
from .core import ImageGrid, SeaFilter, embed, get_sigmas, predict_cached, refresh, relative_l1

REGIONS = ("full", "edit", "bg")


def align_reference(ctx, grid):
    ref = ctx.image_latents
    if ref is None or ctx.latents.shape[0] != 1 or ctx.do_true_cfg or ctx.joint_attention_kwargs:
        raise ValueError("Use single-image Kontext editing with distilled guidance and default attention.")
    source = ImageGrid.from_ids(ctx.latent_ids[grid.size :])
    if source == grid:
        return ref.float()
    image = ref.float().transpose(1, 2).reshape(1, -1, source.height, source.width)
    image = F.interpolate(image, (grid.height, grid.width), mode="bilinear", align_corners=False)
    return image.flatten(2).transpose(1, 2)


def region_weights(x, velocity, sigma, reference):
    clean = x.float() - sigma * velocity.float()
    distance = 1 - F.cosine_similarity(clean, reference, dim=-1, eps=1e-6)
    edit = ((distance - 0.08) / 0.37).clamp(0, 1).flatten()
    return torch.stack([edit, 1 - edit])


def regional_l1(current, reference, weights):
    """Inputs are [tokens, channels], weights [2, tokens]."""
    diff = (current.float() - reference.float()).abs().mean(dim=-1)
    scale = reference.float().abs().mean(dim=-1)
    return (weights @ diff) / (weights @ scale).clamp_min(1e-12)


class SeaProbe(BaseAdapter):
    def __init__(self, cfg, trajectory):
        super().__init__(cfg)
        self.trajectory = trajectory
        self.threshold = float(self.params["threshold"])

    def before_sample(self, pipe, sample_meta):
        super().before_sample(pipe, sample_meta)
        self.previous = self.cache = self.weights = None
        self.distance = 0.0
        self.rows = []
        self.anchors = []

    def denoise_step(self, step_idx, timestep, ctx):
        step = step_idx + 1
        last = step == len(ctx.timesteps)
        x = ctx.latents
        t = timestep.expand(x.shape[0]).to(x.dtype) / 1000
        if step_idx == 0:
            grid = ImageGrid.from_ids(ctx.latent_ids[: x.shape[1]])
            self.reference = align_reference(ctx, grid)
            self.sigmas = get_sigmas(ctx)
            self.sea = SeaFilter(grid.height, grid.width, x.device, float(self.params["power_exp"]))

        # Match SeaCache's shallow probe. Also log the terminal step, excluded from scoring.
        embedding = embed(ctx, x, t, ctx.pooled_prompt_embeds)
        layer = ctx.pipe.transformer.transformer_blocks[0]
        indicator = self.sea(layer.norm1(embedding[0], emb=embedding[1])[0], self.sigmas[step_idx])
        proposal = None
        if self.previous is not None:
            self.distance += relative_l1(indicator, self.previous)
            self.regional_distance += regional_l1(
                indicator.flatten(2)[0].T, self.previous.flatten(2)[0].T, self.weights
            )
            proposal = predict_cached(ctx, x, t, self.cache, embedding)
        self.previous = indicator
        if not math.isfinite(self.distance):
            raise ValueError(f"Non-finite SEA distance at step {step}")
        full = step_idx == 0 or last or self.distance >= self.threshold

        # A new dictionary prevents a diagnostic forward from overwriting the live residual.
        fresh = {}
        truth = refresh(ctx, x, t, fresh)
        if proposal is not None:
            error = regional_l1(proposal[0], truth[0], self.weights)
            overall = (proposal.float() - truth.float()).abs().mean() / truth.float().abs().mean().clamp_min(
                1e-12
            )
            values = torch.cat((self.regional_distance, overall[None], error, self.weights[0].mean()[None]))
            self.rows.append((step, self.anchors[-1], full, last, self.distance, values))

        if full:
            self.cache = fresh
            self.anchors.append(step)
            self.weights = region_weights(x, truth, self.sigmas[step_idx], self.reference)
            self.regional_distance = torch.zeros(2, device=x.device)
            self.distance = 0.0
        velocity = truth if full or self.trajectory == "teacher" else proposal
        return ctx.pipe.scheduler.step(velocity, timestep, x, return_dict=False)[0]

    def after_sample(self, pipe, sample_meta):
        rows = []
        values = torch.stack([r[-1] for r in self.rows]).cpu().tolist()
        for (step, left, full, last, distance, _), (de, db, e, ee, eb, mass) in zip(self.rows, values):
            rows.append(
                dict(
                    step=step,
                    anchor=left,
                    refresh=full,
                    terminal=last,
                    edit_mass=mass,
                    distance=dict(full=distance, edit=de, bg=db),
                    error=dict(full=e, edit=ee, bg=eb),
                )
            )
        self.cache = self.previous = self.weights = self.reference = self.sea = None
        self.rows.clear()
        return {"anchors": self.anchors, "rows": rows}


def forecast(rows, rate, min_mass):
    """Replay logged observations in order. No skip or current-step label can affect its prediction."""
    ema = {}
    first = None
    for row in rows:
        split = min_mass <= row["edit_mass"] <= 1 - min_mass
        row["split"] = split
        row["predictions"] = {}
        row["gains"] = {}
        if row["terminal"]:
            continue
        distances = row["distance"]
        targets = REGIONS if split else ("full",)
        if first is not None:
            for region in targets:
                # Predict the same regional label with successively more information.
                row["predictions"][region] = dict(
                    frozen=first * distances["full"],
                    global_ema=ema["full"] * distances["full"],
                    shared=ema["full"] * distances[region],
                    regional=ema.get(region, ema["full"]) * distances[region],
                    regional_ready=region in ema,
                )
        if not row["refresh"]:
            continue
        for region in targets:
            if distances[region] <= 1e-8:
                continue
            gain = row["error"][region] / distances[region]
            row["gains"][region] = gain
            ema[region] = (1 - rate) * ema[region] + rate * gain if region in ema else gain
        if first is None:
            first = ema.get("full")
        if not split:
            # Do not transfer a stale regional estimate across a collapsed mask.
            ema.pop("edit", None)
            ema.pop("bg", None)


def spearman(pairs):
    if len(pairs) < 3:
        return None

    def ranks(x):
        _, indices, counts = np.unique(x, return_inverse=True, return_counts=True)
        return (counts.cumsum() - (counts + 1) / 2)[indices]

    a, b = map(ranks, np.asarray(pairs).T)
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def average(values):
    values = [x for x in values if x is not None]
    return mean(values) if values else None


def summarize(samples):
    """Evaluate only would-be skips after the first observed refresh error."""
    report = {"images": len(samples), "mean_refreshes": mean(len(s["anchors"]) for s in samples)}
    for region in REGIONS:
        pairs = []
        correlations = []
        predicted_correlations = []
        adjacent = []
        ratios = []
        image_changes = []
        for sample in samples:
            rows = sample["rows"]
            skipped = [r for r in rows if not r["refresh"] and region in r["predictions"]]
            pairs.extend((r["error"][region], r["predictions"][region]) for r in skipped)
            if skipped:
                base_key, new_key = ("frozen", "global_ema") if region == "full" else ("shared", "regional")
                predicted_correlations.append(
                    spearman([(r["predictions"][region][new_key], r["error"][region]) for r in skipped])
                )
                image_changes.append(
                    mean(
                        abs(r["predictions"][region][base_key] - r["error"][region])
                        - abs(r["predictions"][region][new_key] - r["error"][region])
                        for r in skipped
                    )
                )
            correlations.append(spearman([(r["distance"][region], r["error"][region]) for r in skipped]))
            anchors = [r["gains"] for r in rows if r["refresh"] and not r["terminal"]]
            adjacent.append(
                spearman(
                    [
                        (a[region], b[region])
                        for a, b in zip(anchors, anchors[1:])
                        if region in a and region in b
                    ]
                )
            )
            if region == "full":
                ratios.extend(g["edit"] / g["bg"] for g in anchors if "edit" in g and g.get("bg", 0) > 1e-8)
        summary = dict(
            scored_skips=len(pairs),
            images_with_scores=len(image_changes),
            images_improved=sum(change > 0 for change in image_changes),
            raw_spearman=average(correlations),
            predicted_spearman=average(predicted_correlations),
            adjacent_gain_spearman=average(adjacent),
        )
        if region == "full":
            report["paired_refreshes"] = len(ratios)
            report["median_edit_bg_gain_ratio"] = float(np.median(ratios)) if ratios else None
        else:
            summary["regional_ready_skips"] = sum(p["regional_ready"] for _, p in pairs)
        keys = ("frozen", "global_ema") if region == "full" else ("global_ema", "shared", "regional")
        mae = {k: average(abs(p[k] - y) for y, p in pairs) for k in keys}
        summary["mae"] = mae
        summary["ema_mae_reduction"] = 1 - mae[keys[-1]] / mae[keys[-2]] if mae[keys[-2]] else None
        report[region] = summary
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-samples", type=int, default=5)
    parser.add_argument("--data-dir", type=Path, default=Path("benchmarks/data/kontext_bench"))
    parser.add_argument("--trajectory", choices=["teacher", "cache"], default="teacher")
    parser.add_argument("--threshold", type=float, help="SeaCache threshold, defaults to slh.yaml")
    parser.add_argument("--ema", type=float, default=0.5, help="Weight of the newest observed gain")
    parser.add_argument("--min-mass", type=float, default=0.05, help="Minimum mean soft weight per region")
    parser.add_argument("--rescore", type=Path, help="Recompute EMA and summaries on a saved JSON, no model")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if not (0 < args.ema <= 1 and 0 < args.min_mass < 0.5):
        parser.error("Require 0 < ema <= 1 and 0 < min-mass < 0.5.")
    if args.out and args.out.exists():
        raise FileExistsError(args.out)

    def score(report):
        for sample in report["samples"]:
            forecast(sample["rows"], args.ema, args.min_mass)
            sample["summary"] = summarize([sample])
        report.update(ema=args.ema, min_mass=args.min_mass, summary=summarize(report["samples"]))
        return json.dumps(report, indent=2, allow_nan=False)

    if args.rescore:
        if args.threshold is not None:
            parser.error("Changing the refresh threshold requires a new trajectory.")
        report = json.loads(args.rescore.read_text(encoding="utf8"))
        if report.get("format") != "slh_sea_probe_v1":
            parser.error("Expected a probe_sea JSON file.")
        serialized = score(report)
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(serialized, encoding="utf8")
        print(json.dumps(report["summary"], indent=2))
        return

    cfg = load_config("configs/methods/slh.yaml", {"method.params.variant": "seacache"})
    params = cfg["method"]["params"]
    if args.threshold is not None:
        params["threshold"] = args.threshold
    if not math.isfinite(params["threshold"]) or params["threshold"] <= 0:
        parser.error("Require a finite positive threshold.")
    selected = select_calibration_samples(args.data_dir, args.num_samples)
    for row in selected:
        path = args.data_dir / row["image_path"]
        if not path.is_file():
            raise FileNotFoundError(path)

    out = args.out or Path("outputs") / f"sea_probe_{args.trajectory}_{datetime.now():%Y%m%d_%H%M%S}.json"
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    from src.engine.builder import build_base_pipeline
    from src.engine.kontext_runner import KontextEngine

    pipe = build_base_pipeline(cfg)
    if getattr(pipe.transformer, "is_cache_enabled", False):
        raise ValueError("Disable internal transformer caching for this diagnostic.")
    engine = KontextEngine(pipe=pipe, adapter=SeaProbe(cfg, args.trajectory), cfg=cfg)
    report = dict(
        format="slh_sea_probe_v1",
        trajectory=args.trajectory,
        threshold=params["threshold"],
        power_exp=params["power_exp"],
        steps=cfg["pipeline"]["num_inference_steps"],
        samples=[],
    )
    for n, row in enumerate(selected, 1):
        print(f"[{n}/{len(selected)}] {row['sample_id']} {row['category']}", flush=True)
        result = engine.generate(
            image=args.data_dir / row["image_path"],
            prompt=row["instruction"],
            sample_idx=int(row["sample_idx"]),
            output_type="latent",
            enable_profiling=False,
            sample_meta={"sample_id": row["sample_id"]},
        )
        sample = dict(
            sample_id=row["sample_id"], category=row["category"], seed=result.seed, **result.method_metrics
        )
        report["samples"].append(sample)
        out.write_text(score(report), encoding="utf8")
        print(f"  Simulated anchors: {sample['anchors']}", flush=True)
        print(f"  Saved {out}", flush=True)
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
