"""Paired same-image projection diagnostic. No fitting or saved profiles required."""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import torch

from src.config import load_config
from src.methods.base import BaseAdapter
from .adapter import Adapter
from .core import refresh
from .projection import Feedback
from .replay_projection import ReplayProjection


class Reference(BaseAdapter):
    """Only observe the engine's normal 50-step loop."""

    def before_sample(self, pipe, sample_meta):
        super().before_sample(pipe, sample_meta)
        self.inputs = {}

    def denoise_step(self, step_idx, timestep, ctx):
        self.inputs[step_idx] = ctx.latents.clone()
        return None


def mse(x, y):
    return (x.float() - y.float()).square().mean()


class Observer(Feedback):
    """Teacher values are read only here, after producing the online estimate."""

    def __init__(self, max_delta, reference):
        super().__init__("probe", max_delta)
        self.reference = reference
        self.observed = []
        self.secants = {}

    def record(self, window, b, current, post, fit):
        super().record(window, b, current, post, fit)
        d = window.direction
        energy = d.square().mean()
        target_b, target_c = self.reference[b.index], self.reference[current.index]

        def project(error):
            return (error * d).mean() / energy.clamp_min(1e-12)

        alpha_b = project(target_b.float() - b.x.float())
        delta_c = project(target_c.float() - post.float())
        candidate = fit.apply(post, d)
        # Unconstrained one-direction oracle at c, before casting back to model dtype.
        oracle = post.float() + delta_c * d
        values = [
            energy,
            alpha_b,
            delta_c,
            mse(post, target_c),
            mse(candidate, target_c),
            mse(oracle, target_c),
        ]
        if b.index in self.secants:
            values.append(self.secants[b.index])
        self.observed.append(torch.stack(values))

    def metrics(self):
        rows = super().metrics()
        if rows:
            for row, values in zip(rows, torch.stack(self.observed).cpu().tolist()):
                row.update(
                    zip(
                        (
                            "energy",
                            "oracle_alpha_b",
                            "oracle_delta_c",
                            "mse_before",
                            "mse_after",
                            "mse_oracle",
                            "observed_slope",
                        ),
                        values,
                    )
                )
        return rows


class Probe(Adapter):
    def __init__(self, cfg, reference, check_jacobian):
        super().__init__(cfg)
        self.reference = reference
        self.check_jacobian = check_jacobian

    def before_sample(self, pipe, sample_meta):
        super().before_sample(pipe, sample_meta)
        self.feedback = Observer(self.max_delta, self.reference.inputs)

    def denoise_step(self, step_idx, timestep, ctx):
        if step_idx == 0 and not torch.equal(ctx.latents, self.reference.inputs[0]):
            raise ValueError("Different initial noise. Check seed, sample index and image dimensions.")
        result = super().denoise_step(step_idx, timestep, ctx)
        if (
            self.check_jacobian
            and step_idx in self.schedule
            and self.feedback.pending is not None
            and step_idx < len(ctx.timesteps) - 1
        ):
            # One extra full evaluation at the same sigma, on the corrected input.
            # Never write this velocity or residual into the actual sampler.
            b = self.feedback.last
            d = self.feedback.pending.direction
            t = timestep.expand(b.x.shape[0]).to(b.x.dtype) / 1000
            v = refresh(ctx, (b.x.float() + d).to(b.x.dtype), t, {})
            self.feedback.secants[step_idx] = (
                (v.float() - b.velocity.float()) * d
            ).mean() / d.square().mean().clamp_min(1e-12)
        return result


def summarize(samples):
    rows = [row for sample in samples for row in sample["rows"]]
    active = [row for row in rows if row["accepted"]]

    def reduction(records, before, after):
        total = sum(row[before] for row in records)
        return 1.0 - sum(row[after] for row in records) / total if total else None

    summary = dict(
        windows=len(rows),
        accepted=len(active),
        endpoint_reduction=reduction(rows, "mse_before", "mse_after"),
        oracle_reduction=reduction(rows, "mse_before", "mse_oracle"),
        improved_windows=sum(row["mse_after"] < row["mse_before"] for row in active),
        worse_windows=sum(row["mse_after"] > row["mse_before"] for row in active),
    )
    # Does the proposed coefficient beat alpha=1 in the original direction at b?
    before = sum(row["energy"] * (row["oracle_alpha_b"] - 1) ** 2 for row in rows)
    after = sum(row["energy"] * (row["oracle_alpha_b"] - 1 - row["delta"]) ** 2 for row in rows)
    summary["previous_direction_reduction"] = 1 - after / before if before else None
    if active and "observed_slope" in active[0]:
        summary["slope_mae"] = sum(abs(r["slope"] - r["observed_slope"]) for r in active) / len(active)
        summary["zero_slope_mae"] = sum(abs(r["observed_slope"]) for r in active) / len(active)
    if samples and "apply_mse" in samples[0]:
        summary["final_latent_reduction"] = reduction(samples, "base_mse", "apply_mse")
        summary["images_improved"] = sum(s["apply_mse"] < s["base_mse"] for s in samples)
    return summary


def summarize_comparison(samples, modes):
    """Pool per-image final latent MSE. Per-image values remain in the JSON."""
    base = sum(row["base_mse"] for row in samples)
    summary = {"images": len(samples), "base_mse": base / len(samples)}
    for mode in modes:
        total = sum(row[mode]["mse"] for row in samples)
        summary[mode] = {
            "mse": total / len(samples),
            "final_latent_reduction": 1 - total / base if base else None,
            "images_improved": sum(row[mode]["mse"] < row["base_mse"] for row in samples),
        }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--compare",
        nargs="+",
        choices=ReplayProjection.modes,
        help="Compare these closed-loop methods to one shared 50-step reference and fixed 16-step Base.",
    )
    parser.add_argument("--num-samples", type=int, default=1)
    parser.add_argument("--sample-ids", nargs="+", help="Specific smoketest IDs, overriding --num-samples.")
    parser.add_argument(
        "--check-jacobian", action="store_true", help="One extra full call per eligible window."
    )
    parser.add_argument("--probe-only", action="store_true", help="Skip the extra 16-step closed-loop run.")
    parser.add_argument("--max-delta", type=float, default=0.5)
    parser.add_argument("--data-dir", type=Path, default=Path("benchmarks/data/kontext_bench"))
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.compare:
        if args.probe_only or args.check_jacobian:
            parser.error("--compare is separate from the original Jacobian diagnostic.")
        args.compare = list(dict.fromkeys(args.compare))
    with (args.data_dir / "manifest_smoketest.jsonl").open(encoding="utf8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    if args.sample_ids:
        index = {r["sample_id"]: r for r in rows}
        if not set(args.sample_ids) <= index.keys():
            parser.error("Unknown smoketest sample ID.")
        rows = [index[key] for key in args.sample_ids]
    else:
        if not 1 <= args.num_samples <= len(rows):
            parser.error("Invalid sample count.")
        rows = rows[: args.num_samples]
    for row in rows:
        if not (args.data_dir / row["image_path"]).is_file():
            raise FileNotFoundError(args.data_dir / row["image_path"])

    def config(mode):
        return load_config(
            "configs/methods/slh.yaml",
            {
                "method.params.variant": "fixed_post",
                "method.params.projection_mode": mode,
                "method.params.projection_max_delta": args.max_delta,
            },
        )

    cfg = config("disabled" if args.compare else "probe")
    reference = BaseAdapter(cfg) if args.compare else Reference(cfg)
    probe = Adapter(cfg) if args.compare else Probe(cfg, reference, args.check_jacobian)
    modes = [] if args.probe_only else (args.compare or ["apply"])
    candidates = {mode: Adapter(config(mode)) for mode in modes}
    out = args.out or Path("outputs") / f"projection_{datetime.now():%Y%m%d_%H%M%S}.json"
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    from src.engine.builder import build_base_pipeline
    from src.engine.kontext_runner import KontextEngine

    pipe = build_base_pipeline(cfg)
    samples = []
    for row in rows:

        def run(adapter):
            adapter.setup(pipe, adapter.cfg)
            engine = KontextEngine(pipe=pipe, adapter=adapter, cfg=adapter.cfg)
            return engine.generate(
                image=args.data_dir / row["image_path"],
                prompt=row["instruction"],
                sample_idx=int(row["sample_idx"]),
                output_type="latent",
                enable_profiling=False,
                sample_meta={"sample_id": row["sample_id"]},
            )

        print(f"Running {row['sample_id']} ({row['category']})", flush=True)
        teacher = run(reference)
        base = run(probe)
        metrics = base.method_metrics
        sample = dict(
            sample_id=row["sample_id"],
            category=row["category"],
            seed=base.seed,
            anchors=metrics["refresh_steps"],
            rows=metrics.get("projection", []),
            base_mse=mse(base.image, teacher.image).item(),
        )
        if base.seed != teacher.seed:
            raise ValueError("Seed mismatch.")
        for mode, adapter in candidates.items():
            candidate = run(adapter)
            if candidate.seed != base.seed or candidate.method_metrics["refresh_steps"] != sample["anchors"]:
                raise ValueError("Closed-loop seed or anchors differ.")
            loss = mse(candidate.image, teacher.image).item()
            if args.compare:
                sample[mode] = dict(mse=loss, rows=candidate.method_metrics["projection"])
                print(f"{mode} final latent MSE {loss:.6g} (Base {sample['base_mse']:.6g})", flush=True)
            else:
                sample["apply_mse"] = loss
                sample["apply_rows"] = candidate.method_metrics["projection"]
        samples.append(sample)
        summary = summarize_comparison(samples, args.compare) if args.compare else summarize(samples)
        report = dict(
            compare=args.compare,
            max_delta=args.max_delta,
            check_jacobian=args.check_jacobian,
            samples=samples,
            summary=summary,
        )
        out.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")
        print(json.dumps(summary, indent=2), flush=True)
        print(f"Saved {out}", flush=True)


if __name__ == "__main__":
    main()
