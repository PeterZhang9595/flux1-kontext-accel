"""Trace the unchanged Blend policy on selected samples from a saved smoketest."""

import argparse
import json
import math
from datetime import datetime
from pathlib import Path

from .adapter import Adapter
from .sea_risk import Risk


class TraceBlend(Adapter):
    def before_sample(self, pipe, sample_meta):
        super().before_sample(pipe, sample_meta)
        self.rows = []

    def denoise_step(self, step_idx, timestep, ctx):
        step = step_idx + 1
        left = self.refresh_steps[-1] if self.refresh_steps else None
        result = super().denoise_step(step_idx, timestep, ctx)
        refresh = self.refresh_steps[-1] == step
        row = dict(step=step, anchor=left, refresh=refresh, phase="forced")
        self.rows.append(row)
        if step in (1, len(ctx.timesteps)):
            return result

        # refreshed() queues the observation for the next decide(). At this point
        # distance, mass and gains still describe the decision just taken.
        c = self.controller
        risk = c.risk
        score = risk.score(c.distance, c.mass)
        prediction = Risk.score(risk, c.distance, c.mass)
        a = c.distance["full"] / risk.raw_scale
        b = None if prediction is None else prediction / risk.hybrid_scale
        cold = score is None
        row.update(
            phase="cold" if cold else "blend",
            sea=a,
            hybrid=b,
            blend=score,
            max_score=None if cold else max(a, b),
            distance=c.distance.copy(),
            gains=risk.gains.copy(),
            edit_mass=c.mass,
            split=risk.split(c.mass),
            local_bg=risk.local_bg,
        )
        return result


def show(sample, gammas):
    rows = sample["rows"]
    print(f"\n{sample['sample_id']}   anchors={sample['anchors']}   match={sample['match']}")
    if not sample["match"]:
        print(f"WARNING: original anchors={sample['original_anchors']}. Treat this as a different run.")

    def fmt(value):
        return f"{value:7.4f}" if value is not None else "      -"

    print("* = skipped with max(SEA,Hybrid) >= 1.2. Gains are full/edit/bg before this decision.")
    print("step left action     SEA  Hybrid   Blend     max   gainG   gainE   gainB  region")
    for r in rows:
        action = "FULL" if r["refresh"] else "skip"
        prefix = f"{r['step']:4} {r['anchor'] or '-':>4} {action:>5}"
        if r["phase"] == "forced":
            print(prefix, "(forced)")
            continue
        scores = " ".join(fmt(r[k]) for k in ("sea", "hybrid", "blend", "max_score"))
        gains = " ".join(fmt(r["gains"].get(k)) for k in ("full", "edit", "bg"))
        region = "global" if not r["split"] else ("local-bg" if r["local_bg"] else "shared-bg")
        if r["phase"] == "cold":
            region = "cold (raw threshold)"
        mark = " *" if not r["refresh"] and r["max_score"] is not None and r["max_score"] >= 1.2 else ""
        print(f"{prefix} {scores} {gains}  {region}{mark}")

    skips = [r for r in rows if not r["refresh"] and r["phase"] == "blend"]
    print(
        "Peak on Blend skips: SEA={:.5f} Hybrid={:.5f}".format(
            max((r["sea"] for r in skips), default=0), max((r["hybrid"] for r in skips), default=0)
        )
    )
    print(
        "First crossing per original interval (trigger -> original refresh). Only the first change is exact."
    )
    for gamma in gammas:
        hits = {}
        for r in skips:
            if r["max_score"] >= gamma:
                hits.setdefault(r["anchor"], r)
        changes = []
        for r in hits.values():
            end = next(t for t in sample["anchors"] if t > r["step"])
            side = "SEA" if r["sea"] >= r["hybrid"] else "Hybrid"
            changes.append(f"{r['step']}->{end} {side}={r['max_score']:.4f}")
        print(f"gamma={gamma:g}: " + (", ".join(changes) or "no change"))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--exp-dir", type=Path, help="Default: latest completed 15-NFE Blend beta=0.5 run")
    p.add_argument("--sample-ids", nargs="+", default=["kb_0073_03", "kb_0093_03"])
    p.add_argument(
        "--gammas", type=float, nargs="+", default=[1.0, 1.05, 1.1, 1.15, 1.2, 1.25, 1.3, 1.4, 1.5]
    )
    p.add_argument("--trace", type=Path, help="Print a saved trace with new cutoffs, no model needed")
    args = p.parse_args()
    if not all(math.isfinite(g) and g > 0 for g in args.gammas):
        p.error("Expected positive finite cutoffs.")
    if args.trace:
        data = json.loads(args.trace.read_text(encoding="utf8"))
        for sample in data["samples"]:
            show(sample, args.gammas)
        return

    from src.config import load_config
    from src.engine.builder import build_base_pipeline
    from src.engine.kontext_runner import KontextEngine

    folder = args.exp_dir
    if folder is None:
        pattern = "*__slh__sea_blend_nfe15_b0p5__kontext_bench__smoketest"
        folder = max(
            (d for d in Path("experiments").glob(pattern) if (d / "metrics.json").is_file()), default=None
        )
        if folder is None:
            p.error("Cannot find the previous Blend run. Supply --exp-dir.")
    cfg = load_config(folder / "config_resolved.yaml")
    params = cfg["method"]["params"]
    if (
        params.get("variant") != "seacache"
        or params.get("sea_mode") != "blend"
        or not 0 < params["sea_beta"] < 1
        or params["sea_risk_threshold"] != 1
    ):
        p.error("Expected normalized Blend with 0 < beta < 1.")

    def read(name):
        lines = (folder / name).read_text(encoding="utf8").splitlines()
        return {r["sample_id"]: r for r in map(json.loads, lines)}

    records, perf = read("records.jsonl"), read("per_sample_perf.jsonl")
    for sid in args.sample_ids:
        if sid not in records or sid not in perf or records[sid]["seed"] != perf[sid]["seed"]:
            p.error(f"Missing sample or inconsistent seed for {sid}.")
        if not Path(records[sid]["source_image_path"]).is_file():
            p.error(f"Missing original image: {records[sid]['source_image_path']}")
    out = Path("outputs") / f"blend_trace_{datetime.now():%Y%m%d_%H%M%S_%f}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    data = dict(experiment=folder.name, params=params, samples=[])
    print(
        f"{folder}  beta={params['sea_beta']}  raw_scale={params['sea_raw_scale']}  "
        f"hybrid_scale={params['sea_hybrid_scale']}  cold_threshold={params['threshold']}",
        flush=True,
    )
    adapter = TraceBlend(cfg)
    pipe = build_base_pipeline(cfg)
    adapter.setup(pipe, cfg)
    engine = KontextEngine(pipe, adapter, cfg)
    for sid in dict.fromkeys(args.sample_ids):
        rec = records[sid]
        result = engine.generate(
            image=rec["source_image_path"],
            prompt=rec["prompt"],
            sample_idx=rec["sample_idx"],
            seed=rec["seed"],
            sample_meta={"sample_id": sid},
            output_type="latent",
            enable_profiling=False,
        )
        if (result.seed, result.height, result.width) != (rec["seed"], rec["height"], rec["width"]):
            raise ValueError(f"Seed or resolution mismatch for {sid}.")
        anchors = result.method_metrics["refresh_steps"]
        old = perf[sid]["method_metrics"]["refresh_steps"]
        sample = dict(
            sample_id=sid,
            seed=result.seed,
            anchors=anchors,
            original_anchors=old,
            match=anchors == old,
            rows=adapter.rows,
        )
        data["samples"].append(sample)
        out.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf8")
        show(sample, args.gammas)
        print(f"Saved {out}", flush=True)


if __name__ == "__main__":
    main()
