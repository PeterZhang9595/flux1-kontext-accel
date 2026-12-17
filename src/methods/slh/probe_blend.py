"""Trace the unchanged Blend policy on selected samples from a saved smoketest."""

import argparse
import json
import math
from collections import Counter
from datetime import datetime
from pathlib import Path

from .adapter import Adapter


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
        scale = c.trend[step] if c.trend is not None else 1.0
        score = risk.score(c.distance, c.mass, scale, hybrid_distance=c.weighted_distance)
        a, b = risk.components(c.distance, c.mass, scale, hybrid_distance=c.weighted_distance)
        cold = score is None
        feedback = c.budget_feedback
        if feedback is not None:
            row.update(
                budget_delta=feedback.previous_balance,
                cutoff=None if cold else feedback.cutoff,
                virtual_refresh=feedback.virtual_steps[-1] == step,
            )
        mean = None if a is None or b is None else (1 - risk.beta) * a + risk.beta * b
        row.update(
            phase="cold" if cold else "blend",
            sea=a,
            hybrid=b,
            mean=mean,
            blend=score,
            max_score=None if cold else max(a, b),
            distance=c.distance.copy(),
            weighted_distance=None if c.weighted_distance is None else c.weighted_distance.copy(),
            gains=risk.gains.copy(),
            edit_mass=c.mass,
            split=risk.split(c.mass),
            local_bg=risk.local_bg,
        )
        return result


def trigger_label(row, beta, cap):
    if row["phase"] == "forced":
        return "forced"
    if row["phase"] == "cold":
        return "cold"
    if not row["refresh"]:
        return "-"
    a, b = row.get("sea"), row.get("hybrid")
    if a is None or b is None or not (math.isfinite(a) and math.isfinite(b)):
        return "nonfinite"
    if a > b:
        blend_label = "blend:SEA"
    elif b > a:
        blend_label = "blend:Hybrid"
    else:
        blend_label = "blend:tie"
    terms = [((1 - beta) * a + beta * b, blend_label)]
    if cap is not None:
        terms.extend([(a / cap, "cap:SEA"), (b / cap, "cap:Hybrid")])
    if not any(value >= row.get("cutoff", 1.0) - 1e-12 for value, _ in terms):
        return "?"
    primary = max(terms, key=lambda item: item[0])[1]
    return primary


def side_of(label):
    if label in ("cap:SEA", "blend:SEA"):
        return "SEA"
    if label in ("cap:Hybrid", "blend:Hybrid"):
        return "Hybrid"
    return "other"


def load_reference_anchors(folder):
    if folder is None:
        return {}
    path = folder / "per_sample_perf.jsonl"
    if not path.is_file():
        raise FileNotFoundError(f"Missing reference perf file: {path}")
    return {
        row["sample_id"]: row["method_metrics"]["refresh_steps"]
        for row in map(json.loads, path.read_text(encoding="utf8").splitlines())
        if row
    }


def show(sample, gammas, beta=0.5, cap=None):
    rows = sample["rows"]
    reference = sample.get("reference_anchors")
    reference_set = set(reference) if reference else None
    print(f"\n{sample['sample_id']}   anchors={sample['anchors']}   match={sample['match']}")
    if not sample["match"]:
        print(f"WARNING: original anchors={sample['original_anchors']}. Treat this as a different run.")

    def fmt(value):
        return f"{value:7.4f}" if value is not None else "      -"

    print("* = skipped with max(SEA,Hybrid) >= 1.2. Gains are full/edit/bg before this decision.")
    print("step left action     SEA  Hybrid    Mean   Score     max   gainG   gainE   gainB  region  trigger")
    for r in rows:
        action = "FULL" if r["refresh"] else "skip"
        prefix = f"{r['step']:4} {r['anchor'] or '-':>4} {action:>5}"
        if r["phase"] == "forced":
            print(prefix, "(forced)")
            continue
        mean = r.get("mean")
        if mean is None and r.get("sea") is not None and r.get("hybrid") is not None:
            mean = (1 - beta) * r["sea"] + beta * r["hybrid"]
        scores = " ".join(
            fmt(value) for value in (r.get("sea"), r.get("hybrid"), mean, r.get("blend"), r.get("max_score"))
        )
        gains = " ".join(fmt(r["gains"].get(k)) for k in ("full", "edit", "bg"))
        region = "global" if not r["split"] else ("local-bg" if r["local_bg"] else "shared-bg")
        if r["phase"] == "cold":
            region = "cold (raw threshold)"
        mark = " *" if not r["refresh"] and r["max_score"] is not None and r["max_score"] >= 1.2 else ""
        extra = (
            " extra"
            if reference_set is not None
            and r["refresh"]
            and r["phase"] != "forced"
            and r["step"] not in reference_set
            else ""
        )
        label = trigger_label(r, beta, cap)
        if r.get("cutoff") is not None:
            extra += f" C={r['budget_delta']:+d} cutoff={r['cutoff']:.3f} virtual={int(r['virtual_refresh'])}"
        print(f"{prefix} {scores} {gains}  {region}  {label}{extra}{mark}")

    def summarize(candidates, title):
        if not candidates:
            print(f"{title}: none")
            return
        counts = Counter(trigger_label(r, beta, cap) for r in candidates)
        sides = Counter(side_of(label) for label in counts.elements())
        detail = ", ".join(f"{label}={count}" for label, count in sorted(counts.items()))
        print(f"{title}: {detail}; by side: SEA={sides['SEA']}, Hybrid={sides['Hybrid']}, other={sides['other']}")

    summarize(
        [r for r in rows if r["refresh"] and r["phase"] != "forced"],
        "Refresh triggers in this run (primary term)",
    )
    if reference_set is not None:
        steps = {r["step"] for r in rows if r["refresh"]}
        extras = sorted(steps - reference_set)
        removed = sorted(reference_set - steps)
        print(
            f"Reference schedule: {len(reference_set)} refreshes; "
            f"extra {len(extras)} {extras}; removed {len(removed)} {removed}"
        )
        summarize([r for r in rows if r["step"] in extras], "Extra refresh triggers")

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
    p.add_argument(
        "--reference-exp-dir",
        type=Path,
        help="Mark extra refresh steps and trigger sources against this experiment's refresh_steps.",
    )
    p.add_argument("--trace", type=Path, help="Print a saved trace with new cutoffs, no model needed")
    args = p.parse_args()
    if not all(math.isfinite(g) and g > 0 for g in args.gammas):
        p.error("Expected positive finite cutoffs.")
    try:
        reference = load_reference_anchors(args.reference_exp_dir)
    except (OSError, KeyError, TypeError, json.JSONDecodeError) as exc:
        p.error(f"Cannot load reference schedules: {exc}")
    if args.trace:
        data = json.loads(args.trace.read_text(encoding="utf8"))
        params = data.get("params", {})
        beta = float(params.get("sea_beta", 0.5))
        cap = params.get("sea_cap_gamma")
        for sample in data["samples"]:
            if args.reference_exp_dir is not None:
                if sample["sample_id"] not in reference:
                    p.error(f"Reference run has no anchor schedule for {sample['sample_id']}.")
                sample["reference_anchors"] = reference[sample["sample_id"]]
            show(sample, args.gammas, beta, cap)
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
    # Keep the recorded scheduling parameters but use the current SLH memory policy.
    offload = load_config("configs/methods/slh.yaml")["model"]["offload_mode"]
    if cfg["model"].get("offload_mode", "none") != offload:
        print(f"Replaying historical settings with model.offload_mode={offload}")
    cfg["model"]["offload_mode"] = offload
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
        if args.reference_exp_dir is not None and sid not in reference:
            p.error(f"Reference run has no anchor schedule for {sid}.")
        if not Path(records[sid]["source_image_path"]).is_file():
            p.error(f"Missing original image: {records[sid]['source_image_path']}")
    out = Path("outputs") / f"blend_trace_{datetime.now():%Y%m%d_%H%M%S_%f}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    data = dict(experiment=folder.name, params=params, samples=[])
    print(
        f"{folder}  beta={params['sea_beta']}  raw_scale={params['sea_raw_scale']}  "
        f"hybrid_scale={params['sea_hybrid_scale']}  cap={params.get('sea_cap_gamma')}  "
        f"cold_threshold={params['threshold']}",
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
        if args.reference_exp_dir is not None:
            sample["reference_anchors"] = reference[sid]
        data["samples"].append(sample)
        out.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf8")
        show(sample, args.gammas, float(params["sea_beta"]), params.get("sea_cap_gamma"))
        print(f"Saved {out}", flush=True)


if __name__ == "__main__":
    main()
