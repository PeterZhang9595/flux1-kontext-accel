"""Estimate thresholds on a held-out cache probe, optionally run paired Kontext smoketests."""

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path
from statistics import mean

from .sea_risk import MODES, Risk

BASE = Path("experiments/20261207_011912__baseline__50steps__kontext_bench__smoketest")


def increments(rows, risk):
    """Freeze masks and gain updates on logged anchors. Never read a skip error."""
    forced = 2  # first and terminal
    changes = []
    previous = 0.0
    for row in rows:
        if row["terminal"]:
            break
        d, mass = row["distance"], row["edit_mass"]
        # Raw SEA can change its threshold from step 2. Calibrated modes
        # keep the logged cold start until their first measured gain.
        score = d["full"] if risk is None else risk.score(d, mass)
        if score is None:
            forced += int(row["refresh"])
        else:
            change = score - previous
            if not math.isfinite(change) or change < -1e-8:
                raise ValueError("Invalid cumulative risk in probe.")
            changes.append(max(0.0, change))
            previous = score
        if row["refresh"]:
            if risk is not None:
                risk.observe(d, row["error"], mass)
            previous = 0.0
    return forced, changes


def estimate(samples, mode, ema, loss_ema, min_mass, target_nfe=None):
    # Approximate the new clock with additive increments on the old trajectory.
    # A real new refresh changes the mask, state and gains, so always report actual NFE.
    traces = [
        increments(s["rows"], None if mode == "raw" else Risk(mode, ema, loss_ema, min_mass)) for s in samples
    ]
    target = sum(len(s["anchors"]) for s in samples) if target_nfe is None else target_nfe * len(samples)

    def count(threshold):
        total = 0
        for forced, changes in traces:
            total += forced
            acc = 0.0
            for change in changes:
                acc += change
                if acc >= threshold:
                    total += 1
                    acc = 0.0
        return total

    low, high = 0.0, 1.0 + max(sum(v) for _, v in traces)
    if not count(high) < target <= count(0):
        raise ValueError(f"Requested proxy NFE out of range for {mode}.")

    # Find both edges of the plateau for the closest attainable count.
    def boundary(n):
        l, h = low, high
        for _ in range(48):
            mid = (l + h) / 2
            if count(mid) > n:
                l = mid
            else:
                h = mid
        return l, h

    closest = min((count(t) for t in boundary(target)), key=lambda n: abs(n - target))
    threshold = (boundary(closest)[1] + boundary(closest - 1)[0]) / 2
    if threshold <= 1e-10 or count(threshold) != closest:
        raise ValueError("No stable positive threshold on the supplied probe.")
    return threshold, closest / len(samples)


def plan(data, mode, target=None, offset=0.0):
    samples = data["samples"]
    params = dict(variant="seacache", sea_mode=mode, threshold=data["threshold"], power_exp=data["power_exp"])
    if mode == "raw" and target is None:
        return params, mean(len(s["anchors"]) for s in samples)
    threshold, approx = estimate(
        samples, mode, data["ema"], 0.5, data["min_mass"], None if target is None else target + offset
    )
    if mode == "raw":
        params["threshold"] = threshold
    else:
        params.update(
            sea_ema=data["ema"], sea_loss_ema=0.5, sea_min_mass=data["min_mass"], sea_risk_threshold=threshold
        )
    return params, approx


def run(mode, params, baseline, reference, target=None):
    tag = f"sea_{mode}_v1" if target is None else f"sea_{mode}_nfe{target}"
    pattern = f"*__slh__{tag}__kontext_bench__smoketest"
    root = Path("experiments")
    before = set(root.glob(pattern))
    cmd = [
        sys.executable,
        "scripts/run_smoketest_infer.py",
        "--config",
        "configs/methods/slh.yaml",
        "--dataset",
        "kontext_bench",
        "--tag",
        tag,
    ]
    for key, value in params.items():
        cmd.extend(["--set", f"method.params.{key}={value}"])
    subprocess.run(cmd, check=True)
    (folder,) = set(root.glob(pattern)) - before
    subprocess.run(
        [
            sys.executable,
            "scripts/run_smoketest_eval.py",
            "--exp-dir",
            str(folder),
            "--baseline-dir",
            str(baseline),
        ],
        check=True,
    )

    def read(name):
        lines = (folder / name).read_text(encoding="utf8").splitlines()
        return {r["sample_id"]: r for r in map(json.loads, lines)}

    perf = read("per_sample_perf.jsonl")
    quality = read("per_sample_metrics.jsonl")
    if set(perf) != set(reference) or any(
        (row["seed"], row["height"], row["width"], row["num_inference_steps"])
        != (reference[k]["seed"], reference[k]["height"], reference[k]["width"], 50)
        for k, row in perf.items()
    ):
        raise ValueError("Smoketest and reference have different samples, seeds, resolution or steps.")
    anchors = {k: r["method_metrics"]["refresh_steps"] for k, r in perf.items()}
    if any(r["method_metrics"]["smoothed_steps"] for r in perf.values()):
        raise ValueError("Unexpected smoothing in a SeaCache run.")
    return dict(
        mode=mode,
        target=target,
        nfe=mean(map(len, anchors.values())),
        denoise_ms=mean(r["timings_ms"]["denoise_ms"] for r in perf.values()),
        total_ms=mean(r["timings_ms"]["total_ms"] for r in perf.values()),
        bg_local=sum(r["method_metrics"].get("sea_local_bg_steps", 0) for r in perf.values()),
        anchors=anchors,
        lpips={k: quality[k]["lpips"] for k in perf},
        psnr=mean(quality[k]["psnr"] for k in perf),
        ssim=mean(quality[k]["ssim"] for k in perf),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("trace", type=Path)
    p.add_argument("--modes", choices=MODES, nargs="+", default=MODES)
    p.add_argument("--targets", type=int, nargs="+", help="Target mean full forwards, e.g. 15 14.")
    p.add_argument(
        "--proxy-offset",
        action="append",
        default=[],
        metavar="MODE=NFE",
        help="Add prior proxy minus measured NFE to this mode's calibration target.",
    )
    p.add_argument("--baseline-dir", type=Path, default=BASE)
    p.add_argument("--run", action="store_true", help="Also launch inference and evaluation.")
    args = p.parse_args()
    offsets = {}
    for item in args.proxy_offset:
        mode, _, value = item.partition("=")
        try:
            offset = float(value)
        except ValueError:
            p.error("Expected --proxy-offset MODE=NFE, e.g. hybrid=0.8.")
        if not args.targets or mode not in args.modes or not math.isfinite(offset):
            p.error("Offsets require --targets, an enabled mode and a finite value.")
        offsets[mode] = offset
    if args.targets and any(not 2 < t <= 50 for t in args.targets):
        p.error("Target NFE must be between 3 and 50.")
    data = json.loads(args.trace.read_text(encoding="utf8"))
    if (
        data.get("format") != "slh_sea_probe_v1"
        or data["trajectory"] != "cache"
        or data["steps"] != 50
        or not data["samples"]
    ):
        p.error("Expected a nonempty 50-step cache probe.")
    if args.run and not (args.baseline_dir / "records.jsonl").is_file():
        p.error("Supply --baseline-dir for the 50-step Kontext smoketest.")
    samples = data["samples"]
    if args.run:
        records = (args.baseline_dir / "records.jsonl").read_text(encoding="utf8").splitlines()
        ref = {r["sample_id"]: r for r in map(json.loads, records)}
        if (
            len(ref) != 10
            or any(r["num_inference_steps"] != 50 for r in ref.values())
            or any(s["sample_id"] in ref for s in samples)
        ):
            p.error("Expected 10 disjoint 50-step reference samples.")
    plans = {}
    for target in dict.fromkeys(args.targets or [None]):
        for mode in dict.fromkeys(args.modes):
            params, approx = plan(data, mode, target, offsets.get(mode, 0.0))
            plans[target, mode] = params
            print(
                f"{mode} target={target or 'original'}: proxy NFE={approx:.2f}, params={params}", flush=True
            )
    if not args.run:
        return
    results = []
    for (target, mode), params in plans.items():
        r = run(mode, params, args.baseline_dir, ref, target)
        results.append(r)
        print(f"Completed {mode} target={target or 'original'} actual NFE={r['nfe']:.2f}", flush=True)
    print("mode         target   NFE  denoise_ms   total_ms   PSNR    SSIM    LPIPS  local_bg_decisions")
    for r in results:
        print(
            f"{r['mode']:<12} {r['target'] or '-':>6} {r['nfe']:5.2f} {r['denoise_ms']:11.1f} "
            f"{r['total_ms']:10.1f} {r['psnr']:6.2f} "
            f"{r['ssim']:7.4f} {mean(r['lpips'].values()):8.5f} {r['bg_local']:5d}"
        )
    for a, b in zip(results, results[1:]):
        if a["target"] != b["target"]:
            continue
        ids = a["anchors"]
        changed = sum(ids[k] != b["anchors"][k] for k in ids)
        wins = sum(b["lpips"][k] < a["lpips"][k] for k in ids)
        print(
            f"target={a['target'] or 'original'} {b['mode']} vs {a['mode']}: "
            f"delta NFE={b['nfe'] - a['nfe']:+.2f}, total time={b['total_ms']/a['total_ms'] - 1:+.2%}, "
            f"changed schedules {changed}/{len(ids)}, LPIPS wins {wins}/{len(ids)}"
        )


if __name__ == "__main__":
    main()
