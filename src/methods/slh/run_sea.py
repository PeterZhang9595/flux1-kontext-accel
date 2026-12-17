"""Estimate thresholds on a held-out cache probe, optionally run paired Kontext smoketests."""

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path
from statistics import mean

from src.config import load_config
from .sea_risk import DEFAULT_MODES, MODES, BlendedRisk, Risk, trend_distance

BASE = Path("experiments/20261207_011912__baseline__50steps__kontext_bench__smoketest")


def _clock(rows, risk, trend=None, prefix=1):
    """Freeze masks and gain updates on logged anchors. Never read a skip error."""
    forced = 2  # first and terminal
    changes = []
    previous = previous_raw = 0.0
    for row in rows:
        if row["terminal"]:
            break
        raw_d, mass = row["distance"], row["edit_mass"]
        d = row.get("weighted_distance", raw_d)
        # Raw SEA can change its threshold from step 2. Calibrated modes
        # keep the logged cold start until their first measured gain.
        raw = 0.0
        if "weighted_distance" in row and trend is not None:
            raise ValueError("Cannot apply endpoint Trend to an already weighted trace.")
        if "weighted_distance" in row and isinstance(risk, BlendedRisk):
            score = risk.score(raw_d, mass, hybrid_distance=d)
        elif trend is not None and isinstance(risk, BlendedRisk):
            # The unscaled SEA contribution must survive changes in g(t).
            raw, score = risk.components(d, mass)
            raw *= 1 - risk.beta
            if score is not None:
                score *= risk.beta
        else:
            score = raw_d["full"] if risk is None else risk.score(d, mass)
        if row["step"] <= prefix:
            # Spend this forward unconditionally. Keep learning on logged anchors
            # and subtract any pre-prefix distance if the probe skipped this step.
            forced += 1
            previous = 0.0 if score is None else score
        elif score is None:
            forced += int(row["refresh"])
        else:
            change = score - previous
            raw_change = raw - previous_raw
            if any(not math.isfinite(v) or v < -1e-8 for v in (change, raw_change)):
                raise ValueError("Invalid cumulative risk in probe.")
            # Only the underlying distance is additive. The current trend can
            # decrease, so apply it to the entire running sum at decision time.
            scale = trend[row["step"]] if trend is not None else 1.0
            changes.append((max(0.0, raw_change), max(0.0, change), scale))
            previous = score
        previous_raw = raw
        if row["refresh"]:
            if risk is not None:
                risk.observe(trend_distance(d, trend, row["step"]), row["error"], mass)
            previous = previous_raw = 0.0
    return forced, changes


def increments(rows, risk):
    forced, changes = _clock(rows, risk)
    return forced, [raw + delta for raw, delta, _ in changes]


def estimate(samples, mode, ema, loss_ema, min_mass, target_nfe=None, *, blend=None, trend=None, prefix=1):
    # Approximate the new clock with additive increments on the old trajectory.
    # A real new refresh changes the mask, state and gains, so always report actual NFE.
    def new_risk():
        if mode == "raw":
            return None
        if mode == "blend":
            return BlendedRisk(ema, loss_ema, min_mass, *blend)
        return Risk(mode, ema, loss_ema, min_mass)

    traces = [_clock(s["rows"], new_risk(), trend, prefix) for s in samples]
    target = sum(len(s["anchors"]) for s in samples) if target_nfe is None else target_nfe * len(samples)

    def count(threshold):
        total = 0
        for forced, changes in traces:
            total += forced
            raw_acc = acc = 0.0
            for raw_change, change, scale in changes:
                raw_acc += raw_change
                acc += change
                if raw_acc + acc * scale >= threshold:
                    total += 1
                    raw_acc = acc = 0.0
        return total

    low, high = 0.0, 1.0 + max(
        sum(raw for raw, _, _ in v)
        + sum(delta for _, delta, _ in v) * max((scale for _, _, scale in v), default=1.0)
        for _, v in traces
    )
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


def plan(data, mode, target=None, offset=0.0, beta=0.5, cap=None, budget_eta=0.0, *, trend=None):
    samples = data["samples"]
    if trend is not None and (mode != "blend" or not 0 < beta < 1 or cap is not None or budget_eta):
        raise ValueError("Trend Blend requires 0 < beta < 1 without cap or budget feedback.")
    if budget_eta and (not 0 < budget_eta < 0.5 or mode != "blend" or not 0 < beta < 1 or cap is not None):
        raise ValueError("Budget feedback requires uncapped Blend, 0 < beta < 1 and 0 < eta < 0.5.")
    if cap is not None and (not math.isfinite(cap) or cap < 1):
        raise ValueError("Cap gamma must be finite and at least 1.")
    if cap is not None and (mode != "blend" or beta in (0, 1)):
        raise ValueError("A cap requires blend with 0 < beta < 1.")
    # Use the original implementations at the endpoints, including raw SEA's cost.
    if mode == "blend" and beta in (0, 1):
        mode = "raw" if beta == 0 else "hybrid"
    params = dict(variant="seacache", sea_mode=mode, threshold=data["threshold"], power_exp=data["power_exp"])
    if mode == "raw" and target is None:
        return params, mean(len(s["anchors"]) for s in samples)
    budget = None if target is None else target + offset
    settings = (data["ema"], 0.5, data["min_mass"], budget)
    blend = None
    if mode == "blend":
        raw_scale, _ = estimate(samples, "raw", *settings)
        hybrid_scale, _ = estimate(samples, "hybrid", *settings, trend=trend)
        blend = (beta, raw_scale, hybrid_scale)
    threshold, approx = estimate(samples, mode, *settings, blend=blend, trend=trend)
    if trend is not None:
        params.update(sea_gain_trend=trend, budget_steps=target)
    if blend is not None:
        # Matching each clock separately does not guarantee a matching blended count.
        # Absorb the joint cutoff into both scales, preserving their relative weight.
        params.update(
            sea_beta=beta, sea_raw_scale=raw_scale * threshold, sea_hybrid_scale=hybrid_scale * threshold
        )
        threshold = 1.0
    if mode == "raw":
        params["threshold"] = threshold
    else:
        params.update(
            sea_ema=data["ema"], sea_loss_ema=0.5, sea_min_mass=data["min_mass"], sea_risk_threshold=threshold
        )
    # The cap is layered on frozen Blend calibration. Proxy fitting stays
    # uncapped, so both scales reproduce the previous round's values.
    if cap is not None:
        params["sea_cap_gamma"] = cap
    if budget_eta:
        # Standalone raw SEA uses its own cutoff, before Blend's joint rescaling.
        # Any proxy offset applies to the actual Blend only.
        if target is None:
            virtual_threshold = data["threshold"]
        elif offset:
            virtual_threshold, _ = estimate(samples, "raw", data["ema"], 0.5, data["min_mass"], target)
        else:
            virtual_threshold = raw_scale
        params.update(sea_budget_eta=budget_eta, sea_virtual_threshold=virtual_threshold)
    return params, approx


def integral_plans(data, modes, targets, beta, prefix=1):
    """Refit the per-increment curve and calibrate raw, Hybrid and joint thresholds."""
    from .tune_sea import calibrate_integral

    weighted, weights = calibrate_integral(data)
    for target in dict.fromkeys(targets):
        for mode in dict.fromkeys(modes):
            params, approx = plan(weighted, mode, target, beta=beta)
            # Hold the original calibration fixed to isolate the effect of the prefix.
            params.update(sea_step_weights=weights, budget_steps=target, sea_prefix=prefix)
            yield f"{mode}_integral", target, params, approx


def gain_plans(data, report, target=15, prefix=1, blend_beta=None):
    """Run either the gain ablation or a single SEA + Hybrid Trend mixture."""
    ids = {s["sample_id"] for s in data["samples"]}
    results = report["results"]
    for key in ("fixed", "trend+fixed"):
        if set(results[key]["folds"]) != ids or results[key]["refit_rates"] != [1.0]:
            raise ValueError("Expected the same held-out images and alpha=1 for fixed and trend+fixed.")
    steps = data["steps"]
    curve = {int(k): float(v) for k, v in report["refit_trend"].items()}
    if set(curve) != set(range(2, steps)) or not all(math.isfinite(g) and g > 0 for g in curve.values()):
        raise ValueError("Expected a positive trend for every non-forced step.")
    trend = [curve.get(t, 1.0) for t in range(steps + 1)]
    if blend_beta is not None:
        if prefix != 1:
            raise ValueError("Trend Blend uses no forced prefix.")
        params, approx = plan(dict(data, ema=1.0), "blend", target, beta=blend_beta, trend=trend)
        yield "blend_trend", target, params, approx
        return
    raw, raw_nfe = plan(data, "raw")
    yield "raw_gain", None, raw, raw_nfe
    for name, profile in (("hybrid_fixed", None), ("hybrid_trend", trend)):
        threshold, approx = estimate(
            data["samples"], "hybrid", 1.0, 0.5, data["min_mass"], target, trend=profile, prefix=prefix
        )
        params = dict(
            raw,
            sea_mode="hybrid",
            sea_prefix=prefix,
            budget_steps=target,
            sea_ema=1.0,
            sea_loss_ema=0.5,
            sea_min_mass=data["min_mass"],
            sea_risk_threshold=threshold,
        )
        if profile is not None:
            params["sea_gain_trend"] = profile
        yield (f"{name}_p{prefix}" if prefix > 1 else name), target, params, approx


def run(mode, params, baseline, reference, target=None, *, offload_mode=None, stdout=None):
    tag = f"sea_{mode}_v1" if target is None else f"sea_{mode}_nfe{target}"
    if mode in ("blend", "blend_trend", "blend_integral"):
        beta = params.get("sea_beta", float(params["sea_mode"] == "hybrid"))
        tag += "_b" + str(beta).replace(".", "p")
        cap = params.get("sea_cap_gamma")
        if cap is not None:
            tag += "_cap" + str(cap).replace(".", "p")
        if params.get("sea_budget_eta"):
            tag += "_eta" + str(params["sea_budget_eta"]).replace(".", "p")
    if mode in ("hybrid_integral", "blend_integral") and params.get("sea_prefix", 1) > 1:
        tag += f"_p{params['sea_prefix']}"
    if offload_mode is not None:
        tag += f"_{offload_mode}"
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
    if offload_mode is not None:
        cmd.extend(["--set", f"model.offload_mode={offload_mode}"])
    for key, value in params.items():
        cmd.extend(["--set", f"method.params.{key}={value}"])
    subprocess.run(cmd, check=True, stdout=stdout)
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
        stdout=stdout,
    )

    return read_result(
        folder,
        mode,
        target,
        baseline,
        reference,
        params["sea_mode"],
        params.get("sea_cap_gamma"),
        params.get("sea_budget_eta", 0.0),
        params.get("sea_prefix", 1),
    )


def read_result(
    folder, mode, target, baseline, reference, expected_mode, expected_cap=None, expected_eta=0.0,
    expected_prefix=1,
):
    snapshot = folder / "config_resolved.yaml"
    offload = load_config(snapshot)["model"].get("offload_mode", "none") if snapshot.is_file() else None
    summary = json.loads((folder / "metrics.json").read_text(encoding="utf8"))
    if summary.get("baseline_exp_id") != baseline.name:
        raise ValueError(f"{folder} was evaluated against a different baseline.")

    def read(name):
        lines = (folder / name).read_text(encoding="utf8").splitlines()
        return {r["sample_id"]: r for r in map(json.loads, lines)}

    perf = read("per_sample_perf.jsonl")
    quality = read("per_sample_metrics.jsonl")
    if (
        set(perf) != set(reference)
        or set(quality) != set(reference)
        or any(
            (row["seed"], row["height"], row["width"], row["num_inference_steps"])
            != (reference[k]["seed"], reference[k]["height"], reference[k]["width"], 50)
            for k, row in perf.items()
        )
    ):
        raise ValueError("Smoketest and reference have different samples, seeds, resolution or steps.")
    anchors = {k: r["method_metrics"]["refresh_steps"] for k, r in perf.items()}
    for row in perf.values():
        metrics = row["method_metrics"]
        if mode in ("blend_integral", "hybrid_integral") and (
            not metrics.get("sea_integral_enabled") or metrics.get("sea_trend_enabled")
            or metrics.get("sea_ema") != 1.0
        ):
            raise ValueError(f"Expected per-step weighting with alpha=1 in {folder}.")
        if expected_prefix > 1 and (
            metrics.get("prefix_used") != expected_prefix
            or metrics["refresh_steps"][:expected_prefix] != list(range(1, expected_prefix + 1))
        ):
            raise ValueError(f"Missing forced prefix of {expected_prefix} in {folder}.")
        if (
            metrics["smoothed_steps"]
            or metrics["variant"] != "seacache"
            or metrics["sea_mode"] != expected_mode
        ):
            raise ValueError(f"Expected {expected_mode} without smoothing in {folder}.")
        if metrics.get("sea_cap_gamma") != expected_cap:
            raise ValueError(f"Expected Blend cap {expected_cap} in {folder}.")
        if metrics.get("sea_budget_eta", 0.0) != expected_eta:
            raise ValueError(f"Expected budget eta {expected_eta} in {folder}.")
    if expected_eta:
        print("Budget feedback on the current trajectory (one-based steps vs fixed cutoff)")
        counts = []
        for sid, row in perf.items():
            m = row["method_metrics"]
            counts.append(len(m["sea_virtual_steps"]))
            print(
                f"{sid} virtual={counts[-1]} actual={len(anchors[sid])} "
                f"advanced={m['sea_advanced_steps']} deferred={m['sea_deferred_steps']}"
            )
        print(f"Mean virtual NFE={mean(counts):.2f}")
    return dict(
        mode=f"{mode}_p{expected_prefix}" if mode.endswith("_integral") and expected_prefix > 1 else mode,
        offload=offload,
        target=target,
        nfe=mean(map(len, anchors.values())),
        denoise_ms=mean(r["timings_ms"]["denoise_ms"] for r in perf.values()),
        total_ms=mean(r["timings_ms"]["total_ms"] for r in perf.values()),
        bg_local=sum(r["method_metrics"].get("sea_local_bg_steps", 0) for r in perf.values()),
        anchors=anchors,
        quality=quality,
        lpips={k: quality[k]["lpips"] for k in perf},
        psnr=mean(quality[k]["psnr"] for k in perf),
        ssim=mean(quality[k]["ssim"] for k in perf),
    )


def compare_raw(raw, candidate):
    def gap(steps):
        return max(b - a for a, b in zip(steps, steps[1:]))

    rows = []
    for sid, old in raw["quality"].items():
        new = candidate["quality"][sid]
        before, after = raw["anchors"][sid], candidate["anchors"][sid]
        rows.append(
            (
                new["lpips"] - old["lpips"],
                sid,
                len(before),
                len(after),
                gap(before),
                gap(after),
                new["ssim"] - old["ssim"],
                new["psnr"] - old["psnr"],
            )
        )
    print(f"\n{candidate['mode']} target={candidate['target']} vs {raw['mode']} (candidate minus control)")
    print("sample        NFE old/new  gap old/new    dLPIPS    dSSIM    dPSNR")
    for dl, sid, n0, n1, g0, g1, ds, dp in sorted(rows, reverse=True):
        print(f"{sid:<13} {n0:4}/{n1:<4}    {g0:3}/{g1:<3}   {dl:+9.5f} {ds:+8.5f} {dp:+8.3f}")
    if candidate["offload"] is not None and raw["offload"] == candidate["offload"]:
        timing = (
            f"total time={candidate['total_ms']/raw['total_ms'] - 1:+.2%} "
            f"denoise time={candidate['denoise_ms']/raw['denoise_ms'] - 1:+.2%}"
        )
    else:
        timing = f"timing comparison omitted (offload: {raw['offload']} vs {candidate['offload']})"
    print(
        f"NFE saved={raw['nfe'] - candidate['nfe']:+.2f} {timing} "
        f"dLPIPS={mean(row[0] for row in rows):+.5f} "
        f"dSSIM={candidate['ssim'] - raw['ssim']:+.5f} dPSNR={candidate['psnr'] - raw['psnr']:+.3f} "
        f"LPIPS wins={sum(row[0] < 0 for row in rows)}/{len(rows)}"
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("trace", type=Path)
    p.add_argument(
        "--gain-cv", type=Path, help="Run raw SEA, Hybrid alpha=1, and Hybrid alpha=1 + refit trend."
    )
    p.add_argument(
        "--gain-prefix", type=int, default=1,
        help="Force steps 1..P. Integral Trend keeps the no-prefix thresholds. Gain CV refits them."
    )
    p.add_argument(
        "--blend-trend", action="store_true",
        help="With --gain-cv, run only raw SEA mixed with Hybrid Trend at target 15 using --beta.",
    )
    p.add_argument("--modes", choices=MODES, nargs="+", default=DEFAULT_MODES)
    p.add_argument(
        "--integral-trend", action="store_true",
        help="Fit positive per-step weights from the probe and run Hybrid or Blend (default Blend, NFE 15).",
    )
    p.add_argument(
        "--beta", type=float, default=0.5, help="Hybrid weight in blend, from 0 (raw) to 1 (Hybrid)."
    )
    p.add_argument(
        "--cap-gamma",
        type=float,
        help="Blend only: refresh when either normalized score reaches gamma (>= 1). "
        "Proxy calibration stays uncapped, so both scales match the previous Blend run.",
    )
    p.add_argument(
        "--budget-eta",
        type=float,
        default=0.0,
        help="Uncapped Blend only. Adjust cutoff by eta per excess refresh, clipped at +/-2 refreshes.",
    )
    p.add_argument(
        "--compare-raw",
        nargs="+",
        metavar="TAG",
        help="Compare to previous raw SEA runs without rerunning them.",
    )
    p.add_argument("--compare-blend", metavar="TAG", help="Reuse a plain Blend run as a control.")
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
    if args.integral_trend:
        if args.modes == DEFAULT_MODES:
            args.modes = ["blend"]
        if (
            args.gain_cv or args.blend_trend or args.proxy_offset
            or args.cap_gamma is not None or args.budget_eta or not set(args.modes) <= {"blend", "hybrid"}
            or ("blend" in args.modes and not 0 < args.beta < 1)
        ):
            p.error("--integral-trend supports plain Hybrid or Blend with 0 < beta < 1 and no gain report.")
        args.targets = args.targets or [15]
    if args.blend_trend and (not args.gain_cv or args.gain_prefix != 1 or not 0 < args.beta < 1):
        p.error("--blend-trend requires --gain-cv, no prefix and 0 < beta < 1.")
    if not 1 <= args.gain_prefix <= 13 or (args.gain_prefix != 1 and not (args.gain_cv or args.integral_trend)):
        p.error("--gain-prefix requires --gain-cv or --integral-trend and a length from 1 to 13.")
    if args.gain_cv and (
        args.modes != DEFAULT_MODES
        or args.targets
        or args.proxy_offset
        or args.cap_gamma
        or args.budget_eta
        or args.compare_blend
    ):
        p.error("--gain-cv defines its own methods and budgets.")
    if args.budget_eta and (
        not 0 < args.budget_eta < 0.5
        or set(args.modes) != {"blend"}
        or not 0 < args.beta < 1
        or args.cap_gamma is not None
    ):
        p.error("--budget-eta requires --modes blend, 0 < beta < 1, 0 < eta < 0.5 and no cap.")
    if not 0 <= args.beta <= 1:
        p.error("--beta must be in [0,1].")
    if args.cap_gamma is not None and (
        not math.isfinite(args.cap_gamma)
        or args.cap_gamma < 1
        or set(args.modes) != {"blend"}
        or not 0 < args.beta < 1
    ):
        p.error("--cap-gamma requires --modes blend, 0 < beta < 1 and a finite gamma >= 1.")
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
    comparisons = []
    blend_control = None
    if args.run:
        records = (args.baseline_dir / "records.jsonl").read_text(encoding="utf8").splitlines()
        ref = {r["sample_id"]: r for r in map(json.loads, records)}
        if (
            len(ref) != 10
            or any(r["num_inference_steps"] != 50 for r in ref.values())
            or any(s["sample_id"] in ref for s in samples)
        ):
            p.error("Expected 10 disjoint 50-step reference samples.")
        controls = [(tag, "raw") for tag in dict.fromkeys(args.compare_raw or [])]
        if args.compare_blend:
            controls.append((args.compare_blend, "blend"))
        for tag, expected_mode in controls:
            folders = sorted(Path("experiments").glob(f"*__slh__{tag}__kontext_bench__smoketest"))
            folder = next((d for d in reversed(folders) if (d / "metrics.json").is_file()), None)
            if folder is None:
                p.error(f"No evaluated SeaCache run for tag {tag}.")
            print(f"Reusing {folder}", flush=True)
            comparisons.append(read_result(folder, tag, None, args.baseline_dir, ref, expected_mode))
            if expected_mode == "blend" and args.integral_trend and args.gain_prefix > 1:
                blend_control = load_config(folder / "config_resolved.yaml")["method"]["params"]
    plans = {}
    if args.gain_cv or args.integral_trend:
        offload = load_config("configs/methods/slh.yaml")["model"]["offload_mode"]
        if offload != "preencode_offload_text":
            p.error("Gain ablation expects model.offload_mode=preencode_offload_text.")
        print(f"Gain ablation: model.offload_mode={offload}", flush=True)
        if any(control["offload"] != offload for control in comparisons):
            p.error("Reused controls must also use preencode_offload_text.")
    if args.integral_trend:
        for mode, target, params, approx in integral_plans(
            data, args.modes, args.targets, args.beta, args.gain_prefix
        ):
            if mode == "blend_integral" and blend_control is not None:
                if (
                    blend_control.get("sea_prefix", 1) != 1
                    or not blend_control.get("sea_step_weights")
                    or blend_control.get("sea_beta") != args.beta
                    or blend_control.get("budget_steps") != target
                    or blend_control.get("sea_ema") != 1.0
                ):
                    p.error("Use the matching unprefixed Integral Blend run for --compare-blend.")
                params = {k: blend_control[k] for k in params if k != "sea_prefix"}
                params["sea_prefix"] = args.gain_prefix
                print("Reusing the control's per-step weights and thresholds exactly.", flush=True)
            plans[target, mode] = params
            label = "pre-prefix proxy" if args.gain_prefix > 1 else "proxy"
            print(
                f"{mode} prefix={args.gain_prefix} target={target}: {label} NFE={approx:.2f}, "
                f"alpha={params['sea_ema']}, "
                f"beta={params.get('sea_beta', 1)}, threshold={params['sea_risk_threshold']:.6g}, "
                f"raw scale={params.get('sea_raw_scale')}, hybrid scale={params.get('sea_hybrid_scale')}",
                flush=True,
            )
    elif args.gain_cv:
        report = json.loads(args.gain_cv.read_text(encoding="utf8"))
        if Path(report["source"]).name != args.trace.name:
            p.error("The gain report was produced from a different probe.")
        blend_beta = args.beta if args.blend_trend else None
        for mode, target, params, approx in gain_plans(data, report, prefix=args.gain_prefix, blend_beta=blend_beta):
            if mode == "raw_gain" and args.compare_raw:
                continue
            plans[target, mode] = params
            if args.blend_trend:
                print(
                    f"SEA weight={1 - args.beta:g}, Hybrid Trend weight={args.beta:g}, "
                    f"alpha={params['sea_ema']}, raw scale={params['sea_raw_scale']:.6g}, "
                    f"hybrid scale={params['sea_hybrid_scale']:.6g}", flush=True,
                )
            print(
                f"{mode}: proxy NFE={approx:.2f}, threshold={params.get('sea_risk_threshold', params['threshold'])}",
                flush=True,
            )
    else:
        for target in dict.fromkeys(args.targets or [None]):
            for mode in dict.fromkeys(args.modes):
                params, approx = plan(
                    data, mode, target, offsets.get(mode, 0.0), args.beta, args.cap_gamma, args.budget_eta
                )
                plans[target, mode] = params
                label = "pre-feedback proxy" if args.budget_eta else "proxy"
                print(
                    f"{mode} target={target or 'original'}: {label} NFE={approx:.2f}, params={params}",
                    flush=True,
                )
    if not args.run:
        return
    results = []
    for (target, mode), params in plans.items():
        r = run(mode, params, args.baseline_dir, ref, target)
        results.append(r)
        print(f"Completed {mode} target={target or 'original'} actual NFE={r['nfe']:.2f}", flush=True)
    print("mode            target   NFE  denoise_ms   total_ms   PSNR    SSIM    LPIPS  local_bg_decisions")
    for r in comparisons + results:
        print(
            f"{r['mode']:<15} {r['target'] or '-':>6} {r['nfe']:5.2f} {r['denoise_ms']:11.1f} "
            f"{r['total_ms']:10.1f} {r['psnr']:6.2f} "
            f"{r['ssim']:7.4f} {mean(r['lpips'].values()):8.5f} {r['bg_local']:5d}"
        )
    for r in results:
        for raw in comparisons:
            compare_raw(raw, r)
            if blend_control is not None and raw["mode"] == args.compare_blend:
                changed = 0
                for sid, before in raw["anchors"].items():
                    after = r["anchors"][sid]
                    if before != after:
                        changed += 1
                        print(f"{sid} anchors {before} -> {after}")
                print(f"Changed schedules vs Integral Blend: {changed}/{len(raw['anchors'])}")
    if args.blend_trend:
        return
    if args.gain_cv:
        fixed, trend = results[-2:]
        if not comparisons:
            compare_raw(results[0], fixed)
            compare_raw(results[0], trend)
        compare_raw(fixed, trend)
        return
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
