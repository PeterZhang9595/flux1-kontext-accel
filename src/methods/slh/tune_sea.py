"""CPU-only, leave-one-image-out comparison of Hybrid gain estimators on a cache probe."""

import argparse
import json
import math
from datetime import datetime
from functools import lru_cache
from itertools import product
from pathlib import Path
from statistics import mean, median

from .probe_sea import spearman
from .sea_risk import Risk, add_weighted


def trend(samples):
    """A common time curve from training labels only. Remove per-image log-gain offsets."""
    curves = []
    for sample in samples:
        curve = {}
        for r in sample["rows"]:
            d = r["distance"]["full"]
            if not r["terminal"] and d > 1e-8:
                curve[r["step"]] = math.log(max(1e-8, r["error"]["full"] / d))
        center = median(curve.values())
        curves.append({t: v - center for t, v in curve.items()})
    times = set().union(*curves)
    common = {t: median(c[t] for c in curves if t in c) for t in times}
    return {t: math.exp(mean(common[j] for j in (t - 1, t, t + 1) if j in common)) for t in times}


def interval_deltas(rows):
    """Recover one-step distances from the probe's sums since its last refresh."""
    previous = {}
    for row in rows:
        if row["terminal"]:
            break
        distance = row["distance"]
        delta = {k: v - previous.get(k, 0.0) for k, v in distance.items()}
        if any(not math.isfinite(v) or v < 0 for v in delta.values()):
            raise ValueError(f"Invalid cumulative probe distance at step {row['step']}.")
        yield row, delta
        previous = {} if row["refresh"] else distance


def integral_trend(samples, steps):
    """Fit E_k / image_scale ~ sum_{i=a+1..k} g_i d_i on complete calibration intervals.

    Divide each equation by D_k to avoid giving long intervals disproportionate weight.
    Fit positive coefficients with a second-difference penalty shared across images.
    """
    import numpy as np
    from scipy.optimize import lsq_linear

    n = steps - 2  # steps 2 through N-1
    designs, labels = [], []
    for sample in samples:
        rows = sample["rows"]
        if [r["step"] for r in rows] != list(range(2, steps + 1)) or not rows[-1]["terminal"]:
            raise ValueError("Integral Trend requires complete probe trajectories.")
        interval = np.zeros(n)
        ratios = []
        for row, delta in interval_deltas(rows):
            interval[row["step"] - 2] = delta["full"]
            distance = row["distance"]["full"]
            if distance > 1e-8:
                designs.append(interval / distance)
                ratios.append(row["error"]["full"] / distance)
            if row["refresh"]:
                interval.fill(0)
        if not ratios or not all(math.isfinite(x) and x >= 0 for x in ratios) or median(ratios) <= 0:
            raise ValueError("Cannot normalize probe gains for Integral Trend.")
        labels.extend(np.asarray(ratios) / median(ratios))
    # One unit of curvature regularization per image, independent of calibration set size.
    smooth = np.diff(np.eye(n), n=2, axis=0) * math.sqrt(len(samples))
    fit = lsq_linear(
        np.vstack([designs, smooth]), np.r_[labels, np.zeros(len(smooth))], bounds=(1e-6, np.inf)
    )
    if not fit.success or not np.isfinite(fit.x).all():
        raise ValueError(f"Integral Trend fit failed: {fit.message}")
    return [1.0, 1.0, *fit.x.tolist(), 1.0]


def weighted_sample(sample, weights):
    """Keep raw SEA distances intact for Blend. No error labels are needed here."""
    total, rows = {}, []
    for row, delta in interval_deltas(sample["rows"]):
        add_weighted(total, delta, weights[row["step"]])
        rows.append(dict(row, weighted_distance=total.copy()))
        if row["refresh"]:
            total.clear()
    rows.append(sample["rows"][-1])
    return dict(sample, rows=rows)


def replay(sample, rates, min_mass, curve=None):
    """Predict first, then observe only actual refreshes. Preserve Hybrid's BG selector."""
    risk = Risk("hybrid", ema=1.0, loss_ema=0.5, min_mass=min_mass)
    points = []
    for r in sample["rows"]:
        if r["terminal"]:
            continue
        t, mass, d = r["step"], r["edit_mass"], r.get("weighted_distance", r["distance"])
        if curve is not None:
            # Scaling D by g(t) makes observed gain E/(D*g(t)) and prediction c*D*g(t).
            d = {key: value * curve.get(t, 1.0) for key, value in d.items()}
        pred = risk.score(d, mass)
        error = r["error"]
        if pred is not None:
            label = (error["edit"] + error["bg"]) / 2 if risk.split(mass) else error["full"]
            points.append((pred, label, r["refresh"]))
        if not r["refresh"]:
            continue
        old = risk.gains.copy()
        # eta=1 in Risk exposes the new measured ratios and updates the selector
        # with its pre-refresh forecasts. Smooth each valid ratio independently.
        risk.observe(d, error, mass)
        for key, value in risk.gains.items():
            if key not in old:
                continue
            if len(rates) == 3:
                alpha = rates[0 if t <= 16 else 1 if t <= 33 else 2]
            elif len(rates) == 2:
                alpha = rates[0 if value >= old[key] else 1]
            else:
                alpha = rates[0]
            risk.gains[key] = old[key] + alpha * (value - old[key])
    return points


def skip_mae(points):
    return mean(abs(p - y) for p, y, refresh in points if not refresh)


def calibrate_integral(data):
    """Print paired leave-one-image-out scores at alpha=1, then refit on all probe images."""
    samples, steps = data["samples"], data["steps"]
    if len(samples) < 2 or len({s["sample_id"] for s in samples}) != len(samples):
        raise ValueError("Integral Trend needs distinct calibration images for leave-one-out scoring.")
    endpoint, integral = [], []
    for i, sample in enumerate(samples):
        train = samples[:i] + samples[i + 1 :]
        held_out = weighted_sample(sample, integral_trend(train, steps))
        endpoint.append(skip_mae(replay(sample, (1.0,), data["min_mass"], trend(train))))
        integral.append(skip_mae(replay(held_out, (1.0,), data["min_mass"])))
    print(
        f"Hybrid LOIO skip MAE (fixed SEA trajectories, alpha=1): endpoint={mean(endpoint):.6f} "
        f"integral={mean(integral):.6f}, wins={sum(a < b for a, b in zip(integral, endpoint))}/{len(samples)}"
    )
    weights = integral_trend(samples, steps)
    return dict(data, ema=1.0, samples=[weighted_sample(s, weights) for s in samples]), weights


def cutoff(values, count):
    ordered = sorted(values, reverse=True)
    if not 0 < count < len(ordered):
        raise ValueError("Need both refresh and skip observations after cold start.")
    return (ordered[count - 1] + ordered[count]) / 2


def evaluate(data):
    samples = data["samples"]
    ids = tuple(range(len(samples)))
    grid = (0.1, 0.25, 0.5, 0.75, 1.0)
    fixed = [(i / 10,) for i in range(1, 11)]
    families = {
        "baseline": [(0.5,)],
        "fixed": fixed,
        "stage": list(product(grid, repeat=3)),
        "asymmetric": list(product(grid, repeat=2)),
        "trend": [(0.5,)],
        "trend+fixed": fixed,
    }

    @lru_cache(None)
    def curve(train):
        return trend([samples[i] for i in train])

    @lru_cache(None)
    def predict(i, rates, fit):
        return replay(samples[i], rates, data["min_mass"], curve(fit) if fit else None)

    def choose(train, name):
        # Inside the outer training fold, hold out each image for the trend fit too.
        fits = {i: tuple(j for j in train if j != i) if name.startswith("trend") else () for i in train}

        def objective(rates):
            return mean(skip_mae(predict(i, rates, fits[i])) for i in train)

        rates = min(families[name], key=objective)
        pooled = [pt for i in train for pt in predict(i, rates, fits[i])]
        k = sum(int(refresh) for _, _, refresh in pooled)
        # Match the logged refresh fraction on training points, not a simulated new schedule.
        return rates, cutoff([p for p, _, _ in pooled], k), cutoff([y for _, y, _ in pooled], k)

    report = {}
    for name in families:
        folds = {}
        tp = fp = fn = 0
        for i in ids:
            train = tuple(j for j in ids if j != i)
            rates, trigger, danger = choose(train, name)
            points = predict(i, rates, train if name.startswith("trend") else ())
            skips = [(p, y) for p, y, refresh in points if not refresh]
            for p, y, _ in points:
                tp += int(p >= trigger and y >= danger)
                fp += int(p >= trigger and y < danger)
                fn += int(p < trigger and y >= danger)
            folds[samples[i]["sample_id"]] = dict(
                rates=rates,
                skip_mae=skip_mae(points),
                spearman=spearman(skips),
                skips=len(skips),
                prediction_cutoff=trigger,
                error_cutoff=danger,
            )
        mae = mean(f["skip_mae"] for f in folds.values())
        rho = [f["spearman"] for f in folds.values() if f["spearman"] is not None]
        ref = report.get("baseline")
        report[name] = dict(
            skip_mae=mae,
            spearman=mean(rho) if rho else None,
            mae_reduction=1 - mae / ref["skip_mae"] if ref and ref["skip_mae"] else 0,
            wins=sum(f["skip_mae"] < ref["folds"][key]["skip_mae"] for key, f in folds.items()) if ref else 0,
            missed=fn / (tp + fn) if tp + fn else None,
            false_alerts=fp / (tp + fp) if tp + fp else None,
            tp=tp,
            fp=fp,
            fn=fn,
            folds=folds,
            refit_rates=choose(ids, name)[0],
        )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    data = json.loads(args.trace.read_text(encoding="utf8"))
    if (
        data.get("format") != "slh_sea_probe_v1"
        or data.get("trajectory") != "cache"
        or data.get("steps") != 50
    ):
        parser.error("Expected a 50-step probe_sea cache trace.")
    samples = data["samples"]
    if len(samples) < 3 or len({s["sample_id"] for s in samples}) != len(samples):
        parser.error("Need at least 3 distinct images for nested leave-one-out scoring.")
    for sample in samples:
        if [r["step"] for r in sample["rows"]] != list(range(2, 51)):
            parser.error(f"Incomplete rows for {sample['sample_id']}.")
    results = evaluate(data)
    skips = sum(f["skips"] for f in results["baseline"]["folds"].values())
    print(f"Hybrid LOIO: {len(samples)} images, {skips} scored skips. Fixed SEA trajectories.")
    print("MAE/rho: skips only. Miss/FDR: high-error classification on all eligible steps.")
    print("Rates: stage=(2-16,17-33,34-49), asymmetric=(up,down). Refit uses all images.")
    print("method          MAE    vs base    rho    Miss     FDR   wins   refit rates")

    def fmt(x, spec):
        return format(x, spec) if x is not None else "n/a"

    for name, r in results.items():
        print(
            f"{name:<12} {r['skip_mae']:.6f} {r['mae_reduction']:+9.2%} "
            f"{fmt(r['spearman'], '.3f'):>6} {fmt(r['missed'], '.1%'):>7} "
            f"{fmt(r['false_alerts'], '.1%'):>7} {r['wins']:3}/{len(samples)}   {r['refit_rates']}"
        )
    print("Held-out skip MAE by image")
    print("sample        " + "".join(f"{name:>13}" for name in results))
    for s in samples:
        sid = s["sample_id"]
        print(f"{sid:<14}" + "".join(f"{r['folds'][sid]['skip_mae']:13.6f}" for r in results.values()))
    out = args.out or Path("outputs") / f"sea_gain_cv_{datetime.now():%Y%m%d_%H%M%S_%f}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf8") as f:
        json.dump(
            dict(source=str(args.trace), results=results, refit_trend=trend(samples)),
            f,
            indent=2,
            allow_nan=False,
        )
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
