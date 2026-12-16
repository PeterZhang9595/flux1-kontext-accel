"""Compare regional predictors on a saved probe_sea trace, with no model or GPU.

Run from the repository root: python src/methods/slh/compare_sea.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean


def replay(rows, region, rate):
    """Yield absolute errors only at would-be skips. Reset all history per image."""
    losses = None
    for row in rows:
        if row["terminal"]:
            continue
        pred = row["predictions"].get(region)
        if not row["split"] or not pred or not pred["regional_ready"]:
            losses = None
        if not pred:
            continue
        shared, regional = pred["shared"], pred["regional"]
        # No loss history or exact tie: prefer shared for selection. Use an
        # equal blend for shrinkage until one predictor earns more weight.
        ls, lr = losses or (0.0, 0.0)
        weight = ls / (ls + lr) if ls + lr > 0 else 0.5
        guesses = {
            "shared": shared,
            "regional": regional,
            "asymmetric": regional if region == "edit" else shared,
            "half": 0.5 * (shared + regional),
            "shrink": shared + weight * (regional - shared),
            "select": regional if lr < ls else shared,
        }
        target = row["error"][region]
        errors = {name: abs(value - target) for name, value in guesses.items()}
        if not row["refresh"]:
            yield errors, weight, losses is not None
            continue
        # The current full forward can inform only subsequent decisions.
        if pred["regional_ready"] and row["distance"][region] > 1e-8:
            observed = (errors["shared"], errors["regional"])
            if losses is None:
                losses = observed
            else:
                losses = tuple((1 - rate) * old + rate * new for old, new in zip(losses, observed))


def summarize(samples, region, rate):
    pooled = []
    per_image = {}
    for sample in samples:
        scored = list(replay(sample["rows"], region, rate))
        if not scored:
            continue
        pooled.extend(scored)
        per_image[sample["sample_id"]] = {
            name: mean(err[name] for err, _, _ in scored) for name in scored[0][0]
        }
    if not pooled:
        return {"skips": 0, "images": 0}
    mae = {name: mean(err[name] for err, _, _ in pooled) for name in pooled[0][0]}
    history = [w for _, w, ready in pooled if ready]
    methods = {}
    for name, value in mae.items():
        diffs = [scores["asymmetric"] - scores[name] for scores in per_image.values()]
        methods[name] = {
            "mae": value,
            "reduction_vs_shared": 1 - value / mae["shared"] if mae["shared"] else None,
            "reduction_vs_asymmetric": 1 - value / mae["asymmetric"] if mae["asymmetric"] else None,
            "wins_vs_asymmetric": sum(d > 0 for d in diffs),
            "losses_vs_asymmetric": sum(d < 0 for d in diffs),
        }
    return dict(
        skips=len(pooled),
        images=len(per_image),
        history_skips=len(history),
        mean_regional_weight=mean(history) if history else None,
        methods=methods,
        per_image=per_image,
    )


def show(region, result):
    def pct(value):
        return f"{value:+.2%}" if value is not None else "n/a"

    print(f"\n{region}: {result['images']} images, {result['skips']} scored skips")
    if not result["skips"]:
        return
    print(
        f"Skips with loss history: {result['history_skips']}, "
        f"mean regional weight: {result['mean_regional_weight']}"
    )
    print("method           MAE     vs shared    vs asymmetric    W/L vs asymmetric")
    for name, row in result["methods"].items():
        print(
            f"{name:<12} {row['mae']:.6f} {pct(row['reduction_vs_shared']):>11} "
            f"{pct(row['reduction_vs_asymmetric']):>16} "
            f"{row['wins_vs_asymmetric']:>8}/{row['losses_vs_asymmetric']}"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", nargs="?", type=Path, help="Default: latest outputs/sea_probe_cache_*.json")
    parser.add_argument("--loss-ema", type=float, default=0.5, help="Weight of most recent observed loss")
    parser.add_argument("--out", type=Path, help="Optional summary JSON including per-image MAE")
    args = parser.parse_args()
    if not 0 < args.loss_ema <= 1:
        parser.error("--loss-ema must be in (0,1]")
    path = args.trace or max(Path("outputs").glob("sea_probe_cache_*.json"), default=None)
    if not path or not path.is_file():
        parser.error(
            "Supply the original probe_sea JSON path or run from the repo root on the experiment host."
        )
    data = json.loads(path.read_text(encoding="utf8"))
    if data.get("format") != "slh_sea_probe_v1" or not data.get("samples"):
        parser.error("Expected a nonempty probe_sea JSON, including per-step predictions.")
    samples = data["samples"]
    if args.trace is None and (data["trajectory"] != "cache" or len(samples) != 5):
        parser.error(f"{path} is not a five-image cache run. Specify the intended file explicitly.")
    print(
        f"{path}  trajectory={data['trajectory']}  images={len(samples)}  "
        f"threshold={data['threshold']}  gain_ema={data['ema']}  loss_ema={args.loss_ema}"
    )
    report = {"source": str(path), "loss_ema": args.loss_ema}
    for region in ("edit", "bg"):
        report[region] = summarize(samples, region, args.loss_ema)
        show(region, report[region])
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x", encoding="utf8") as f:
            json.dump(report, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
