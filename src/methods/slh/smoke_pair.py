"""Run exactly two Kontext smoketests against an existing 50-step reference."""

import argparse
import json
import subprocess
import sys
from contextlib import redirect_stdout
from datetime import datetime
from pathlib import Path
from statistics import mean

from benchmarks.dataset import load_manifest
from src.config import load_config

from .calibrate import select_calibration_samples
from .run_sea import integral_plans, plan, run


def reference_run(explicit=None):
    samples = load_manifest("kontext_bench", "smoketest")
    runtime = load_config("configs/methods/slh.yaml")["runtime"]
    expected = {
        s.sample_id: (s.instruction, runtime["seed"] + (s.sample_idx if runtime["deterministic_per_sample"] else 0))
        for s in samples
    }
    if len(samples) != 10 or len(expected) != 10:
        raise ValueError("Expected ten distinct Kontext smoketest samples.")
    for s in samples:
        if not s.abs_image_path.is_file():
            raise FileNotFoundError(s.abs_image_path)
    candidates = [explicit] if explicit else sorted(
        Path("experiments").glob("*__baseline__*__kontext_bench__smoketest"), reverse=True
    )
    for folder in candidates:
        records = folder / "records.jsonl"
        if not records.is_file():
            continue
        try:
            rows = [json.loads(line) for line in records.read_text(encoding="utf8").splitlines() if line]
            if len(rows) == 10 and {r["sample_id"] for r in rows} == expected.keys() and all(
                r["num_inference_steps"] == 50
                and (r["prompt"], r["seed"]) == expected[r["sample_id"]]
                and (folder / r["gen_image_path"]).is_file()
                for r in rows
            ):
                return folder, {r["sample_id"]: r for r in rows}
        except (KeyError, json.JSONDecodeError):
            continue
    raise FileNotFoundError("No matching 50-step baseline with ten images. Check --baseline-dir and seeds.")


def calibration(explicit, log):
    data_dir = Path("benchmarks/data/kontext_bench")
    selected = select_calibration_samples(data_dir, 5)
    ids = {s["sample_id"] for s in selected}

    def read(path):
        data = json.loads(path.read_text(encoding="utf8"))
        samples = data["samples"]
        if (
            data["format"] != "slh_sea_probe_v1" or data["trajectory"] != "cache"
            or data["steps"] != 50 or data["threshold"] != 0.45 or data["power_exp"] != 2.0
            or data["min_mass"] != 0.05 or len(samples) != 5 or {s["sample_id"] for s in samples} != ids
            or any([r["step"] for r in s["rows"]] != list(range(2, 51)) for s in samples)
        ):
            raise ValueError(f"Incompatible or incomplete cache probe: {path}")
        print(f"Calibration: {path}", file=log, flush=True)
        return data

    if explicit:
        return read(explicit)
    for path in sorted(Path("outputs").glob("sea_probe_cache_*.json"), reverse=True):
        try:
            return read(path)
        except (ValueError, KeyError, TypeError):
            continue

    print("Calibrating on five held-out images...", file=sys.stderr, flush=True)
    path = Path(log.name).with_name(f"sea_probe_cache_{datetime.now():%Y%m%d_%H%M%S_%f}.json")
    subprocess.run(
        [
            sys.executable, "-m", "src.methods.slh.probe_sea", "--trajectory", "cache",
            "--num-samples", "5", "--threshold", "0.45", "--offload-mode", "none", "--out", str(path),
        ],
        check=True, stdout=log,
    )
    return read(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-dir", type=Path, help="Default: newest matching 50-step baseline.")
    parser.add_argument("--trace", type=Path, help="Use a specific five-image calibration trace.")
    args = parser.parse_args()
    baseline, reference = reference_run(args.baseline_dir)
    path = Path("outputs") / f"sea_pair_{datetime.now():%Y%m%d_%H%M%S_%f}.log"
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Run log: {path}", file=sys.stderr, flush=True)
    with path.open("x", encoding="utf8") as log, redirect_stdout(log):
        print(f"Reference: {baseline}", flush=True)
        data = calibration(args.trace, log)
        if any(s["sample_id"] in reference for s in data["samples"]):
            raise ValueError("Calibration overlaps the smoketest.")
        raw, _ = plan(data, "raw")
        (ours,) = integral_plans(data, ["blend"], [15], 0.5, prefix=5)
        mode, target, params, _ = ours
        results = []
        for name, method, settings, budget in (
            ("SeaCache", "raw", raw, None), ("Ours", mode, params, target)
        ):
            print(f"Running {name}...", file=sys.stderr, flush=True)
            log.flush()
            result = run(method, settings, baseline, reference, budget, offload_mode="none", stdout=log)
            if result["offload"] != "none":
                raise ValueError(f"Unexpected offload mode for {name}.")
            results.append((name, result))

    print("Method       NFE  Total(s)  Denoise(s)   PSNR    SSIM    LPIPS")
    for name, r in results:
        print(
            f"{name:<9} {r['nfe']:6.2f} {r['total_ms']/1000:9.2f} {r['denoise_ms']/1000:11.2f} "
            f"{r['psnr']:6.2f} {r['ssim']:7.4f} {mean(r['lpips'].values()):8.5f}"
        )


if __name__ == "__main__":
    main()
