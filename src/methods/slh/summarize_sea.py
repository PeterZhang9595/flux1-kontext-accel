"""Compact, read-only Kontext smoketest comparison for SLH SeaCache runs."""

import argparse
import json
from pathlib import Path
from statistics import mean

from src.config import load_config

from .run_sea import BASE, read_result


DEFAULT_TAGS = {
    "sea_raw_v1": "SeaCache",
    "sea_raw_nfe15": "SeaCache (15)",
    "sea_hybrid_v1": "Hybrid",
    "sea_raw_gain_v1": "SeaCache (gain)",
    "sea_blend_integral_nfe15_b0p5": "Integral Blend",
    "sea_integral_p5_none": "Integral Blend + P5",
}


def latest(tag, reference, offload):
    pattern = f"*__slh__{tag}__kontext_bench__smoketest"
    for folder in sorted(BASE.parent.glob(pattern), reverse=True):
        if not all((folder / name).is_file() for name in (
            "metrics.json", "config_resolved.yaml", "per_sample_perf.jsonl", "per_sample_metrics.jsonl"
        )):
            continue
        cfg = load_config(folder / "config_resolved.yaml")
        if cfg["model"].get("offload_mode", "none") != offload:
            continue
        summary = json.loads((folder / "metrics.json").read_text(encoding="utf8"))
        if summary.get("baseline_exp_id") != BASE.name or summary.get("num_samples") != len(reference):
            continue
        p = cfg["method"]["params"]
        result = read_result(
            folder, tag, None, BASE, reference, p["sea_mode"], p.get("sea_cap_gamma"),
            p.get("sea_budget_eta", 0.0), p.get("sea_prefix", 1),
        )
        return folder.name[:15], result
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tags", nargs="+", help="Use these experiment tags instead of the shortlist.")
    parser.add_argument("--offload-mode", default="none", choices=["none", "preencode_offload_text"])
    args = parser.parse_args()
    lines = (BASE / "records.jsonl").read_text(encoding="utf8").splitlines()
    reference = {r["sample_id"]: r for r in map(json.loads, lines)}
    if len(reference) != 10 or any(r["num_inference_steps"] != 50 for r in reference.values()):
        parser.error("Expected 10 reference images with 50 denoising steps.")
    print(f"Kontext | 10 images | offload={args.offload_mode} | latest complete run per tag")
    print("Method                 Run             NFE  Total(s) Denoise(s)   PSNR   SSIM    LPIPS")
    count = 0
    for tag in dict.fromkeys(args.tags or DEFAULT_TAGS):
        match = latest(tag, reference, args.offload_mode)
        if match is None:
            if args.tags:
                print(f"Skipped {tag} (no matching complete run)")
            continue
        stamp, r = match
        print(
            f"{DEFAULT_TAGS.get(tag, tag):<22} {stamp[4:]}  {r['nfe']:5.2f} "
            f"{r['total_ms']/1000:8.2f} {r['denoise_ms']/1000:10.2f} "
            f"{r['psnr']:6.2f} {r['ssim']:6.4f} {mean(r['lpips'].values()):8.5f}"
        )
        count += 1
    if not count:
        parser.error("No completed runs match these tags, baseline and offload mode.")


if __name__ == "__main__":
    main()
