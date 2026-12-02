from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from benchmarks.dataset import KONTEXT_CATEGORIES, PIE_CATEGORIES


def _stats_summary(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": round(float(arr.mean()), 3),
        "median": round(float(np.median(arr)), 3),
        "p95": round(float(np.percentile(arr, 95)), 3),
    }


def aggregate_perf_rows(
    rows: list[dict[str, Any]],
    *,
    exp_id: str = "",
    experiment_name: str = "",
    dataset: str = "",
    split: str = "",
    warmup_runs: int = 3,
    timing_flags: dict[str, bool] | None = None,
) -> dict[str, Any]:
    """
    Aggregate per-sample timing records into the `perf_summary.json` schema defined in
    `docs/PROFILING_AND_CONSTRAINTS.md`.
    """
    stage_buckets: dict[str, list[float]] = defaultdict(list)
    breakdown_buckets: dict[str, list[float]] = defaultdict(list)
    step_series: list[list[float]] = []
    vram_values: list[float] = []
    cat_buckets: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    method_metric_buckets: dict[str, list[float]] = defaultdict(list)

    for row in rows:
        timings = row.get("timings_ms") or {}
        for k, v in timings.items():
            if isinstance(v, (int, float)):
                stage_buckets[k].append(float(v))

        breakdown = row.get("denoise_breakdown_ms") or {}
        for k, v in breakdown.items():
            if isinstance(v, (int, float)):
                breakdown_buckets[k].append(float(v))

        steps = row.get("step_timings_ms") or []
        if steps:
            step_series.append([float(x) for x in steps])

        vram = row.get("peak_vram_gb")
        if isinstance(vram, (int, float)):
            vram_values.append(float(vram))

        cat = str(row.get("category", "unknown"))
        if "total_ms" in timings:
            cat_buckets[cat]["total_ms"].append(float(timings["total_ms"]))
        if "denoise_ms" in timings:
            cat_buckets[cat]["denoise_ms"].append(float(timings["denoise_ms"]))

        for mk, mv in (row.get("method_metrics") or {}).items():
            if isinstance(mv, (int, float)) and not isinstance(mv, bool):
                method_metric_buckets[mk].append(float(mv))

    stage_order = (
        "total_ms",
        "encode_prompt_ms",
        "prepare_latents_ms",
        "denoise_ms",
        "vae_decode_ms",
        "ms_per_step",
    )
    stages_ms: dict[str, dict[str, float]] = {}
    for key in stage_order:
        if key in stage_buckets:
            stages_ms[key] = _stats_summary(stage_buckets[key])
    for key in sorted(stage_buckets.keys()):
        if key not in stages_ms:
            stages_ms[key] = _stats_summary(stage_buckets[key])

    mean_denoise = stages_ms.get("denoise_ms", {}).get("mean", 0.0)
    denoise_breakdown_mean_ms: dict[str, dict[str, float]] = {}
    for key, vals in breakdown_buckets.items():
        m = float(np.mean(vals))
        denoise_breakdown_mean_ms[key] = {
            "mean": round(m, 3),
            "ratio_of_denoise": round(m / mean_denoise, 4) if mean_denoise > 0 else 0.0,
        }

    # Compute mean latency per denoising step across samples (handles variable step lengths safely)
    mean_step_timings_ms: list[float] = []
    if step_series:
        max_len = max(len(s) for s in step_series)
        for step_i in range(max_len):
            vals_i = [s[step_i] for s in step_series if step_i < len(s)]
            mean_step_timings_ms.append(round(float(np.mean(vals_i)), 3))

    peak_vram_gb = (
        {"mean": round(float(np.mean(vram_values)), 3), "max": round(float(np.max(vram_values)), 3)}
        if vram_values
        else {"mean": 0.0, "max": 0.0}
    )

    preferred_order = KONTEXT_CATEGORIES if dataset == "kontext_bench" else PIE_CATEGORIES
    ordered_cats = [c for c in preferred_order if c in cat_buckets]
    for c in sorted(cat_buckets.keys()):
        if c not in ordered_cats:
            ordered_cats.append(c)

    by_category_mean_ms: dict[str, dict[str, Any]] = {}
    for cat in ordered_cats:
        cb = cat_buckets[cat]
        by_category_mean_ms[cat] = {
            "count": len(cb.get("total_ms", [])),
            "total_ms": round(float(np.mean(cb["total_ms"])), 3) if cb.get("total_ms") else 0.0,
            "denoise_ms": round(float(np.mean(cb["denoise_ms"])), 3) if cb.get("denoise_ms") else 0.0,
        }

    method_metrics_mean = {
        k: round(float(np.mean(v)), 4) for k, v in sorted(method_metric_buckets.items())
    }

    return {
        "exp_id": exp_id,
        "experiment_name": experiment_name,
        "dataset": dataset,
        "split": split,
        "num_samples": len(rows),
        "warmup_runs": warmup_runs,
        "timing_flags": timing_flags
        or {
            "stage_level_timing": bool(stages_ms),
            "denoise_breakdown_timing": bool(denoise_breakdown_mean_ms),
            "step_level_timing": bool(mean_step_timings_ms),
        },
        "stages_ms": stages_ms,
        "denoise_breakdown_mean_ms": denoise_breakdown_mean_ms,
        "mean_step_timings_ms": mean_step_timings_ms,
        "peak_vram_gb": peak_vram_gb,
        "by_category_mean_ms": by_category_mean_ms,
        "method_metrics_mean": method_metrics_mean,
    }


def aggregate_perf_jsonl(
    perf_jsonl_path: str | Path,
    output_json_path: str | Path | None = None,
    **meta_kwargs: Any,
) -> dict[str, Any]:
    """Read `per_sample_perf.jsonl`, aggregate statistics, and optionally write `perf_summary.json`."""
    path = Path(perf_jsonl_path)
    rows: list[dict[str, Any]] = []
    if path.exists():
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))

    summary = aggregate_perf_rows(rows, **meta_kwargs)
    if output_json_path is not None:
        out = Path(output_json_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
    return summary
