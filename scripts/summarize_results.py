from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from benchmarks.dataset import KONTEXT_CATEGORIES, PIE_CATEGORIES, VALID_DATASETS, VALID_SPLITS


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _fmt(val: Any, digits: int = 4, suffix: str = "") -> str:
    if val is None or val == "":
        return "-"
    if isinstance(val, (int, float)):
        return f"{val:.{digits}f}{suffix}"
    return str(val)


def _markdown_table(headers: list[str], rows: list[list[str]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def collect_experiments(
    experiments_dir: Path,
    dataset: str,
    split: str,
    exp_ids: list[str] | None = None,
) -> list[dict[str, Any]]:
    if not experiments_dir.exists():
        return []
    allow = set(exp_ids) if exp_ids else None
    items: list[dict[str, Any]] = []
    for sub in sorted(experiments_dir.iterdir()):
        if not sub.is_dir():
            continue
        if allow is not None and sub.name not in allow:
            continue
        meta = _read_json(sub / "exp_meta.json")
        if not meta:
            continue
        if meta.get("dataset") != dataset or meta.get("split") != split:
            continue
        items.append(
            {
                "exp_dir": sub,
                "exp_id": meta.get("exp_id", sub.name),
                "meta": meta,
                "perf": _read_json(sub / "perf_summary.json"),
                "metrics": _read_json(sub / "metrics.json"),
            }
        )
    return items


def summarize_dataset_split(
    experiments_dir: Path,
    dataset: str,
    split: str,
    exp_ids: list[str] | None = None,
    output_prefix: Path | None = None,
) -> tuple[str, list[dict[str, Any]]]:
    items = collect_experiments(experiments_dir, dataset=dataset, split=split, exp_ids=exp_ids)
    if not items:
        return f"No experiments found for dataset={dataset}, split={split}.", []

    # Locate baseline reference perf for Speedup calculation
    baseline_by_id = {it["exp_id"]: it for it in items if it["meta"].get("method") == "baseline"}
    latest_baseline = next((it for it in reversed(items) if it["meta"].get("method") == "baseline"), None)

    is_pie = dataset == "pie_bench_pp"
    quality_cols = (
        ["psnr", "ssim", "lpips", "clip_i", "dino_v2", "clip_t", "d_clip", "aspacc_clip", "bg_psnr", "bg_ssim", "bg_lpips"]
        if is_pie
        else ["psnr", "ssim", "lpips", "clip_i", "dino_v2"]
    )

    flat_rows: list[dict[str, Any]] = []
    md_rows: list[list[str]] = []

    for it in items:
        meta = it["meta"]
        perf = it["perf"]
        metrics = it["metrics"]
        stages = perf.get("stages_ms", {})
        overall = metrics.get("overall", {})

        total_mean = stages.get("total_ms", {}).get("mean")
        denoise_mean = stages.get("denoise_ms", {}).get("mean")
        ms_step = stages.get("ms_per_step", {}).get("mean")
        vram_max = perf.get("peak_vram_gb", {}).get("max")

        base_id = metrics.get("baseline_exp_id") or meta.get("baseline_exp_id")
        base_item = baseline_by_id.get(base_id) if base_id else latest_baseline
        base_stages = (base_item or {}).get("perf", {}).get("stages_ms", {})
        base_total = base_stages.get("total_ms", {}).get("mean")
        base_denoise = base_stages.get("denoise_ms", {}).get("mean")

        e2e_speedup = (base_total / total_mean) if (base_total and total_mean) else None
        denoise_speedup = (base_denoise / denoise_mean) if (base_denoise and denoise_mean) else None

        row_dict: dict[str, Any] = {
            "exp_id": it["exp_id"],
            "method": meta.get("method", ""),
            "tag": meta.get("tag", ""),
            "num_samples": perf.get("num_samples") or metrics.get("num_samples") or 0,
            "total_ms": total_mean,
            "denoise_ms": denoise_mean,
            "ms_per_step": ms_step,
            "e2e_speedup": round(e2e_speedup, 3) if e2e_speedup is not None else None,
            "denoise_speedup": round(denoise_speedup, 3) if denoise_speedup is not None else None,
            "peak_vram_max_gb": vram_max,
        }
        for qk in quality_cols:
            row_dict[qk] = overall.get(qk)
        flat_rows.append(row_dict)

        md_line = [
            f"`{it['exp_id']}`",
            str(row_dict["method"]),
            str(row_dict["num_samples"]),
            _fmt(total_mean, 1),
            _fmt(denoise_mean, 1),
            _fmt(e2e_speedup, 2, "x"),
            _fmt(denoise_speedup, 2, "x"),
            _fmt(vram_max, 2),
        ]
        for qk in quality_cols:
            digits = 2 if qk.endswith("psnr") else 4
            md_line.append(_fmt(row_dict[qk], digits))
        md_rows.append(md_line)

    headers = [
        "Exp ID",
        "Method",
        "N",
        "Total (ms)",
        "Denoise (ms)",
        "E2E Speedup",
        "Denoise Speedup",
        "Max VRAM (GB)",
        *[k.upper() for k in quality_cols],
    ]

    sections = [
        f"# Experiment Summary: `{dataset}` (`{split}`)\n",
        "## 1. Overall Comparison\n",
        _markdown_table(headers, md_rows),
        "\n## 2. By-Category Breakdown\n",
    ]

    categories = KONTEXT_CATEGORIES if dataset == "kontext_bench" else PIE_CATEGORIES
    for cat in categories:
        cat_rows: list[list[str]] = []
        for it in items:
            c_perf = it["perf"].get("by_category_mean_ms", {}).get(cat, {})
            c_met = it["metrics"].get("by_category", {}).get(cat, {})
            if not c_perf and not c_met:
                continue
            line = [
                f"`{it['exp_id']}`",
                str(it["meta"].get("method", "")),
                str(c_met.get("count") or c_perf.get("count") or "-"),
                _fmt(c_perf.get("total_ms"), 1),
                _fmt(c_perf.get("denoise_ms"), 1),
            ]
            for qk in quality_cols:
                digits = 2 if qk.endswith("psnr") else 4
                line.append(_fmt(c_met.get(qk), digits))
            cat_rows.append(line)

        if cat_rows:
            cat_headers = ["Exp ID", "Method", "N", "Total (ms)", "Denoise (ms)", *[k.upper() for k in quality_cols]]
            sections.append(f"### Category: `{cat}`\n")
            sections.append(_markdown_table(cat_headers, cat_rows))
            sections.append("")

    markdown_text = "\n".join(sections)

    if output_prefix is not None:
        output_prefix.parent.mkdir(parents=True, exist_ok=True)
        md_path = output_prefix.with_suffix(".md")
        csv_path = output_prefix.with_suffix(".csv")
        md_path.write_text(markdown_text, encoding="utf-8")
        with csv_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(flat_rows[0].keys()))
            writer.writeheader()
            writer.writerows(flat_rows)
        print(f"[Summarize] Wrote {md_path} and {csv_path}")

    return markdown_text, flat_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Scan experiments/ and export Markdown & CSV comparison tables.")
    parser.add_argument("--experiments-dir", type=str, default="experiments")
    parser.add_argument("--dataset", choices=list(VALID_DATASETS), required=True)
    parser.add_argument("--split", choices=list(VALID_SPLITS), default="subset")
    parser.add_argument("--exp-ids", nargs="*", default=None, help="Optional subset of exp_ids to include.")
    parser.add_argument(
        "--out",
        type=str,
        default=None,
        help="Optional output path prefix (writes `<out>.md` and `<out>.csv`).",
    )
    args = parser.parse_args()

    out_prefix = Path(args.out) if args.out else None
    md, _ = summarize_dataset_split(
        experiments_dir=Path(args.experiments_dir),
        dataset=args.dataset,
        split=args.split,
        exp_ids=args.exp_ids,
        output_prefix=out_prefix,
    )
    print(md)


if __name__ == "__main__":
    main()
