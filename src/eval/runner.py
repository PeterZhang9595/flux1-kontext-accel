from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from benchmarks.dataset import KONTEXT_CATEGORIES, PIE_CATEGORIES, load_manifest
from src.eval.backbones import EvalBackbones
from src.eval.fidelity_metrics import compute_fidelity_vs_baseline
from src.eval.pie_metrics import compute_pie_metrics


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _resolve_image_path(exp_dir: Path, raw_path: str) -> Path:
    p = Path(raw_path)
    return p if p.is_absolute() else (exp_dir / p)


def find_latest_baseline_dir(
    experiments_root: Path,
    dataset: str,
    split: str,
    exclude_dir: Path | None = None,
) -> Path | None:
    """Locate the most recent `baseline` experiment matching `(dataset, split)`."""
    if not experiments_root.exists():
        return None
    candidates: list[Path] = []
    for sub in sorted(experiments_root.iterdir(), reverse=True):
        if not sub.is_dir():
            continue
        if exclude_dir is not None and sub.resolve() == exclude_dir.resolve():
            continue
        meta_file = sub / "exp_meta.json"
        if not meta_file.exists():
            continue
        try:
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        if (
            meta.get("method") == "baseline"
            and meta.get("dataset") == dataset
            and meta.get("split") == split
            and (sub / "records.jsonl").exists()
        ):
            candidates.append(sub)
    return candidates[0] if candidates else None


def _aggregate_metric_rows(
    rows: list[dict[str, Any]],
    metric_keys: list[str],
    category_order: tuple[str, ...],
) -> tuple[dict[str, float | None], dict[str, dict[str, Any]]]:
    overall: dict[str, float | None] = {}
    for k in metric_keys:
        vals = [float(r[k]) for r in rows if r.get(k) is not None]
        overall[k] = round(float(np.mean(vals)), 5) if vals else None

    by_cat_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_cat_rows[str(r.get("category", "unknown"))].append(r)

    ordered_cats = [c for c in category_order if c in by_cat_rows]
    for c in sorted(by_cat_rows.keys()):
        if c not in ordered_cats:
            ordered_cats.append(c)

    by_category: dict[str, dict[str, Any]] = {}
    has_bg_metrics = "bg_psnr" in metric_keys
    for cat in ordered_cats:
        c_rows = by_cat_rows[cat]
        entry: dict[str, Any] = {"count": len(c_rows)}
        if has_bg_metrics:
            entry["bg_valid_count"] = sum(1 for r in c_rows if r.get("bg_psnr") is not None)
        for k in metric_keys:
            vals = [float(r[k]) for r in c_rows if r.get(k) is not None]
            entry[k] = round(float(np.mean(vals)), 5) if vals else None
        by_category[cat] = entry

    return overall, by_category


def evaluate_experiment(
    exp_dir: str | Path,
    baseline_dir: str | Path | None = None,
    *,
    data_root: str | Path = "benchmarks/data",
    batch_size: int = 32,
    device: str = "cuda",
) -> dict[str, Any]:
    """
    Offline quality evaluation entrypoint for one experiment folder under `experiments/<exp_id>/`.

    - Computes Group A (Accel vs. Baseline: PSNR, SSIM, LPIPS-alex, CLIP-I, DINOv2) on BOTH datasets
      whenever a Baseline experiment is matched (skipped when evaluating the Baseline itself).
    - Computes Group B & C on PIE-Bench++ (`clip_t`, `d_clip`, `aspacc_clip`, `bg_psnr`, `bg_ssim`, `bg_lpips`).
    - Outputs `per_sample_metrics.jsonl` and `metrics.json` (with `overall` + `by_category` grouping).
    """
    exp_path = Path(exp_dir).resolve()
    meta_path = exp_path / "exp_meta.json"
    records_path = exp_path / "records.jsonl"
    if not meta_path.exists() or not records_path.exists():
        raise FileNotFoundError(f"Experiment directory missing exp_meta.json or records.jsonl: {exp_path}")

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    records = _read_jsonl(records_path)
    if not records:
        raise ValueError(f"No sample records found in {records_path}.")

    dataset = str(meta["dataset"])
    split = str(meta["split"])
    method = str(meta.get("method", "unknown"))
    is_baseline = method == "baseline"

    # Resolve baseline directory for Group A fidelity metrics
    base_path: Path | None = None
    if baseline_dir is not None:
        base_path = Path(baseline_dir).resolve()
        if base_path == exp_path:
            base_path = None
    elif not is_baseline:
        base_path = find_latest_baseline_dir(
            experiments_root=exp_path.parent,
            dataset=dataset,
            split=split,
            exclude_dir=exp_path,
        )

    backbones = EvalBackbones(device=device)
    per_sample_rows: list[dict[str, Any]] = [
        {
            "sample_id": str(rec["sample_id"]),
            "category": str(rec.get("category", "unknown")),
        }
        for rec in records
    ]
    metric_keys: list[str] = []

    # Group A: Accel vs. Baseline fidelity (both benchmarks)
    if base_path is not None:
        base_records_path = base_path / "records.jsonl"
        if not base_records_path.exists():
            raise FileNotFoundError(f"Baseline records.jsonl not found: {base_records_path}")
        base_by_id = {str(r["sample_id"]): r for r in _read_jsonl(base_records_path)}

        accel_img_paths: list[Path] = []
        base_img_paths: list[Path] = []
        matched_indices: list[int] = []
        for idx, rec in enumerate(records):
            sid = str(rec["sample_id"])
            if sid not in base_by_id:
                continue
            accel_img_paths.append(_resolve_image_path(exp_path, rec["gen_image_path"]))
            base_img_paths.append(_resolve_image_path(base_path, base_by_id[sid]["gen_image_path"]))
            matched_indices.append(idx)

        if matched_indices:
            fidelity_scores = compute_fidelity_vs_baseline(
                accel_image_paths=accel_img_paths,
                baseline_image_paths=base_img_paths,
                backbones=backbones,
                batch_size=batch_size,
            )
            for row_idx, scores in zip(matched_indices, fidelity_scores):
                per_sample_rows[row_idx].update(scores)
            metric_keys.extend(["psnr", "ssim", "lpips", "clip_i", "dino_v2"])
    elif not is_baseline:
        print(
            f"[Warning] No matching baseline experiment found for ({dataset}, {split}). "
            "Skipping Group A (Accel vs. Baseline) metrics. Pass `--baseline-dir` to compute them."
        )

    # Group B & C: PIE-Bench++ dedicated editing & background preservation metrics
    if dataset == "pie_bench_pp":
        manifest_path = records[0].get("manifest_path")
        manifest_samples = load_manifest(
            dataset=dataset,
            split=split,
            data_root=data_root,
            manifest_path=manifest_path if manifest_path and Path(manifest_path).exists() else None,
        )
        manifest_by_id = {s.sample_id: s for s in manifest_samples}
        pie_scores = compute_pie_metrics(
            records=records,
            manifest_by_id=manifest_by_id,
            exp_dir=exp_path,
            backbones=backbones,
            batch_size=batch_size,
        )
        for row, scores in zip(per_sample_rows, pie_scores):
            row.update(scores)
        metric_keys.extend(["clip_t", "d_clip", "aspacc_clip", "bg_psnr", "bg_ssim", "bg_lpips"])

    # Write per-sample metrics JSONL
    per_sample_out = exp_path / "per_sample_metrics.jsonl"
    with per_sample_out.open("w", encoding="utf-8") as f:
        for row in per_sample_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    category_order = KONTEXT_CATEGORIES if dataset == "kontext_bench" else PIE_CATEGORIES
    overall, by_category = _aggregate_metric_rows(per_sample_rows, metric_keys, category_order)

    baseline_exp_id = base_path.name if base_path is not None else None
    metrics_summary = {
        "exp_id": meta.get("exp_id", exp_path.name),
        "method": method,
        "dataset": dataset,
        "split": split,
        "baseline_exp_id": baseline_exp_id,
        "num_samples": len(per_sample_rows),
        "eval_models": backbones.metadata(),
        "overall": overall,
        "by_category": by_category,
    }
    if "bg_psnr" in metric_keys:
        metrics_summary["bg_valid_count"] = sum(1 for r in per_sample_rows if r.get("bg_psnr") is not None)

    metrics_out = exp_path / "metrics.json"
    with metrics_out.open("w", encoding="utf-8") as f:
        json.dump(metrics_summary, f, indent=2, ensure_ascii=False)

    # Record baseline link back into exp_meta.json for traceability
    if baseline_exp_id is not None and meta.get("baseline_exp_id") != baseline_exp_id:
        meta["baseline_exp_id"] = baseline_exp_id
        meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    return metrics_summary
