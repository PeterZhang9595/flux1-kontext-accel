from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

# Allow running directly via `python scripts/run_infer.py`
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import yaml

from benchmarks.dataset import (
    VALID_DATASETS,
    VALID_SPLITS,
    AsyncImageSaver,
    SourceImageCache,
    get_manifest_path,
    load_manifest,
)
from scripts.exp_utils import get_git_commit, get_hardware_info, make_exp_id
from src.config import load_config
from src.engine import KontextEngine
from src.eval.perf_aggregator import aggregate_perf_jsonl


def _read_completed_ids(records_path: Path) -> set[str]:
    done: set[str] = set()
    if not records_path.exists():
        return done
    with records_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                done.add(str(json.loads(line)["sample_id"]))
    return done


def _resolve_resume_dir(resume_arg: str, experiments_dir: Path) -> Path:
    candidate = Path(resume_arg)
    if candidate.exists():
        return candidate.resolve()
    nested = experiments_dir / resume_arg
    if nested.exists():
        return nested.resolve()
    raise FileNotFoundError(f"Resume experiment directory not found: {resume_arg}")


def run_inference_for_datasets(
    *,
    config_path: str | Path,
    datasets: list[str],
    split: str,
    tag: str | None = None,
    overrides: list[str] | None = None,
    experiments_dir: str | Path | None = None,
    data_root: str | Path | None = None,
    limit: int | None = None,
    resume: str | None = None,
    denoise_breakdown_timing: bool | None = None,
    step_level_timing: bool | None = None,
) -> list[Path]:
    """
    Run inference on one or more datasets reusing a single loaded `KontextEngine`.
    Creates one self-contained directory `experiments/<exp_id>/` per dataset run.
    """
    if split not in VALID_SPLITS:
        raise ValueError(f"Unsupported split '{split}'. Choose from {VALID_SPLITS}.")
    if resume is not None and len(datasets) > 1:
        raise ValueError("`--resume` can only target a single dataset at a time.")

    override_list = list(overrides or [])
    if denoise_breakdown_timing is not None:
        override_list.append(f"benchmark.denoise_breakdown_timing={'true' if denoise_breakdown_timing else 'false'}")
    if step_level_timing is not None:
        override_list.append(f"benchmark.step_level_timing={'true' if step_level_timing else 'false'}")

    cfg = load_config(config_path, overrides=override_list)
    bench_cfg = cfg.get("benchmark", {})
    exp_root = Path(experiments_dir or bench_cfg.get("experiments_dir", "experiments"))
    ds_root = Path(data_root or bench_cfg.get("data_root", "benchmarks/data"))

    method_name = str(cfg.get("method", {}).get("name", "baseline"))
    exp_tag = tag or str(cfg.get("experiment_name") or method_name)
    warmup_runs = int(bench_cfg.get("warmup_runs", 3))
    timing_flags = {
        "stage_level_timing": bool(bench_cfg.get("stage_level_timing", True)),
        "denoise_breakdown_timing": bool(bench_cfg.get("denoise_breakdown_timing", False)),
        "step_level_timing": bool(bench_cfg.get("step_level_timing", False)),
    }

    # Build engine & warmup ONCE across datasets
    print(f"[Infer] Loading KontextEngine from {config_path} (method={method_name}, split={split})")
    engine = KontextEngine.from_config(cfg)
    if warmup_runs > 0:
        print(f"[Infer] Running {warmup_runs} untimed warmup iterations...")
        engine.warmup(num_runs=warmup_runs)

    created_dirs: list[Path] = []
    source_cache = SourceImageCache(enabled=bool(bench_cfg.get("source_image_mem_cache", True)))
    io_workers = int(bench_cfg.get("io_workers", 4))
    async_save = bool(bench_cfg.get("async_image_save", True))
    save_pie_512 = bool(bench_cfg.get("save_pie_512_copy", True))

    for dataset in datasets:
        manifest_path = get_manifest_path(dataset=dataset, split=split, data_root=ds_root)
        samples = load_manifest(dataset=dataset, split=split, data_root=ds_root, manifest_path=manifest_path)
        if limit is not None and limit > 0:
            samples = samples[:limit]

        if resume is not None:
            exp_dir = _resolve_resume_dir(resume, exp_root)
            exp_id = exp_dir.name
        else:
            exp_id = make_exp_id(method=method_name, tag=exp_tag, dataset=dataset, split=split)
            exp_dir = (exp_root / exp_id).resolve()
            exp_dir.mkdir(parents=True, exist_ok=True)

        images_dir = exp_dir / "images"
        images_512_dir = exp_dir / "images_512"
        images_dir.mkdir(parents=True, exist_ok=True)

        # Save resolved YAML snapshot & metadata
        cfg_snapshot = dict(cfg)
        cfg_snapshot.setdefault("benchmark", {})["dataset"] = dataset
        cfg_snapshot["benchmark"]["split"] = split
        with (exp_dir / "config_resolved.yaml").open("w", encoding="utf-8") as f:
            yaml.safe_dump(cfg_snapshot, f, sort_keys=False, allow_unicode=True)

        meta_path = exp_dir / "exp_meta.json"
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        else:
            meta = {
                "exp_id": exp_id,
                "experiment_name": str(cfg.get("experiment_name", method_name)),
                "method": method_name,
                "tag": exp_tag,
                "dataset": dataset,
                "split": split,
                "manifest_path": str(manifest_path),
                "config_source": str(config_path),
                "cli_overrides": override_list,
                "timing_flags": timing_flags,
                "warmup_runs": warmup_runs,
                "git_commit": get_git_commit(),
                "hardware": get_hardware_info(),
                "started_at": datetime.now().isoformat(timespec="seconds"),
                "finished_at": None,
                "baseline_exp_id": None,
            }
            meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

        records_path = exp_dir / "records.jsonl"
        perf_path = exp_dir / "per_sample_perf.jsonl"
        completed_ids = _read_completed_ids(records_path) if resume is not None else set()

        print(
            f"[Infer] Experiment {exp_id} | dataset={dataset} split={split} "
            f"samples={len(samples)} (skipping {len(completed_ids)} completed)"
        )

        with (
            AsyncImageSaver(max_workers=io_workers, enabled=async_save) as saver,
            records_path.open("a", encoding="utf-8") as rec_f,
            perf_path.open("a", encoding="utf-8") as perf_f,
        ):
            for idx, sample in enumerate(samples, start=1):
                if sample.sample_id in completed_ids:
                    continue

                src_img = source_cache.get(sample.abs_image_path)
                result = engine.generate(
                    image=src_img,
                    prompt=sample.instruction,
                    sample_idx=sample.sample_idx,
                    sample_meta={
                        "sample_id": sample.sample_id,
                        "dataset": dataset,
                        "split": split,
                        "category": sample.category,
                    },
                )

                rel_img = f"images/{sample.sample_id}.png"
                abs_img = images_dir / f"{sample.sample_id}.png"
                rel_img_512: str | None = None
                abs_img_512: Path | None = None
                if dataset == "pie_bench_pp" and save_pie_512:
                    rel_img_512 = f"images_512/{sample.sample_id}.png"
                    abs_img_512 = images_512_dir / f"{sample.sample_id}.png"

                saver.submit(result.image, abs_img, path_512=abs_img_512)

                record_row = {
                    "sample_id": sample.sample_id,
                    "sample_idx": sample.sample_idx,
                    "dataset": dataset,
                    "split": split,
                    "category": sample.category,
                    "manifest_path": str(manifest_path),
                    "source_image_path": str(sample.abs_image_path),
                    "gen_image_path": rel_img,
                    "gen_image_512_path": rel_img_512,
                    "prompt": sample.instruction,
                    "seed": result.seed,
                    "height": result.height,
                    "width": result.width,
                    "num_inference_steps": result.num_inference_steps,
                }
                rec_f.write(json.dumps(record_row, ensure_ascii=False) + "\n")
                rec_f.flush()

                perf_row = {
                    "sample_id": sample.sample_id,
                    "category": sample.category,
                    "height": result.height,
                    "width": result.width,
                    "num_inference_steps": result.num_inference_steps,
                    "seed": result.seed,
                    "timings_ms": {k: round(v, 3) for k, v in result.timings_ms.items()},
                    "denoise_breakdown_ms": {k: round(v, 3) for k, v in result.denoise_breakdown_ms.items()},
                    "step_timings_ms": [round(v, 3) for v in result.step_timings_ms],
                    "peak_vram_gb": round(result.peak_vram_gb, 3),
                    "method_metrics": result.method_metrics,
                }
                perf_f.write(json.dumps(perf_row, ensure_ascii=False) + "\n")
                perf_f.flush()

                if idx % 10 == 0 or idx == len(samples):
                    tot = result.timings_ms.get("total_ms", 0.0)
                    den = result.timings_ms.get("denoise_ms", 0.0)
                    print(
                        f"  [{idx}/{len(samples)}] {sample.sample_id} ({sample.category}) "
                        f"total={tot:.1f}ms denoise={den:.1f}ms vram={result.peak_vram_gb:.2f}GB"
                    )

        # Aggregate perf_summary.json after all samples & background writes complete
        summary = aggregate_perf_jsonl(
            perf_jsonl_path=perf_path,
            output_json_path=exp_dir / "perf_summary.json",
            exp_id=exp_id,
            experiment_name=str(cfg.get("experiment_name", method_name)),
            dataset=dataset,
            split=split,
            warmup_runs=warmup_runs,
            timing_flags=timing_flags,
        )
        meta["finished_at"] = datetime.now().isoformat(timespec="seconds")
        meta["num_samples"] = summary["num_samples"]
        meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

        print(f"[Infer] Done -> {exp_dir}")
        print(f"        mean total_ms={summary['stages_ms'].get('total_ms', {}).get('mean')} | "
              f"denoise_ms={summary['stages_ms'].get('denoise_ms', {}).get('mean')} | "
              f"peak_vram_max={summary['peak_vram_gb'].get('max')}GB")
        created_dirs.append(exp_dir)

    return created_dirs


def build_arg_parser(
    *,
    default_split: str = "subset",
    default_dataset: str = "kontext_bench",
    lock_split: bool = False,
    description: str = "Unified FLUX.1 Kontext inference & profiling runner.",
) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", type=str, required=True, help="YAML config path (e.g. configs/baseline.yaml).")
    parser.add_argument(
        "--dataset",
        choices=[*VALID_DATASETS, "all"],
        default=default_dataset,
        help="Target benchmark dataset or 'all' to run both sequentially.",
    )
    if not lock_split:
        parser.add_argument("--split", choices=list(VALID_SPLITS), default=default_split)
    parser.add_argument("--tag", type=str, default=None, help="Short experiment tag included in exp_id.")
    parser.add_argument("--experiments-dir", type=str, default=None, help="Root directory for experiments/.")
    parser.add_argument("--data-root", type=str, default=None, help="Root directory for benchmarks/data/.")
    parser.add_argument("--limit", type=int, default=None, help="Optional cap on sample count for quick debugging.")
    parser.add_argument("--resume", type=str, default=None, help="Existing exp_id or path to resume interrupted run.")
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        help="Dot-separated YAML override (repeatable), e.g. --set pipeline.num_inference_steps=25",
    )
    if not lock_split:
        parser.add_argument("--denoise-breakdown", dest="denoise_breakdown", action="store_true", default=None)
        parser.add_argument("--no-denoise-breakdown", dest="denoise_breakdown", action="store_false")
        parser.add_argument("--step-timing", dest="step_timing", action="store_true", default=None)
        parser.add_argument("--no-step-timing", dest="step_timing", action="store_false")
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    datasets = list(VALID_DATASETS) if args.dataset == "all" else [args.dataset]
    run_inference_for_datasets(
        config_path=args.config,
        datasets=datasets,
        split=args.split,
        tag=args.tag,
        overrides=args.overrides,
        experiments_dir=args.experiments_dir,
        data_root=args.data_root,
        limit=args.limit,
        resume=args.resume,
        denoise_breakdown_timing=args.denoise_breakdown,
        step_level_timing=args.step_timing,
    )


if __name__ == "__main__":
    main()
