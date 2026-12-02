from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from benchmarks.dataset import VALID_DATASETS, VALID_SPLITS
from scripts.exp_utils import find_latest_exp_dir
from src.eval.runner import evaluate_experiment


def run_eval_cli(
    *,
    exp_dir: str | None = None,
    baseline_dir: str | None = None,
    method: str | None = None,
    tag: str | None = None,
    dataset: str = "kontext_bench",
    split: str = "subset",
    experiments_dir: str = "experiments",
    data_root: str = "benchmarks/data",
    batch_size: int = 32,
    device: str = "cuda",
) -> list[dict]:
    """Resolve one or more target experiment folders and execute offline evaluation."""
    target_dirs: list[Path] = []
    if exp_dir is not None:
        p = Path(exp_dir)
        target_dirs.append(p if p.exists() else Path(experiments_dir) / exp_dir)
    else:
        datasets = list(VALID_DATASETS) if dataset == "all" else [dataset]
        for ds in datasets:
            found = find_latest_exp_dir(
                experiments_dir=experiments_dir,
                dataset=ds,
                split=split,
                method=method,
                tag=tag,
            )
            if found is None:
                raise FileNotFoundError(
                    f"No experiment found in '{experiments_dir}' for "
                    f"(dataset={ds}, split={split}, method={method}, tag={tag})."
                )
            target_dirs.append(found)

    summaries: list[dict] = []
    for target in target_dirs:
        print(f"[Eval] Evaluating {target} ...")
        summary = evaluate_experiment(
            exp_dir=target,
            baseline_dir=baseline_dir,
            data_root=data_root,
            batch_size=batch_size,
            device=device,
        )
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        summaries.append(summary)
    return summaries


def build_eval_arg_parser(
    *,
    default_split: str = "subset",
    default_dataset: str = "kontext_bench",
    lock_split: bool = False,
    description: str = "Unified offline image quality & editing evaluation runner.",
) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--exp-dir",
        type=str,
        default=None,
        help="Experiment directory or exp_id under experiments/. If omitted, auto-picks latest matching run.",
    )
    parser.add_argument(
        "--baseline-dir",
        type=str,
        default=None,
        help="Optional explicit baseline experiment directory (auto-matched by dataset+split if omitted).",
    )
    parser.add_argument("--method", type=str, default=None, help="Filter method when auto-selecting latest exp.")
    parser.add_argument("--tag", type=str, default=None, help="Filter tag when auto-selecting latest exp.")
    parser.add_argument("--dataset", choices=[*VALID_DATASETS, "all"], default=default_dataset)
    if not lock_split:
        parser.add_argument("--split", choices=list(VALID_SPLITS), default=default_split)
    parser.add_argument("--experiments-dir", type=str, default="experiments")
    parser.add_argument("--data-root", type=str, default="benchmarks/data")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", type=str, default="cuda")
    return parser


def main() -> None:
    parser = build_eval_arg_parser()
    args = parser.parse_args()
    run_eval_cli(
        exp_dir=args.exp_dir,
        baseline_dir=args.baseline_dir,
        method=args.method,
        tag=args.tag,
        dataset=args.dataset,
        split=args.split,
        experiments_dir=args.experiments_dir,
        data_root=args.data_root,
        batch_size=args.batch_size,
        device=args.device,
    )


if __name__ == "__main__":
    main()
