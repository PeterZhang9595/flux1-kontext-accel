from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from benchmarks.dataset import VALID_DATASETS
from scripts.run_infer import build_arg_parser, run_inference_for_datasets


def main() -> None:
    parser = build_arg_parser(
        default_split="full",
        default_dataset="kontext_bench",
        lock_split=True,
        description="Full benchmark inference runner (strictly L1-only timing for clean formal benchmarking).",
    )
    args = parser.parse_args()
    datasets = list(VALID_DATASETS) if args.dataset == "all" else [args.dataset]
    run_inference_for_datasets(
        config_path=args.config,
        datasets=datasets,
        split="full",
        tag=args.tag,
        overrides=args.overrides,
        experiments_dir=args.experiments_dir,
        data_root=args.data_root,
        limit=args.limit,
        resume=args.resume,
        # Strictly lock L2/L3 off on full benchmark runs per docs/PROFILING_AND_CONSTRAINTS.md
        denoise_breakdown_timing=False,
        step_level_timing=False,
    )


if __name__ == "__main__":
    main()
