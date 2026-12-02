from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.run_eval import build_eval_arg_parser, run_eval_cli


def main() -> None:
    parser = build_eval_arg_parser(
        default_split="subset",
        default_dataset="all",
        lock_split=True,
        description="Balanced subset offline quality evaluation runner (100 samples/dataset).",
    )
    args = parser.parse_args()
    run_eval_cli(
        exp_dir=args.exp_dir,
        baseline_dir=args.baseline_dir,
        method=args.method,
        tag=args.tag,
        dataset=args.dataset,
        split="subset",
        experiments_dir=args.experiments_dir,
        data_root=args.data_root,
        batch_size=args.batch_size,
        device=args.device,
    )


if __name__ == "__main__":
    main()
