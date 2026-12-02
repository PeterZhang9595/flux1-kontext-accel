from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

from benchmarks.dataset import KONTEXT_CATEGORIES, PIE_CATEGORIES, VALID_DATASETS


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _allocate_balanced_quotas(counts: dict[str, int], target_total: int) -> dict[str, int]:
    """Allocate `target_total` samples as evenly as possible across non-empty categories."""
    categories = [cat for cat, cnt in counts.items() if cnt > 0]
    total_avail = sum(counts[c] for c in categories)
    target = min(target_total, total_avail)

    quotas = {c: 0 for c in categories}
    remaining = target
    while remaining > 0:
        elig = [c for c in categories if quotas[c] < counts[c]]
        if not elig:
            break
        share = max(1, remaining // len(elig))
        for c in elig:
            if remaining <= 0:
                break
            take = min(share, counts[c] - quotas[c], remaining)
            quotas[c] += take
            remaining -= take
    return quotas


def stratified_sample(
    rows: list[dict[str, Any]],
    target_size: int,
    category_order: tuple[str, ...],
    seed: int = 42,
) -> list[dict[str, Any]]:
    """
    Deterministic, category-balanced stratified sampling.
    Within each category, interleaves secondary strata (e.g., `num_aspects` or aspect ratio bucket)
    so both `subset` (100) and `smoketest` (10) stay diverse and representative.
    """
    rng = random.Random(seed)
    by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_cat[str(row["category"])].append(row)

    ordered_cats = [c for c in category_order if c in by_cat]
    for c in sorted(by_cat.keys()):
        if c not in ordered_cats:
            ordered_cats.append(c)

    counts = {c: len(by_cat[c]) for c in ordered_cats}
    quotas = _allocate_balanced_quotas(counts, target_size)

    selected: list[dict[str, Any]] = []
    for cat in ordered_cats:
        quota = quotas.get(cat, 0)
        if quota <= 0:
            continue
        pool = list(by_cat[cat])

        # Secondary stratification: balance num_aspects (PIE++) or orientation (Kontext)
        sub_buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for item in pool:
            if item.get("num_aspects") is not None:
                sub_key = f"asp_{min(int(item['num_aspects']), 3)}"
            else:
                w = int(item.get("width", 1024))
                h = int(item.get("height", 1024))
                sub_key = "square" if abs(w - h) <= 64 else ("landscape" if w > h else "portrait")
            sub_buckets[sub_key].append(item)

        for bucket_rows in sub_buckets.values():
            rng.shuffle(bucket_rows)

        # Round-robin pick across secondary buckets for diversity
        bucket_keys = sorted(sub_buckets.keys())
        picked_cat: list[dict[str, Any]] = []
        while len(picked_cat) < quota:
            progressed = False
            for bk in bucket_keys:
                if sub_buckets[bk] and len(picked_cat) < quota:
                    picked_cat.append(sub_buckets[bk].pop())
                    progressed = True
            if not progressed:
                break
        selected.extend(picked_cat)

    # Preserve canonical sample_idx order so logs & seeds align cleanly with manifest_full
    selected.sort(key=lambda r: int(r.get("sample_idx", 0)))
    return selected


def build_dataset_splits(
    dataset: str,
    data_root: str | Path = "benchmarks/data",
    subset_size: int = 100,
    smoketest_size: int = 10,
    seed: int = 42,
) -> dict[str, Any]:
    """
    Generate `manifest_subset.jsonl` (100 balanced samples) and `manifest_smoketest.jsonl` (10 balanced samples)
    from `manifest_full.jsonl`. Smoketest is sampled from `subset` so every smoketest sample also exists in subset.
    """
    dataset_dir = Path(data_root) / dataset
    full_path = dataset_dir / "manifest_full.jsonl"
    if not full_path.exists():
        raise FileNotFoundError(f"Full manifest not found: {full_path}")

    category_order = KONTEXT_CATEGORIES if dataset == "kontext_bench" else PIE_CATEGORIES
    full_rows = _load_jsonl(full_path)

    # Ensure every row has a canonical sample_idx tied to manifest_full
    for idx, row in enumerate(full_rows):
        row.setdefault("sample_idx", idx)

    subset_rows = stratified_sample(full_rows, target_size=subset_size, category_order=category_order, seed=seed)
    smoketest_rows = stratified_sample(
        subset_rows, target_size=smoketest_size, category_order=category_order, seed=seed + 1
    )

    subset_path = dataset_dir / "manifest_subset.jsonl"
    smoketest_path = dataset_dir / "manifest_smoketest.jsonl"
    _write_jsonl(subset_path, subset_rows)
    _write_jsonl(smoketest_path, smoketest_rows)

    def _dist(rows: list[dict[str, Any]]) -> dict[str, int]:
        d: dict[str, int] = defaultdict(int)
        for r in rows:
            d[str(r["category"])] += 1
        return dict(d)

    summary = {
        "dataset": dataset,
        "full": {"count": len(full_rows), "by_category": _dist(full_rows)},
        "subset": {"count": len(subset_rows), "by_category": _dist(subset_rows), "path": str(subset_path)},
        "smoketest": {"count": len(smoketest_rows), "by_category": _dist(smoketest_rows), "path": str(smoketest_path)},
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Build balanced subset (100) and smoketest (10) splits.")
    parser.add_argument("--dataset", choices=[*VALID_DATASETS, "all"], default="all")
    parser.add_argument("--data-root", type=str, default="benchmarks/data")
    parser.add_argument("--subset-size", type=int, default=100)
    parser.add_argument("--smoketest-size", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    targets = list(VALID_DATASETS) if args.dataset == "all" else [args.dataset]
    for ds in targets:
        summary = build_dataset_splits(
            dataset=ds,
            data_root=args.data_root,
            subset_size=args.subset_size,
            smoketest_size=args.smoketest_size,
            seed=args.seed,
        )
        print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
