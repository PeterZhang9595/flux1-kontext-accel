from __future__ import annotations

import argparse
import json
import os
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from PIL import Image

from benchmarks.build_splits import build_dataset_splits

DEFAULT_HF_ENDPOINT = "https://hf-mirror.com"

# Map official Kontext-Bench category labels to canonical snake_case keys
_KONTEXT_CAT_MAP: dict[str, str] = {
    "instruction editing - local": "local",
    "local": "local",
    "instruction editing - global": "global",
    "global": "global",
    "character reference": "character_ref",
    "character_ref": "character_ref",
    "style reference": "style_ref",
    "style_ref": "style_ref",
    "text editing": "text_editing",
    "text_editing": "text_editing",
}


def normalize_kontext_category(raw_cat: str) -> str:
    key = str(raw_cat).strip().lower()
    if key in _KONTEXT_CAT_MAP:
        return _KONTEXT_CAT_MAP[key]
    if "local" in key:
        return "local"
    if "global" in key:
        return "global"
    if "character" in key:
        return "character_ref"
    if "style" in key:
        return "style_ref"
    if "text" in key:
        return "text_editing"
    return key.replace(" ", "_").replace("-", "_")


def _download_file(url: str, dst: Path, retries: int = 3, timeout: int = 60) -> Path:
    if dst.exists() and dst.stat().st_size > 0:
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    last_err: Exception | None = None
    for _ in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "flux1-kontext-accel/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp, tmp.open("wb") as out:
                while True:
                    chunk = resp.read(1 << 16)
                    if not chunk:
                        break
                    out.write(chunk)
            tmp.replace(dst)
            return dst
        except Exception as exc:
            last_err = exc
            if tmp.exists():
                tmp.unlink(missing_ok=True)
    raise RuntimeError(f"Failed to download {url}: {last_err}") from last_err


def prepare_kontext_bench(
    data_root: str | Path = "benchmarks/data",
    repo_id: str = "black-forest-labs/kontext-bench",
    hf_endpoint: str | None = None,
    hf_split: str = "test",
    local_dir: str | Path | None = None,
    subset_size: int = 100,
    smoketest_size: int = 10,
    split_seed: int = 42,
    workers: int = 8,
) -> Path:
    """
    Download `black-forest-labs/kontext-bench` directly from HF mirror (no `datasets` library required)
    or load from `--local-dir`, save the 108 unique source images, write `manifest_full.jsonl`,
    and build balanced `manifest_subset.jsonl` (100) and `manifest_smoketest.jsonl` (10).
    """
    endpoint = (hf_endpoint or os.environ.get("HF_ENDPOINT") or DEFAULT_HF_ENDPOINT).rstrip("/")
    out_dir = Path(data_root) / "kontext_bench"
    images_dir = out_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load metadata.jsonl (1,026 rows)
    if local_dir is not None:
        local_meta = Path(local_dir) / hf_split / "metadata.jsonl"
        if not local_meta.exists():
            local_meta = Path(local_dir) / "metadata.jsonl"
        meta_lines = local_meta.read_text(encoding="utf-8").splitlines()
    else:
        meta_url = f"{endpoint}/datasets/{repo_id}/resolve/main/{hf_split}/metadata.jsonl"
        req = urllib.request.Request(meta_url, headers={"User-Agent": "flux1-kontext-accel/1.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            meta_lines = resp.read().decode("utf-8").splitlines()

    raw_rows = [json.loads(line) for line in meta_lines if line.strip()]

    # 2. Download or copy the 108 unique source images in parallel
    unique_files: dict[str, Path] = {}
    for row in raw_rows:
        rel_name = str(row["file_name"]).replace("\\", "/")
        img_name = Path(rel_name).name
        unique_files[rel_name] = images_dir / img_name

    if local_dir is not None:
        import shutil

        for rel_name, dst in unique_files.items():
            if not dst.exists():
                src_cand = Path(local_dir) / hf_split / rel_name
                if not src_cand.exists():
                    src_cand = Path(local_dir) / rel_name
                shutil.copy2(src_cand, dst)
    else:
        print(f"[Kontext-Bench] Downloading {len(unique_files)} unique source images from {endpoint} ...")
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(
                    _download_file,
                    f"{endpoint}/datasets/{repo_id}/resolve/main/{hf_split}/{rel_name}",
                    dst,
                ): rel_name
                for rel_name, dst in unique_files.items()
            }
            done_cnt = 0
            for fut in as_completed(futures):
                fut.result()
                done_cnt += 1
                if done_cnt % 25 == 0 or done_cnt == len(futures):
                    print(f"  [Kontext-Bench] Downloaded {done_cnt}/{len(futures)} images")

    # 3. Read image sizes once & build manifest_full.jsonl
    size_cache: dict[str, tuple[int, int]] = {}
    for rel_name, dst in unique_files.items():
        with Image.open(dst) as im:
            size_cache[Path(rel_name).name] = im.size

    manifest_rows: list[dict[str, Any]] = []
    for idx, row in enumerate(raw_rows):
        key = str(row.get("key") or f"{idx:04d}")
        img_idx = str(row.get("image_idx") or row.get("img_idx") or key.split("_")[0])
        img_name = Path(str(row["file_name"]).replace("\\", "/")).name
        w, h = size_cache[img_name]

        manifest_rows.append(
            {
                "sample_id": f"kb_{key}",
                "sample_idx": idx,
                "dataset": "kontext_bench",
                "image_path": f"images/{img_name}",
                "instruction": str(row["instruction"]).strip(),
                "category": normalize_kontext_category(row.get("category", "local")),
                "width": w,
                "height": h,
                "image_idx": img_idx,
                "prompt_idx": str(row.get("prompt_idx", "")),
            }
        )

    full_path = out_dir / "manifest_full.jsonl"
    with full_path.open("w", encoding="utf-8") as f:
        for item in manifest_rows:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    summary = build_dataset_splits(
        dataset="kontext_bench",
        data_root=data_root,
        subset_size=subset_size,
        smoketest_size=smoketest_size,
        seed=split_seed,
    )
    print(f"[Kontext-Bench] Saved {len(manifest_rows)} tasks ({len(size_cache)} unique images) -> {full_path}")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return full_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and prepare Kontext-Bench manifests & splits.")
    parser.add_argument("--data-root", type=str, default="benchmarks/data")
    parser.add_argument("--repo-id", type=str, default="black-forest-labs/kontext-bench")
    parser.add_argument("--hf-endpoint", type=str, default=None, help=f"HF mirror URL (default: {DEFAULT_HF_ENDPOINT}).")
    parser.add_argument("--hf-split", type=str, default="test")
    parser.add_argument("--local-dir", type=str, default=None, help="Optional local dataset directory.")
    parser.add_argument("--subset-size", type=int, default=100)
    parser.add_argument("--smoketest-size", type=int, default=10)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    prepare_kontext_bench(
        data_root=args.data_root,
        repo_id=args.repo_id,
        hf_endpoint=args.hf_endpoint,
        hf_split=args.hf_split,
        local_dir=args.local_dir,
        subset_size=args.subset_size,
        smoketest_size=args.smoketest_size,
        split_seed=args.split_seed,
        workers=args.workers,
    )


if __name__ == "__main__":
    main()
