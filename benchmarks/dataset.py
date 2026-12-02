from __future__ import annotations

import json
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

# Canonical category ordering for grouped reporting
KONTEXT_CATEGORIES: tuple[str, ...] = (
    "local",
    "global",
    "character_ref",
    "style_ref",
    "text_editing",
)

PIE_CATEGORIES: tuple[str, ...] = (
    "object_level",
    "attribute_level",
    "image_level",
)

VALID_DATASETS: tuple[str, ...] = ("kontext_bench", "pie_bench_pp")
VALID_SPLITS: tuple[str, ...] = ("smoketest", "subset", "full")


@dataclass
class BenchmarkSample:
    """In-memory representation of one row from `manifest_<split>.jsonl`."""

    sample_id: str
    sample_idx: int
    dataset: str
    image_path: str
    abs_image_path: Path
    instruction: str
    category: str
    width: int
    height: int
    # Optional PIE-Bench++ fields
    original_prompt: str | None = None
    editing_prompt: str | None = None
    reverted_prompts: list[str] = field(default_factory=list)
    num_aspects: int | None = None
    editing_type: str | None = None
    mask_rle: Any = None
    raw: dict[str, Any] = field(default_factory=dict)


def get_manifest_path(
    dataset: str,
    split: str = "full",
    data_root: str | Path = "benchmarks/data",
) -> Path:
    """Resolve `benchmarks/data/<dataset>/manifest_<split>.jsonl`."""
    if dataset not in VALID_DATASETS:
        raise ValueError(f"Unsupported dataset '{dataset}'. Choose from {VALID_DATASETS}.")
    if split not in VALID_SPLITS:
        raise ValueError(f"Unsupported split '{split}'. Choose from {VALID_SPLITS}.")
    return Path(data_root) / dataset / f"manifest_{split}.jsonl"


def load_manifest(
    dataset: str,
    split: str = "full",
    data_root: str | Path = "benchmarks/data",
    manifest_path: str | Path | None = None,
) -> list[BenchmarkSample]:
    """
    Load an entire manifest JSONL into memory once before inference/evaluation.
    Eliminates per-sample glob/JSON overhead during benchmarking loops.
    """
    path = Path(manifest_path) if manifest_path is not None else get_manifest_path(dataset, split, data_root)
    if not path.exists():
        raise FileNotFoundError(
            f"Manifest not found: {path}. "
            f"Run `python -m benchmarks.download_{dataset}` first to prepare the dataset."
        )

    dataset_dir = path.parent
    samples: list[BenchmarkSample] = []
    with path.open("r", encoding="utf-8") as f:
        for line_idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            rel_img = row["image_path"]
            abs_img = Path(rel_img) if Path(rel_img).is_absolute() else (dataset_dir / rel_img)
            samples.append(
                BenchmarkSample(
                    sample_id=str(row["sample_id"]),
                    sample_idx=int(row.get("sample_idx", line_idx)),
                    dataset=str(row.get("dataset", dataset)),
                    image_path=rel_img,
                    abs_image_path=abs_img,
                    instruction=str(row["instruction"]),
                    category=str(row["category"]),
                    width=int(row.get("width", 1024)),
                    height=int(row.get("height", 1024)),
                    original_prompt=row.get("original_prompt"),
                    editing_prompt=row.get("editing_prompt"),
                    reverted_prompts=list(row.get("reverted_prompts") or []),
                    num_aspects=row.get("num_aspects"),
                    editing_type=row.get("editing_type"),
                    mask_rle=row.get("mask_rle"),
                    raw=row,
                )
            )
    return samples


class SourceImageCache:
    """
    In-memory RGB image cache keyed by resolved path.
    Eliminates repeated disk reads / JPEG decoding on Kontext-Bench (108 source images -> 1,026 tasks).
    """

    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled
        self._cache: dict[str, Image.Image] = {}

    def get(self, image_path: str | Path) -> Image.Image:
        key = str(Path(image_path).resolve())
        if self.enabled and key in self._cache:
            return self._cache[key]
        with Image.open(image_path) as im:
            rgb = im.convert("RGB")
        if self.enabled:
            self._cache[key] = rgb
        return rgb

    def clear(self) -> None:
        self._cache.clear()


class AsyncImageSaver:
    """
    Background PNG writer using `ThreadPoolExecutor` so 1024x1024 PNG compression
    never blocks the GPU inference loop or pollutes `StageProfiler` timings.
    """

    def __init__(self, max_workers: int = 4, enabled: bool = True) -> None:
        self.enabled = enabled and max_workers > 0
        self._executor: ThreadPoolExecutor | None = (
            ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="img_saver") if self.enabled else None
        )
        self._futures: list[Future[None]] = []

    @staticmethod
    def _write_task(
        image: Image.Image,
        path: Path,
        path_512: Path | None = None,
    ) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        image.save(path, format="PNG")
        if path_512 is not None:
            path_512.parent.mkdir(parents=True, exist_ok=True)
            resized = image if image.size == (512, 512) else image.resize((512, 512), Image.Resampling.BICUBIC)
            resized.save(path_512, format="PNG")

    def submit(
        self,
        image: Image.Image,
        path: str | Path,
        path_512: str | Path | None = None,
    ) -> None:
        dst = Path(path)
        dst_512 = Path(path_512) if path_512 is not None else None
        if self._executor is None:
            self._write_task(image, dst, dst_512)
            return
        # Copy PIL buffer safely before submitting to worker thread
        self._futures.append(self._executor.submit(self._write_task, image.copy(), dst, dst_512))

    def flush(self) -> None:
        """Wait for all pending writes and propagate any worker exception."""
        for fut in self._futures:
            fut.result()
        self._futures.clear()

    def close(self) -> None:
        try:
            self.flush()
        finally:
            if self._executor is not None:
                self._executor.shutdown(wait=True)
                self._executor = None

    def __enter__(self) -> "AsyncImageSaver":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


def decode_rle_mask(mask_data: Any, height: int = 512, width: int = 512) -> np.ndarray | None:
    """
    Decode PIE-Bench / PIE-Bench++ edit mask into a binary uint8 array of shape `(H, W)` with values `{0, 1}`.

    Supported formats:
    1. PIE-Bench++ space-separated `(start, length)` RLE string, e.g. `"0 513 1023 2 ..."` (0-indexed 1-runs)
    2. PIE-Bench alternating RLE list `[n0, n1, n2, ...]` (0-run first, sum == H * W)
    3. COCO RLE dict `{"size": [H, W], "counts": list[int] | str | bytes}`
    4. Direct 2D binary array / list / PIL Image
    """
    if mask_data is None:
        return None

    # Format 1: Space-separated (start, length) RLE string (UB-CVML-Group/PIE_Bench_pp official format)
    if isinstance(mask_data, str):
        tokens = mask_data.strip().split()
        if not tokens:
            return None
        nums = [int(x) for x in tokens]
        expected = int(height) * int(width)
        flat = np.zeros(expected, dtype=np.uint8)
        if len(nums) % 2 == 0 and all(nums[i] + nums[i + 1] <= expected for i in range(0, len(nums), 2)):
            for i in range(0, len(nums), 2):
                start, length = nums[i], nums[i + 1]
                if length > 0:
                    flat[start : start + length] = 1
            return flat.reshape((int(height), int(width)))
        # Fallback: alternating run lengths encoded as space-separated string
        if sum(nums) == expected:
            pos = 0
            val = 0
            for run in nums:
                if val == 1 and run > 0:
                    flat[pos : pos + run] = 1
                pos += run
                val = 1 - val
            return flat.reshape((int(height), int(width)))
        raise ValueError(f"Unrecognized string mask_rle format (len={len(nums)}, sum={sum(nums)}).")

    # Format 2: Direct PIL Image
    if isinstance(mask_data, Image.Image):
        arr = np.asarray(mask_data.convert("L"))
        return (arr > 127).astype(np.uint8)

    # Format 2: COCO-style RLE dictionary
    if isinstance(mask_data, dict) and "counts" in mask_data:
        h, w = mask_data.get("size", [height, width])
        counts = mask_data["counts"]
        if isinstance(counts, list):
            flat = np.zeros(int(h) * int(w), dtype=np.uint8)
            pos = 0
            val = 0
            for run in counts:
                run = int(run)
                if val == 1 and run > 0:
                    flat[pos : pos + run] = 1
                pos += run
                val = 1 - val
            # COCO uncompressed RLE uses Fortran (column-major) order; PIE-Bench row-major uses order='C'
            order = mask_data.get("order", "C")
            return flat.reshape((int(h), int(w)), order=order)
        # Compressed COCO RLE string/bytes
        try:
            from pycocotools import mask as coco_mask  # type: ignore

            rle = {"size": [int(h), int(w)], "counts": counts.encode("utf-8") if isinstance(counts, str) else counts}
            decoded = coco_mask.decode(rle)
            return (decoded > 0).astype(np.uint8)
        except ImportError as exc:
            raise ImportError(
                "Compressed COCO RLE mask requires `pycocotools`. Install it with `pip install pycocotools`."
            ) from exc

    # Format 3: PIE-Bench alternating RLE list or 2D array
    if isinstance(mask_data, (list, tuple, np.ndarray)):
        arr = np.asarray(mask_data)
        if arr.ndim == 2:
            return (arr > 0).astype(np.uint8)
        if arr.ndim == 1:
            total = int(arr.sum())
            expected = int(height) * int(width)
            if total == expected:
                flat = np.zeros(expected, dtype=np.uint8)
                pos = 0
                val = 0
                for run in arr.tolist():
                    run = int(run)
                    if val == 1 and run > 0:
                        flat[pos : pos + run] = 1
                    pos += run
                    val = 1 - val
                return flat.reshape((int(height), int(width)))
            if arr.size == expected:
                return (arr.reshape((int(height), int(width))) > 0).astype(np.uint8)

    raise ValueError(f"Unsupported mask_rle format: {type(mask_data).__name__}")
