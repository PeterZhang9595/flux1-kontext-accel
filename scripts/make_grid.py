from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def _load_jsonl_map(path: Path, key: str = "sample_id") -> dict[str, dict[str, Any]]:
    mapping: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return mapping
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                row = json.loads(line)
                mapping[str(row[key])] = row
    return mapping


def _fit_tile(img: Image.Image, tile_size: int) -> Image.Image:
    im = img.convert("RGB")
    im.thumbnail((tile_size, tile_size), Image.Resampling.BICUBIC)
    canvas = Image.new("RGB", (tile_size, tile_size), color=(245, 245, 245))
    ox = (tile_size - im.width) // 2
    oy = (tile_size - im.height) // 2
    canvas.paste(im, (ox, oy))
    return canvas


def make_comparison_grid(
    exp_dirs: list[Path],
    output_path: Path,
    sample_ids: list[str] | None = None,
    num_samples: int = 5,
    tile_size: int = 384,
) -> Path:
    """
    Build a horizontal comparison grid `[Source | Exp_1 | Exp_2 | ...]` across selected `sample_id`s,
    annotated with method name, latency (`total_ms`), and LPIPS / PSNR if available.
    """
    if not exp_dirs:
        raise ValueError("Provide at least one experiment directory.")

    loaded = []
    for ed in exp_dirs:
        meta = json.loads((ed / "exp_meta.json").read_text(encoding="utf-8"))
        records = _load_jsonl_map(ed / "records.jsonl")
        perfs = _load_jsonl_map(ed / "per_sample_perf.jsonl")
        metrics = _load_jsonl_map(ed / "per_sample_metrics.jsonl")
        loaded.append({"dir": ed, "meta": meta, "records": records, "perfs": perfs, "metrics": metrics})

    if sample_ids:
        selected_ids = list(sample_ids)
    else:
        common = list(loaded[0]["records"].keys())
        for item in loaded[1:]:
            common = [sid for sid in common if sid in item["records"]]
        selected_ids = common[:num_samples]

    if not selected_ids:
        raise ValueError("No overlapping sample_ids found across the given experiments.")

    header_h = 46
    pad = 8
    cols = 1 + len(loaded)  # Source + N experiments
    rows = len(selected_ids)

    grid_w = cols * tile_size + (cols + 1) * pad
    grid_h = rows * (tile_size + header_h) + (rows + 1) * pad
    canvas = Image.new("RGB", (grid_w, grid_h), color=(255, 255, 255))
    draw = ImageDraw.Draw(canvas)

    for r_idx, sid in enumerate(selected_ids):
        y_top = pad + r_idx * (tile_size + header_h + pad)
        first_rec = loaded[0]["records"][sid]

        # Column 0: Source image
        src_path = Path(first_rec["source_image_path"])
        src_label = f"Source | {sid} ({first_rec.get('category', '')})"
        draw.text((pad + 4, y_top + 4), src_label[:52], fill=(20, 20, 20))
        prompt_preview = str(first_rec.get("prompt", ""))[:52]
        draw.text((pad + 4, y_top + 22), prompt_preview, fill=(90, 90, 90))
        if src_path.exists():
            with Image.open(src_path) as im_s:
                canvas.paste(_fit_tile(im_s, tile_size), (pad, y_top + header_h))

        # Columns 1..N: Experiment outputs
        for c_idx, item in enumerate(loaded, start=1):
            x_left = pad + c_idx * (tile_size + pad)
            rec = item["records"].get(sid)
            perf = item["perfs"].get(sid, {})
            met = item["metrics"].get(sid, {})
            method = item["meta"].get("method", item["dir"].name)
            tag = item["meta"].get("tag", "")

            tot_ms = perf.get("timings_ms", {}).get("total_ms")
            line1 = f"{method}/{tag}" + (f" | {tot_ms / 1000.0:.2f}s" if tot_ms else "")
            line2_parts = []
            if met.get("psnr") is not None:
                line2_parts.append(f"PSNR:{met['psnr']:.2f}")
            if met.get("lpips") is not None:
                line2_parts.append(f"LPIPS:{met['lpips']:.3f}")
            if met.get("aspacc_clip") is not None:
                line2_parts.append(f"AspAcc:{met['aspacc_clip']:.2f}")
            draw.text((x_left + 4, y_top + 4), line1[:52], fill=(20, 20, 20))
            draw.text((x_left + 4, y_top + 22), " ".join(line2_parts)[:52], fill=(70, 70, 70))

            if rec is not None:
                gen_path = Path(rec["gen_image_path"])
                if not gen_path.is_absolute():
                    gen_path = item["dir"] / gen_path
                if gen_path.exists():
                    with Image.open(gen_path) as im_g:
                        canvas.paste(_fit_tile(im_g, tile_size), (x_left, y_top + header_h))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path, format="PNG")
    print(f"[Grid] Saved comparison grid ({rows} rows x {cols} cols) -> {output_path}")
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Create side-by-side qualitative comparison grids from experiments/.")
    parser.add_argument("--exp-dirs", nargs="+", required=True, help="Experiment directories (e.g. baseline zyy lzx).")
    parser.add_argument("--sample-ids", nargs="*", default=None, help="Specific sample_ids to plot.")
    parser.add_argument("--num-samples", type=int, default=5, help="Number of samples if --sample-ids omitted.")
    parser.add_argument("--tile-size", type=int, default=384)
    parser.add_argument("--out", type=str, required=True, help="Output PNG path.")
    args = parser.parse_args()

    make_comparison_grid(
        exp_dirs=[Path(p) for p in args.exp_dirs],
        output_path=Path(args.out),
        sample_ids=args.sample_ids,
        num_samples=args.num_samples,
        tile_size=args.tile_size,
    )


if __name__ == "__main__":
    main()
