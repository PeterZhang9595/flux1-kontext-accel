from __future__ import annotations

import argparse
import difflib
import json
import os
import re
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from io import BytesIO
from pathlib import Path
from typing import Any

from PIL import Image

from benchmarks.build_splits import build_dataset_splits

DEFAULT_HF_ENDPOINT = "https://hf-mirror.com"

# Official 10 configs in UB-CVML-Group/PIE_Bench_pp (total = 700 rows)
PIE_BENCH_PP_CONFIGS: tuple[tuple[str, int], ...] = (
    ("0_random_140", 0),
    ("1_change_object_80", 1),
    ("2_add_object_80", 2),
    ("3_delete_object_80", 3),
    ("4_change_attribute_content_40", 4),
    ("5_change_attribute_pose_40", 5),
    ("6_change_attribute_color_40", 6),
    ("7_change_attribute_material_40", 7),
    ("8_change_background_80", 8),
    ("9_change_style_80", 9),
)

_EDITING_TYPE_ID_TO_NAME: dict[int, str] = {
    0: "random_editing",
    1: "change_object",
    2: "add_object",
    3: "delete_object",
    4: "change_content",
    5: "change_pose",
    6: "change_color",
    7: "change_material",
    8: "change_background",
    9: "change_style",
}

_FINE_TYPE_TO_MAJOR: dict[str, str] = {
    # Object-level edits (1, 2, 3)
    "change_object": "object_level",
    "add_object": "object_level",
    "delete_object": "object_level",
    "object": "object_level",
    "add": "object_level",
    "delete": "object_level",
    # Attribute-level edits (4, 5, 6, 7)
    "change_content": "attribute_level",
    "change_pose": "attribute_level",
    "change_color": "attribute_level",
    "change_material": "attribute_level",
    "content": "attribute_level",
    "pose": "attribute_level",
    "color": "attribute_level",
    "material": "attribute_level",
    "random_editing": "attribute_level",
    # Image-level / scene edits (8, 9)
    "change_background": "image_level",
    "change_style": "image_level",
    "background": "image_level",
    "style": "image_level",
}


def _clean_whitespace(text: str) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"\s+([,.;:!?])", r"\1", text)
    return text


def strip_brackets(prompt: str) -> str:
    """Remove PIE-Bench++ square-bracket markers `[...]` while preserving inner text."""
    return _clean_whitespace(prompt.replace("[", "").replace("]", ""))


def map_pie_category(
    editing_type_id: Any = None,
    editing_type: Any = None,
    edit_action: dict[str, Any] | None = None,
) -> tuple[str, str]:
    """
    Return `(major_category, fine_editing_type)`.
    `major_category` is strictly one of: `object_level` | `attribute_level` | `image_level`.
    For `0_random_140` (`editing_type_id == 0`), determines `major_category` by majority vote of
    `edit_type` values inside `edit_action`.
    """
    fine_name = ""
    if editing_type is not None and str(editing_type).strip():
        fine_name = str(editing_type).strip().lower().replace(" ", "_").replace("-", "_")
    elif editing_type_id is not None:
        try:
            fine_name = _EDITING_TYPE_ID_TO_NAME.get(int(editing_type_id), "random_editing")
        except (ValueError, TypeError):
            fine_name = str(editing_type_id).strip().lower()
    else:
        fine_name = "random_editing"

    if fine_name == "random_editing" and edit_action:
        votes: Counter[str] = Counter()
        for spec in edit_action.values():
            et = spec.get("edit_type")
            if et is not None and int(et) in _EDITING_TYPE_ID_TO_NAME and int(et) != 0:
                sub_name = _EDITING_TYPE_ID_TO_NAME[int(et)]
                votes[_FINE_TYPE_TO_MAJOR[sub_name]] += 1
        if votes:
            # Deterministic tie-break: object_level > attribute_level > image_level
            best = max(votes.items(), key=lambda kv: (kv[1], kv[0]))[0]
            return best, fine_name

    if fine_name in _FINE_TYPE_TO_MAJOR:
        return _FINE_TYPE_TO_MAJOR[fine_name], fine_name

    if any(k in fine_name for k in ("object", "add", "delete", "remove")):
        return "object_level", fine_name
    if any(k in fine_name for k in ("background", "style", "scene")):
        return "image_level", fine_name
    return "attribute_level", fine_name


def _replace_phrase_once(text: str, target: str, replacement: str) -> str:
    """Replace one occurrence of `target` (preferring bracketed `[target]`) in `text`."""
    bracketed = f"[{target}]"
    if bracketed in text:
        return strip_brackets(text.replace(bracketed, replacement, 1))
    pattern = re.compile(rf"(?i)(?<!\w){re.escape(target)}(?!\w)")
    replaced, count = pattern.subn(replacement, strip_brackets(text), count=1)
    if count > 0:
        return _clean_whitespace(replaced)
    return _clean_whitespace(strip_brackets(text).replace(target, replacement, 1))


def build_reverted_prompts_and_instruction(
    raw_original_prompt: str,
    raw_editing_prompt: str,
    *,
    edit_action: dict[str, Any] | None = None,
    explicit_instruction: str | None = None,
    explicit_reverted: list[str] | None = None,
) -> tuple[str, str, str, list[str]]:
    """
    Build clean `(original_prompt, editing_prompt, instruction, reverted_prompts)` for PIE-Bench++.

    Primary path uses `UB-CVML-Group/PIE_Bench_pp`'s structured `edit_action` dict:
      - `action == "+"`: phrase added -> revert by removing phrase from `target_prompt`
      - `action == "-"`: phrase deleted -> revert by reinserting phrase at `position` into `target_prompt`
      - `action == "<orig>"`: phrase replaced `<orig>` -> revert by replacing phrase back with `<orig>`
    """
    clean_src = strip_brackets(raw_original_prompt)
    clean_tgt = strip_brackets(raw_editing_prompt)

    change_phrases: list[str] = []
    reverted_prompts: list[str] = []

    if explicit_reverted:
        reverted_prompts = [strip_brackets(p) for p in explicit_reverted if str(p).strip()]

    # Primary path: official PIE-Bench++ `edit_action` dictionary
    if edit_action and isinstance(edit_action, dict):
        tgt_words = clean_tgt.split()
        for phrase, spec in edit_action.items():
            phrase_str = str(phrase).strip()
            action = str(spec.get("action", "")).strip()
            pos = spec.get("position")

            if action == "+":
                change_phrases.append(f"add '{phrase_str}'")
                if not explicit_reverted:
                    rev = _replace_phrase_once(raw_editing_prompt, phrase_str, "")
                    if rev and rev != clean_tgt:
                        reverted_prompts.append(rev)
            elif action == "-":
                change_phrases.append(f"remove '{phrase_str}'")
                if not explicit_reverted:
                    insert_at = min(max(int(pos), 0), len(tgt_words)) if isinstance(pos, int) else len(tgt_words)
                    rev = _clean_whitespace(" ".join(tgt_words[:insert_at] + [phrase_str] + tgt_words[insert_at:]))
                    if rev and rev != clean_tgt:
                        reverted_prompts.append(rev)
            elif action:
                change_phrases.append(f"replace '{action}' with '{phrase_str}'")
                if not explicit_reverted:
                    rev = _replace_phrase_once(raw_editing_prompt, phrase_str, action)
                    if rev and rev != clean_tgt:
                        reverted_prompts.append(rev)

    # Fallback path: word-level SequenceMatcher diff when edit_action is unavailable
    if not reverted_prompts:
        src_words = clean_src.split()
        tgt_words = clean_tgt.split()
        matcher = difflib.SequenceMatcher(a=src_words, b=tgt_words)
        for tag, i1, i2, j1, j2 in matcher.get_opcodes():
            if tag == "equal":
                continue
            s_seg = " ".join(src_words[i1:i2]).strip()
            t_seg = " ".join(tgt_words[j1:j2]).strip()
            if tag == "replace" and s_seg and t_seg:
                change_phrases.append(f"replace '{s_seg}' with '{t_seg}'")
            elif tag == "insert" and t_seg:
                change_phrases.append(f"add '{t_seg}'")
            elif tag == "delete" and s_seg:
                change_phrases.append(f"remove '{s_seg}'")

            rev = _clean_whitespace(" ".join(tgt_words[:j1] + src_words[i1:i2] + tgt_words[j2:]))
            if rev and rev != clean_tgt:
                reverted_prompts.append(rev)

    if not reverted_prompts:
        reverted_prompts = [clean_src]

    if explicit_instruction and str(explicit_instruction).strip():
        instruction = str(explicit_instruction).strip()
    elif change_phrases:
        edits = "; ".join(change_phrases)
        instruction = f"Edit the image: {edits}. Target scene: {clean_tgt}"
    else:
        instruction = f"Edit the image to match the description: {clean_tgt}"

    return clean_src, clean_tgt, instruction, reverted_prompts


def _download_file(url: str, dst: Path, retries: int = 3, timeout: int = 120) -> Path:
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


def _extract_image(img_obj: Any, dst: Path) -> tuple[int, int]:
    if dst.exists():
        with Image.open(dst) as existing:
            return existing.size

    dst.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(img_obj, Image.Image):
        rgb = img_obj.convert("RGB")
        rgb.save(dst, format="PNG")
        return rgb.size
    if isinstance(img_obj, dict) and img_obj.get("bytes") is not None:
        with Image.open(BytesIO(img_obj["bytes"])) as im:
            rgb = im.convert("RGB")
            rgb.save(dst, format="PNG")
            return rgb.size
    if isinstance(img_obj, (bytes, bytearray)):
        with Image.open(BytesIO(img_obj)) as im:
            rgb = im.convert("RGB")
            rgb.save(dst, format="PNG")
            return rgb.size
    raise ValueError(f"Unsupported PIE-Bench++ image field: {type(img_obj).__name__}")


def prepare_pie_bench_pp(
    data_root: str | Path = "benchmarks/data",
    repo_id: str = "UB-CVML-Group/PIE_Bench_pp",
    hf_endpoint: str | None = None,
    local_dir: str | Path | None = None,
    subset_size: int = 100,
    smoketest_size: int = 10,
    split_seed: int = 42,
    workers: int = 5,
    keep_parquets: bool = False,
) -> Path:
    """
    Download all 10 Parquet splits of `UB-CVML-Group/PIE_Bench_pp` from HF mirror (or read from
    `--local-dir`), unpack 700 512x512 PNG images, parse `edit_action` into natural Kontext instructions
    and arXiv:2406.00985v3 `reverted_prompts`, map into 3 major categories, and build full/subset/smoketest manifests.
    """
    import pyarrow.parquet as pq

    endpoint = (hf_endpoint or os.environ.get("HF_ENDPOINT") or DEFAULT_HF_ENDPOINT).rstrip("/")
    out_dir = Path(data_root) / "pie_bench_pp"
    images_dir = out_dir / "images"
    parquet_dir = Path(local_dir) if local_dir is not None else (out_dir / "_parquets")
    images_dir.mkdir(parents=True, exist_ok=True)
    parquet_dir.mkdir(parents=True, exist_ok=True)

    # 1. Download any missing parquet files directly from HF mirror
    if local_dir is None:
        print(f"[PIE-Bench++] Downloading 10 parquet splits from {endpoint} ...")
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {}
            for cfg_name, _ in PIE_BENCH_PP_CONFIGS:
                dst = parquet_dir / f"{cfg_name}.parquet"
                url = f"{endpoint}/datasets/{repo_id}/resolve/main/{cfg_name}/V1-00000-of-00001.parquet"
                futures[pool.submit(_download_file, url, dst)] = cfg_name
            for fut in as_completed(futures):
                fut.result()

    # 2. Unpack all 10 parquets in deterministic order
    manifest_rows: list[dict[str, Any]] = []
    global_idx = 0

    for cfg_name, type_id in PIE_BENCH_PP_CONFIGS:
        pq_path = parquet_dir / f"{cfg_name}.parquet"
        if not pq_path.exists():
            alt = parquet_dir / cfg_name / "V1-00000-of-00001.parquet"
            if alt.exists():
                pq_path = alt
            else:
                raise FileNotFoundError(f"Missing PIE-Bench++ parquet file: {pq_path}")

        table = pq.read_table(pq_path)
        cols = table.column_names
        for i in range(table.num_rows):
            row = {k: table[k][i].as_py() for k in cols}
            raw_id = row.get("id") or f"{type_id}_{i:04d}"
            sample_id = f"pie_{str(raw_id).replace('/', '_')}"
            rel_img_path = f"images/{sample_id}.png"
            abs_img_path = out_dir / rel_img_path

            w, h = _extract_image(row["image"], abs_img_path)

            raw_src = str(row.get("source_prompt") or row.get("original_prompt") or "")
            raw_tgt = str(row.get("target_prompt") or row.get("editing_prompt") or "")
            ea_raw = row.get("edit_action")
            edit_action = json.loads(ea_raw) if isinstance(ea_raw, str) and ea_raw.strip() else (ea_raw or {})

            clean_src, clean_tgt, instruction, reverted_prompts = build_reverted_prompts_and_instruction(
                raw_original_prompt=raw_src,
                raw_editing_prompt=raw_tgt,
                edit_action=edit_action,
            )

            major_cat, fine_type = map_pie_category(editing_type_id=type_id, edit_action=edit_action)

            manifest_rows.append(
                {
                    "sample_id": sample_id,
                    "sample_idx": global_idx,
                    "dataset": "pie_bench_pp",
                    "image_path": rel_img_path,
                    "instruction": instruction,
                    "original_prompt": clean_src,
                    "editing_prompt": clean_tgt,
                    "reverted_prompts": reverted_prompts,
                    "num_aspects": len(reverted_prompts),
                    "category": major_cat,
                    "editing_type": fine_type,
                    "editing_type_id": type_id,
                    "mask_rle": row.get("mask"),
                    "width": w,
                    "height": h,
                }
            )
            global_idx += 1

    full_path = out_dir / "manifest_full.jsonl"
    with full_path.open("w", encoding="utf-8") as f:
        for item in manifest_rows:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    if local_dir is None and not keep_parquets and parquet_dir.exists():
        import shutil

        shutil.rmtree(parquet_dir, ignore_errors=True)

    summary = build_dataset_splits(
        dataset="pie_bench_pp",
        data_root=data_root,
        subset_size=subset_size,
        smoketest_size=smoketest_size,
        seed=split_seed,
    )
    print(f"[PIE-Bench++] Saved {len(manifest_rows)} tasks -> {full_path}")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return full_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and prepare PIE-Bench++ manifests & splits.")
    parser.add_argument("--data-root", type=str, default="benchmarks/data")
    parser.add_argument("--repo-id", type=str, default="UB-CVML-Group/PIE_Bench_pp")
    parser.add_argument("--hf-endpoint", type=str, default=None, help=f"HF mirror URL (default: {DEFAULT_HF_ENDPOINT}).")
    parser.add_argument("--local-dir", type=str, default=None, help="Optional local parquet directory.")
    parser.add_argument("--subset-size", type=int, default=100)
    parser.add_argument("--smoketest-size", type=int, default=10)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--keep-parquets", action="store_true", help="Keep downloaded raw parquet files.")
    args = parser.parse_args()

    prepare_pie_bench_pp(
        data_root=args.data_root,
        repo_id=args.repo_id,
        hf_endpoint=args.hf_endpoint,
        local_dir=args.local_dir,
        subset_size=args.subset_size,
        smoketest_size=args.smoketest_size,
        split_seed=args.split_seed,
        workers=args.workers,
        keep_parquets=args.keep_parquets,
    )


if __name__ == "__main__":
    main()
