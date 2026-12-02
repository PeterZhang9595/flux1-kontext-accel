from __future__ import annotations

import json
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent


def ensure_repo_root() -> Path:
    """Ensure repository root is on `sys.path` when running scripts directly."""
    root_str = str(REPO_ROOT)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    return REPO_ROOT


def sanitize_token(raw: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", str(raw).strip()).strip("_")
    return cleaned or "default"


def make_exp_id(method: str, tag: str, dataset: str, split: str, timestamp: str | None = None) -> str:
    """
    Standard experiment directory name:
    `<YYYYMMDD_HHMMSS>__<method>__<tag>__<dataset>__<split>`
    """
    ts = timestamp or datetime.now().strftime("%Y%m%d_%H%M%S")
    return "__".join(
        [
            ts,
            sanitize_token(method),
            sanitize_token(tag),
            sanitize_token(dataset),
            sanitize_token(split),
        ]
    )


def get_git_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(REPO_ROOT),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


def get_hardware_info() -> dict[str, Any]:
    info: dict[str, Any] = {"device": "cpu"}
    try:
        import torch

        if torch.cuda.is_available():
            idx = torch.cuda.current_device()
            props = torch.cuda.get_device_properties(idx)
            info = {
                "device": "cuda",
                "gpu_name": props.name,
                "vram_gb": round(props.total_memory / (1024**3), 2),
                "torch_version": torch.__version__,
                "cuda_version": torch.version.cuda,
            }
        else:
            info["torch_version"] = torch.__version__
    except Exception:
        pass
    return info


def find_latest_exp_dir(
    experiments_dir: str | Path,
    *,
    dataset: str,
    split: str,
    method: str | None = None,
    tag: str | None = None,
) -> Path | None:
    """Find the most recent experiment folder matching `(dataset, split[, method[, tag]])`."""
    root = Path(experiments_dir)
    if not root.exists():
        return None
    for sub in sorted(root.iterdir(), reverse=True):
        if not sub.is_dir():
            continue
        meta_path = sub / "exp_meta.json"
        if not meta_path.exists():
            continue
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        if meta.get("dataset") != dataset or meta.get("split") != split:
            continue
        if method is not None and meta.get("method") != method:
            continue
        if tag is not None and meta.get("tag") != tag:
            continue
        return sub
    return None
