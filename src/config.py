from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge `override` into a copy of `base`."""
    merged = deepcopy(base)
    for key, value in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = deepcopy(value)
    return merged


def _parse_scalar(raw: str) -> Any:
    """Parse CLI override string value via YAML safe_load (handles bool/int/float/null/lists)."""
    return yaml.safe_load(raw)


def apply_dot_overrides(
    cfg: dict[str, Any],
    overrides: dict[str, Any] | list[str] | None,
) -> dict[str, Any]:
    """Apply dot-separated key overrides such as `pipeline.num_inference_steps=25`."""
    if not overrides:
        return cfg

    result = deepcopy(cfg)
    items: list[tuple[str, Any]] = []
    if isinstance(overrides, dict):
        items = list(overrides.items())
    else:
        for entry in overrides:
            if "=" not in entry:
                raise ValueError(f"Invalid override '{entry}', expected 'key.subkey=value'.")
            k, v = entry.split("=", 1)
            items.append((k.strip(), _parse_scalar(v.strip())))

    for dotted_key, value in items:
        parts = dotted_key.split(".")
        cursor = result
        for part in parts[:-1]:
            if part not in cursor or not isinstance(cursor[part], dict):
                cursor[part] = {}
            cursor = cursor[part]
        cursor[parts[-1]] = value

    return result


def load_config(
    config_source: str | Path | dict[str, Any],
    overrides: dict[str, Any] | list[str] | None = None,
) -> dict[str, Any]:
    """
    Load a YAML config file with recursive `_base_` inheritance support.

    Example:
        cfg = load_config("configs/methods/zyy.yaml", overrides=["pipeline.num_inference_steps=25"])
    """
    if isinstance(config_source, dict):
        return apply_dot_overrides(deepcopy(config_source), overrides)

    path = Path(config_source).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        raw_cfg = yaml.safe_load(f) or {}

    if not isinstance(raw_cfg, dict):
        raise ValueError(f"Top-level YAML structure in {path} must be a mapping.")

    base_ref = raw_cfg.pop("_base_", None)
    if base_ref is not None:
        base_refs = [base_ref] if isinstance(base_ref, str) else list(base_ref)
        accumulated: dict[str, Any] = {}
        for ref in base_refs:
            parent_path = (path.parent / ref).resolve()
            parent_cfg = load_config(parent_path)
            accumulated = _deep_merge(accumulated, parent_cfg)
        cfg = _deep_merge(accumulated, raw_cfg)
    else:
        cfg = raw_cfg

    return apply_dot_overrides(cfg, overrides)
