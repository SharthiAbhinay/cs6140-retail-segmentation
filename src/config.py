"""Configuration loading."""
from __future__ import annotations

import copy
from pathlib import Path

import yaml


def _deep_update(base: dict, update: dict) -> dict:
    for key, value in update.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _deep_update(base[key], value)
        else:
            base[key] = copy.deepcopy(value)
    return base


def load_config(path: str, store: str | None = None, fast: bool = False) -> dict:
    """Load the YAML config, apply --store and --fast overrides, and resolve paths."""
    path = Path(path).resolve()
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if store:
        cfg["store"] = store
    if fast:
        _deep_update(cfg, cfg.get("fast_overrides", {}))
    cfg["fast"] = bool(fast)
    root = path.parent
    if fast:
        # Keep quick trial runs separate so they are never mistaken for (or reused as) final results.
        cfg["results_dir"] = cfg["results_dir"].rstrip("/\\") + "_fast"
    for key in ("data_dir", "processed_dir", "results_dir"):
        cfg[key] = str((root / cfg[key]).resolve())
    return cfg
