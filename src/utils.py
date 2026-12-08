"""Small helpers: logging, seeds, JSON, timing, output folders."""
from __future__ import annotations

import json
import logging
import os
import random
import time
from pathlib import Path

import numpy as np


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def get_logger(log_path: Path | None = None) -> logging.Logger:
    logger = logging.getLogger("m5seg")
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%H:%M:%S")
    if not any(isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler)
               for h in logger.handlers):
        sh = logging.StreamHandler()
        sh.setFormatter(fmt)
        logger.addHandler(sh)
    if log_path is not None:
        log_path = str(Path(log_path).resolve())
        if not any(isinstance(h, logging.FileHandler) and h.baseFilename == log_path
                   for h in logger.handlers):
            fh = logging.FileHandler(log_path, encoding="utf-8")
            fh.setFormatter(fmt)
            logger.addHandler(fh)
    return logger


def _json_default(obj):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Not JSON serializable: {type(obj)}")


def save_json(obj, path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=_json_default)


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


class Timer:
    def __enter__(self):
        self.start = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.seconds = time.perf_counter() - self.start


def store_dirs(cfg: dict) -> dict:
    """Create and return the output folders for the configured store."""
    root = Path(cfg["results_dir"]) / cfg["store"]
    dirs = {
        "root": root,
        "segmentation": root / "segmentation",
        "predictions": root / "predictions",
        "tables": root / "tables",
        "figures": root / "figures",
        "logs": root / "logs",
    }
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    Path(cfg["processed_dir"]).mkdir(parents=True, exist_ok=True)
    return dirs
