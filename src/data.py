"""Data preparation (proposal Section 3.1).

Loads the three M5 files, keeps one store and the FOODS/HOUSEHOLD categories, trims each
series to start at its first recorded sale, drops series with too little history, and builds
daily price features. Results are cached in data/processed/ so later stages load quickly.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .utils import load_json, save_json

META_COLS = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]


@dataclass
class StoreData:
    meta: pd.DataFrame          # one row per kept series (row i <-> series index i)
    Y: np.ndarray               # (n_series, n_days) unit sales, NaN before first sale
    price: np.ndarray           # (n_series, n_days) daily sell price
    price_ratio: np.ndarray     # price / mean of the previous 8 weeks' prices
    price_change: np.ndarray    # week-over-week relative price change
    calendar: pd.DataFrame      # index = day (1-based): wday, month, event_type, snap
    first_idx: np.ndarray       # 0-based index of each series' first sale

    @property
    def n_series(self) -> int:
        return self.Y.shape[0]

    @property
    def n_days(self) -> int:
        return self.Y.shape[1]


def _read_sales(path: Path, store: str, categories: list, n_days: int) -> pd.DataFrame:
    d_cols = [f"d_{i}" for i in range(1, n_days + 1)]
    dtype = {c: np.float32 for c in d_cols}
    parts = []
    for chunk in pd.read_csv(path, usecols=META_COLS + d_cols, dtype=dtype, chunksize=4000):
        keep = (chunk["store_id"] == store) & chunk["cat_id"].isin(categories)
        if keep.any():
            parts.append(chunk.loc[keep])
    if not parts:
        raise ValueError(f"No series found for store={store} and categories={categories}.")
    sales = pd.concat(parts, ignore_index=True)
    return sales.sort_values("id").reset_index(drop=True)


def _read_prices(path: Path, store: str) -> pd.DataFrame:
    parts = []
    dtype = {"store_id": str, "item_id": str, "wm_yr_wk": np.int32, "sell_price": np.float32}
    for chunk in pd.read_csv(path, dtype=dtype, chunksize=1_000_000):
        parts.append(chunk.loc[chunk["store_id"] == store])
    return pd.concat(parts, ignore_index=True)


def prepare_store_data(cfg: dict, logger) -> StoreData:
    raw = Path(cfg["data_dir"])
    store, n_days = cfg["store"], cfg["n_days"]
    for name in ("sales_train_evaluation.csv", "calendar.csv", "sell_prices.csv"):
        if not (raw / name).exists():
            raise FileNotFoundError(
                f"Missing {raw / name}. Download the M5 files from Kaggle into {raw} (see README)."
            )

    logger.info("Reading sales for store %s ...", store)
    sales = _read_sales(raw / "sales_train_evaluation.csv", store, cfg["categories"], n_days)
    d_cols = [f"d_{i}" for i in range(1, n_days + 1)]
    Y = sales[d_cols].to_numpy(dtype=np.float32)
    meta = sales[META_COLS].rename(columns={"id": "series_id"}).reset_index(drop=True)
    n_before = len(meta)

    # Trim leading zeros: products not yet launched would otherwise look intermittent.
    has_sale = Y > 0
    first_idx = np.where(has_sale.any(axis=1), has_sale.argmax(axis=1), n_days)
    Y[np.arange(n_days)[None, :] < first_idx[:, None]] = np.nan

    # Keep series with enough history before the segmentation cutoff.
    history = (cfg["seg_cutoff"] - 1) - first_idx
    keep = history >= cfg["min_history_days"]
    Y, meta, first_idx = Y[keep], meta.loc[keep].reset_index(drop=True), first_idx[keep]
    logger.info("Series: %d before filtering, %d kept, %d excluded (< %d days of history).",
                n_before, len(meta), n_before - len(meta), cfg["min_history_days"])

    # Calendar features.
    cal = pd.read_csv(raw / "calendar.csv")
    cal["day"] = cal["d"].str[2:].astype(int)
    cal = cal.loc[cal["day"] <= n_days].set_index("day").sort_index()
    state = meta["state_id"].iloc[0]
    calendar = pd.DataFrame({
        "wday": cal["wday"].astype(np.int8),
        "month": cal["month"].astype(np.int8),
        "event_type": cal["event_type_1"].fillna("none").astype(str),
        "snap": cal[f"snap_{state}"].astype(np.int8),
    }, index=cal.index)

    # Price features at weekly level, then mapped to days.
    logger.info("Reading prices ...")
    prices = _read_prices(raw / "sell_prices.csv", store)
    weekly = prices.pivot_table(index="item_id", columns="wm_yr_wk", values="sell_price", aggfunc="mean")
    weekly = weekly.reindex(index=meta["item_id"].to_numpy())
    weekly = weekly.reindex(columns=sorted(weekly.columns))
    w = weekly.to_numpy(dtype=np.float64)
    prev8 = pd.DataFrame(w.T).shift(1).rolling(8, min_periods=1).mean().to_numpy().T
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio_w = w / prev8
        prev1 = np.concatenate([np.full((w.shape[0], 1), np.nan), w[:, :-1]], axis=1)
        change_w = w / prev1 - 1.0
    week_of_day = cal.loc[1:n_days, "wm_yr_wk"].to_numpy()
    col = pd.Index(weekly.columns).get_indexer(week_of_day)

    def to_daily(arr):
        out = np.full((arr.shape[0], n_days), np.nan, dtype=np.float32)
        ok = col >= 0
        out[:, ok] = arr[:, col[ok]]
        return out

    data = StoreData(meta=meta, Y=Y, price=to_daily(w), price_ratio=to_daily(ratio_w),
                     price_change=to_daily(change_w), calendar=calendar, first_idx=first_idx)
    _save(data, cfg)
    save_json({
        "store": store, "categories": cfg["categories"], "n_series_before_filtering": n_before,
        "n_series_kept": len(meta), "n_excluded_short_history": n_before - len(meta),
        "min_history_days": cfg["min_history_days"], "n_days": n_days,
        "departments": meta["dept_id"].value_counts().sort_index().to_dict(),
    }, Path(cfg["processed_dir"]) / f"{store}_report.json")
    return data


def _paths(cfg: dict) -> dict:
    p = Path(cfg["processed_dir"])
    s = cfg["store"]
    return {"npz": p / f"{s}.npz", "meta": p / f"{s}_meta.csv", "cal": p / f"{s}_calendar.csv"}


def _save(data: StoreData, cfg: dict) -> None:
    paths = _paths(cfg)
    np.savez_compressed(paths["npz"], Y=data.Y, price=data.price, price_ratio=data.price_ratio,
                        price_change=data.price_change, first_idx=data.first_idx)
    data.meta.to_csv(paths["meta"], index=False)
    data.calendar.to_csv(paths["cal"])


def load_store_data(cfg: dict) -> StoreData:
    paths = _paths(cfg)
    if not paths["npz"].exists():
        raise FileNotFoundError(f"No processed data for {cfg['store']}. Run the 'prepare' stage first.")
    arr = np.load(paths["npz"])
    meta = pd.read_csv(paths["meta"])
    calendar = pd.read_csv(paths["cal"], index_col=0)
    calendar["event_type"] = calendar["event_type"].astype(str)
    return StoreData(meta=meta, Y=arr["Y"], price=arr["price"], price_ratio=arr["price_ratio"],
                     price_change=arr["price_change"], calendar=calendar, first_idx=arr["first_idx"])


def prep_report(cfg: dict) -> dict:
    return load_json(Path(cfg["processed_dir"]) / f"{cfg['store']}_report.json")
