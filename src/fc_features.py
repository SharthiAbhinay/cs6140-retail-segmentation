"""Forecasting features (proposal Section 3.2, Stage C).

Builds one long table (one row per series-day) used by every model. All sales-based
features are lagged by at least 28 days, so a row in a 28-day test window only uses
sales observed before the forecast origin. Calendar and price features are known in
advance and used directly.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def feature_lists(cfg: dict) -> dict:
    fc = cfg["features"]
    lag_cols = [f"lag_{L}" for L in fc["lags"]]
    roll_cols = []
    for w in fc["roll_windows"]:
        roll_cols += [f"rmean_{w}", f"rstd_{w}"]
    numeric = lag_cols + roll_cols + ["price", "price_ratio", "price_change"]
    return {
        "numeric": numeric,
        # LightGBM: wday/month as integers, event/department/product as categoricals
        "lgb": numeric + ["snap", "wday", "month", "event_type", "dept_id", "item_id"],
        "ridge_numeric": numeric + ["snap"],
        "ridge_categorical": ["wday", "month", "event_type", "dept_id"],
    }


def build_panel(data, cfg: dict, logger) -> pd.DataFrame:
    fc = cfg["features"]
    horizon = cfg["horizon"]
    if min(fc["lags"]) < horizon:
        raise ValueError("All lags must be >= horizon to avoid using test-window information.")
    Y = data.Y
    n, T = Y.shape
    dfY = pd.DataFrame(Y.T)  # days x series
    feats = {}
    for L in fc["lags"]:
        feats[f"lag_{L}"] = dfY.shift(L).to_numpy(dtype=np.float32).T
    base = dfY.shift(horizon)
    for w in fc["roll_windows"]:
        roll = base.rolling(w, min_periods=w)
        feats[f"rmean_{w}"] = roll.mean().to_numpy(dtype=np.float32).T
        feats[f"rstd_{w}"] = roll.std().to_numpy(dtype=np.float32).T
    feats["price"] = data.price
    feats["price_ratio"] = data.price_ratio
    feats["price_change"] = data.price_change

    # A row is usable once the shortest lag exists and the target is observed.
    valid = ~np.isnan(feats[f"lag_{min(fc['lags'])}"]) & ~np.isnan(Y)
    s_idx, t_idx = np.nonzero(valid)
    panel = pd.DataFrame({
        "series": s_idx.astype(np.int32),
        "day": (t_idx + 1).astype(np.int16),
        "y": Y[s_idx, t_idx].astype(np.float32),
    })
    for name, arr in feats.items():
        panel[name] = arr[s_idx, t_idx].astype(np.float32)

    cal = data.calendar.reindex(np.arange(1, T + 1))
    days = panel["day"].to_numpy()
    panel["wday"] = cal["wday"].to_numpy()[days - 1].astype(np.int8)
    panel["month"] = cal["month"].to_numpy()[days - 1].astype(np.int8)
    panel["snap"] = cal["snap"].to_numpy()[days - 1].astype(np.int8)
    event_cats = sorted(cal["event_type"].astype(str).unique())
    panel["event_type"] = pd.Categorical(cal["event_type"].astype(str).to_numpy()[days - 1],
                                         categories=event_cats)
    items = data.meta["item_id"].to_numpy()
    depts = data.meta["dept_id"].to_numpy()
    panel["item_id"] = pd.Categorical(items[s_idx], categories=sorted(np.unique(items)))
    panel["dept_id"] = pd.Categorical(depts[s_idx], categories=sorted(np.unique(depts)))
    panel = panel.sort_values(["series", "day"], kind="stable").reset_index(drop=True)
    logger.info("Feature panel: %s rows x %d columns.", f"{len(panel):,}", panel.shape[1])
    return panel


def origin_indices(panel: pd.DataFrame, cfg: dict, origin: int):
    """Row indices for train / validation / test at one rolling origin."""
    T = cfg["test_starts"][origin]
    h = cfg["horizon"]
    val_start = T - h
    day = panel["day"].to_numpy()
    train = day < val_start
    hist = cfg["features"].get("train_history_days")
    if hist:
        train &= day >= val_start - int(hist)
    val = (day >= val_start) & (day < T)
    test = (day >= T) & (day < T + h)
    return np.nonzero(train)[0], np.nonzero(val)[0], np.nonzero(test)[0]
