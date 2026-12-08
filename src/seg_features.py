"""Stage A: per-series segmentation features (proposal Section 3.2).

All features use only days before cfg['seg_cutoff'], so test-period data never
influences how series are grouped.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from statsmodels.tsa.seasonal import STL

FEATURES = ["trend", "seasonal_strength", "intermittency", "cv", "mean_weekly_volume", "acf7"]


def _acf(y: np.ndarray, lag: int) -> float:
    d = y - y.mean()
    denom = np.sum(d * d)
    if denom <= 0 or len(y) <= lag:
        return 0.0
    return float(np.sum(d[lag:] * d[:-lag]) / denom)


def _seasonal_strength(y: np.ndarray) -> float:
    """Strength of weekly seasonality, F_S = max(0, 1 - Var(R) / Var(S + R)) (Hyndman & Athanasopoulos)."""
    if np.allclose(y, y[0]):
        return 0.0
    res = STL(y, period=7, robust=False).fit()
    resid = np.asarray(res.resid)
    seas = np.asarray(res.seasonal)
    var_sr = np.var(seas + resid)
    if var_sr <= 0:
        return 0.0
    return float(max(0.0, 1.0 - np.var(resid) / var_sr))


def compute_raw_features(data, cfg: dict, logger) -> pd.DataFrame:
    cut = cfg["seg_cutoff"] - 1  # number of usable day indices (days 1 .. seg_cutoff-1)
    rows = []
    for i in range(data.n_series):
        y = data.Y[i, :cut]
        y = y[~np.isnan(y)].astype(np.float64)
        t = np.arange(len(y), dtype=np.float64)
        mean = y.mean()
        slope = np.polyfit(t, y, 1)[0]
        rows.append({
            "trend": slope * 365.0 / (mean + 1e-8),  # relative change per year
            "seasonal_strength": _seasonal_strength(y),
            "intermittency": float(np.mean(y == 0)),
            "cv": float(y.std() / mean) if mean > 0 else 0.0,
            "mean_weekly_volume": float(mean * 7.0),
            "acf7": _acf(y, 7),
        })
        if (i + 1) % 500 == 0:
            logger.info("  segmentation features: %d / %d series", i + 1, data.n_series)
    feats = pd.DataFrame(rows)
    feats.insert(0, "series_id", data.meta["series_id"].to_numpy())
    return feats


def transform_features(raw: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Reduce skew before standardization: log1p for heavy-tailed features, winsorize others."""
    seg = cfg["segmentation"]
    out = raw.copy()
    for col in seg.get("log_features", []):
        out[col] = np.log1p(out[col].clip(lower=0))
    for col in seg.get("winsorize_features", []):
        lo, hi = out[col].quantile([0.01, 0.99])
        out[col] = out[col].clip(lo, hi)
    return out
