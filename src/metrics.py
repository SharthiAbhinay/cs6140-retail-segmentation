"""Forecast metrics (proposal Section 3.3): RMSE, MASE, and pinball loss, per series."""
from __future__ import annotations

import numpy as np
import pandas as pd


def mase_scale(Y: np.ndarray, start_day: int, m: int = 7) -> np.ndarray:
    """Per-series in-sample MAE of the seasonal naive method (lag m) on days < start_day.

    Series with a zero scale (constant history) get NaN and are excluded from MASE averages.
    """
    hist = Y[:, : start_day - 1].astype(np.float64)
    diff = np.abs(hist[:, m:] - hist[:, :-m])
    with np.errstate(invalid="ignore"):
        scale = np.nanmean(np.where(np.isnan(diff), np.nan, diff), axis=1)
    scale[~np.isfinite(scale) | (scale == 0)] = np.nan
    return scale


def actuals(Y: np.ndarray, test_start: int, horizon: int) -> np.ndarray:
    return Y[:, test_start - 1: test_start - 1 + horizon].astype(np.float64)


def point_metrics(y_true: np.ndarray, y_pred: np.ndarray, scale: np.ndarray) -> pd.DataFrame:
    """Per-series metrics for a point forecast. Arrays are (n_series, horizon)."""
    err = y_true - y_pred
    mae = np.mean(np.abs(err), axis=1)
    return pd.DataFrame({
        "mase": mae / scale,
        "rmse": np.sqrt(np.mean(err ** 2, axis=1)),
        "mae": mae,
        "sse": np.sum(err ** 2, axis=1),
        "pinball_50": 0.5 * mae,
    })


def pinball(y_true: np.ndarray, q_pred: np.ndarray, q: float) -> np.ndarray:
    diff = y_true - q_pred
    return np.mean(np.maximum(q * diff, (q - 1.0) * diff), axis=1)


def rows_mase(series: np.ndarray, y: np.ndarray, pred: np.ndarray, scale: np.ndarray) -> float:
    """Mean per-series MASE computed from long-format rows (used for model selection on validation)."""
    err = pd.Series(np.abs(y - pred)).groupby(series).mean()
    vals = err.to_numpy() / scale[err.index.to_numpy()]
    return float(np.nanmean(vals))
