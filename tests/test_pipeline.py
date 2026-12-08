"""Correctness checks for the pipeline. They need no Kaggle data.

Run with either:
    python tests/test_pipeline.py
    python -m pytest tests
"""
from __future__ import annotations

import copy
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import StoreData  # noqa: E402
from src.fc_features import build_panel, feature_lists, origin_indices  # noqa: E402
from src.metrics import mase_scale, pinball, point_metrics  # noqa: E402
from src.stats_tests import holm, paired_compare, rank_biserial  # noqa: E402

LOG = logging.getLogger("tests")
CFG = {
    "horizon": 28, "test_starts": [1858, 1886, 1914], "seg_cutoff": 1830,
    "features": {"lags": [28, 35, 42, 49], "roll_windows": [7, 28], "train_history_days": None},
}


def _toy_data(n=6, T=1941, seed=0) -> StoreData:
    rng = np.random.default_rng(seed)
    Y = rng.poisson(3, size=(n, T)).astype(np.float32)
    first = np.array([0, 0, 50, 100, 0, 300])[:n]
    for i, f in enumerate(first):
        Y[i, :f] = np.nan
    price = np.full((n, T), 2.0, dtype=np.float32)
    meta = pd.DataFrame({"series_id": [f"S{i}" for i in range(n)], "item_id": [f"I{i}" for i in range(n)],
                         "dept_id": ["FOODS_1"] * (n // 2) + ["HOUSEHOLD_1"] * (n - n // 2)})
    days = np.arange(1, T + 1)
    calendar = pd.DataFrame({"wday": (days % 7) + 1, "month": (days // 30) % 12 + 1,
                             "event_type": "none", "snap": (days % 30 < 10).astype(int)}, index=days)
    return StoreData(meta=meta, Y=Y, price=price, price_ratio=np.ones_like(price),
                     price_change=np.zeros_like(price), calendar=calendar, first_idx=first)


def test_no_test_window_leakage():
    """Features for test rows must not change when test-window sales change."""
    data = _toy_data()
    p1 = build_panel(data, CFG, LOG)
    for j, T in enumerate(CFG["test_starts"]):
        corrupted = copy.deepcopy(data)
        corrupted.Y[:, T - 1:] = 999.0
        p2 = build_panel(corrupted, CFG, LOG)
        _, _, te = origin_indices(p1, CFG, j)
        cols = feature_lists(CFG)["numeric"]
        assert np.allclose(p1.iloc[te][cols].to_numpy(), p2.iloc[te][cols].to_numpy(), equal_nan=True), j


def test_splits_are_ordered_and_disjoint():
    panel = build_panel(_toy_data(), CFG, LOG)
    day = panel["day"].to_numpy()
    for j, T in enumerate(CFG["test_starts"]):
        tr, va, te = origin_indices(panel, CFG, j)
        assert day[tr].max() < day[va].min() <= day[va].max() < day[te].min()
        assert day[va].min() == T - 28 and day[te].min() == T and day[te].max() == T + 27


def test_trimmed_days_are_not_rows():
    data = _toy_data()
    panel = build_panel(data, CFG, LOG)
    first_day = panel.groupby("series")["day"].min().to_numpy()
    assert np.all(first_day >= data.first_idx + 1 + 28)


def test_seasonal_naive_repeats_last_week():
    from src.models import seasonal_naive
    data = _toy_data()
    T = 1858
    f = seasonal_naive(data.Y, T, 28)
    assert f.shape == (data.n_series, 28)
    assert np.allclose(f[:, :7], data.Y[:, T - 8:T - 1]) and np.allclose(f[:, 7:14], f[:, :7])


def test_mase_and_pinball():
    Y = np.tile(np.array([0, 2, 0, 2, 0, 2, 0, 4, 0, 2], dtype=float), (2, 4))
    scale = mase_scale(Y, start_day=21, m=7)
    assert scale.shape == (2,) and np.all(scale > 0)
    y_true = np.array([[1.0, 2.0], [0.0, 0.0]])
    m = point_metrics(y_true, y_true, np.array([1.0, 1.0]))
    assert np.allclose(m["mase"], 0) and np.allclose(m["rmse"], 0)
    pb = pinball(np.array([[10.0]]), np.array([[8.0]]), 0.9)
    assert np.isclose(pb[0], 0.9 * 2.0)
    pb = pinball(np.array([[8.0]]), np.array([[10.0]]), 0.9)
    assert np.isclose(pb[0], 0.1 * 2.0)


def test_constant_history_gets_nan_scale():
    Y = np.ones((1, 40))
    assert np.isnan(mase_scale(Y, start_day=30)[0])


def test_holm_and_effect_size():
    adj = holm([0.01, 0.04, 0.03])
    assert np.allclose(adj, [0.03, 0.06, 0.06])
    assert rank_biserial(np.array([-1.0, -2.0, -3.0])) == -1.0
    assert rank_biserial(np.array([1.0, 2.0])) == 1.0


def test_paired_compare_detects_better_model():
    rng = np.random.default_rng(1)
    a = rng.uniform(0.8, 1.2, 400)
    b = a - 0.05 + rng.normal(0, 0.01, 400)
    groups = np.repeat([0, 1], 200)
    res = paired_compare(a, b, groups, n_boot=300, seed=0)
    overall = res[res["group"] == "all"].iloc[0]
    assert overall["ci_high"] < 0 and overall["mean_diff"] < 0


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"PASS  {t.__name__}")
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"FAIL  {t.__name__}: {e!r}")
    print(f"\n{len(tests) - failed}/{len(tests)} tests passed")
    sys.exit(1 if failed else 0)
