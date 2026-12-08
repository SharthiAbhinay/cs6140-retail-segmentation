"""Generate a small synthetic dataset in the exact M5 file format.

Used only to check that the pipeline runs end-to-end (it is NOT the project data):
    python tools/make_synthetic_m5.py
    python run.py --config config_synthetic.yaml --fast
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

N_DAYS = 1969            # calendar length in M5 (sales file has 1941 days)
N_SALES_DAYS = 1941
STORES = {"CA_1": "CA", "TX_1": "TX"}
DEPTS = {"FOODS_1": 20, "FOODS_2": 20, "FOODS_3": 30, "HOUSEHOLD_1": 25, "HOUSEHOLD_2": 25, "HOBBIES_1": 10}


def main(out_dir="data/synthetic", seed=0):
    rng = np.random.default_rng(seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    dates = pd.date_range("2011-01-29", periods=N_DAYS, freq="D")
    wm_yr_wk = 11101 + np.arange(N_DAYS) // 7
    events = np.where(rng.random(N_DAYS) < 0.03, rng.choice(["Sporting", "Cultural", "National", "Religious"], N_DAYS), None)
    cal = pd.DataFrame({
        "date": dates.strftime("%Y-%m-%d"), "wm_yr_wk": wm_yr_wk, "weekday": dates.day_name(),
        "wday": (dates.dayofweek + 2) % 7 + 1, "month": dates.month, "year": dates.year,
        "d": [f"d_{i}" for i in range(1, N_DAYS + 1)],
        "event_name_1": np.where(events == None, None, "Event"), "event_type_1": events,  # noqa: E711
        "event_name_2": None, "event_type_2": None,
        "snap_CA": (dates.day <= 10).astype(int), "snap_TX": ((dates.day >= 5) & (dates.day <= 15)).astype(int),
        "snap_WI": ((dates.day >= 2) & (dates.day <= 16)).astype(int),
    })
    cal.to_csv(out / "calendar.csv", index=False)

    items = []
    for dept, n in DEPTS.items():
        for k in range(1, n + 1):
            items.append((f"{dept}_{k:03d}", dept, dept.rsplit("_", 1)[0]))

    sales_rows, price_rows = [], []
    t = np.arange(N_SALES_DAYS)
    wday = cal["wday"].to_numpy()[:N_SALES_DAYS]
    n_weeks = wm_yr_wk.max() - wm_yr_wk.min() + 1
    for store, state in STORES.items():
        for item_id, dept, cat in items:
            intermittent = cat == "HOUSEHOLD" and rng.random() < 0.7 or rng.random() < 0.15
            base = rng.uniform(0.05, 0.6) if intermittent else rng.uniform(1.5, 25)
            launch = 0 if rng.random() < 0.8 else int(rng.integers(100, 1700))
            weekly_price = np.round(rng.uniform(1, 20) * (1 + 0.002 * np.arange(n_weeks)), 2)
            promo = rng.random(n_weeks) < 0.05
            weekly_price = np.where(promo, np.round(weekly_price * 0.8, 2), weekly_price)
            day_price = weekly_price[wm_yr_wk[:N_SALES_DAYS] - wm_yr_wk.min()]
            season = 1 + 0.3 * np.sin(2 * np.pi * wday / 7) * (0 if intermittent else 1)
            trend = 1 + rng.normal(0, 0.3) * t / N_SALES_DAYS
            lam = np.clip(base * season * trend * (day_price.mean() / day_price) ** 1.5, 0.01, None)
            y = rng.poisson(lam).astype(int)
            y[:launch] = 0
            sales_rows.append([f"{item_id}_{store}_evaluation", item_id, dept, cat, store, state] + y.tolist())
            first_week = wm_yr_wk[launch]
            for w in range(first_week, wm_yr_wk.max() + 1):
                price_rows.append((store, item_id, int(w), float(weekly_price[w - wm_yr_wk.min()])))

    cols = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"] + [f"d_{i}" for i in range(1, N_SALES_DAYS + 1)]
    pd.DataFrame(sales_rows, columns=cols).to_csv(out / "sales_train_evaluation.csv", index=False)
    pd.DataFrame(price_rows, columns=["store_id", "item_id", "wm_yr_wk", "sell_price"]).to_csv(
        out / "sell_prices.csv", index=False)
    print(f"Synthetic M5-format data written to {out.resolve()}")


if __name__ == "__main__":
    main()
