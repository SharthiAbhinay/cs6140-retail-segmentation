"""Fallback analysis (proposal Section 3.4): learning curves for per-cluster models.

For each k-means cluster, a fixed random 25% "core" of its series is always in training and is
the evaluation set. More of the cluster's series are added (50%, 75%, 100%) and the core's test
MASE is recorded. Error that keeps falling as data grows means per-cluster models are
variance-limited, i.e. partitioning costs too much data.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .fc_features import origin_indices
from .metrics import actuals, mase_scale, point_metrics
from .models import lgb_fit_predict_other, rows_to_wide
from .utils import Timer


def run_learning_curves(ctx):
    cfg, log = ctx.cfg, ctx.logger
    lc = cfg["learning_curve"]
    j = lc["origin_index"]
    T = cfg["test_starts"][j]
    tr, va, te = origin_indices(ctx.panel, cfg, j)
    yt, scale = actuals(ctx.data.Y, T, ctx.h), mase_scale(ctx.data.Y, T)
    rng = np.random.default_rng(cfg["seed"])
    fractions = sorted(lc["fractions"])
    rows = []
    log.info("Learning curves (origin %d).", j + 1)
    with Timer() as t:
        for c in sorted(np.unique(ctx.kmeans)):
            members = rng.permutation(np.nonzero(ctx.kmeans == c)[0])
            n_core = max(1, int(round(fractions[0] * len(members))))
            core = members[:n_core]
            te_core = te[np.isin(ctx.S[te], core)]
            for f in fractions:
                train_series = members[:max(n_core, int(round(f * len(members))))]
                sel = lambda idx: idx[np.isin(ctx.S[idx], train_series)]  # noqa: E731
                pred, best, _ = lgb_fit_predict_other(ctx.panel, sel(tr), sel(va), te_core, ctx.feats["lgb"],
                                                      ctx.base_params, ctx.es, refit=ctx.refit)
                wide = rows_to_wide(ctx.panel, te_core, pred, ctx.n, T, ctx.h)
                m = point_metrics(yt[core], wide[core], scale[core])
                rows.append({"cluster": int(c), "fraction": f, "n_train_series": len(train_series),
                             "n_eval_series": n_core, "core_mase": float(np.nanmean(m["mase"])),
                             "best_iteration": best})
                log.info("  cluster %d, fraction %.2f: core MASE %.4f", c, f, rows[-1]["core_mase"])
    df = pd.DataFrame(rows)
    df.to_csv(ctx.dirs["tables"] / "learning_curves.csv", index=False)
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for c, g in df.groupby("cluster"):
        ax.plot(g["fraction"], g["core_mase"], marker="o", label=f"cluster {c}")
    ax.set(xlabel="fraction of the cluster's series used for training", ylabel="test MASE on fixed core series",
           title="Per-cluster learning curves")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(ctx.dirs["figures"] / "learning_curves.png", dpi=150)
    plt.close(fig)
    log.info("Learning curves finished in %.1f min.", t.seconds / 60)
    return df
