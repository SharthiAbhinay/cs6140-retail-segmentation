"""Statistical comparison of two models (proposal Section 3.3).

For each pair, per-series errors are compared within each cluster: Wilcoxon signed-rank
test, bootstrap 95% CI for the mean difference (resampling series), rank-biserial
effect size, and Holm correction across clusters.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import rankdata, wilcoxon


def holm(pvals) -> np.ndarray:
    p = np.asarray(pvals, dtype=float)
    out = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    idx = np.argsort(p[ok])
    m = ok.sum()
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(idx):
        running = max(running, (m - rank) * p[ok][i])
        adj[i] = min(1.0, running)
    out[ok] = adj
    return out


def rank_biserial(d: np.ndarray) -> float:
    """Matched-pairs rank-biserial correlation; positive means the second model has larger error."""
    d = d[d != 0]
    if len(d) == 0:
        return 0.0
    r = rankdata(np.abs(d))
    return float((r[d > 0].sum() - r[d < 0].sum()) / r.sum())


def paired_compare(err_a: np.ndarray, err_b: np.ndarray, groups: np.ndarray, n_boot: int = 1000,
                   alpha: float = 0.05, seed: int = 0) -> pd.DataFrame:
    """Compare model B against baseline A. diff = err_B - err_A, so negative values favor B."""
    rng = np.random.default_rng(seed)
    diff = err_b - err_a
    ok = np.isfinite(diff)
    rows = []
    for g in ["all"] + sorted(np.unique(groups).tolist()):
        mask = ok if g == "all" else ok & (groups == g)
        d = diff[mask]
        n = len(d)
        row = {"group": str(g), "n_series": n, "mean_A": float(np.mean(err_a[mask])) if n else np.nan,
               "mean_B": float(np.mean(err_b[mask])) if n else np.nan,
               "mean_diff": float(np.mean(d)) if n else np.nan,
               "median_diff": float(np.median(d)) if n else np.nan,
               "share_B_better": float(np.mean(d < 0)) if n else np.nan}
        if n >= 2:
            boot = d[rng.integers(0, n, size=(n_boot, n))].mean(axis=1)
            row["ci_low"], row["ci_high"] = np.quantile(boot, [alpha / 2, 1 - alpha / 2]).tolist()
        else:
            row["ci_low"] = row["ci_high"] = np.nan
        try:
            row["wilcoxon_p"] = float(wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
        except ValueError:
            row["wilcoxon_p"] = np.nan
        row["rank_biserial"] = rank_biserial(d) if n else np.nan
        rows.append(row)
    out = pd.DataFrame(rows)
    grp = out["group"] != "all"
    out["p_holm"] = np.nan
    out.loc[grp, "p_holm"] = holm(out.loc[grp, "wilcoxon_p"].to_numpy())
    out.loc[~grp, "p_holm"] = out.loc[~grp, "wilcoxon_p"]
    return out
