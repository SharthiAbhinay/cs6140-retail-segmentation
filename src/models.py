"""Model building blocks (proposal Section 3.2).

M1 seasonal naive, M2 ridge regression (with residual diagnostics), and LightGBM
fit/refit helpers used by M3-M6, the Tweedie, tuned, and quantile variants, and the
mixture-of-experts experts.
"""
from __future__ import annotations

import inspect

import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.stattools import durbin_watson as sm_durbin_watson

from .metrics import rows_mase


# ---------------------------------------------------------------- helpers
def take(panel: pd.DataFrame, idx: np.ndarray, columns: list) -> pd.DataFrame:
    """Select rows and columns in one copy (avoids copying every panel column first)."""
    return panel.iloc[idx, panel.columns.get_indexer(columns)]


def rows_to_wide(panel: pd.DataFrame, idx: np.ndarray, pred: np.ndarray, n_series: int,
                 test_start: int, horizon: int) -> np.ndarray:
    """Place long-format test predictions into an (n_series, horizon) array."""
    out = np.full((n_series, horizon), np.nan, dtype=np.float64)
    s = panel["series"].to_numpy()[idx]
    d = panel["day"].to_numpy()[idx].astype(int) - test_start
    out[s, d] = pred
    return out


def durbin_watson(resid: np.ndarray) -> float:
    resid = np.asarray(resid, dtype=np.float64)
    return float(sm_durbin_watson(resid)) if np.sum(resid ** 2) > 0 else np.nan


# ---------------------------------------------------------------- M1
def seasonal_naive(Y: np.ndarray, test_start: int, horizon: int) -> np.ndarray:
    """Repeat the final observed week (days test_start-7 .. test_start-1) across the horizon."""
    last_week = Y[:, test_start - 8: test_start - 1].astype(np.float64)
    reps = int(np.ceil(horizon / 7))
    return np.tile(last_week, reps)[:, :horizon]


# ---------------------------------------------------------------- M2
def make_ridge(alpha: float, numeric: list, categorical: list) -> Pipeline:
    pre = ColumnTransformer(
        [("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                           ("scale", StandardScaler())]), numeric),
         ("cat", OneHotEncoder(handle_unknown="ignore"), categorical)],
        sparse_threshold=1.0,
    )
    return Pipeline([("pre", pre), ("ridge", Ridge(alpha=alpha))])


def _ridge_frame(panel, idx, numeric, categorical):
    X = take(panel, idx, numeric + categorical).copy()
    for c in categorical:
        X[c] = X[c].astype(str)
    return X


def ridge_fit_predict(panel, tr, va, te, numeric, categorical, alphas, val_scale, refit=True):
    """Choose alpha on validation MASE, then (optionally) refit on train+validation."""
    Xtr, Xva = _ridge_frame(panel, tr, numeric, categorical), _ridge_frame(panel, va, numeric, categorical)
    ytr, yva = panel["y"].to_numpy()[tr], panel["y"].to_numpy()[va]
    s_va = panel["series"].to_numpy()[va]
    scores = {}
    for a in alphas:
        model = make_ridge(a, numeric, categorical).fit(Xtr, ytr)
        scores[a] = rows_mase(s_va, yva, np.clip(model.predict(Xva), 0, None), val_scale)
    best = min(scores, key=scores.get)
    model = make_ridge(best, numeric, categorical)
    if refit:
        idx = np.concatenate([tr, va])
        model.fit(_ridge_frame(panel, idx, numeric, categorical), panel["y"].to_numpy()[idx])
    else:
        model.fit(Xtr, ytr)
    pred = np.clip(model.predict(_ridge_frame(panel, te, numeric, categorical)), 0, None)
    return pred, model, {"alpha_scores": scores, "best_alpha": best}


def ridge_diagnostics(model, panel, tr, numeric, categorical, fig_path, seed, max_series=300):
    """Durbin-Watson per series and a residuals-vs-fitted plot on training data (sample of series)."""
    rng = np.random.default_rng(seed)
    series = panel["series"].to_numpy()
    uniq = np.unique(series[tr])
    pick = rng.choice(uniq, size=min(max_series, len(uniq)), replace=False)
    sub = tr[np.isin(series[tr], pick)]
    fitted = model.predict(_ridge_frame(panel, sub, numeric, categorical))
    resid = panel["y"].to_numpy()[sub] - fitted
    df = pd.DataFrame({"s": series[sub], "day": panel["day"].to_numpy()[sub], "r": resid})
    dw = df.sort_values(["s", "day"]).groupby("s")["r"].apply(lambda r: durbin_watson(r.to_numpy()))
    # Breusch-Pagan test of homoskedasticity: do squared residuals depend on the fitted values?
    exog = np.column_stack([np.ones_like(fitted), fitted])
    bp_lm, bp_p, _, _ = het_breuschpagan(resid, exog)
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.hexbin(fitted, resid, gridsize=60, bins="log", cmap="viridis")
    ax.axhline(0, color="red", lw=1)
    ax.set(title="Ridge (M2): residuals vs fitted (training sample)", xlabel="fitted", ylabel="residual")
    fig.tight_layout()
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)
    return {"durbin_watson_mean": float(np.nanmean(dw)), "durbin_watson_median": float(np.nanmedian(dw)),
            "share_series_dw_below_1_5": float(np.mean(dw < 1.5)),
            "breusch_pagan_lm": float(bp_lm), "breusch_pagan_p": float(bp_p),
            "n_series_sampled": int(len(pick)), "n_rows": int(len(sub))}


# ---------------------------------------------------------------- LightGBM
def _fit_early_stopping(model, X_train, y_train, X_val, y_val, es_rounds):
    """Fit with early stopping on a validation set, using the API of the installed LightGBM version.

    LightGBM 4.7.0 replaced fit(eval_set=[(X, y)]) with fit(eval_X=X, eval_y=y); older versions only
    accept eval_set. Both give the same model.
    """
    callbacks = [lgb.early_stopping(es_rounds, verbose=False), lgb.log_evaluation(0)]
    if "eval_X" in inspect.signature(model.fit).parameters:
        model.fit(X_train, y_train, eval_X=X_val, eval_y=y_val, callbacks=callbacks)
    else:
        model.fit(X_train, y_train, eval_set=[(X_val, y_val)], callbacks=callbacks)
    return model


def lgb_fit_predict(panel, tr, va, te, features, params, es_rounds, refit=True, predict_val=True):
    """Fit with early stopping on validation; optionally refit on train+val with the chosen tree count.

    Returns (test_pred, val_pred, best_iteration). `te` may be None (selection runs).
    """
    y = panel["y"].to_numpy()
    model = lgb.LGBMRegressor(**params)
    _fit_early_stopping(model, take(panel, tr, features), y[tr], take(panel, va, features), y[va], es_rounds)
    best = int(model.best_iteration_ or params.get("n_estimators", 100))
    val_pred = model.predict(take(panel, va, features), num_iteration=best) if predict_val else None
    test_pred = None
    if te is not None:
        if refit:
            idx = np.concatenate([tr, va])
            final = lgb.LGBMRegressor(**{**params, "n_estimators": best})
            final.fit(take(panel, idx, features), y[idx])
            test_pred = final.predict(take(panel, te, features))
        else:
            test_pred = model.predict(take(panel, te, features), num_iteration=best)
    # Demand is non-negative, so every forecast (including quantiles) is clipped at zero.
    if val_pred is not None:
        val_pred = np.clip(val_pred, 0, None)
    if test_pred is not None:
        test_pred = np.clip(test_pred, 0, None)
    return test_pred, val_pred, best


def lgb_fit_predict_other(panel, tr, va, te_rows, features, params, es_rounds, refit=True, val_rows=None):
    """Like lgb_fit_predict, but predicts an arbitrary set of rows (mixture-of-experts experts, learning curves).

    Returns (test_pred, best_iteration, val_pred). val_pred is the early-stopped model's forecast for
    `val_rows` (None if not requested); it never uses validation targets beyond early stopping.
    """
    y = panel["y"].to_numpy()
    model = lgb.LGBMRegressor(**params)
    _fit_early_stopping(model, take(panel, tr, features), y[tr], take(panel, va, features), y[va], es_rounds)
    best = int(model.best_iteration_ or params.get("n_estimators", 100))
    val_pred = None
    if val_rows is not None:
        val_pred = np.clip(model.predict(take(panel, val_rows, features), num_iteration=best), 0, None)
    if refit:
        idx = np.concatenate([tr, va])
        model = lgb.LGBMRegressor(**{**params, "n_estimators": best})
        model.fit(take(panel, idx, features), y[idx])
        pred = model.predict(take(panel, te_rows, features))
    else:
        pred = model.predict(take(panel, te_rows, features), num_iteration=best)
    return np.clip(pred, 0, None), best, val_pred
