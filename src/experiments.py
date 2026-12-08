"""Stages C, D, and E (proposal Section 3.2).

Every model is trained and evaluated at the same three rolling origins. Test-window
predictions are saved as results/<store>/predictions/<model>.npz (one (n_series, 28)
array per origin), so stages can be resumed and evaluation runs separately.
"""
from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .fc_features import feature_lists, origin_indices
from .metrics import actuals, mase_scale, rows_mase
from .seg_features import FEATURES
from .models import (lgb_fit_predict, lgb_fit_predict_other, ridge_diagnostics,
                     ridge_fit_predict, rows_to_wide, seasonal_naive)
from .utils import Timer, load_json, save_json


def config_fingerprint(cfg: dict) -> str:
    """Short hash of every setting that affects results (paths and the store name are excluded)."""
    keep = {k: v for k, v in cfg.items() if k not in ("data_dir", "processed_dir", "results_dir", "store")}
    return hashlib.sha1(json.dumps(keep, sort_keys=True, default=str).encode()).hexdigest()[:12]


class Context:
    """Everything a model run needs: config, data, feature panel, clusters, and output folders."""

    def __init__(self, cfg, data, panel, clusters, dirs, logger, force=False, redo=()):
        if not (clusters["series_id"].to_numpy() == data.meta["series_id"].to_numpy()).all():
            raise ValueError("clusters.csv does not match the processed data. Re-run 'segment' with --force.")
        self.cfg, self.data, self.panel, self.dirs, self.logger, self.force = cfg, data, panel, dirs, logger, force
        self.clusters = clusters
        self.redo = set(redo)
        self.n, self.h = data.n_series, cfg["horizon"]
        self.S = panel["series"].to_numpy()
        self.kmeans = clusters["kmeans"].to_numpy()
        self.dept = pd.Categorical(data.meta["dept_id"]).codes.astype(int)
        gmm_cols = [c for c in clusters.columns if c.startswith("gmm_p")]
        self.resp = clusters[gmm_cols].to_numpy()
        self.feats = feature_lists(cfg)
        self.base_params = {**cfg["lightgbm"]["params"], "random_state": cfg["seed"]}
        self.es = cfg["lightgbm"]["early_stopping_rounds"]
        self.refit = cfg["lightgbm"]["refit_on_validation"]
        self.n_origins = len(cfg["test_starts"])
        self.fingerprint = config_fingerprint(cfg)
        # Cluster label as a categorical feature for the M5 control.
        k = int(self.kmeans.max()) + 1
        panel["cluster"] = pd.Categorical(self.kmeans[self.S], categories=list(range(k)))

    # ------------------------------------------------------------ persistence
    def pred_path(self, name):
        return self.dirs["predictions"] / f"{name}.npz"

    def done(self, name) -> bool:
        if self.pred_path(name).exists() and not self.force and name not in self.redo:
            self.logger.info("  %s: predictions exist, skipping (use --force to recompute).", name)
            log_path = self.dirs["logs"] / f"{name}.json"
            saved = load_json(log_path).get("config_fingerprint") if log_path.exists() else None
            if saved is not None and saved != self.fingerprint:
                self.logger.warning("  %s: these predictions were made with different settings than the current "
                                    "config. Use --redo %s (or --force) to retrain with the current settings.",
                                    name, name)
            return True
        return False

    def save(self, name, preds, kind, info):
        np.savez_compressed(self.pred_path(name), kind=np.array(kind),
                            **{f"origin_{j}": p for j, p in enumerate(preds)})
        save_json({**info, "config_fingerprint": self.fingerprint}, self.dirs["logs"] / f"{name}.json")


# ---------------------------------------------------------------- generic LightGBM runner
def run_lgb(ctx: Context, name: str, groups=None, features=None, params=None, group_params=None,
            kind="point", extra_info=None):
    if ctx.done(name):
        return
    features = features or ctx.feats["lgb"]
    params = params or ctx.base_params
    group_ids = [None] if groups is None else sorted(np.unique(groups))
    preds, best_iters = [], []
    with Timer() as t:
        for j in range(ctx.n_origins):
            T = ctx.cfg["test_starts"][j]
            tr, va, te = origin_indices(ctx.panel, ctx.cfg, j)
            wide = np.full((ctx.n, ctx.h), np.nan)
            iters = {}
            for g in group_ids:
                if g is None:
                    sel = lambda idx: idx  # noqa: E731
                else:
                    sel = lambda idx, g=g: idx[groups[ctx.S[idx]] == g]  # noqa: E731
                p = group_params.get(g if g is not None else "all", params) if group_params else params
                te_g = sel(te)
                pred, _, best = lgb_fit_predict(ctx.panel, sel(tr), sel(va), te_g, features, p, ctx.es,
                                                refit=ctx.refit, predict_val=False)
                part = rows_to_wide(ctx.panel, te_g, pred, ctx.n, T, ctx.h)
                wide = np.where(np.isnan(part), wide, part)
                iters[str(g if g is not None else "all")] = best
            preds.append(wide)
            best_iters.append(iters)
            ctx.logger.info("  %s: origin %d/%d done.", name, j + 1, ctx.n_origins)
    info = {"model": name, "kind": kind, "seconds": t.seconds, "best_iterations": best_iters,
            "features": features, "params": params if not group_params else None,
            "group_params": {str(k): v for k, v in group_params.items()} if group_params else None,
            "n_groups": len(group_ids)}
    if extra_info:
        info.update(extra_info)
    ctx.save(name, preds, kind, info)
    ctx.logger.info("  %s finished in %.1f min.", name, t.seconds / 60)


# ---------------------------------------------------------------- Stage C
def run_core(ctx: Context):
    cfg, Y, h = ctx.cfg, ctx.data.Y, ctx.h
    log = ctx.logger
    log.info("Stage C: core models (M1-M4).")

    if not ctx.done("M1_seasonal_naive"):
        preds = [seasonal_naive(Y, T, h) for T in cfg["test_starts"]]
        ctx.save("M1_seasonal_naive", preds, "point", {"model": "M1_seasonal_naive"})

    if not ctx.done("M2_ridge"):
        num, cat = ctx.feats["ridge_numeric"], ctx.feats["ridge_categorical"]
        preds, infos = [], []
        with Timer() as t:
            for j, T in enumerate(cfg["test_starts"]):
                tr, va, te = origin_indices(ctx.panel, cfg, j)
                val_scale = mase_scale(Y, T - h)
                pred, model, info = ridge_fit_predict(ctx.panel, tr, va, te, num, cat, cfg["ridge_alphas"],
                                                      val_scale, refit=ctx.refit)
                preds.append(rows_to_wide(ctx.panel, te, pred, ctx.n, T, h))
                infos.append(info)
                if j == ctx.n_origins - 1:
                    diag = ridge_diagnostics(model, ctx.panel, tr, num, cat,
                                             ctx.dirs["figures"] / "ridge_residuals_vs_fitted.png", cfg["seed"])
                log.info("  M2_ridge: origin %d/%d done (alpha=%s).", j + 1, ctx.n_origins, info["best_alpha"])
        ctx.save("M2_ridge", preds, "point", {"model": "M2_ridge", "seconds": t.seconds,
                                              "selection": infos, "diagnostics": diag})

    run_lgb(ctx, "M3_global")
    run_lgb(ctx, "M4_per_cluster", groups=ctx.kmeans)


# ---------------------------------------------------------------- Stage D helpers
def _selection_rows(ctx):
    j = ctx.cfg["tuning"]["origin_index"]
    T = ctx.cfg["test_starts"][j]
    tr, va, _ = origin_indices(ctx.panel, ctx.cfg, j)
    val_scale = mase_scale(ctx.data.Y, T - ctx.h)
    return tr, va, val_scale


def _val_score(ctx, groups, params_for_group, features, tr, va, val_scale):
    """Validation MASE over all series, fitting one model per group (or one global model)."""
    y, s = ctx.panel["y"].to_numpy(), ctx.S
    pred_all = np.full(len(va), np.nan)
    group_ids = [None] if groups is None else sorted(np.unique(groups))
    per_group = {}
    for g in group_ids:
        mask_va = np.ones(len(va), bool) if g is None else groups[s[va]] == g
        mask_tr = np.ones(len(tr), bool) if g is None else groups[s[tr]] == g
        _, vp, _ = lgb_fit_predict(ctx.panel, tr[mask_tr], va[mask_va], None, features,
                                   params_for_group(g), ctx.es, refit=False, predict_val=True)
        pred_all[mask_va] = vp
        per_group[str(g if g is not None else "all")] = rows_mase(s[va][mask_va], y[va][mask_va], vp, val_scale)
    return rows_mase(s[va], y[va], pred_all, val_scale), per_group


def select_tweedie_power(ctx, groups, label):
    tr, va, val_scale = _selection_rows(ctx)
    scores = {}
    for pw in ctx.cfg["tweedie_powers"]:
        params = {**ctx.base_params, "objective": "tweedie", "tweedie_variance_power": pw}
        scores[pw], _ = _val_score(ctx, groups, lambda g, p=params: p, ctx.feats["lgb"], tr, va, val_scale)
        ctx.logger.info("  %s: Tweedie power %.1f -> validation MASE %.4f", label, pw, scores[pw])
    return min(scores, key=scores.get), scores


def _sample_params(rng):
    return {
        "num_leaves": int(rng.choice([31, 63, 127, 255])),
        "learning_rate": float(10 ** rng.uniform(np.log10(0.02), np.log10(0.1))),
        "min_child_samples": int(rng.choice([20, 50, 100, 200, 500])),
        "colsample_bytree": float(rng.uniform(0.5, 1.0)),
        "subsample": float(rng.uniform(0.5, 1.0)),
        "reg_lambda": float(10 ** rng.uniform(-3, 1)),
    }


def tune(ctx, groups, label):
    """Random search with the same candidate list and the same number of trials for every model."""
    rng = np.random.default_rng(ctx.cfg["seed"])
    candidates = [_sample_params(rng) for _ in range(ctx.cfg["tuning"]["n_trials"])]
    tr, va, val_scale = _selection_rows(ctx)
    group_ids = ["all"] if groups is None else sorted(np.unique(groups))
    best = {g: (np.inf, None) for g in group_ids}
    for i, cand in enumerate(candidates):
        params = {**ctx.base_params, **cand}
        _, per_group = _val_score(ctx, groups, lambda g, p=params: p, ctx.feats["lgb"], tr, va, val_scale)
        for g in group_ids:
            score = per_group[str(g)]
            if score < best[g][0]:
                best[g] = (score, params)
        ctx.logger.info("  %s: tuning trial %d/%d done.", label, i + 1, len(candidates))
    group_params = {g: best[g][1] for g in group_ids}
    scores = {str(g): best[g][0] for g in group_ids}
    return group_params, scores


# ---------------------------------------------------------------- Stage D
def run_controls(ctx: Context):
    log = ctx.logger
    log.info("Stage D: controls and robustness.")
    run_lgb(ctx, "M5_global_cluster_label", features=ctx.feats["lgb"] + ["cluster"])
    run_lgb(ctx, "M6_per_department", groups=ctx.dept)

    for name, groups in (("M3_tweedie", None), ("M4_tweedie", ctx.kmeans)):
        if not ctx.done(name):
            pw, scores = select_tweedie_power(ctx, groups, name)
            params = {**ctx.base_params, "objective": "tweedie", "tweedie_variance_power": pw}
            run_lgb(ctx, name, groups=groups, params=params,
                    extra_info={"tweedie_power": pw, "power_scores": scores})

    if not ctx.done("M3_tuned"):
        gp, scores = tune(ctx, None, "M3_tuned")
        run_lgb(ctx, "M3_tuned", params=gp["all"], extra_info={"validation_scores": scores})
    if not ctx.done("M4_tuned"):
        gp, scores = tune(ctx, ctx.kmeans, "M4_tuned")
        run_lgb(ctx, "M4_tuned", groups=ctx.kmeans, group_params=gp, extra_info={"validation_scores": scores})

    q = {**ctx.base_params, "objective": "quantile", "alpha": ctx.cfg["quantile_alpha"]}
    run_lgb(ctx, "M3_q90", params=q, kind="q90")
    run_lgb(ctx, "M4_q90", groups=ctx.kmeans, params=q, kind="q90")


# ---------------------------------------------------------------- Stage E
def _segmentation_matrix(ctx) -> np.ndarray:
    """Standardized segmentation features s_i, aligned with the series order (input to the learned gate)."""
    feats = pd.read_csv(ctx.dirs["segmentation"] / "features_transformed.csv").set_index("series_id")
    X = feats.loc[ctx.data.meta["series_id"].to_numpy(), FEATURES].to_numpy(dtype=np.float64)
    return StandardScaler().fit_transform(X)


def _learned_gate(X, val_err, K, seed):
    """Stretch goal: multinomial logistic regression predicting each series' best expert from s_i.

    Labels come from each expert's validation-window MASE (before the test window), so no test
    information is used. Returns gate probabilities (n_series, K) and fit details.
    """
    ok = np.isfinite(val_err).all(axis=1)
    label = np.where(ok, np.nanargmin(np.where(np.isfinite(val_err), val_err, np.inf), axis=1), -1)
    train = label >= 0
    classes = np.unique(label[train])
    probs = np.zeros((len(X), K))
    if len(classes) == 1:
        probs[:, classes[0]] = 1.0
        return probs, {"classes": classes.tolist(), "train_accuracy": 1.0}
    gate = LogisticRegression(max_iter=2000, random_state=seed).fit(X[train], label[train])
    probs[:, gate.classes_] = gate.predict_proba(X)
    return probs, {"classes": gate.classes_.tolist(),
                   "train_accuracy": float(gate.score(X[train], label[train])),
                   "best_expert_counts": np.bincount(label[train], minlength=K).tolist()}


def run_moe(ctx: Context):
    """Mixture of experts: one expert per GMM component, combined three ways.

    MoE_soft blends experts by GMM posterior probabilities; MoE_hard uses only the most probable
    component's expert; MoE_learned_gate (stretch goal) blends them with a multinomial logistic
    regression trained to predict which expert forecast each series best on the validation window.
    Experts drop the product identifier so they can forecast series outside their own component.
    All three use the same experts, so the comparisons isolate the gating rule.
    """
    log = ctx.logger
    log.info("Stage E: mixture of experts.")
    names = ("MoE_soft", "MoE_hard", "MoE_learned_gate")
    if all(ctx.done(n) for n in names):
        return
    resp = ctx.resp
    K = resp.shape[1]
    hard = resp.argmax(axis=1)
    features = [f for f in ctx.feats["lgb"] if f != "item_id"]
    X_seg = _segmentation_matrix(ctx)
    soft_preds, hard_preds, gate_preds, iters, gate_info = [], [], [], [], []
    with Timer() as t:
        for j, T in enumerate(ctx.cfg["test_starts"]):
            tr, va, te = origin_indices(ctx.panel, ctx.cfg, j)
            val_start = T - ctx.h
            y_val, val_scale = actuals(ctx.data.Y, val_start, ctx.h), mase_scale(ctx.data.Y, val_start)
            experts = np.zeros((K, ctx.n, ctx.h))
            val_err = np.full((ctx.n, K), np.nan)
            it = {}
            for k in range(K):
                sel = lambda idx, k=k: idx[hard[ctx.S[idx]] == k]  # noqa: E731
                pred, best, vpred = lgb_fit_predict_other(ctx.panel, sel(tr), sel(va), te, features,
                                                          ctx.base_params, ctx.es, refit=ctx.refit, val_rows=va)
                experts[k] = rows_to_wide(ctx.panel, te, pred, ctx.n, T, ctx.h)
                v_wide = rows_to_wide(ctx.panel, va, vpred, ctx.n, val_start, ctx.h)
                val_err[:, k] = np.mean(np.abs(y_val - v_wide), axis=1) / val_scale
                it[str(k)] = best
            soft_preds.append(np.einsum("nk,knh->nh", resp, experts))
            hard_preds.append(experts[hard, np.arange(ctx.n)])
            probs, ginfo = _learned_gate(X_seg, val_err, K, ctx.cfg["seed"])
            gate_preds.append(np.einsum("nk,knh->nh", probs, experts))
            ginfo["agreement_with_gmm_argmax"] = float(np.mean(probs.argmax(axis=1) == hard))
            gate_info.append(ginfo)
            iters.append(it)
            log.info("  MoE: origin %d/%d done.", j + 1, ctx.n_origins)
    info = {"seconds": t.seconds, "K": K, "best_iterations": iters, "features": features,
            "uncertain_threshold": ctx.cfg["moe"]["uncertain_threshold"],
            "n_uncertain": int(np.sum(resp.max(axis=1) < ctx.cfg["moe"]["uncertain_threshold"]))}
    ctx.save("MoE_soft", soft_preds, "point", {"model": "MoE_soft", **info})
    ctx.save("MoE_hard", hard_preds, "point", {"model": "MoE_hard", **info})
    ctx.save("MoE_learned_gate", gate_preds, "point", {"model": "MoE_learned_gate", "gate": gate_info, **info})
    log.info("  MoE finished in %.1f min.", t.seconds / 60)
