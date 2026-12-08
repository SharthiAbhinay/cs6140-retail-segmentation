"""Evaluation (proposal Section 3.3): metrics, per-cluster tables, paired tests, and the decision rule.

Writes CSV tables to results/<store>/tables/, LaTeX versions to results/<store>/tables/latex/,
figures to results/<store>/figures/, and a readable summary to results/<store>/summary.md.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .metrics import actuals, mase_scale, pinball, point_metrics
from .stats_tests import paired_compare
from .utils import save_json

MODEL_ORDER = [
    "M1_seasonal_naive", "M2_ridge", "M3_global", "M4_per_cluster",
    "M5_global_cluster_label", "M6_per_department", "M3_tweedie", "M4_tweedie",
    "M3_tuned", "M4_tuned", "M3_q90", "M4_q90", "MoE_hard", "MoE_soft", "MoE_learned_gate",
]

# (baseline A, challenger B): negative differences favor B.
PAIRS = [
    ("M3_global", "M4_per_cluster"),            # central experiment
    ("M3_global", "M5_global_cluster_label"),   # does the cluster label alone help?
    ("M5_global_cluster_label", "M4_per_cluster"),
    ("M3_global", "M6_per_department"),
    ("M6_per_department", "M4_per_cluster"),    # data-driven vs native taxonomy
    ("M3_global", "M3_tweedie"),                # loss-function remedy without partitioning
    ("M4_per_cluster", "M3_tweedie"),           # partitioning vs loss function, head to head
    ("M3_tweedie", "M4_tweedie"),               # does partitioning still help under Tweedie loss?
    ("M3_tuned", "M4_tuned"),
    ("M3_q90", "M4_q90"),
    ("M1_seasonal_naive", "M3_global"),
    ("M2_ridge", "M3_global"),
    ("MoE_hard", "MoE_soft"),
    ("MoE_soft", "MoE_learned_gate"),
    ("M4_per_cluster", "MoE_soft"),
]


def _load_predictions(dirs):
    preds = {}
    for name in MODEL_ORDER:
        path = dirs["predictions"] / f"{name}.npz"
        if path.exists():
            z = np.load(path)
            arrs = [z[k] for k in sorted((k for k in z.files if k.startswith("origin_")),
                                         key=lambda k: int(k.split("_")[1]))]
            preds[name] = (arrs, str(z["kind"]))
    return preds


P_COLUMNS = {"wilcoxon_p", "p_holm"}


def _cell(col, v, floatfmt, latex=False):
    """Format one table cell; p-values below 0.0001 are shown as <0.0001 instead of 0.0000."""
    if isinstance(v, (float, np.floating)):
        if np.isnan(v):
            return ""
        if col in P_COLUMNS and v < 1e-4:
            return r"$<$0.0001" if latex else "<0.0001"
        return floatfmt.format(v)
    return None


def _md_table(df: pd.DataFrame, floatfmt: str = "{:.4f}") -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(str(c) for c in cols) + " |", "|" + "---|" * len(cols)]
    for _, row in df.iterrows():
        cells = []
        for c in cols:
            v = row[c]
            formatted = _cell(c, v, floatfmt)
            cells.append(str(v) if formatted is None else formatted)
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _latex_table(df: pd.DataFrame, path, caption: str, label: str, floatfmt: str = "{:.4f}") -> None:
    """Write a booktabs LaTeX table (\\input it from the report)."""
    def esc(x):
        return str(x).replace("_", r"\_").replace("%", r"\%")
    cols = list(df.columns)
    align = "".join("r" if pd.api.types.is_numeric_dtype(df[c]) and df[c].dtype != bool else "l" for c in cols)
    wide = len(cols) > 6
    lines = [r"\begin{table}[h]", r"\centering", r"\small"]
    if wide:  # shrink wide tables to the text width (needs \usepackage{graphicx})
        lines.append(r"\resizebox{\textwidth}{!}{%")
    lines += [r"\begin{tabular}{" + align + "}", r"\toprule",
              " & ".join(esc(c) for c in cols) + r" \\", r"\midrule"]
    for _, row in df.iterrows():
        cells = []
        for c in cols:
            v = row[c]
            formatted = _cell(c, v, floatfmt, latex=True)
            cells.append(esc(v) if formatted is None else formatted)
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}" + ("}" if wide else ""), rf"\caption{{{esc(caption)}}}",
              rf"\label{{{label}}}", r"\end{table}"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _group_table(per_series: dict, labels: np.ndarray, h: int, group_name: str) -> pd.DataFrame:
    """Metrics per group (cluster or department), per origin and averaged over origins.

    MASE and pinball are means of per-series values; RMSE is pooled over the group's series-days.
    """
    rows = []
    groups = ["all"] + sorted(np.unique(labels).tolist())
    for name, d in per_series.items():
        metrics = ["mase", "rmse", "pinball_50"] if d["kind"] == "point" else ["pinball_90"]
        n_orig = next(iter(v for k, v in d.items() if k != "kind")).shape[1]
        for g in groups:
            mask = np.ones(len(labels), bool) if g == "all" else labels == g
            for metric in metrics:
                row = {"model": name, "metric": metric, group_name: str(g), "n_series": int(mask.sum())}
                for j in range(n_orig):
                    if metric == "rmse":
                        row[f"origin_{j + 1}"] = float(np.sqrt(np.nansum(d["sse"][mask, j]) / (mask.sum() * h)))
                    else:
                        row[f"origin_{j + 1}"] = float(np.nanmean(d[metric][mask, j]))
                row["mean"] = float(np.mean([row[f"origin_{j + 1}"] for j in range(n_orig)]))
                rows.append(row)
    return pd.DataFrame(rows)


def evaluate(cfg, data, clusters, dirs, logger):
    logger.info("Evaluation: computing metrics and statistical comparisons.")
    preds = _load_predictions(dirs)
    if not preds:
        raise FileNotFoundError("No predictions found. Run the model stages first.")
    Y, h, starts = data.Y, cfg["horizon"], cfg["test_starts"]
    kmeans = clusters["kmeans"].to_numpy()
    dept = data.meta["dept_id"].to_numpy()
    resp = clusters[[c for c in clusters.columns if c.startswith("gmm_p")]].to_numpy()
    uncertain = resp.max(axis=1) < cfg["moe"]["uncertain_threshold"]
    q = cfg["quantile_alpha"]
    latex_dir = dirs["tables"] / "latex"
    latex_dir.mkdir(parents=True, exist_ok=True)

    agg_rows, per_series = [], {}
    for name, (arrs, kind) in preds.items():
        store = {"kind": kind}
        cols = {"mase": [], "sse": [], "pinball_50": [], "pinball_90": []}
        for j, (T, arr) in enumerate(zip(starts, arrs)):
            yt, scale = actuals(Y, T, h), mase_scale(Y, T)
            row = {"model": name, "kind": kind, "origin": j + 1, "test_days": f"{T}-{T + h - 1}"}
            if kind == "point":
                m = point_metrics(yt, arr, scale)
                row.update(mase=float(np.nanmean(m["mase"])),
                           rmse=float(np.sqrt(m["sse"].sum() / (yt.shape[0] * h))),
                           pinball_50=float(m["pinball_50"].mean()), pinball_90=np.nan)
                cols["mase"].append(m["mase"].to_numpy())
                cols["sse"].append(m["sse"].to_numpy())
                cols["pinball_50"].append(m["pinball_50"].to_numpy())
            else:
                pb = pinball(yt, arr, q)
                row.update(mase=np.nan, rmse=np.nan, pinball_50=np.nan, pinball_90=float(pb.mean()))
                cols["pinball_90"].append(pb)
            agg_rows.append(row)
        for key, lst in cols.items():
            if lst:
                store[key] = np.vstack(lst).T  # (n_series, n_origins)
        per_series[name] = store

    agg = pd.DataFrame(agg_rows)
    mean_rows = (agg.groupby(["model", "kind"], sort=False)[["mase", "rmse", "pinball_50", "pinball_90"]]
                 .mean().reset_index().assign(origin="mean", test_days="all"))
    agg = pd.concat([agg, mean_rows], ignore_index=True)
    agg.to_csv(dirs["tables"] / "aggregate_metrics.csv", index=False)

    per_cluster = _group_table(per_series, kmeans, h, "cluster")
    per_cluster.to_csv(dirs["tables"] / "per_cluster_metrics.csv", index=False)
    per_dept = _group_table(per_series, dept, h, "department")
    per_dept.to_csv(dirs["tables"] / "per_department_metrics.csv", index=False)

    # Paired comparisons on per-series error averaged over the three origins.
    def primary(name):
        d = per_series[name]
        return d["mase"] if d["kind"] == "point" else d["pinball_90"]

    comp = []
    for a, b in PAIRS:
        if a in per_series and b in per_series and per_series[a]["kind"] == per_series[b]["kind"]:
            ea, eb = primary(a).mean(axis=1), primary(b).mean(axis=1)
            res = paired_compare(ea, eb, kmeans, cfg["stats"]["n_bootstrap"], cfg["stats"]["alpha"], cfg["seed"])
            res.insert(0, "A", a)
            res.insert(1, "B", b)
            res.insert(2, "grouping", "kmeans_cluster")
            comp.append(res)
    if "MoE_hard" in per_series and "MoE_soft" in per_series:
        ea, eb = primary("MoE_hard").mean(axis=1), primary("MoE_soft").mean(axis=1)
        grp = np.where(uncertain, "uncertain_membership", "confident_membership")
        res = paired_compare(ea, eb, grp, cfg["stats"]["n_bootstrap"], cfg["stats"]["alpha"], cfg["seed"])
        res = res[res["group"] != "all"]
        res.insert(0, "A", "MoE_hard")
        res.insert(1, "B", "MoE_soft")
        res.insert(2, "grouping", "gmm_membership")
        comp.append(res)
    comparisons = pd.concat(comp, ignore_index=True) if comp else pd.DataFrame()
    comparisons.to_csv(dirs["tables"] / "comparisons.csv", index=False)

    decision = _decision(agg, comparisons, kmeans)
    save_json(decision, dirs["tables"] / "decision.json")
    _figures(agg, per_cluster, dirs)
    _latex_exports(agg, per_cluster, per_dept, comparisons, latex_dir, cfg["store"])
    _summary(cfg, agg, per_cluster, per_dept, comparisons, decision, dirs)
    logger.info("Verdict: %s", decision.get("central", {}).get("verdict", "n/a"))
    for key in ("loss_function_check", "concentration"):
        if key in decision:
            logger.info("%s: %s", key, decision[key].get("interpretation", ""))
    return decision


def _cmp(comparisons, a, b, group="all"):
    if comparisons.empty:
        return None
    sel = comparisons[(comparisons["A"] == a) & (comparisons["B"] == b) & (comparisons["group"] == group)]
    return sel.iloc[0] if len(sel) else None


def _sig(row, direction="better"):
    """CI entirely below zero (B better) or above zero (B worse)."""
    if row is None:
        return False
    return bool(row["ci_high"] < 0) if direction == "better" else bool(row["ci_low"] > 0)


def _decision(agg, comparisons, kmeans) -> dict:
    out = {}
    per_origin = agg[agg["origin"] != "mean"].pivot(index="origin", columns="model", values="mase")
    means = per_origin.mean()

    # 1) The proposal's decision rule (Section 3.3).
    if {"M3_global", "M4_per_cluster", "M5_global_cluster_label"} <= set(per_origin.columns):
        m3, m4, m5 = per_origin["M3_global"], per_origin["M4_per_cluster"], per_origin["M5_global_cluster_label"]
        a = bool((m4 < m3).all())
        rows = comparisons[(comparisons["A"] == "M3_global") & (comparisons["B"] == "M4_per_cluster")
                           & (comparisons["group"] != "all")]
        b = bool((rows["ci_high"] < 0).any())
        imp4, imp5 = float(m3.mean() - m4.mean()), float(m3.mean() - m5.mean())
        c = imp4 > imp5
        m5_helps = _sig(_cmp(comparisons, "M3_global", "M5_global_cluster_label"))
        m4_helps = _sig(_cmp(comparisons, "M3_global", "M4_per_cluster"))
        rmse = agg[agg["origin"] == "mean"].set_index("model")["rmse"]
        rmse3, rmse4 = float(rmse["M3_global"]), float(rmse["M4_per_cluster"])
        if a and b and c:
            verdict = ("SUPPORTED: per-cluster models beat the global model at every origin, significantly in "
                       "at least one cluster, and by more than the cluster-label control.")
        elif m5_helps and not c:
            verdict = ("SEGMENT INFORMATION HELPS, PARTITIONING DOES NOT: the global model with the cluster "
                       "label matches or beats the per-cluster models.")
        elif not m4_helps and not m5_helps and not b:
            verdict = "REJECTED: neither per-cluster models nor the cluster label improve on the global model."
        else:
            verdict = "MIXED: some but not all criteria hold; see the criteria below."
        out["central"] = {"criterion_a_all_origins": a, "criterion_b_ci_excludes_zero_in_a_cluster": b,
                          "criterion_c_beats_label_control": c, "improvement_M4_over_M3": imp4,
                          "improvement_M5_over_M3": imp5, "M5_significant_overall": m5_helps,
                          "M4_significant_overall": m4_helps, "verdict": verdict,
                          "rmse_M3": rmse3, "rmse_M4": rmse4,
                          "metric_note": ("The decision rule uses MASE. Per-cluster models do not improve RMSE "
                                          f"({rmse4:.4f} vs {rmse3:.4f}), which is dominated by high-volume series.")
                          if rmse4 >= rmse3 else "Per-cluster models also improve RMSE."}

    # 2) Is the improvement concentrated in identifiable segments (second half of the hypothesis)?
    rows = comparisons[(comparisons["A"] == "M3_global") & (comparisons["B"] == "M4_per_cluster")
                       & (comparisons["group"] != "all")] if not comparisons.empty else pd.DataFrame()
    if len(rows):
        n_total = rows["n_series"].sum()
        total_gain = -(rows["mean_diff"] * rows["n_series"]).sum() / n_total
        per = {}
        for _, r in rows.iterrows():
            gain = -r["mean_diff"]
            per[r["group"]] = {"n_series": int(r["n_series"]), "mean_gain": float(gain),
                               "share_of_total_gain": float(gain * r["n_series"] / (total_gain * n_total))
                               if total_gain != 0 else np.nan,
                               "significant_gain": bool(r["ci_high"] < 0), "significant_loss": bool(r["ci_low"] > 0)}
        most_intermittent = str(int(np.max(kmeans)))
        best_cluster = max(per, key=lambda g: per[g]["mean_gain"])
        concentrated = (best_cluster == most_intermittent and per[most_intermittent]["significant_gain"]
                        and not all(v["significant_gain"] for v in per.values()))
        out["concentration"] = {
            "per_cluster": per, "most_intermittent_cluster": most_intermittent,
            "gain_concentrated_in_most_intermittent_cluster": bool(concentrated),
            "interpretation": (f"The gain is concentrated in cluster {most_intermittent} (most intermittent); "
                               "other clusters gain little or lose accuracy." if concentrated else
                               "The gain is not concentrated in the most intermittent cluster."),
        }

    # 3) Loss-function check: does a Tweedie loss explain the segmentation gain?
    if {"M3_global", "M4_per_cluster", "M3_tweedie", "M4_tweedie"} <= set(means.index):
        imp_sq = float(means["M3_global"] - means["M4_per_cluster"])
        imp_tw = float(means["M3_tweedie"] - means["M4_tweedie"])
        tw_row = _cmp(comparisons, "M3_tweedie", "M4_tweedie")
        head = _cmp(comparisons, "M4_per_cluster", "M3_tweedie")
        remaining = imp_tw / imp_sq if imp_sq > 0 else np.nan
        pct = max(0.0, 100 * remaining) if np.isfinite(remaining) else np.nan
        kept = "none" if np.isfinite(pct) and pct < 0.5 else f"only {pct:.0f}%"
        if head is not None and not _sig(head, "worse"):
            interp = ("On MASE, a single global model with a Tweedie loss matches or beats the per-cluster "
                      f"squared-error models, and under Tweedie loss partitioning keeps {kept} of its "
                      "squared-error gain. This suggests that much of the segmentation benefit can be obtained "
                      "through the choice of loss function.")
        else:
            interp = ("On MASE, per-cluster models beat the Tweedie global model, so the segmentation gain does "
                      "not appear to be explained by the loss function alone.")
        out["loss_function_check"] = {
            "gain_from_partitioning_squared_error": imp_sq, "gain_from_partitioning_tweedie": imp_tw,
            "share_of_gain_remaining_under_tweedie": float(remaining),
            "partitioning_significant_under_tweedie": _sig(tw_row),
            "tweedie_global_vs_per_cluster_squared_error": float(means["M3_tweedie"] - means["M4_per_cluster"]),
            "interpretation": interp}

    # 4) Tuning check: does partitioning still help when both sides are tuned?
    if {"M3_tuned", "M4_tuned"} <= set(means.index):
        row = _cmp(comparisons, "M3_tuned", "M4_tuned")
        out["tuning_check"] = {"gain_from_partitioning_tuned": float(means["M3_tuned"] - means["M4_tuned"]),
                               "significant": _sig(row)}

    # 5) Stage E: soft vs hard gating (same rule as the central experiment, criteria a and b).
    if {"MoE_hard", "MoE_soft"} <= set(per_origin.columns):
        a = bool((per_origin["MoE_soft"] < per_origin["MoE_hard"]).all())
        sel = comparisons[(comparisons["A"] == "MoE_hard") & (comparisons["B"] == "MoE_soft")]
        b = bool((sel["ci_high"] < 0).any())
        unc = _cmp(comparisons, "MoE_hard", "MoE_soft", "uncertain_membership")
        out["soft_vs_hard"] = {
            "criterion_a_all_origins": a, "criterion_b_ci_excludes_zero": b,
            "gain_uncertain_series": float(-unc["mean_diff"]) if unc is not None else np.nan,
            "verdict": "SUPPORTED: soft gating beats hard gating." if a and b else
                       "NOT SUPPORTED: soft gating does not reliably beat hard gating."}
    if {"MoE_soft", "MoE_learned_gate"} <= set(per_origin.columns):
        row = _cmp(comparisons, "MoE_soft", "MoE_learned_gate")
        out["learned_gate"] = {"gain_over_soft_gate": float(means["MoE_soft"] - means["MoE_learned_gate"]),
                               "significant": _sig(row)}
    return out


def _figures(agg, per_cluster, dirs):
    point = agg[(agg["kind"] == "point")]
    models = [m for m in MODEL_ORDER if m in set(point["model"])]
    means = point[point["origin"] == "mean"].set_index("model").loc[models, "mase"]
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.bar(range(len(models)), means.to_numpy(), color="#4C72B0", alpha=0.8, label="mean of origins")
    for j in sorted(o for o in point["origin"].unique() if o != "mean"):
        vals = point[point["origin"] == j].set_index("model").loc[models, "mase"]
        ax.scatter(range(len(models)), vals.to_numpy(), color="black", s=12, zorder=3)
    ax.set_xticks(range(len(models)), models, rotation=35, ha="right")
    ax.set(ylabel="mean MASE (lower is better)", title="Point-forecast accuracy by model (dots = individual origins)")
    fig.tight_layout()
    fig.savefig(dirs["figures"] / "model_comparison_mase.png", dpi=150)
    plt.close(fig)

    show = [m for m in ["M3_global", "M4_per_cluster", "M5_global_cluster_label", "M6_per_department",
                        "M3_tweedie", "M4_tweedie"] if m in set(per_cluster["model"])]
    pc = per_cluster[(per_cluster["model"].isin(show)) & (per_cluster["cluster"] != "all")
                     & (per_cluster["metric"] == "mase")]
    if len(pc):
        clusters = sorted(pc["cluster"].unique(), key=int)
        width = 0.8 / len(show)
        fig, ax = plt.subplots(figsize=(10, 4.5))
        for i, m in enumerate(show):
            vals = pc[pc["model"] == m].set_index("cluster").loc[clusters, "mean"]
            ax.bar(np.arange(len(clusters)) + i * width, vals.to_numpy(), width, label=m)
        ax.set_xticks(np.arange(len(clusters)) + 0.4 - width / 2, [f"cluster {c}" for c in clusters])
        ax.set(ylabel="mean MASE", title="Per-cluster accuracy (clusters ordered by intermittency)")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(dirs["figures"] / "per_cluster_mase.png", dpi=150)
        plt.close(fig)


def _latex_exports(agg, per_cluster, per_dept, comparisons, latex_dir, store):
    mean = agg[agg["origin"] == "mean"].drop(columns=["origin", "test_days", "kind"])
    mean = mean.set_index("model").reindex([m for m in MODEL_ORDER if m in set(mean["model"])]).reset_index()
    _latex_table(mean, latex_dir / "aggregate_metrics.tex",
                 f"Test accuracy averaged over the three origins ({store}).", f"tab:aggregate_{store}")
    pc = per_cluster[per_cluster["metric"] == "mase"].pivot(index="model", columns="cluster", values="mean")
    pc = pc.reindex([m for m in MODEL_ORDER if m in pc.index]).reset_index()
    pc.columns = ["model"] + [f"cluster {c}" if c != "all" else "all" for c in pc.columns[1:]]
    _latex_table(pc, latex_dir / "per_cluster_mase.tex",
                 f"Mean MASE by k-means cluster, ordered by intermittency ({store}).", f"tab:cluster_{store}")
    pdp = per_dept[per_dept["metric"] == "mase"].pivot(index="model", columns="department", values="mean")
    pdp = pdp.reindex([m for m in MODEL_ORDER if m in pdp.index]).reset_index()
    _latex_table(pdp, latex_dir / "per_department_mase.tex",
                 f"Mean MASE by department ({store}).", f"tab:dept_{store}")
    if not comparisons.empty:
        cols = ["A", "B", "group", "n_series", "mean_diff", "ci_low", "ci_high", "p_holm", "rank_biserial"]
        _latex_table(comparisons[cols], latex_dir / "comparisons.tex",
                     "Paired comparisons by cluster: per-series MASE for point forecasts and 0.9-quantile pinball "
                     f"loss for quantile forecasts (B minus A; negative favors B) ({store}).",
                     f"tab:comparisons_{store}")
        overall = comparisons[comparisons["group"] == "all"]
        _latex_table(overall[["A", "B", "mean_A", "mean_B", "mean_diff", "ci_low", "ci_high", "rank_biserial"]],
                     latex_dir / "comparisons_overall.tex",
                     "Paired comparisons over all series: per-series MASE for point forecasts and 0.9-quantile "
                     f"pinball loss for quantile forecasts (B minus A; negative favors B) ({store}).",
                     f"tab:comparisons_overall_{store}")


def _fmt(v):
    if isinstance(v, dict):
        return ", ".join(f"{k}={_fmt(x)}" for k, x in v.items())
    if isinstance(v, (float, np.floating)):
        return f"{v:.4f}"
    return str(v)


def _summary(cfg, agg, per_cluster, per_dept, comparisons, decision, dirs):
    lines = [f"# Results summary: store {cfg['store']}", ""]
    if cfg.get("fast"):
        lines += ["> **Fast mode** was used: these numbers are for checking the pipeline, not for the report.", ""]
    lines += ["## Decision rule (central experiment: M3 global vs M4 per-cluster)", ""]
    for key, val in decision.get("central", {}).items():
        lines.append(f"- **{key}**: {val}")
    for title, key in (("Where the gain comes from", "concentration"),
                       ("Loss-function check (Tweedie)", "loss_function_check"),
                       ("Tuning check", "tuning_check"),
                       ("Soft vs hard mixture of experts", "soft_vs_hard"),
                       ("Learned gate (stretch goal)", "learned_gate")):
        if key in decision:
            lines += ["", f"## {title}", ""]
            for k, v in decision[key].items():
                if isinstance(v, dict):
                    for g, gv in v.items():
                        lines.append(f"- **{k} / {g}**: {_fmt(gv)}")
                else:
                    lines.append(f"- **{k}**: {_fmt(v)}")
    lines += ["", "## Aggregate metrics (mean over the three origins)", ""]
    mean = agg[agg["origin"] == "mean"].drop(columns=["origin", "test_days"])
    lines.append(_md_table(mean))
    for metric in ("mase", "rmse"):
        lines += ["", f"## Per-cluster {metric.upper()} (k-means clusters, ordered by intermittency)", ""]
        pc = per_cluster[per_cluster["metric"] == metric].pivot(index="model", columns="cluster", values="mean")
        pc = pc.reindex([m for m in MODEL_ORDER if m in pc.index]).reset_index()
        lines.append(_md_table(pc))
    lines += ["", "## Per-department MASE", ""]
    pdp = per_dept[per_dept["metric"] == "mase"].pivot(index="model", columns="department", values="mean")
    pdp = pdp.reindex([m for m in MODEL_ORDER if m in pdp.index]).reset_index()
    lines.append(_md_table(pdp))
    if not comparisons.empty:
        lines += ["", "## Paired comparisons (overall rows; see tables/comparisons.csv for every cluster)", "",
                  "Errors are per-series MASE for point forecasts and 0.9-quantile pinball loss for the quantile "
                  "models (M3_q90 vs M4_q90). Difference = error(B) - error(A); negative values favor B.", ""]
        cols = ["A", "B", "n_series", "mean_A", "mean_B", "mean_diff", "ci_low", "ci_high", "wilcoxon_p",
                "rank_biserial"]
        lines.append(_md_table(comparisons[comparisons["group"] == "all"][cols]))
    (dirs["root"] / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
