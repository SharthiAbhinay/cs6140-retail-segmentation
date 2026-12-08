"""Descriptive figures and tables for the report (data and segmentation).

Reads existing outputs only (processed data, features, clusters), so it never changes the
clusters that the models depend on.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def run_eda(data, clusters, cfg, dirs, logger):
    logger.info("EDA: descriptive figures and tables.")
    raw = pd.read_csv(dirs["segmentation"] / "features_raw.csv").set_index("series_id")
    raw = raw.loc[data.meta["series_id"].to_numpy()]
    dept = data.meta["dept_id"].to_numpy()
    kmeans = clusters["kmeans"].to_numpy()
    fig_dir, tab_dir = dirs["figures"], dirs["tables"]

    # Data description by department
    desc = pd.DataFrame({"department": dept, "intermittency": raw["intermittency"].to_numpy(),
                         "mean_weekly_volume": raw["mean_weekly_volume"].to_numpy(),
                         "seasonal_strength": raw["seasonal_strength"].to_numpy(),
                         "history_days": (cfg["seg_cutoff"] - 1) - data.first_idx})
    table = desc.groupby("department").agg(
        n_series=("intermittency", "size"), mean_intermittency=("intermittency", "mean"),
        median_weekly_volume=("mean_weekly_volume", "median"), mean_seasonal_strength=("seasonal_strength", "mean"),
        median_history_days=("history_days", "median"))
    table.loc["all"] = [len(desc), desc["intermittency"].mean(), desc["mean_weekly_volume"].median(),
                        desc["seasonal_strength"].mean(), desc["history_days"].median()]
    table.round(4).to_csv(tab_dir / "data_description.csv")
    pd.crosstab(dept, kmeans).to_csv(dirs["segmentation"] / "kmeans_by_department_counts.csv")

    # Intermittency by department
    depts = sorted(np.unique(dept))
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.boxplot([desc.loc[desc["department"] == d, "intermittency"] for d in depts], showfliers=False)
    ax.set_xticks(range(1, len(depts) + 1), depts, rotation=20)
    ax.set(ylabel="share of zero-sale days", title="Intermittency by department (before the segmentation cutoff)")
    fig.tight_layout()
    fig.savefig(fig_dir / "intermittency_by_department.png", dpi=150)
    plt.close(fig)

    # One typical series per cluster: fully observed in the plotted window, with a zero-sale share in
    # the window closest to the cluster's median intermittency (so discontinued products are not shown).
    clusters_ids = sorted(np.unique(kmeans))
    end = cfg["seg_cutoff"] - 1
    start = max(0, end - 182)
    fig, axes = plt.subplots(len(clusters_ids), 1, figsize=(9, 2.3 * len(clusters_ids)), sharex=True, squeeze=False)
    for ax, c in zip(axes[:, 0], clusters_ids):
        members = np.nonzero(kmeans == c)[0]
        target = np.median(raw["intermittency"].to_numpy()[members])
        window = data.Y[members, start:end]
        observed = ~np.isnan(window).any(axis=1)
        zero_share = np.where(observed, (window == 0).mean(axis=1), np.inf)
        zero_share[zero_share >= 1.0] = np.inf  # never pick a series with no sales in the window
        pick = members[np.argmin(np.abs(zero_share - target))]
        ax.plot(np.arange(start + 1, end + 1), data.Y[pick, start:end], lw=0.9)
        ax.set_title(f"cluster {c}: {data.meta['series_id'].iloc[pick]} "
                     f"(zero-sale share {np.mean(data.Y[pick, start:end] == 0):.2f} in this window; "
                     f"cluster median {target:.2f})", fontsize=9)
        ax.set_ylabel("units")
    axes[-1, 0].set_xlabel("day")
    fig.suptitle("Typical series per k-means cluster (last 26 weeks before the cutoff)", fontsize=10)
    fig.tight_layout()
    fig.savefig(fig_dir / "example_series_by_cluster.png", dpi=150)
    plt.close(fig)

    # GMM membership certainty (motivates soft gating)
    resp = clusters[[c for c in clusters.columns if c.startswith("gmm_p")]].to_numpy()
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(resp.max(axis=1), bins=np.linspace(1.0 / resp.shape[1], 1.0, 31), color="#4C72B0", alpha=0.85)
    ax.axvline(cfg["moe"]["uncertain_threshold"], color="red", ls="--", label="uncertain-membership threshold")
    ax.set(xlabel="largest GMM posterior probability", ylabel="number of series",
           title="How confidently each series belongs to one GMM component")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "gmm_membership_certainty.png", dpi=150)
    plt.close(fig)
