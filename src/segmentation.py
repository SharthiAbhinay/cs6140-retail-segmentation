"""Stage B: segmentation (proposal Section 3.2).

PCA (90% variance) -> k-means (k chosen by silhouette), Ward hierarchical clustering
(robustness check via ARI), and a Gaussian mixture fit by EM (K chosen by BIC) whose
posterior probabilities drive the soft mixture of experts in Stage E.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from .seg_features import FEATURES, compute_raw_features, transform_features
from .utils import save_json


def _merge_small(Z: np.ndarray, labels: np.ndarray, min_size: int):
    """Merge clusters smaller than min_size into the nearest cluster (by centroid distance)."""
    labels = labels.copy()
    merges = []
    while True:
        uniq, counts = np.unique(labels, return_counts=True)
        if len(uniq) <= 1 or counts.min() >= min_size:
            break
        small = uniq[counts.argmin()]
        cents = {u: Z[labels == u].mean(axis=0) for u in uniq}
        target = min((u for u in uniq if u != small),
                     key=lambda u: np.linalg.norm(cents[u] - cents[small]))
        merges.append({"from": int(small), "into": int(target), "size": int(counts.min())})
        labels[labels == small] = target
    return labels, merges


def _order_by(labels: np.ndarray, key: np.ndarray) -> np.ndarray:
    """Relabel clusters 0..m-1 in increasing order of mean `key` (here: intermittency)."""
    uniq = np.unique(labels)
    order = sorted(uniq, key=lambda u: key[labels == u].mean())
    mapping = {old: new for new, old in enumerate(order)}
    return np.array([mapping[v] for v in labels], dtype=int)


def run_segmentation(data, cfg: dict, dirs: dict, logger) -> pd.DataFrame:
    seg = cfg["segmentation"]
    seed = cfg["seed"]
    out, fig_dir = dirs["segmentation"], dirs["figures"]

    logger.info("Stage A: computing segmentation features ...")
    raw = compute_raw_features(data, cfg, logger)
    feats = transform_features(raw, cfg)
    raw.to_csv(out / "features_raw.csv", index=False)
    feats.to_csv(out / "features_transformed.csv", index=False)

    X = StandardScaler().fit_transform(feats[FEATURES].to_numpy())
    pca = PCA(n_components=seg["pca_variance"], svd_solver="full", random_state=seed).fit(X)
    Z = pca.transform(X)
    loadings = pd.DataFrame(pca.components_.T, index=FEATURES,
                            columns=[f"PC{i + 1}" for i in range(pca.n_components_)])
    loadings.loc["explained_variance_ratio"] = pca.explained_variance_ratio_
    loadings.to_csv(out / "pca_loadings.csv")
    logger.info("PCA kept %d components (%.1f%% variance).", pca.n_components_,
                100 * pca.explained_variance_ratio_.sum())

    ks = list(range(seg["k_min"], seg["k_max"] + 1))
    ks = [k for k in ks if k < len(Z)]
    min_size = seg["min_cluster_size"]
    intermittency = raw["intermittency"].to_numpy()

    # k-means with silhouette selection
    sil, inertia, km_labels = {}, {}, {}
    for k in ks:
        km = KMeans(n_clusters=k, n_init=seg["kmeans_n_init"], random_state=seed).fit(Z)
        km_labels[k] = km.labels_
        inertia[k] = float(km.inertia_)
        sil[k] = float(silhouette_score(Z, km.labels_))
    best_k = max(sil, key=sil.get)
    kmeans, merges = _merge_small(Z, km_labels[best_k], min_size)
    kmeans = _order_by(kmeans, intermittency)
    k_final = len(np.unique(kmeans))
    logger.info("k-means: best k by silhouette = %d (%.3f); after merging small clusters: %d clusters.",
                best_k, sil[best_k], k_final)

    # Ward hierarchical clustering at the same number of clusters
    if k_final > 1:
        ward = AgglomerativeClustering(n_clusters=k_final, linkage="ward").fit_predict(Z)
        ward = _order_by(ward, intermittency)
    else:
        ward = np.zeros(len(Z), dtype=int)

    # Gaussian mixture via EM with BIC selection; every component must support its own expert
    bic, gmm_models, gmm_valid = {}, {}, {}
    for k in ks:
        g = GaussianMixture(n_components=k, covariance_type="full", n_init=seg["gmm_n_init"],
                            random_state=seed).fit(Z)
        bic[k] = float(g.bic(Z))
        gmm_models[k] = g
        counts = np.bincount(g.predict(Z), minlength=k)
        gmm_valid[k] = bool(counts.min() >= min_size)
    valid_ks = [k for k in ks if gmm_valid[k]]
    if valid_ks:
        best_K = min(valid_ks, key=lambda k: bic[k])
    else:
        best_K = max(ks, key=lambda k: np.bincount(gmm_models[k].predict(Z), minlength=k).min())
        logger.warning("No GMM had all components >= %d series; using K=%d.", min_size, best_K)
    gmm = gmm_models[best_K]
    resp = gmm.predict_proba(Z)
    comp_order = sorted(range(best_K), key=lambda c: np.average(intermittency, weights=resp[:, c] + 1e-12))
    resp = resp[:, comp_order]
    gmm_hard = resp.argmax(axis=1)
    logger.info("GMM: K = %d by BIC (among K with all components >= %d series).", best_K, min_size)

    dept = data.meta["dept_id"].to_numpy()
    summary = {
        "n_series": int(len(Z)),
        "pca_components": int(pca.n_components_),
        "pca_explained_variance": float(pca.explained_variance_ratio_.sum()),
        "silhouette_by_k": sil, "inertia_by_k": inertia,
        "best_k_silhouette": int(best_k), "kmeans_merges": merges, "kmeans_n_clusters": int(k_final),
        "kmeans_sizes": np.bincount(kmeans).tolist(),
        "ari_kmeans_vs_ward": float(adjusted_rand_score(kmeans, ward)),
        "ari_kmeans_vs_department": float(adjusted_rand_score(kmeans, dept)),
        "ari_gmm_vs_kmeans": float(adjusted_rand_score(gmm_hard, kmeans)),
        "ari_gmm_vs_department": float(adjusted_rand_score(gmm_hard, dept)),
        "gmm_bic_by_k": bic, "gmm_valid_by_k": gmm_valid, "gmm_K": int(best_K),
        "gmm_sizes": np.bincount(gmm_hard, minlength=best_K).tolist(),
        "share_uncertain_membership": float(np.mean(resp.max(axis=1) < cfg["moe"]["uncertain_threshold"])),
    }
    save_json(summary, out / "summary.json")

    clusters = pd.DataFrame({
        "series_id": data.meta["series_id"], "item_id": data.meta["item_id"],
        "dept_id": data.meta["dept_id"], "kmeans": kmeans, "ward": ward, "gmm": gmm_hard,
    })
    for c in range(best_K):
        clusters[f"gmm_p{c}"] = resp[:, c]
    clusters.to_csv(out / "clusters.csv", index=False)

    # Cluster profiles (raw feature means) and department composition
    prof = raw[FEATURES].assign(cluster=kmeans).groupby("cluster").mean()
    prof.insert(0, "n_series", np.bincount(kmeans))
    prof.to_csv(out / "kmeans_profiles.csv")
    pd.crosstab(kmeans, dept, normalize="index").round(3).to_csv(out / "kmeans_by_department.csv")
    gprof = raw[FEATURES].assign(component=gmm_hard).groupby("component").mean()
    gprof.insert(0, "n_series", np.bincount(gmm_hard, minlength=best_K))
    gprof.to_csv(out / "gmm_profiles.csv")

    _plots(Z, ks, sil, inertia, bic, kmeans, raw, fig_dir)
    return clusters


def _plots(Z, ks, sil, inertia, bic, kmeans, raw, fig_dir):
    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    ax[0].plot(ks, [sil[k] for k in ks], marker="o")
    ax[0].set(title="Silhouette by k (k-means)", xlabel="k", ylabel="silhouette")
    ax[1].plot(ks, [inertia[k] for k in ks], marker="o")
    ax[1].set(title="Elbow: within-cluster SS", xlabel="k", ylabel="inertia")
    ax[2].plot(ks, [bic[k] for k in ks], marker="o")
    ax[2].set(title="GMM BIC by K", xlabel="K", ylabel="BIC")
    fig.tight_layout()
    fig.savefig(fig_dir / "segmentation_model_selection.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 5))
    pc2 = Z[:, 1] if Z.shape[1] > 1 else np.zeros(len(Z))
    sc = ax.scatter(Z[:, 0], pc2, c=kmeans, s=6, cmap="tab10", alpha=0.7)
    ax.set(title="Series in PCA space, colored by k-means cluster", xlabel="PC1", ylabel="PC2")
    fig.colorbar(sc, ax=ax, label="cluster")
    fig.tight_layout()
    fig.savefig(fig_dir / "pca_clusters.png", dpi=150)
    plt.close(fig)

    prof = raw[FEATURES].assign(cluster=kmeans).groupby("cluster").mean()
    z = (prof - raw[FEATURES].mean()) / raw[FEATURES].std()
    fig, ax = plt.subplots(figsize=(8, 0.6 * len(prof) + 2))
    im = ax.imshow(z.to_numpy(), cmap="RdBu_r", vmin=-2, vmax=2, aspect="auto")
    ax.set_xticks(range(len(FEATURES)), FEATURES, rotation=30, ha="right")
    ax.set_yticks(range(len(prof)), [f"cluster {c}" for c in prof.index])
    ax.set_title("Cluster profiles (feature means, standardized)")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(fig_dir / "cluster_profiles.png", dpi=150)
    plt.close(fig)


def load_clusters(dirs: dict) -> pd.DataFrame:
    path = dirs["segmentation"] / "clusters.csv"
    if not path.exists():
        raise FileNotFoundError("No clusters found. Run the 'segment' stage first.")
    return pd.read_csv(path)
