"""QB style clustering with DBSCAN, as a comparison to k-means.

Same input as qb_cluster.py: within-season z-scored QB style features, PCA fit
on 2016-2024 keeping the fewest PCs that reach 90% variance (r = 6), DBSCAN on
the PC scores. Holdout seasons are not used.

Choosing eps: the k-distance curve (distance to each point's min_samples-th
nearest neighbor, sorted) is plotted, then eps is swept over a quantile range
of those distances for several min_samples values.

Silhouette is reported two ways, because DBSCAN labels some points as noise:
    sil_core  noise dropped; only clustered points scored (flatters DBSCAN,
              since the hardest points are removed)
    sil_all   noise kept as one extra group (comparable to k-means, which
              must place every point)
Settings with fewer than 2 clusters have no silhouette.
"""

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from sklearn.cluster import DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors

from cluster_pipeline import FIG_DIR, N_INIT, SEED, VAR_TARGET, Position, load
from features import QB_EFFICIENCY, QB_STYLE, qb_features

MIN_SAMPLES = [4, 6, 8, 12, 16]
EPS_QUANTILES = np.linspace(0.05, 0.95, 37)
KMEANS_K = [2, 4]  # rule pick and the k used in qb_cluster.py


def pc_scores(X):
    full = PCA(svd_solver="full").fit(X)
    r = int(np.searchsorted(np.cumsum(full.explained_variance_ratio_), VAR_TARGET) + 1)
    return PCA(n_components=r, svd_solver="full").fit_transform(X), r


def k_distances(Z, m):
    """Sorted distance from each point to its m-th nearest neighbor (self excluded)."""
    dist, _ = NearestNeighbors(n_neighbors=m + 1).fit(Z).kneighbors(Z)
    return np.sort(dist[:, m])


def score(Z, labels):
    clustered = labels >= 0
    n_clusters = len(set(labels[clustered]))
    row = {
        "clusters": n_clusters,
        "noise_pct": 1 - clustered.mean(),
        "largest_pct": np.bincount(labels[clustered]).max() / len(labels) if clustered.any() else 0.0,
        "sil_core": None,
        "sil_all": None,
    }
    if n_clusters >= 2:
        row["sil_core"] = silhouette_score(Z[clustered], labels[clustered])
    if n_clusters + (~clustered).any() >= 2:
        row["sil_all"] = silhouette_score(Z, labels)
    return row


def sweep(Z):
    rows = []
    for m in MIN_SAMPLES:
        kd = k_distances(Z, m)
        for q in EPS_QUANTILES:
            eps = float(np.quantile(kd, q))
            labels = DBSCAN(eps=eps, min_samples=m).fit_predict(Z)
            rows.append({"min_samples": m, "eps_q": round(q, 3), "eps": eps, **score(Z, labels)})
    return pl.DataFrame(rows)


def plot_k_distance(Z):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for m in MIN_SAMPLES:
        ax.plot(k_distances(Z, m), label=f"min_samples = {m}")
    ax.set_xlabel("QB-seasons sorted by distance")
    ax.set_ylabel("distance to min_samples-th neighbor (6-PC space)")
    ax.set_title("QB k-distance curves for choosing DBSCAN eps")
    ax.legend()
    FIG_DIR.mkdir(exist_ok=True)
    fig.savefig(FIG_DIR / "qb_dbscan_kdist.png", dpi=200, bbox_inches="tight")


if __name__ == "__main__":
    train, _ = load(Position("qb", qb_features, QB_STYLE, QB_EFFICIENCY))
    Z, r = pc_scores(train.select(QB_STYLE).to_numpy())
    print(f"QB train: {len(Z)} seasons, {r} PCs")

    for k in KMEANS_K:
        km = KMeans(n_clusters=k, n_init=N_INIT, random_state=SEED).fit(Z)
        print(f"k-means k={k}: silhouette {silhouette_score(Z, km.labels_):.3f}, "
              f"sizes {sorted(np.bincount(km.labels_).tolist(), reverse=True)}")

    res = sweep(Z)
    with pl.Config(tbl_rows=-1, float_precision=3):
        print("\nbest sil_all per min_samples:")
        print(res.drop_nulls("sil_all").sort("sil_all", descending=True)
              .group_by("min_samples", maintain_order=True).first().sort("min_samples"))
        print("\nbest sil_core per min_samples (noise excluded):")
        print(res.drop_nulls("sil_core").sort("sil_core", descending=True)
              .group_by("min_samples", maintain_order=True).first().sort("min_samples"))
        print("\nsettings with 2+ clusters and under 20% noise:")
        print(res.filter((pl.col("clusters") >= 2) & (pl.col("noise_pct") < 0.20)))
        print("\nfull sweep, min_samples = 8:")
        print(res.filter(pl.col("min_samples") == 8))

    plot_k_distance(Z)
    plt.show()
