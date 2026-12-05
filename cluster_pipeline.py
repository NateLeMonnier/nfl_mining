"""Shared PCA -> k-means pipeline for every position script.

Notation: r = number of PCA components kept, k = number of k-means clusters.

PCA and k-means are fit on 2016-2024 only. 2025 is projected through the
fitted PCA and assigned to the nearest training centroid, so it stays a
holdout for the out-of-sample team-success test.

Choosing r: smallest r whose cumulative explained variance reaches VAR_TARGET.

Choosing k: sweep K_RANGE, shortlist every k within SIL_TOL of the best
silhouette, take the largest shortlisted k whose clusters all have at least
MIN_CLUSTER_SIZE player-seasons, then confirm the clusters have readable
profiles before hard-coding it as Position.k.

Usage (one script per position):
    from cluster_pipeline import Position, run, trajectories
    pos = Position("qb", qb_features, QB_STYLE, QB_EFFICIENCY, k=4)
    res = run(pos)
    trajectories(res, ["Josh Allen", ...])
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from adjustText import adjust_text
from matplotlib.lines import Line2D
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

from features import TRAIN_SEASONS, load_raw, zscore_within_season

VAR_TARGET = 0.90
K_RANGE = range(2, 11)
SIL_TOL = 0.02
MIN_CLUSTER_SIZE = 15
CONTINUUM_SIL = 0.25
SEED = 42
N_INIT = 50
N_CLOSEST = 5
LABEL_MIN_SEASONS = 5  # label players with at least this many training seasons,
MAX_TYPICAL_LABELS = 40  # raising the cutoff until at most this many qualify
OUTLIER_Q = 0.95       # also label seasons beyond this quantile of r-D centroid distance

FIG_DIR = Path(__file__).parent / "figures"
DATA_DIR = Path(__file__).parent / "data"


@dataclass
class Position:
    name: str             # "qb", "rb", ...: file prefix and plot titles
    features: Callable    # raw -> one row per player-season, e.g. qb_features
    style: list[str]      # clustering features
    efficiency: list[str] # profiled per cluster, never clustered on
    r: int | None = None  # None: smallest r reaching VAR_TARGET
    k: int | None = None  # None: silhouette rule pick


@dataclass
class Result:
    pos: Position
    train: pl.DataFrame   # with cluster, centroid_dist
    hold: pl.DataFrame
    Z_train: np.ndarray
    Z_hold: np.ndarray
    pca: PCA
    km: KMeans
    var: np.ndarray       # full-spectrum explained variance ratio
    r: int
    k: int


def _kmeans(k):
    return KMeans(n_clusters=k, n_init=N_INIT, random_state=SEED)


def _save(fig, pos, name):
    FIG_DIR.mkdir(exist_ok=True)
    fig.savefig(FIG_DIR / f"{pos.name}_{name}.png", dpi=200, bbox_inches="tight")


# ---------------------------------------------------------------- steps

def load(pos, raw=None):
    """Within-season z-scored features split into train and 2025 holdout."""
    raw = load_raw() if raw is None else raw
    df = zscore_within_season(pos.features(raw), pos.style)
    train = df.filter(pl.col("season").is_in(list(TRAIN_SEASONS)))
    hold = df.filter(~pl.col("season").is_in(list(TRAIN_SEASONS)))
    print(f"[{pos.name}] train rows: {len(train)}  holdout rows: {len(hold)}")
    return train, hold


def fit_pca(pos, X_train):
    """Full spectrum for the scree plot, then refit at r for the clustering space."""
    full = PCA(svd_solver="full").fit(X_train)
    var = full.explained_variance_ratio_
    cum = np.cumsum(var)
    print("\nPC  var    cum")
    for i, (v, c) in enumerate(zip(var, cum), 1):
        print(f"{i:<3} {v:.3f}  {c:.3f}")
    r = pos.r if pos.r is not None else int(np.searchsorted(cum, VAR_TARGET) + 1)

    pca = PCA(n_components=r, svd_solver="full").fit(X_train)
    loadings = pl.DataFrame(
        pca.components_.T, schema=[f"PC{i}" for i in range(1, r + 1)]
    ).insert_column(0, pl.Series("feature", pos.style))
    print(f"\nloadings (r={r}, {cum[r - 1]:.1%} variance):")
    with pl.Config(tbl_rows=-1, float_precision=2):
        print(loadings)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    pcs = np.arange(1, len(var) + 1)
    ax.bar(pcs, var, label="component")
    ax.plot(pcs, cum, "-o", color="black", label="cumulative")
    ax.axhline(VAR_TARGET, ls="--", color="gray")
    ax.axvline(r + 0.5, ls=":", color="gray")
    ax.set_xlabel("principal component")
    ax.set_ylabel("share of variance")
    ax.set_title(f"{pos.name.upper()} style features: PCA scree (2016-2024)")
    ax.legend()
    _save(fig, pos, "scree")
    return pca, var, r


def choose_k(pos, Z_train, r):
    sweep = []
    for k in K_RANGE:
        km = _kmeans(k).fit(Z_train)
        sweep.append({
            "k": k,
            "silhouette": silhouette_score(Z_train, km.labels_),
            "inertia": km.inertia_,
            "min_size": int(np.bincount(km.labels_).min()),
        })
    sweep = pl.DataFrame(sweep)
    print("\nk sweep:")
    with pl.Config(tbl_rows=-1, float_precision=3):
        print(sweep)

    best_sil = sweep["silhouette"].max()
    shortlist = sweep.filter(pl.col("silhouette") >= best_sil - SIL_TOL)
    eligible = shortlist.filter(pl.col("min_size") >= MIN_CLUSTER_SIZE)
    rule_k = int((eligible if len(eligible) else shortlist)["k"].max())
    print(f"\nbest silhouette {best_sil:.3f}; shortlist k = {shortlist['k'].to_list()}; "
          f"rule pick k = {rule_k}")
    if best_sil < CONTINUUM_SIL:
        print(f"best silhouette below {CONTINUUM_SIL}: report {pos.name.upper()} "
              f"styles as a continuum")

    k_final = pos.k if pos.k is not None else rule_k
    print(f"using k = {k_final}")

    fig, ax1 = plt.subplots(figsize=(7, 4.5))
    ax1.plot(sweep["k"], sweep["silhouette"], "-o", label="silhouette")
    ax1.axhspan(best_sil - SIL_TOL, best_sil, color="gray", alpha=0.15)
    ax1.axvline(k_final, ls=":", color="gray")
    ax1.set_xlabel("k")
    ax1.set_ylabel("silhouette")
    ax2 = ax1.twinx()
    ax2.plot(sweep["k"], sweep["inertia"], "-s", color="tab:orange", label="inertia")
    ax2.set_ylabel("inertia")
    ax1.set_title(f"k-means on {r} PC scores: silhouette and inertia")
    fig.legend(loc="upper right", bbox_to_anchor=(0.88, 0.88))
    _save(fig, pos, "k_sweep")
    return k_final


def biplot(res):
    """PC1-PC2 scatter with loading arrows.

    Labels each long-career player once, at their season closest to its own
    centroid, plus the outlier seasons: farthest from their own centroid in all
    r dims, which is the distance k-means uses (an r-D outlier can sit mid-plot
    in this 2-D view).
    """
    pos, train, Z_train, km, pca, var = res.pos, res.train, res.Z_train, res.km, res.pca, res.var
    cum = np.cumsum(var)
    train = train.with_row_index("row")
    # Raise the season cutoff until the typical-season labels fit (WR has many long careers).
    n_seasons = train.group_by("player_id").len()["len"]
    min_seasons = next(t for t in range(LABEL_MIN_SEASONS, n_seasons.max() + 1)
                       if (n_seasons >= t).sum() <= MAX_TYPICAL_LABELS)
    typical = (
        train.filter(pl.len().over("player_id") >= min_seasons)
        .sort("centroid_dist")
        .group_by("player_id", maintain_order=True)
        .first()
    )
    outlier_cut = train["centroid_dist"].quantile(OUTLIER_Q)
    outliers = train.filter(pl.col("centroid_dist") >= outlier_cut)
    is_typical = np.isin(np.arange(len(train)), typical["row"].to_numpy())
    is_outlier = np.isin(np.arange(len(train)), outliers["row"].to_numpy())
    faded = ~(is_typical | is_outlier)

    fig, ax = plt.subplots(figsize=(12, 9.5))
    ax.scatter(Z_train[faded, 0], Z_train[faded, 1], c=km.labels_[faded],
               cmap="tab10", vmin=0, vmax=9, alpha=0.2, s=14)
    ax.scatter(Z_train[is_typical, 0], Z_train[is_typical, 1], c=km.labels_[is_typical],
               cmap="tab10", vmin=0, vmax=9, s=45, edgecolors="black", linewidths=0.6,
               label=f"most typical season, {pos.name.upper()}s with "
                     f"{min_seasons}+ seasons")
    ax.scatter(Z_train[is_outlier, 0], Z_train[is_outlier, 1], c=km.labels_[is_outlier],
               cmap="tab10", vmin=0, vmax=9, s=45, marker="D", edgecolors="black",
               linewidths=0.6, label=f"outlier: top {1 - OUTLIER_Q:.0%} distance to "
                                     f"own centroid in {res.r}-D (italic)")
    ax.scatter(km.cluster_centers_[:, 0], km.cluster_centers_[:, 1], marker="X",
               s=200, c=range(res.k), cmap="tab10", vmin=0, vmax=9, edgecolors="black")
    # Ring of points around each centroid that labels must avoid: the X marker
    # is much larger than a single point.
    angles = np.linspace(0, 2 * np.pi, 8, endpoint=False)
    radius = 0.035 * np.ptp(Z_train[:, :2], axis=0)
    ring = (km.cluster_centers_[:, None, :2]
            + radius * np.c_[np.cos(angles), np.sin(angles)]).reshape(-1, 2)
    avoid = np.r_[km.cluster_centers_[:, :2], ring]
    # Loading arrows scaled to the score range so they are readable on the same axes.
    scale = 0.8 * np.abs(Z_train[:, :2]).max() / np.abs(pca.components_[:2]).max()
    feat_texts = []
    for j, feat in enumerate(pos.style):
        dx, dy = pca.components_[0, j] * scale, pca.components_[1, j] * scale
        ax.arrow(0, 0, dx, dy, color="black", alpha=0.35, width=0.01, head_width=0.08)
        feat_texts.append(ax.text(dx * 1.04, dy * 1.04, feat, fontsize=8, color="dimgray"))
    # Last name only, plus first initial when two labeled players share a last name.
    labeled = (
        pl.concat([typical.select(train.columns), outliers]).unique("row")
        .with_columns(pl.col("player_name").str.split(" ").list.last().alias("last"))
        .with_columns(
            pl.when(pl.col("player_id").n_unique().over("last") > 1)
            .then(pl.col("player_name").str.slice(0, 1) + ". " + pl.col("last"))
            .otherwise(pl.col("last")).alias("label")
        )
    )
    texts = feat_texts + [
        ax.text(*Z_train[r["row"], :2], f"{r['label']} '{r['season'] % 100:02d}",
                fontsize=7.5, style="italic" if is_outlier[r["row"]] else "normal")
        for r in labeled.iter_rows(named=True)
    ]
    shown = is_typical | is_outlier
    ax.margins(0.06)
    adjust_text(
        texts, ax=ax,
        x=np.r_[Z_train[shown, 0], avoid[:, 0]],
        y=np.r_[Z_train[shown, 1], avoid[:, 1]],
        expand=(1.4, 1.8),
        force_text=(0.3, 0.5),
        arrowprops=dict(arrowstyle="-", color="gray", lw=0.5),
    )
    # Gray legend markers: color means cluster, marker shape means why it is labeled.
    ax.legend(handles=[
        Line2D([], [], ls="", marker=m, mfc="lightgray", mec="black", label=h.get_label())
        for m, h in zip("oD", ax.collections[1:3])
    ], loc="upper left", fontsize=8)
    ax.set_xlabel(f"PC1 ({var[0]:.1%})")
    ax.set_ylabel(f"PC2 ({var[1]:.1%})")
    ax.set_title(f"{pos.name.upper()} player-seasons 2016-2024, k={res.k} "
                 f"(clustered in {res.r} PCs; this view shows {cum[1]:.0%} of variance)")
    ax.grid(True, alpha=0.3)
    _save(fig, pos, "biplot")


def profiles(res):
    pos, train, k = res.pos, res.train, res.k
    profile = (
        train.group_by("cluster")
        .agg(
            pl.len().alias("n"),
            pl.col("player_id").n_unique().alias("players"),
            *[pl.col(c).mean() for c in pos.style],
            *[pl.col(c).mean() for c in pos.efficiency],
        )
        .sort("cluster")
    )
    print("\ncluster profiles (style = mean within-season z-score, efficiency = raw mean):")
    with pl.Config(tbl_cols=-1, tbl_width_chars=250, float_precision=2):
        print(profile)

    print(f"\n{N_CLOSEST} player-seasons closest to each centroid:")
    for c in range(k):
        closest = (
            train.filter(pl.col("cluster") == c)
            .sort("centroid_dist")
            .head(N_CLOSEST)
        )
        names = ", ".join(f"{r['player_name']} {r['season']}"
                          for r in closest.iter_rows(named=True))
        print(f"  cluster {c}: {names}")

    fig, ax = plt.subplots(figsize=(9, 0.6 * k + 2))
    heat = profile.select(pos.style).to_numpy()
    lim = np.abs(heat).max()
    im = ax.imshow(heat, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
    ax.set_xticks(range(len(pos.style)), pos.style, rotation=40, ha="right")
    ax.set_yticks(range(k), [f"cluster {c} (n={n})" for c, n in
                             zip(profile["cluster"], profile["n"])])
    for i in range(heat.shape[0]):
        for j in range(heat.shape[1]):
            ax.text(j, i, f"{heat[i, j]:.1f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax, label="mean within-season z-score")
    ax.set_title(f"{pos.name.upper()} cluster style profiles")
    _save(fig, pos, "profiles")


def report_holdout(res):
    train_dist_p90 = res.train["centroid_dist"].quantile(0.90)
    print(f"\n2025 assignments (train 90th pct centroid distance = {train_dist_p90:.2f}):")
    with pl.Config(tbl_rows=-1, float_precision=2):
        print(res.hold.select("player_name", "team", "cluster", "centroid_dist")
              .sort("cluster", "centroid_dist"))


def trajectories(res, names, nrows, ncols):
    """One panel per player: seasons in order on the PC1-PC2 plane, colored by
    the cluster assigned in r dims. Cluster switches need not look like
    boundary crossings here.
    """
    pos, Z_train, km, var = res.pos, res.Z_train, res.km, res.var
    seasons = pl.concat([
        df.select("player_name", "season", "cluster")
        .hstack(pl.DataFrame(Z[:, :2], schema=["x", "y"]))
        for df, Z in [(res.train, Z_train), (res.hold, res.Z_hold)]
    ])
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 4.25 * nrows),
                             sharex=True, sharey=True, squeeze=False)
    for ax, name in zip(axes.flat, names):
        ax.scatter(Z_train[:, 0], Z_train[:, 1], c=km.labels_, cmap="tab10",
                   vmin=0, vmax=9, alpha=0.12, s=8)
        ax.scatter(km.cluster_centers_[:, 0], km.cluster_centers_[:, 1], marker="X", s=90,
                   c=range(res.k), cmap="tab10", vmin=0, vmax=9, edgecolors="black",
                   alpha=0.6)
        p = seasons.filter(pl.col("player_name") == name).sort("season")
        ax.plot(p["x"], p["y"], "-", color="gray", lw=1, zorder=2)
        is_hold = ~p["season"].is_in(list(TRAIN_SEASONS)).to_numpy()
        for mask, kw in [(~is_hold, {}), (is_hold, dict(marker="s"))]:
            ax.scatter(p["x"].to_numpy()[mask], p["y"].to_numpy()[mask],
                       c=p["cluster"].to_numpy()[mask], cmap="tab10", vmin=0, vmax=9,
                       s=55, edgecolors="black", linewidths=0.7, zorder=3, **kw)
        years = [ax.text(r["x"], r["y"], f"'{r['season'] % 100:02d}", fontsize=7.5, zorder=4)
                 for r in p.iter_rows(named=True)]
        adjust_text(years, ax=ax, x=p["x"].to_numpy(), y=p["y"].to_numpy(),
                    arrowprops=dict(arrowstyle="-", color="gray", lw=0.4))
        ax.set_title(name, fontsize=11)
        ax.grid(True, alpha=0.3)
    for ax in axes[-1]:
        ax.set_xlabel(f"PC1 ({var[0]:.1%})")
    for ax in axes[:, 0]:
        ax.set_ylabel(f"PC2 ({var[1]:.1%})")
    fig.suptitle(f"{pos.name.upper()} style by season (color = cluster assigned in "
                 f"{res.r} PCs; square = 2025 holdout, projected)")
    fig.tight_layout()
    _save(fig, pos, "trajectories")


def save(res):
    pc_cols = [f"PC{i}" for i in range(1, res.r + 1)]
    out = pl.concat([
        df.select("player_id", "player_name", "season", "team", "cluster", "centroid_dist")
        .with_columns(pl.lit(split).alias("split"))
        .hstack(pl.DataFrame(Z, schema=pc_cols))
        for df, Z, split in [(res.train, res.Z_train, "train"),
                             (res.hold, res.Z_hold, "holdout")]
    ])
    path = DATA_DIR / f"{res.pos.name}_clusters.parquet"
    out.write_parquet(path)
    print(f"\nwrote {path} ({len(out)} rows)")


# ---------------------------------------------------------------- driver

def run(pos, raw=None):
    """Fit PCA and k-means on train, assign the holdout, write every standard
    figure and the cluster parquet. Position scripts add extra plots on the
    returned Result.
    """
    train, hold = load(pos, raw)
    X_train = train.select(pos.style).to_numpy()
    X_hold = hold.select(pos.style).to_numpy()

    pca, var, r = fit_pca(pos, X_train)
    Z_train = pca.transform(X_train)
    Z_hold = pca.transform(X_hold)  # centered with the training mean
    k = choose_k(pos, Z_train, r)

    km = _kmeans(k).fit(Z_train)
    train = train.with_columns(
        pl.Series("cluster", km.labels_),
        pl.Series("centroid_dist", km.transform(Z_train).min(axis=1)),
    )
    hold = hold.with_columns(
        pl.Series("cluster", km.predict(Z_hold)),
        pl.Series("centroid_dist", km.transform(Z_hold).min(axis=1)),
    )
    res = Result(pos, train, hold, Z_train, Z_hold, pca, km, var, r, k)

    biplot(res)
    profiles(res)
    report_holdout(res)
    save(res)
    return res
