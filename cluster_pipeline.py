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
    trajectories(res, ["Josh Allen", ...], nrows=2, ncols=3)
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from adjustText import adjust_text
from matplotlib import patheffects
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import adjusted_rand_score
from sklearn.metrics.cluster import contingency_matrix

from features import TRAIN_SEASONS, load_raw, zscore_within_season

VAR_TARGET = 0.90
K_RANGE = range(2, 11)
SIL_TOL = 0.02
MIN_CLUSTER_SIZE = 15
CONTINUUM_SIL = 0.25
SEED = 42
N_INIT = 50
N_CLOSEST = 5
LABEL_MIN_SEASONS = 5  # only players with at least this many training seasons get a "typical" label
LABEL_PER_CLUSTER = 5  # label this many closest-to-centroid players per cluster
N_LABELS = 20          # minimum labeled players; any shortfall is filled with top-yardage players
N_OUTLIERS = 8         # optionally also label this many seasons farthest from their own centroid

FIG_DIR = Path(__file__).parent / "figures"
DATA_DIR = Path(__file__).parent / "data"

# ---- plot style, shared by every figure
TRAIN_SPAN = f"{TRAIN_SEASONS.start}-{TRAIN_SEASONS[-1]}"
CMAP = plt.get_cmap("tab10")  # one fixed color per cluster index, in every plot
HALO = [patheffects.withStroke(linewidth=2.5, foreground="white")]  # keeps labels legible over points
NAME_SUFFIXES = {"jr", "sr", "ii", "iii", "iv", "v"}
NAME_PARTICLES = {"st.", "de", "van", "von", "la", "le", "da", "di"}


@dataclass
class Position:
    name: str             # "qb", "rb", ...: file prefix and plot titles
    features: Callable    # raw -> one row per player-season, e.g. qb_features
    style: list[str]      # clustering features
    efficiency: list[str] # profiled per cluster, never clustered on
    r: int | None = None  # None: smallest r reaching VAR_TARGET
    k: int | None = None  # None: silhouette rule pick
    yards: pl.Expr | None = None  # season yards; ranks the extra biplot labels (None: next-closest)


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


# ---------------------------------------------------------------- plot helpers

def _save(fig, pos, name):
    FIG_DIR.mkdir(exist_ok=True)
    fig.savefig(FIG_DIR / f"{pos.name}_{name}.png", dpi=200, bbox_inches="tight")


def _color(c):
    """RGBA for one cluster index."""
    return CMAP(int(c) % CMAP.N)


def _colors(labels):
    """(n, 4) RGBA array for an array of cluster indices."""
    return CMAP(np.asarray(labels, dtype=int) % CMAP.N)


def _short_name(full):
    """Compact, mostly unambiguous label: 'Odell Beckham Jr.' -> 'O. Beckham',
    'Amon-Ra St. Brown' -> 'A. St. Brown', 'D.J. Moore' -> 'D.J. Moore'.
    """
    parts = full.split()
    while len(parts) > 1 and parts[-1].lower().rstrip(".") in NAME_SUFFIXES:
        parts.pop()
    if len(parts) == 1:
        return parts[0]
    first = parts[0] if "." in parts[0] else f"{parts[0][0]}."
    last = parts[-1]
    if len(parts) > 2 and parts[-2].lower() in NAME_PARTICLES:
        last = f"{parts[-2]} {last}"
    return f"{first} {last}"


def _season_label(row):
    return f"{_short_name(row['player_name'])} '{row['season'] % 100:02d}"


def _cluster_handles(counts):
    return [Patch(facecolor=_color(c), edgecolor="black", label=f"cluster {c} (n={n})")
            for c, n in enumerate(counts)]


def _plot_scree(pos, var, r):
    cum = np.cumsum(var)
    pcs = np.arange(1, len(var) + 1)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar(pcs, var, alpha=0.8, label="per component")
    ax.plot(pcs, cum, "-o", color="black", label="cumulative")
    ax.axhline(VAR_TARGET, ls="--", color="gray", lw=1)
    ax.text(0.6, VAR_TARGET + 0.01, f"{VAR_TARGET:.0%} target", fontsize=8,
            color="gray", va="bottom")
    ax.axvline(r + 0.5, ls=":", color="gray", label=f"r = {r} kept")
    ax.set_xticks(pcs)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("principal component")
    ax.set_ylabel("share of variance")
    ax.set_title(f"{pos.name.upper()} style features: PCA scree ({TRAIN_SPAN})")
    ax.legend(loc="center right")
    _save(fig, pos, "scree")


def _plot_k_sweep(pos, ks, silhouette, inertia, best_sil, k_final, r):
    blue, orange = "tab:blue", "tab:orange"
    fig, ax1 = plt.subplots(figsize=(7, 4.5))
    ax2 = ax1.twinx()
    (l_sil,) = ax1.plot(ks, silhouette, "-o", color=blue, label="silhouette")
    (l_ine,) = ax2.plot(ks, inertia, "-s", color=orange, label="inertia")
    band = ax1.axhspan(best_sil - SIL_TOL, best_sil, color="gray", alpha=0.15,
                       label=f"within {SIL_TOL} of best silhouette")
    chosen = ax1.axvline(k_final, ls=":", color="gray", label=f"k = {k_final}")
    ax1.set_xticks(ks)
    ax1.set_xlabel("k")
    ax1.set_ylabel("silhouette", color=blue)
    ax2.set_ylabel("inertia", color=orange)
    ax1.tick_params(axis="y", colors=blue)
    ax2.tick_params(axis="y", colors=orange)
    ax1.set_title(f"{pos.name.upper()}: k-means on {r} PC scores")
    # Legend below the axes so it never covers either curve.
    ax1.legend(handles=[l_sil, l_ine, band, chosen], loc="upper center",
               bbox_to_anchor=(0.5, -0.15), ncol=2, frameon=False, fontsize=9)
    _save(fig, pos, "k_sweep")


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

    _plot_scree(pos, var, r)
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

    _plot_k_sweep(pos, sweep["k"].to_list(), sweep["silhouette"].to_list(),
                  sweep["inertia"].to_list(), best_sil, k_final, r)
    return k_final


def biplot(res):
    """PC1-PC2 scatter with loading arrows.

    Labels, one season per player:
      1. the LABEL_PER_CLUSTER closest-to-centroid long-career players in each
         cluster (circles), each at the season closest to their own centroid;
      2. if that is fewer than N_LABELS players, the shortfall filled with the
         highest-yardage players, rotating through the clusters so each gets its
         top-yardage players first (triangles), each at their best-yardage season;
      3. optionally the N_OUTLIERS seasons farthest from their own centroid in
         all r dims (diamonds, italic). An r-D outlier can sit mid-plot in this
         2-D view.
    """
    pos, train, Z, km, pca, var = res.pos, res.train, res.Z_train, res.km, res.pca, res.var
    cum = np.cumsum(var)
    rank_key = pos.yards.fill_null(0) if pos.yards is not None else -pl.col("centroid_dist")
    train = train.with_row_index("row").with_columns(rank_key.alias("label_rank"))
    cols = train.columns
    typical = (
        train.filter(pl.len().over("player_id") >= LABEL_MIN_SEASONS)
        .sort("centroid_dist")
        .group_by("player_id", maintain_order=True)
        .first()
        .sort("centroid_dist")
        .group_by("cluster", maintain_order=True)
        .head(LABEL_PER_CLUSTER)
    )
    outliers = train.sort("centroid_dist", descending=True).head(N_OUTLIERS)
    base = pl.concat([typical.select(cols), outliers]).unique("row")
    need = max(0, N_LABELS - base["player_id"].n_unique())
    fill = (
        train.filter(~pl.col("player_id").is_in(base["player_id"].to_list()))
        .sort("label_rank", descending=True)
        .group_by("player_id", maintain_order=True)
        .first()  # each player's best-yardage season
        .with_columns(pl.col("label_rank").rank("ordinal", descending=True).over("cluster").alias("rk"))
        .sort("rk", "cluster")
        .head(need)
        .select(cols)
    )
    labeled = pl.concat([base, fill]).unique("row")

    idx = np.arange(len(train))
    is_typical = np.isin(idx, typical["row"].to_numpy())
    is_outlier = np.isin(idx, outliers["row"].to_numpy())
    is_fill = np.isin(idx, fill["row"].to_numpy())
    faded = ~(is_typical | is_outlier | is_fill)
    colors = _colors(km.labels_)

    fig, ax = plt.subplots(figsize=(12, 9.5))

    def scatter(mask, **kw):
        if mask.any():
            ax.scatter(Z[mask, 0], Z[mask, 1], c=colors[mask], **kw)

    scatter(faded, alpha=0.2, s=14)
    scatter(is_typical, s=45, edgecolors="black", linewidths=0.6)
    scatter(is_fill, s=55, marker="^", edgecolors="black", linewidths=0.6)
    scatter(is_outlier, s=45, marker="D", edgecolors="black", linewidths=0.6)
    ax.scatter(km.cluster_centers_[:, 0], km.cluster_centers_[:, 1], marker="X",
               s=200, c=_colors(np.arange(res.k)), edgecolors="black")

    # Loading arrows scaled to the score range so they are readable on the same axes.
    # annotate() arrows keep a constant head size regardless of the data range.
    scale = 0.8 * np.abs(Z[:, :2]).max() / np.abs(pca.components_[:2]).max()
    tips = pca.components_[:2].T * scale  # (n_features, 2)
    feat_texts = []
    for (dx, dy), feat in zip(tips, pos.style):
        ax.annotate("", xy=(dx, dy), xytext=(0, 0),
                    arrowprops=dict(arrowstyle="->", color="black", alpha=0.35, lw=1))
        feat_texts.append(ax.text(dx * 1.04, dy * 1.04, feat, fontsize=8, color="dimgray",
                                  path_effects=HALO))
    ax.margins(0.06)
    ax.update_datalim(tips)  # annotate() does not move the limits; make room for the arrows
    ax.autoscale_view()

    label_texts = [
        ax.text(Z[row["row"], 0], Z[row["row"], 1], _season_label(row), fontsize=7.5,
                style="italic" if is_outlier[row["row"]] else "normal", path_effects=HALO)
        for row in labeled.iter_rows(named=True)
    ]
    shown = is_typical | is_fill | is_outlier
    adjust_text(
        feat_texts + label_texts, ax=ax,
        x=np.r_[Z[shown, 0], km.cluster_centers_[:, 0]],
        y=np.r_[Z[shown, 1], km.cluster_centers_[:, 1]],
        expand=(1.3, 1.6),
        arrowprops=dict(arrowstyle="-", color="gray", lw=0.5),
    )

    # Legend sits outside the axes (adjust_text cannot see it, so it must not overlap labels).
    # Color = cluster; marker shape = why a season is labeled.
    gray = dict(ls="", mfc="lightgray", mec="black")
    handles = _cluster_handles(np.bincount(km.labels_, minlength=res.k)) + [
        Line2D([], [], marker="o", **gray,
               label=f"{LABEL_PER_CLUSTER} closest to centroid per cluster "
                     f"({pos.name.upper()}s with {LABEL_MIN_SEASONS}+ seasons)"),
        Line2D([], [], marker="^", **gray,
               label=f"top yardage, fills to {N_LABELS} labeled players"),
        *([Line2D([], [], marker="D", **gray,
                  label=f"{N_OUTLIERS} farthest from own centroid in {res.r}-D (italic)")]
          if N_OUTLIERS else []),
        Line2D([], [], marker="X", ms=10, **gray, label="cluster centroid"),
    ]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1.0),
              fontsize=8, frameon=False)
    ax.set_xlabel(f"PC1 ({var[0]:.1%})")
    ax.set_ylabel(f"PC2 ({var[1]:.1%})")
    ax.set_title(f"{pos.name.upper()} player-seasons {TRAIN_SPAN}, k={res.k}\n"
                 f"clustered in {res.r} PCs; this view shows {cum[1]:.0%} of variance",
                 fontsize=11)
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

    fig, ax = plt.subplots(figsize=(max(9, 0.9 * len(pos.style)), 0.6 * k + 2))
    heat = profile.select(pos.style).to_numpy()
    lim = np.abs(heat).max()
    im = ax.imshow(heat, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
    ax.set_xticks(range(len(pos.style)), pos.style, rotation=40, ha="right",
                  rotation_mode="anchor")
    ax.set_yticks(range(k), [f"cluster {c} (n={n})" for c, n in
                             zip(profile["cluster"], profile["n"])])
    for i in range(heat.shape[0]):
        for j in range(heat.shape[1]):
            # White text on the saturated ends of the colormap, black in the pale middle.
            ax.text(j, i, f"{heat[i, j]:.1f}", ha="center", va="center", fontsize=8,
                    color="white" if abs(heat[i, j]) > 0.6 * lim else "black")
    fig.colorbar(im, ax=ax, label="mean within-season z-score")
    ax.set_title(f"{pos.name.upper()} cluster style profiles")
    _save(fig, pos, "profiles")


def report_holdout(res):
    train_dist_p90 = res.train["centroid_dist"].quantile(0.90)
    print(f"\n2025 assignments (train 90th pct centroid distance = {train_dist_p90:.2f}):")
    with pl.Config(tbl_rows=-1, float_precision=2):
        print(res.hold.select("player_name", "team", "cluster", "centroid_dist")
              .sort("cluster", "centroid_dist"))

def plot_and_compare(res, names = None):
    tracked_players = {
        "rb": [
            "Derrick Henry", "Christian McCaffrey", "Saquon Barkley",
            "Alvin Kamara", "Nick Chubb", "Josh Jacobs", "Aaron Jones",
            "Ezekiel Elliott", "Joe Mixon", "Austin Ekeler",
        ],
        "wr": [
            "Davante Adams", "Tyreek Hill", "Stefon Diggs", "Mike Evans",
            "Cooper Kupp", "Justin Jefferson", "CeeDee Lamb",
            "Ja'Marr Chase", "A.J. Brown", "Deebo Samuel",
        ],
        "te": [
            "Travis Kelce", "George Kittle", "Mark Andrews", "Dallas Goedert",
            "Tyler Higbee", "David Njoku", "T.J. Hockenson", "Evan Engram",
            "Hunter Henry", "Dalton Schultz",
        ],
    }

    if names is None:
        names = tracked_players[res.pos.name]

    trajectories(res, names, nrows=2, ncols=5)

    # Give Ward the same training PCA scores and cluster count as K-means.
    scores = res.Z_train
    kmeans_labels = res.km.labels_
    ward_labels = AgglomerativeClustering(
        n_clusters=res.k,
        linkage="ward",
    ).fit_predict(scores)

    print(f"K-means silhouette: {silhouette_score(scores, kmeans_labels):.3f}")
    print(f"Ward silhouette:    {silhouette_score(scores, ward_labels):.3f}")
    print(f"Adjusted Rand index: {adjusted_rand_score(kmeans_labels, ward_labels):.3f}")
    overlap = contingency_matrix(kmeans_labels, ward_labels)

    # Each percentage is relative to its K-means cluster (one row).
    row_pct = 100 * overlap / overlap.sum(axis=1, keepdims=True)

    fig, ax = plt.subplots(figsize=(7, 5), layout="constrained")
    image = ax.imshow(row_pct, cmap="Blues", vmin=0, vmax=100)

    ax.set_xticks(range(overlap.shape[1]), np.unique(ward_labels))
    ax.set_yticks(range(overlap.shape[0]), np.unique(kmeans_labels))
    ax.set_xlabel("Ward cluster")
    ax.set_ylabel("K-means cluster")
    ax.set_title("Player-season overlap, 2016–2024")

    for (row, col), count in np.ndenumerate(overlap):
        pct = row_pct[row, col]
        ax.text(
            col, row, f"{count}\n({pct:.1f}%)",
            ha="center", va="center",
            color="white" if pct > 55 else "black",
        )

    fig.colorbar(image, ax=ax, label="% of K-means cluster")
    _save(fig, res.pos, "cluster_overlap")

    fig, axes = plt.subplots(
        1, 2, figsize=(12, 5), sharex=True, sharey=True,
        layout="constrained",
    )

    panels = [
        ("K-means", kmeans_labels, "tab10"),
        ("Ward", ward_labels, "Set2"),
    ]

    for ax, (title, labels, palette) in zip(axes, panels):
        colors = plt.get_cmap(palette)

        for cluster in np.unique(labels):
            mask = labels == cluster
            ax.scatter(
                scores[mask, 0], scores[mask, 1],
                color=colors(int(cluster)), s=24, alpha=0.65,
                label=f"Cluster {cluster} (n={mask.sum()})",
            )

        ax.set_title(title)
        ax.set_xlabel(f"PC1 ({res.var[0]:.1%})")
        ax.grid(alpha=0.2)
        ax.legend()

    axes[0].set_ylabel(f"PC2 ({res.var[1]:.1%})")
    fig.suptitle(f"Clustering on {res.r} PCs, shown in two dimensions")
    _save(fig, res.pos, "kmeans_vs_ward")

def trajectories(res, names, nrows, ncols):
    """One panel per player: seasons in order on the PC1-PC2 plane, colored by
    the cluster assigned in r dims, arrows showing direction. Cluster switches
    need not look like boundary crossings here.
    """
    if len(names) > nrows * ncols:
        raise ValueError(f"{len(names)} players do not fit in a {nrows}x{ncols} grid")
    pos, Z_train, km, var = res.pos, res.Z_train, res.km, res.var
    seasons = pl.concat([
        df.select("player_name", "season", "cluster")
        .hstack(pl.DataFrame(Z[:, :2], schema=["x", "y"]))
        for df, Z in [(res.train, Z_train), (res.hold, res.Z_hold)]
    ])
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 4.25 * nrows),
                             sharex=True, sharey=True, squeeze=False,
                             layout="constrained")

    # Fix the shared limits up front so label placement later uses the final geometry.
    Z_all = np.vstack([Z_train[:, :2], res.Z_hold[:, :2]])
    pad = 0.05 * np.ptp(Z_all, axis=0)
    axes[0, 0].set_xlim(Z_all[:, 0].min() - pad[0], Z_all[:, 0].max() + pad[0])
    axes[0, 0].set_ylim(Z_all[:, 1].min() - pad[1], Z_all[:, 1].max() + pad[1])

    pending = []  # (ax, year labels, x, y), placed after the layout is final
    for ax, name in zip(axes.flat, names):
        ax.scatter(Z_train[:, 0], Z_train[:, 1], c=_colors(km.labels_), alpha=0.12, s=8)
        ax.scatter(km.cluster_centers_[:, 0], km.cluster_centers_[:, 1], marker="X", s=90,
                   c=_colors(np.arange(res.k)), edgecolors="black", alpha=0.6)
        ax.set_title(name, fontsize=11)
        ax.grid(True, alpha=0.3)
        p = seasons.filter(pl.col("player_name") == name).sort("season")
        if p.is_empty():
            ax.text(0.5, 0.5, "no seasons found", transform=ax.transAxes,
                    ha="center", color="gray")
            continue
        x, y = p["x"].to_numpy(), p["y"].to_numpy()
        for (x0, y0), (x1, y1) in zip(zip(x[:-1], y[:-1]), zip(x[1:], y[1:])):
            ax.annotate("", xy=(x1, y1), xytext=(x0, y0), zorder=2,
                        arrowprops=dict(arrowstyle="->", color="gray", lw=1,
                                        shrinkA=4, shrinkB=4))
        is_hold = ~p["season"].is_in(list(TRAIN_SEASONS)).to_numpy()
        cl = _colors(p["cluster"].to_numpy())
        for mask, kw in [(~is_hold, {}), (is_hold, dict(marker="s"))]:
            if mask.any():
                ax.scatter(x[mask], y[mask], c=cl[mask], s=55, edgecolors="black",
                           linewidths=0.7, zorder=3, **kw)
        years = [ax.text(row["x"], row["y"], f"'{row['season'] % 100:02d}", fontsize=7.5,
                         zorder=4, path_effects=HALO)
                 for row in p.iter_rows(named=True)]
        pending.append((ax, years, x, y))

    for ax in axes.flat[len(names):]:
        ax.set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel(f"PC1 ({var[0]:.1%})")
    for ax in axes[:, 0]:
        ax.set_ylabel(f"PC2 ({var[1]:.1%})")
    fig.suptitle(f"{pos.name.upper()} style by season (color = cluster assigned in "
                 f"{res.r} PCs; square = 2025 holdout, projected)")
    fig.legend(handles=_cluster_handles(np.bincount(km.labels_, minlength=res.k)),
               loc="outside lower center", ncol=min(res.k, 5), frameon=False, fontsize=9)

    fig.canvas.draw()  # apply the constrained layout before measuring text boxes
    for ax, years, x, y in pending:
        adjust_text(years, ax=ax, x=x, y=y,
                    arrowprops=dict(arrowstyle="-", color="gray", lw=0.4))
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