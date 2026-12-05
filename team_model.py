"""Team archetypes vs. offensive success (same-season, descriptive).

Step 1: one row per team-season. For each position, the share of the team's
usage that went to each style cluster (QB: dropbacks + designed runs,
RB: carries + targets, WR/TE: targets). Usage is counted from play-by-play
per team, so traded players are split correctly. Players below a position's
clustering qualifier have no cluster and are left out of the shares; the
coverage columns report how much team usage the shares rest on.

Step 2: descriptive checks on 2016-2024 only (2025 stays untouched for the
model test). Outcome is offensive EPA/play centered within season, since
league-wide EPA drifts year to year.
"""

import sys

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from scipy import stats

from cluster_pipeline import DATA_DIR, FIG_DIR
from features import TRAIN_SEASONS, load_raw

POSITIONS = ["qb", "rb", "wr", "te"]
KEY = ["team", "season"]

# `python team_model.py nofield` reads rb/wr/te_nofield_clusters.parquet (see
# nofield_cluster.py) and tags its outputs with the variant name.
VARIANT = sys.argv[1] if len(sys.argv) > 1 else ""
TAG = f"_{VARIANT}" if VARIANT else ""


def cluster_file(pos):
    name = pos if pos == "qb" or not VARIANT else f"{pos}_{VARIANT}"
    return DATA_DIR / f"{name}_clusters.parquet"


# ---------------------------------------------------------------- step 1

def player_usage(pbp):
    """Per player-team-season usage counts from play-by-play."""
    dropbacks = (
        pbp.filter((pl.col("qb_dropback") == 1) & pl.col("passer_id").is_not_null())
        .group_by(pl.col("passer_id").alias("player_id"), pl.col("posteam").alias("team"), "season")
        .agg(pl.len().alias("dropbacks"))
    )
    carries = (
        pbp.filter((pl.col("play_type") == "run") & (pl.col("qb_dropback") != 1)
                   & pl.col("rusher_id").is_not_null())
        .group_by(pl.col("rusher_id").alias("player_id"), pl.col("posteam").alias("team"), "season")
        .agg(pl.len().alias("carries"))
    )
    targets = (
        pbp.filter((pl.col("pass_attempt") == 1) & (pl.col("sack") != 1)
                   & pl.col("receiver_id").is_not_null())
        .group_by(pl.col("receiver_id").alias("player_id"), pl.col("posteam").alias("team"), "season")
        .agg(pl.len().alias("targets"))
    )
    keys = ["player_id", "team", "season"]
    return (
        dropbacks.join(carries, on=keys, how="full", coalesce=True)
        .join(targets, on=keys, how="full", coalesce=True)
        .fill_null(0)
    )


def usage_weight(pos):
    if pos == "qb":
        return pl.col("dropbacks") + pl.col("carries")
    if pos == "rb":
        return pl.col("carries") + pl.col("targets")
    return pl.col("targets")


def team_shares(pos, usage, team_totals):
    """Cluster usage shares and coverage for one position, one row per team-season."""
    clusters = pl.read_parquet(cluster_file(pos)).select(
        "player_id", "season", "cluster"
    )
    # Cluster is a player-season label; usage is split by team via pbp.
    df = (
        usage.join(clusters, on=["player_id", "season"], how="inner")
        .with_columns(usage_weight(pos).alias("w"))
        .filter(pl.col("w") > 0)
    )
    k = clusters["cluster"].max() + 1
    wide = (
        df.group_by(KEY)
        .agg(
            pl.col("w").sum().alias(f"{pos}_usage"),
            *[pl.col("w").filter(pl.col("cluster") == c).sum().alias(f"{pos}_c{c}")
              for c in range(k)],
        )
        .with_columns([(pl.col(f"{pos}_c{c}") / pl.col(f"{pos}_usage")).alias(f"{pos}_c{c}")
                       for c in range(k)])
    )
    # Coverage: clustered usage over the team's total usage of that kind.
    denom = {"qb": "team_dropbacks_runs", "rb": "team_carries_targets",
             "wr": "team_targets", "te": "team_targets"}[pos]
    return (
        wide.join(team_totals, on=KEY, how="left")
        .with_columns((pl.col(f"{pos}_usage") / pl.col(denom)).alias(f"{pos}_coverage"))
        .select(*KEY, *[f"{pos}_c{c}" for c in range(k)], f"{pos}_coverage")
    )


def build_team_table(raw):
    pbp = raw["pbp"]
    outcome = (
        pbp.filter(pl.col("epa").is_not_null())
        .group_by(pl.col("posteam").alias("team"), "season")
        .agg(
            pl.col("epa").mean().alias("epa_per_play"),
            pl.col("success").mean().alias("success_rate"),
            pl.len().alias("plays"),
        )
        .with_columns(
            (pl.col("epa_per_play") - pl.col("epa_per_play").mean().over("season"))
            .alias("epa_centered")
        )
    )
    usage = player_usage(pbp)
    team_totals = usage.group_by(KEY).agg(
        pl.col("targets").sum().alias("team_targets"),
        (pl.col("carries") + pl.col("targets")).sum().alias("team_carries_targets"),
        # QB denominator: dropbacks plus designed runs by anyone who dropped back.
        (pl.col("dropbacks") + pl.col("carries")).filter(pl.col("dropbacks") > 0)
        .sum().alias("team_dropbacks_runs"),
    )

    table = outcome
    for pos in POSITIONS:
        table = table.join(team_shares(pos, usage, team_totals), on=KEY, how="left")
    return table.with_columns(
        pl.when(pl.col("season").is_in(list(TRAIN_SEASONS)))
        .then(pl.lit("train")).otherwise(pl.lit("holdout")).alias("split")
    ).sort(KEY)


def share_cols(table, pos):
    return [c for c in table.columns if c.startswith(f"{pos}_c") and c[len(pos) + 2:].isdigit()]


def report_coverage(table):
    print(f"\nteam-seasons: {len(table)}  "
          f"(train {table.filter(pl.col('split') == 'train').height}, "
          f"holdout {table.filter(pl.col('split') == 'holdout').height})")
    print("\nusage coverage by clustered players (median / 10th pct / min):")
    for pos in POSITIONS:
        cov = table[f"{pos}_coverage"]
        missing = table[f"{pos}_c0"].null_count()
        print(f"  {pos}: {cov.median():.2f} / {cov.quantile(0.10):.2f} / {cov.min():.2f}"
              f"   team-seasons with no clustered {pos}: {missing}")
    print("  (wr/te coverage is a share of all team targets, so it is below 1 by design)")


def describe_clusters(raw, usage):
    """Highest-usage player-seasons per cluster, to put names on cluster ids."""
    print("\nhighest-usage player-seasons per cluster (train):")
    for pos in POSITIONS:
        cl = pl.read_parquet(cluster_file(pos)).filter(pl.col("split") == "train")
        u = (usage.group_by("player_id", "season").agg(usage_weight(pos).sum().alias("w")))
        top = (
            cl.join(u, on=["player_id", "season"], how="left")
            .sort("w", descending=True)
            .group_by("cluster", maintain_order=True)
            .agg(pl.len().alias("n"), pl.col("player_name").head(4), pl.col("season").head(4))
            .sort("cluster")
        )
        for row in top.iter_rows(named=True):
            names = ", ".join(f"{n} '{str(s)[2:]}" for n, s in zip(row["player_name"], row["season"]))
            print(f"  {pos}_c{row['cluster']}: {names}")


# ---------------------------------------------------------------- step 2

def qb_boxplot(train):
    """EPA/play by the QB cluster that took the most of the team's dropbacks."""
    cols = share_cols(train, "qb")
    df = (
        train.drop_nulls(cols)
        .with_columns(
            pl.concat_list(cols).list.arg_max().alias("qb_main"),
            pl.max_horizontal(cols).alias("qb_main_share"),
        )
    )
    groups = [df.filter(pl.col("qb_main") == c)["epa_centered"].to_numpy()
              for c in range(len(cols))]
    f, p_anova = stats.f_oneway(*groups)
    h, p_kw = stats.kruskal(*groups)
    print("\nQB: main cluster (most team dropbacks) vs season-centered EPA/play")
    for c, g in enumerate(groups):
        print(f"  qb_c{c}: n={len(g):3d}  mean={g.mean():+.3f}  median={np.median(g):+.3f}")
    print(f"  ANOVA F={f:.2f} p={p_anova:.4f}   Kruskal-Wallis H={h:.2f} p={p_kw:.4f}")
    print(f"  team-seasons where main QB cluster had <75% of dropbacks: "
          f"{(df['qb_main_share'] < 0.75).sum()}")

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.boxplot(groups, tick_labels=[f"qb_c{c}\n(n={len(g)})" for c, g in enumerate(groups)])
    rng = np.random.default_rng(0)
    for i, g in enumerate(groups, start=1):
        ax.scatter(i + rng.uniform(-0.12, 0.12, len(g)), g, s=8, alpha=0.4, color="gray")
    ax.axhline(0, color="black", lw=0.5, ls="--")
    ax.set_ylabel("offensive EPA/play (centered within season)")
    ax.set_title(f"Main QB cluster vs offense, 2016-2024\n"
                 f"ANOVA p={p_anova:.3f}, Kruskal-Wallis p={p_kw:.3f}")
    FIG_DIR.mkdir(exist_ok=True)
    fig.savefig(FIG_DIR / f"team_qb_box{TAG}.png", dpi=200, bbox_inches="tight")


def share_scatter(train):
    """Season-centered EPA/play against every cluster share, one panel each."""
    panels = [(pos, c) for pos in POSITIONS for c in share_cols(train, pos)]
    ncols = 4
    nrows = int(np.ceil(len(panels) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3.4 * nrows), sharey=True)
    print("\nshare of position usage vs season-centered EPA/play (train):")
    print(f"  {'share':8s} {'n':>4s} {'mean':>6s} {'pearson r':>10s} {'p':>7s} {'spearman':>9s} {'p':>7s}")
    for ax, (pos, col) in zip(axes.flat, panels):
        df = train.drop_nulls(col)
        x, y = df[col].to_numpy(), df["epa_centered"].to_numpy()
        r, p = stats.pearsonr(x, y)
        rho, p_s = stats.spearmanr(x, y)
        print(f"  {col:8s} {len(x):4d} {x.mean():6.2f} {r:+10.3f} {p:7.4f} {rho:+9.3f} {p_s:7.4f}")
        ax.scatter(x, y, s=8, alpha=0.4)
        slope, icept = np.polyfit(x, y, 1)
        xs = np.array([0, 1])
        ax.plot(xs, icept + slope * xs, color="red", lw=1)
        ax.axhline(0, color="black", lw=0.5, ls="--")
        ax.set_title(f"{col}: r={r:+.2f} (p={p:.3f})", fontsize=10)
        ax.set_xlim(-0.03, 1.03)
        ax.set_xlabel(f"share of team {pos.upper()} usage")
    for ax in axes.flat[len(panels):]:
        ax.set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel("EPA/play (season-centered)")
    fig.suptitle("Cluster usage share vs offensive EPA/play, 2016-2024", y=1.0)
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"team_share_scatter{TAG}.png", dpi=200, bbox_inches="tight")


if __name__ == "__main__":
    raw = load_raw()
    table = build_team_table(raw)
    report_coverage(table)
    describe_clusters(raw, player_usage(raw["pbp"]))

    path = DATA_DIR / f"team_seasons{TAG}.parquet"
    table.write_parquet(path)
    print(f"\nwrote {path} ({len(table)} rows)")

    train = table.filter(pl.col("split") == "train")
    qb_boxplot(train)
    share_scatter(train)
    plt.show()
