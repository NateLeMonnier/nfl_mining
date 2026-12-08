"""PPR fantasy points per game by style cluster, one panel per position.

Points come from nflreadpy weekly player stats (regular season only); games
are the weeks a player appears in those stats. All seasons 2016-2025 are
plotted. Each panel title carries a Kruskal-Wallis test across clusters, since
points per game are right-skewed.
"""

import matplotlib.pyplot as plt
import nflreadpy as nfl
import numpy as np
import polars as pl
from scipy import stats

from cluster_pipeline import DATA_DIR, FIG_DIR
from features import SEASONS, _cached

POSITIONS = ["qb", "rb", "wr", "te"]

# Short names from results.txt; QB c1 has no name yet.
CLUSTER_NAMES = {
    "qb": ["quick game", "", "aggressive", "designed run"],
    "rb": ["inside / short-yardage", "heavy box / screens", "outside / receiving"],
    "wr": ["possession / slot", "outside / vertical", "designed touches / YAC"],
    "te": ["short-area / blocking", "downfield receiving"],
}


def fantasy_per_game():
    weekly = _cached(
        "player_stats_2016_2025",
        lambda: nfl.load_player_stats(list(SEASONS)),
    )
    return (
        weekly.filter(pl.col("season_type") == "REG")
        .group_by("player_id", "season")
        .agg(pl.len().alias("games"), pl.col("fantasy_points_ppr").sum().alias("ppr_points"))
        .with_columns((pl.col("ppr_points") / pl.col("games")).alias("ppr_per_game"))
    )


def p_label(p):
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


def main():
    fpg = fantasy_per_game()
    fig, axes = plt.subplots(1, 4, figsize=(18, 5.5))
    rng = np.random.default_rng(0)

    for ax, pos in zip(axes, POSITIONS):
        df = pl.read_parquet(DATA_DIR / f"{pos}_clusters.parquet").join(
            fpg, on=["player_id", "season"], how="left"
        )
        missing = df["ppr_per_game"].null_count()
        if missing:
            print(f"{pos}: {missing} player-seasons with no weekly stats, dropped")
        df = df.drop_nulls("ppr_per_game")

        ks = sorted(df["cluster"].unique().to_list())
        groups = [df.filter(pl.col("cluster") == k)["ppr_per_game"].to_numpy() for k in ks]
        h, p = stats.kruskal(*groups)

        ax.boxplot(groups, positions=range(len(ks)), widths=0.55, showfliers=False,
                   medianprops={"color": "black"})
        for i, g in enumerate(groups):
            x = i + rng.uniform(-0.18, 0.18, len(g))
            ax.scatter(x, g, s=8, alpha=0.35, color=f"C{i}", zorder=3)

        names = CLUSTER_NAMES[pos]
        ax.set_xticks(range(len(ks)))
        ax.set_xticklabels(
            [f"c{k}\n{names[k].replace(' / ', ' /\n')}\n(n={len(g)})".replace("\n\n", "\n")
             for k, g in zip(ks, groups)],
            fontsize=8,
        )
        ax.set_title(f"{pos.upper()}: Kruskal-Wallis {p_label(p)}")
        ax.set_ylabel("PPR points per game")
        ax.grid(axis="y", alpha=0.3)

        print(f"\n{pos.upper()}  H = {h:.1f}, {p_label(p)}")
        for k, g in zip(ks, groups):
            print(f"  c{k} {names[k]:<24} n={len(g):<4} median={np.median(g):5.1f}  mean={g.mean():5.1f}")

    fig.suptitle("PPR fantasy points per game by style cluster, 2016-2025 regular season")
    fig.tight_layout()
    out = FIG_DIR / "fantasy_by_cluster.png"
    fig.savefig(out, dpi=200)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
