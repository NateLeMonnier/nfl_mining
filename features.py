"""Shared data loading and feature building for the NFL style-clustering project.

Every position script builds its feature table through this module so sample
cutoffs, null handling, and season adjustment are identical across positions.

Each <pos>_features() returns one row per player-season with:
    - id columns (player_id, player_name, season, team)
    - usage columns (attempts, targets, carries, snap_share, ...) used only as
      team-mix weights, never as clustering features
    - the <POS>_STYLE columns (cluster on these)
    - the <POS>_EFFICIENCY columns (profile clusters / outcomes only)

Usage:
    from features import load_raw, wr_features, WR_STYLE, zscore_within_season
    raw = load_raw()
    wr = zscore_within_season(wr_features(raw), WR_STYLE)
"""

from pathlib import Path

import nflreadpy as nfl
import numpy as np
import polars as pl

SEASONS = range(2016, 2026)
TRAIN_SEASONS = range(2016, 2025)  # 2025 is the holdout
CACHE_DIR = Path(__file__).parent / "data"

TE_MIN_SNAP_SHARE = 0.40
DEEP_AIR_YARDS = 20

# Route labels change names across eras (e.g. IN vs IN/DIG); collapse them.
# Route is recorded only for the targeted receiver on each pass play.
ROUTE_GROUPS = {
    "FLAT": "short", "HITCH": "short", "HITCH/CURL": "short", "SLANT": "short",
    "QUICK OUT": "short", "ANGLE": "short", "TEXAS/ANGLE": "short",
    "SWING": "short", "SHALLOW CROSS/DRAG": "short",
    "IN": "intermediate", "IN/DIG": "intermediate", "OUT": "intermediate",
    "DEEP OUT": "intermediate", "CROSS": "intermediate",
    "GO": "deep", "POST": "deep", "CORNER": "deep", "WHEEL": "deep",
    "SCREEN": "screen",
}

QB_STYLE = [
    "avg_time_to_throw", "adot", "aggressiveness", "deep_rate",
    "behind_los_rate", "middle_rate", "scramble_rate", "designed_run_rate",
]
QB_EFFICIENCY = ["epa_per_dropback", "cpoe", "success_rate", "sack_rate"]

# Field-position and down-distance features are team-relative (observed /
# expected given the team's own situational mix): raw inside-10 and
# short-yardage carry rates track how often the offense gets there, which
# leaks team success into the style clusters.
RB_STYLE = [
    "pct_8_box", "avg_time_to_los", "outside_run_rate", "short_yardage_index",
    "goal_line_index", "target_rate", "adot", "screen_share",
]
RB_EFFICIENCY = ["ryoe_per_att", "epa_per_carry", "success_rate", "yards_per_target"]

# inside_20_rate dropped from WR and TE: red-zone share tracks offense quality.
WR_STYLE = [
    "avg_cushion", "avg_separation", "adot", "deep_rate", "behind_los_rate",
    "middle_rate", "short_route_share", "intermediate_route_share", "rush_share",
]
WR_EFFICIENCY = ["epa_per_target", "catch_pct_over_exp", "yac_over_exp", "yards_per_target"]

TE_STYLE = [
    "adot", "deep_rate", "behind_los_rate", "middle_rate",
    # rush_share dropped: 82% of TE seasons have 0 carries, so 2-3 gadget
    # carries became a z-score outlier that formed its own cluster.
    "short_route_share", "intermediate_route_share", "targets_per_snap",
]
TE_EFFICIENCY = ["epa_per_target", "catch_rate", "yards_per_target"]
# TE style columns computed per target; shrunk toward the season mean in te_features.
TE_TARGET_RATES = [
    "adot", "deep_rate", "behind_los_rate", "middle_rate",
    "short_route_share", "intermediate_route_share",
]


# ---------------------------------------------------------------- loading

def _cached(name, loader):
    """Read a parquet cache if present, else call loader() and write it."""
    path = CACHE_DIR / f"{name}.parquet"
    if path.exists():
        return pl.read_parquet(path)
    CACHE_DIR.mkdir(exist_ok=True)
    df = loader()
    df.write_parquet(path)
    return df


PBP_COLS = [
    "game_id", "play_id", "season", "season_type", "posteam", "play_type",
    "passer_id", "rusher_id", "receiver_id", "qb_dropback", "qb_scramble",
    "pass_attempt", "sack", "complete_pass", "air_yards", "pass_location",
    "run_location", "run_gap", "yardline_100", "ydstogo", "yards_gained",
    "two_point_attempt", "epa", "qb_epa", "success", "cpoe",
]


def _load_pbp(seasons):
    """Regular-season pass and run plays, with the targeted route attached."""
    pbp = (
        nfl.load_pbp(seasons)
        .select(PBP_COLS)
        .filter(
            (pl.col("season_type") == "REG")
            & pl.col("play_type").is_in(["pass", "run"])
            & (pl.col("two_point_attempt") != 1)
        )
    )
    routes = (
        nfl.load_participation(seasons)
        .select(
            pl.col("nflverse_game_id").alias("game_id"),
            "play_id",
            pl.col("route").replace("", None).replace_strict(
                ROUTE_GROUPS, default=None, return_dtype=pl.String
            ).alias("route_group"),
        )
    )
    return pbp.join(routes, on=["game_id", "play_id"], how="left")


def _load_snaps(seasons):
    """Player-season offensive snap share, keyed by gsis id."""
    ids = (
        nfl.load_players()
        .select(pl.col("pfr_id").alias("pfr_player_id"), pl.col("gsis_id").alias("player_id"))
        .drop_nulls()
        .unique("pfr_player_id")
    )
    return (
        nfl.load_snap_counts(seasons)
        .filter((pl.col("game_type") == "REG") & (pl.col("offense_snaps") > 0))
        .join(ids, on="pfr_player_id", how="inner")
        .group_by("player_id", "season")
        .agg(
            pl.col("player").first().alias("snap_name"),
            pl.col("position").first().alias("snap_position"),
            pl.col("team").last().alias("snap_team"),
            pl.col("offense_snaps").sum(),
            pl.col("offense_pct").mean().alias("snap_share"),
            pl.len().alias("games"),
        )
    )


def _load_ngs(seasons, stat_type):
    """NGS season rows (week 0). Only players who meet NGS qualifiers appear."""
    return nfl.load_nextgen_stats(seasons, stat_type=stat_type).filter(
        (pl.col("week") == 0) & (pl.col("season_type") == "REG")
    )


def load_raw(seasons=SEASONS):
    """Pull and cache every source the feature builders need."""
    seasons = list(seasons)
    tag = f"{seasons[0]}_{seasons[-1]}"
    return {
        "pbp": _cached(f"pbp_{tag}", lambda: _load_pbp(seasons)),
        "snaps": _cached(f"snaps_{tag}", lambda: _load_snaps(seasons)),
        "ngs_pass": _cached(f"ngs_pass_{tag}", lambda: _load_ngs(seasons, "passing")),
        "ngs_rec": _cached(f"ngs_rec_{tag}", lambda: _load_ngs(seasons, "receiving")),
        "ngs_rush": _cached(f"ngs_rush_{tag}", lambda: _load_ngs(seasons, "rushing")),
    }


# ---------------------------------------------------------------- PBP aggregates

def _rate(cond, over=None):
    """Mean of a boolean condition, optionally restricted to rows where `over` holds."""
    cond = cond.cast(pl.Float64)
    return cond.filter(over).mean() if over is not None else cond.mean()


def _target_profile(pbp):
    """Per receiver-season target-shape features (shared by RB, WR, TE)."""
    targets = pbp.filter((pl.col("pass_attempt") == 1) & (pl.col("sack") != 1)
                         & pl.col("receiver_id").is_not_null())
    has_route = pl.col("route_group").is_not_null()
    return (
        targets.group_by(pl.col("receiver_id").alias("player_id"), "season")
        .agg(
            pl.len().alias("targets"),
            pl.col("posteam").last().alias("team"),
            pl.col("air_yards").mean().alias("adot"),
            pl.col("air_yards").var().alias("air_yards_var"),
            _rate(pl.col("air_yards") >= DEEP_AIR_YARDS, pl.col("air_yards").is_not_null()).alias("deep_rate"),
            _rate(pl.col("air_yards") <= 0, pl.col("air_yards").is_not_null()).alias("behind_los_rate"),
            _rate(pl.col("pass_location") == "middle", pl.col("pass_location").is_not_null()).alias("middle_rate"),
            _rate(pl.col("route_group") == "short", has_route).alias("short_route_share"),
            _rate(pl.col("route_group") == "intermediate", has_route).alias("intermediate_route_share"),
            _rate(pl.col("route_group") == "screen", has_route).alias("screen_share"),
            pl.col("epa").mean().alias("epa_per_target"),
            pl.col("complete_pass").mean().alias("catch_rate"),
            pl.col("yards_gained").mean().alias("yards_per_target"),
        )
    )


def _team_relative_index(runs):
    """Observed / expected short-yardage and goal-line carries per rusher-season.

    Expected = the rusher's carries for each team times that team's share of
    designed runs in the situation, summed over teams (handles trades).
    1 = used in the situation as often as the team's average carry; a
    goal-line specialist is well above 1, a change-of-pace back below.
    """
    short = (pl.col("ydstogo") <= 2).cast(pl.Int64)
    goal = (pl.col("yardline_100") <= 10).cast(pl.Int64)
    team = runs.group_by("posteam", "season").agg(
        (short.sum() / pl.len()).alias("team_short_rate"),
        (goal.sum() / pl.len()).alias("team_goal_rate"),
    )
    return (
        runs.group_by(pl.col("rusher_id").alias("player_id"), "posteam", "season")
        .agg(pl.len().alias("n"), short.sum().alias("short"), goal.sum().alias("goal"))
        .join(team, on=["posteam", "season"])
        .group_by("player_id", "season")
        .agg(
            (pl.col("short").sum() / (pl.col("n") * pl.col("team_short_rate")).sum())
            .alias("short_yardage_index"),
            (pl.col("goal").sum() / (pl.col("n") * pl.col("team_goal_rate")).sum())
            .alias("goal_line_index"),
        )
    )


def _carry_profile(pbp):
    """Per rusher-season designed-run features. Scrambles are excluded."""
    runs = pbp.filter((pl.col("play_type") == "run") & (pl.col("qb_dropback") != 1)
                      & pl.col("rusher_id").is_not_null())
    return (
        runs.group_by(pl.col("rusher_id").alias("player_id"), "season")
        .agg(
            pl.len().alias("carries"),
            pl.col("posteam").last().alias("rush_team"),
            _rate(pl.col("run_gap") == "end", pl.col("run_location").is_not_null()).alias("outside_run_rate"),
            pl.col("epa").mean().alias("epa_per_carry"),
            pl.col("success").mean().alias("success_rate"),
        )
        .join(_team_relative_index(runs), on=["player_id", "season"], how="left")
    )


def _with_touch_shares(df):
    """Add target_rate and rush_share; missing targets or carries count as zero."""
    t = pl.col("targets").fill_null(0)
    c = pl.col("carries").fill_null(0)
    touches = t + c
    return df.with_columns(
        pl.when(touches > 0).then(t / touches).alias("target_rate"),
        pl.when(touches > 0).then(c / touches).alias("rush_share"),
    )


# ---------------------------------------------------------------- positions

def qb_features(raw):
    """QB-seasons that meet the NGS passing qualifier."""
    pbp = raw["pbp"]
    dropbacks = (
        pbp.filter((pl.col("qb_dropback") == 1) & pl.col("passer_id").is_not_null())
        .group_by(pl.col("passer_id").alias("player_id"), "season")
        .agg(
            pl.len().alias("dropbacks"),
            pl.col("posteam").last().alias("team"),
            _rate(pl.col("air_yards") >= DEEP_AIR_YARDS, pl.col("air_yards").is_not_null()).alias("deep_rate"),
            _rate(pl.col("air_yards") <= 0, pl.col("air_yards").is_not_null()).alias("behind_los_rate"),
            _rate(pl.col("pass_location") == "middle", pl.col("pass_location").is_not_null()).alias("middle_rate"),
            _rate(pl.col("qb_scramble") == 1).alias("scramble_rate"),
            _rate(pl.col("sack") == 1).alias("sack_rate"),
            pl.col("qb_epa").mean().alias("epa_per_dropback"),
            pl.col("cpoe").mean().alias("cpoe"),
            pl.col("success").mean().alias("success_rate"),
        )
    )
    designed_runs = (
        pbp.filter((pl.col("play_type") == "run") & (pl.col("qb_dropback") != 1))
        .group_by(pl.col("rusher_id").alias("player_id"), "season")
        .agg(pl.len().alias("designed_runs"))
    )
    ngs = raw["ngs_pass"].select(
        pl.col("player_gsis_id").alias("player_id"), "season",
        pl.col("player_display_name").alias("player_name"),
        "attempts", "avg_time_to_throw",
        pl.col("avg_intended_air_yards").alias("adot"), "aggressiveness",
    )
    return (
        ngs.join(dropbacks, on=["player_id", "season"], how="left")
        .join(designed_runs, on=["player_id", "season"], how="left")
        .with_columns(pl.col("designed_runs").fill_null(0))
        .with_columns(
            (pl.col("designed_runs") / (pl.col("dropbacks") + pl.col("designed_runs")))
            .alias("designed_run_rate")
        )
        .select("player_id", "player_name", "season", "team", "attempts",
                "dropbacks", "designed_runs", *QB_STYLE, *QB_EFFICIENCY)
    )


def rb_features(raw):
    """RB-seasons that meet the NGS rushing qualifier."""
    ngs = raw["ngs_rush"].filter(pl.col("player_position").is_in(["RB", "HB", "FB"])).select(
        pl.col("player_gsis_id").alias("player_id"), "season",
        pl.col("player_display_name").alias("player_name"),
        pl.col("percent_attempts_gte_eight_defenders").alias("pct_8_box"),
        "avg_time_to_los",
        pl.col("rush_yards_over_expected_per_att").alias("ryoe_per_att"),
    )
    df = (
        ngs.join(_carry_profile(raw["pbp"]), on=["player_id", "season"], how="left")
        .join(_target_profile(raw["pbp"]), on=["player_id", "season"], how="left")
        .join(raw["snaps"].select("player_id", "season", "snap_share"),
              on=["player_id", "season"], how="left")
        .with_columns(pl.coalesce("team", "rush_team").alias("team"))
    )
    return _with_touch_shares(df).select(
        "player_id", "player_name", "season", "team", "carries", "targets",
        "snap_share", *RB_STYLE, *RB_EFFICIENCY,
    )


def wr_features(raw):
    """WR-seasons that meet the NGS receiving qualifier."""
    ngs = raw["ngs_rec"].filter(pl.col("player_position") == "WR").select(
        pl.col("player_gsis_id").alias("player_id"), "season",
        pl.col("player_display_name").alias("player_name"),
        "avg_cushion", "avg_separation",
        pl.col("avg_intended_air_yards").alias("ngs_adot"),
        pl.col("avg_yac_above_expectation").alias("yac_over_exp"),
    )
    xcatch = (
        raw["pbp"].filter((pl.col("pass_attempt") == 1) & pl.col("receiver_id").is_not_null())
        .group_by(pl.col("receiver_id").alias("player_id"), "season")
        .agg((pl.col("cpoe").mean() / 100).alias("catch_pct_over_exp"))
    )
    df = (
        ngs.join(_target_profile(raw["pbp"]), on=["player_id", "season"], how="left")
        .join(_carry_profile(raw["pbp"]).select("player_id", "season", "carries"),
              on=["player_id", "season"], how="left")
        .join(xcatch, on=["player_id", "season"], how="left")
        .join(raw["snaps"].select("player_id", "season", "snap_share"),
              on=["player_id", "season"], how="left")
        # NGS aDOT is tracking-based; prefer it over PBP where available.
        .with_columns(pl.coalesce("ngs_adot", "adot").alias("adot"))
    )
    return _with_touch_shares(df).select(
        "player_id", "player_name", "season", "team", "targets", "carries",
        "snap_share", *WR_STYLE, *WR_EFFICIENCY,
    )


def te_features(raw):
    """TE-seasons with offensive snap share >= TE_MIN_SNAP_SHARE.

    Sampled from snap counts, not NGS, so blocking TEs are included. NGS
    features (cushion, separation) are therefore unavailable for TE.
    """
    snaps = raw["snaps"].filter(
        (pl.col("snap_position") == "TE") & (pl.col("snap_share") >= TE_MIN_SNAP_SHARE)
    )
    df = (
        snaps.join(_target_profile(raw["pbp"]), on=["player_id", "season"], how="left")
        .join(_carry_profile(raw["pbp"]).select("player_id", "season", "carries"),
              on=["player_id", "season"], how="left")
        .with_columns(
            pl.col("snap_name").alias("player_name"),
            pl.coalesce("team", "snap_team").alias("team"),
            pl.col("targets").fill_null(0),
        )
        .with_columns((pl.col("targets") / pl.col("offense_snaps")).alias("targets_per_snap"))
    )
    # Blocking TEs have few targets, so their target-shape rates are noisy.
    df = shrink_to_season_mean(_with_touch_shares(df), TE_TARGET_RATES, "targets",
                               {"adot": "air_yards_var"})
    return df.select(
        "player_id", "player_name", "season", "team", "targets", "carries",
        "snap_share", *TE_STYLE, *TE_EFFICIENCY,
    )


# ---------------------------------------------------------------- adjustment

def zscore_within_season(df, cols):
    """Standardize each column within its season to remove league-wide drift.

    Missing values are set to 0 after scaling, i.e. the season mean.
    """
    return df.with_columns(
        ((pl.col(c) - pl.col(c).mean().over("season")) / pl.col(c).std().over("season"))
        .fill_null(0).fill_nan(0)
        for c in cols
    )


def shrink_to_season_mean(df, cols, n_col, within_var=None):
    """Empirical-Bayes shrinkage of per-player rates toward the season mean.

    Each value x from n plays becomes (n*x + m*mu) / (n + m), where mu is the
    n-weighted season mean and m = sigma2 / tau2 is the prior strength in plays:
    sigma2 is play-to-play variance (mu*(1-mu) for a 0/1 rate, otherwise the
    n-weighted mean of the column named in within_var), tau2 is the true
    between-player variance, estimated by method of moments on training seasons
    as weighted total variance minus sigma2 * players / plays. If tau2 <= 0 the
    column is set to mu. Rows with n == 0 or a missing value also get mu.
    """
    within_var = within_var or {}
    n = pl.col(n_col).fill_null(0)
    df = df.with_columns(
        ((pl.col(c) * n).sum() / pl.when(pl.col(c).is_not_null()).then(n).sum())
        .over("season").alias(f"_mu_{c}")
        for c in cols
    )
    train = df.filter(pl.col("season").is_in(list(TRAIN_SEASONS)) & (n > 0))
    priors = {}
    for c in cols:
        t = train.filter(pl.col(c).is_not_null())
        w, x, mu = t[n_col].to_numpy(), t[c].to_numpy(), t[f"_mu_{c}"].to_numpy()
        if c in within_var:
            v = t[within_var[c]].to_numpy()
            ok = ~np.isnan(v)
            sigma2 = np.average(v[ok], weights=w[ok])
        else:
            sigma2 = np.average(mu * (1 - mu), weights=w)
        tau2 = np.average((x - mu) ** 2, weights=w) - sigma2 * len(w) / w.sum()
        priors[c] = sigma2 / tau2 if tau2 > 0 else np.inf
    print("shrinkage prior strength m (plays):",
          ", ".join(f"{c}={m:.0f}" for c, m in priors.items()))
    return df.with_columns(
        pl.when(pl.col(c).is_null() | (n == 0)).then(pl.col(f"_mu_{c}"))
        .otherwise((n * pl.col(c) + m * pl.col(f"_mu_{c}")) / (n + m))
        .alias(c)
        if np.isfinite(m) else pl.col(f"_mu_{c}").alias(c)
        for c, m in priors.items()
    ).drop(f"_mu_{c}" for c in cols)
