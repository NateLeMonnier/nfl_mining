"""Step 3: does team style composition explain offensive EPA/play?

Outcome: offensive EPA/play centered within season (team_seasons.parquet).
Style: cluster usage shares per position, cluster 0 dropped as each
position's baseline (shares sum to 1).

Quality controls are prior-season, not same-season: same-season player
EPA is a component of team EPA/play, so controlling for it would explain the
outcome with itself. Controls:
    lag_team_epa   the team's own season-centered EPA/play last season
    qb_prior_epa   current QBs' previous-season EPA/dropback (season-centered,
                   weighted by current dropbacks; QBs with fewer than
                   QB_PRIOR_MIN dropbacks last season count as unknown)
    qb_prior_cov   share of current dropbacks by QBs with a known prior
2016 has no prior season in the data, so models use 2017-2024 for fitting
and 2025 as the single out-of-sample test.

Models: M1 style only, M2 controls only, M3 controls + style.
OLS with HC3 standard errors; leave-one-season-out CV R^2 within training.
"""

import numpy as np
import polars as pl
from scipy import stats

from cluster_pipeline import DATA_DIR
from team_model import KEY, POSITIONS, share_cols

QB_PRIOR_MIN = 100
CONTROLS = ["lag_team_epa", "qb_prior_epa", "qb_prior_cov"]


# ---------------------------------------------------------------- data

def qb_prior(pbp):
    """Dropback-weighted previous-season EPA/dropback of each team's QBs."""
    qb = (
        pbp.filter((pl.col("qb_dropback") == 1) & pl.col("passer_id").is_not_null())
        .group_by(pl.col("passer_id").alias("player_id"), pl.col("posteam").alias("team"), "season")
        .agg(pl.len().alias("dropbacks"), pl.col("qb_epa").sum().alias("epa_sum"))
    )
    season_level = (
        qb.group_by("player_id", "season")
        .agg(pl.col("dropbacks").sum(), pl.col("epa_sum").sum())
        .filter(pl.col("dropbacks") >= QB_PRIOR_MIN)
        .with_columns((pl.col("epa_sum") / pl.col("dropbacks")).alias("epa"))
        .with_columns((pl.col("epa") - pl.col("epa").mean().over("season")).alias("prior_epa"),
                      (pl.col("season") + 1).alias("season"))
        .select("player_id", "season", "prior_epa")
    )
    return (
        qb.join(season_level, on=["player_id", "season"], how="left")
        .group_by(KEY)
        .agg(
            (pl.col("prior_epa") * pl.col("dropbacks")).sum().alias("wsum"),
            pl.col("dropbacks").filter(pl.col("prior_epa").is_not_null()).sum().alias("known"),
            pl.col("dropbacks").sum().alias("total"),
        )
        .with_columns(
            pl.when(pl.col("known") > 0).then(pl.col("wsum") / pl.col("known")).alias("qb_prior_epa"),
            (pl.col("known") / pl.col("total")).alias("qb_prior_cov"),
        )
        .select(*KEY, "qb_prior_epa", "qb_prior_cov")
    )


def model_table():
    from features import load_raw
    table = pl.read_parquet(DATA_DIR / "team_seasons.parquet")
    lag = table.select("team", (pl.col("season") + 1).alias("season"),
                       pl.col("epa_centered").alias("lag_team_epa"))
    df = (
        table.join(lag, on=KEY, how="left")
        .join(qb_prior(load_raw()["pbp"]), on=KEY, how="left")
        .filter(pl.col("season") > 2016)
    )
    # Teams whose QBs all lack a prior season: fill with the training mean
    # (qb_prior_cov = 0 carries the "unknown" information).
    fill = df.filter(pl.col("split") == "train")["qb_prior_epa"].mean()
    df = df.with_columns(pl.col("qb_prior_epa").fill_null(fill))
    style = [c for pos in POSITIONS for c in share_cols(df, pos)[1:]]
    return df.drop_nulls(style + CONTROLS + ["epa_centered"]), style


# ---------------------------------------------------------------- OLS

def ols(X, y):
    """OLS with intercept; returns coefficients, HC3 covariance, R^2, adj R^2."""
    X = np.c_[np.ones(len(X)), X]
    XtX_inv = np.linalg.inv(X.T @ X)
    beta = XtX_inv @ X.T @ y
    resid = y - X @ beta
    h = np.einsum("ij,jk,ik->i", X, XtX_inv, X)
    meat = X.T @ (X * (resid / (1 - h))[:, None] ** 2)
    cov = XtX_inv @ meat @ XtX_inv
    n, p = X.shape
    r2 = 1 - resid @ resid / ((y - y.mean()) @ (y - y.mean()))
    return beta, cov, r2, 1 - (1 - r2) * (n - 1) / (n - p), resid


def wald(beta, cov, idx):
    """Joint HC3 Wald test that beta[idx] are all zero (F form)."""
    b = beta[idx]
    w = b @ np.linalg.inv(cov[np.ix_(idx, idx)]) @ b
    q = len(idx)
    return w / q, stats.chi2.sf(w, q)


def predict(X_train, y_train, X_test):
    beta = ols(X_train, y_train)[0]
    return np.c_[np.ones(len(X_test)), X_test] @ beta


def loso_r2(df, cols):
    """Leave-one-season-out R^2 on the season-centered outcome (baseline 0)."""
    y_all, pred_all = [], []
    for s in df["season"].unique().sort():
        tr, te = df.filter(pl.col("season") != s), df.filter(pl.col("season") == s)
        pred_all.append(predict(tr.select(cols).to_numpy(), tr["epa_centered"].to_numpy(),
                                te.select(cols).to_numpy()))
        y_all.append(te["epa_centered"].to_numpy())
    y, pred = np.concatenate(y_all), np.concatenate(pred_all)
    return 1 - ((y - pred) ** 2).sum() / (y ** 2).sum()


def test_r2(train, test, cols):
    y = test["epa_centered"].to_numpy()
    pred = predict(train.select(cols).to_numpy(), train["epa_centered"].to_numpy(),
                   test.select(cols).to_numpy())
    return 1 - ((y - pred) ** 2).sum() / (y ** 2).sum(), np.sqrt(((y - pred) ** 2).mean())


# ---------------------------------------------------------------- report

def coef_table(name, cols, beta, cov, n):
    se = np.sqrt(np.diag(cov))
    print(f"\n{name}  (HC3 standard errors)")
    print(f"  {'term':14s} {'coef':>8s} {'se':>7s} {'t':>6s} {'p':>7s}")
    for i, c in enumerate(["intercept", *cols]):
        t = beta[i] / se[i]
        p = 2 * stats.t.sf(abs(t), n - len(cols) - 1)
        print(f"  {c:14s} {beta[i]:+8.4f} {se[i]:7.4f} {t:+6.2f} {p:7.4f}")


if __name__ == "__main__":
    df, style = model_table()
    train = df.filter(pl.col("split") == "train")
    test = df.filter(pl.col("split") == "holdout")
    y = train["epa_centered"].to_numpy()
    print(f"rows: train {len(train)} (2017-2024), test {len(test)} (2025)")
    print(f"qb_prior_cov: median {train['qb_prior_cov'].median():.2f}, "
          f"teams with no known prior QB: {(train['qb_prior_cov'] == 0).sum()}")
    print("baselines (cluster 0 dropped): " + ", ".join(f"{p}_c0" for p in POSITIONS))

    models = {"M1 style": style, "M2 controls": CONTROLS, "M3 controls+style": CONTROLS + style}
    fits = {}
    for name, cols in models.items():
        beta, cov, r2, adj, _ = ols(train.select(cols).to_numpy(), y)
        fits[name] = (beta, cov, r2, adj)
        coef_table(name, cols, beta, cov, len(y))

    print("\njoint tests (HC3 Wald, F form)")
    for name in ["M1 style", "M3 controls+style"]:
        beta, cov = fits[name][:2]
        cols = models[name]
        idx = [cols.index(c) + 1 for c in style]
        f, p = wald(beta, cov, idx)
        print(f"  {name}: all style shares = 0   F={f:.2f} p={p:.4f}")
        for pos in POSITIONS:
            idx = [cols.index(c) + 1 for c in style if c.startswith(pos)]
            f, p = wald(beta, cov, idx)
            print(f"    {pos} shares = 0  ({len(idx)} terms)  F={f:.2f} p={p:.4f}")

    # Classical nested F-test, M3 vs M2 (homoskedastic, for reference).
    resid = {n: ols(train.select(c).to_numpy(), y)[4] for n, c in models.items()}
    rss = {n: r @ r for n, r in resid.items()}
    q, dfr = len(style), len(train) - len(models["M3 controls+style"]) - 1
    f = ((rss["M2 controls"] - rss["M3 controls+style"]) / q) / (rss["M3 controls+style"] / dfr)
    print(f"  nested F, M3 vs M2 (classical): F={f:.2f} p={stats.f.sf(f, q, dfr):.4f}")

    print("\nfit and prediction (R^2 on season-centered EPA/play; 0 = predicting the league mean)")
    print(f"  {'model':20s} {'R2':>6s} {'adj R2':>7s} {'LOSO R2':>8s} {'2025 R2':>8s} {'2025 RMSE':>10s}")
    for name, cols in models.items():
        r2, adj = fits[name][2:]
        cv = loso_r2(train, cols)
        tr2, rmse = test_r2(train, test, cols)
        print(f"  {name:20s} {r2:6.3f} {adj:7.3f} {cv:8.3f} {tr2:8.3f} {rmse:10.4f}")
