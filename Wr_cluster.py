import nflreadpy as nfl
import pandas as pd


# Import player data since 2000 to pandas
player_stats = nfl.load_player_stats(list(range(2000, 2026)))
player_df = player_stats.to_pandas()
print(f"Number of Data Points and Dimensions: {player_df.shape}")

import numpy as np

import polars as pl
import matplotlib.pyplot as plt
import nflreadpy as nfl
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.neighbors import NearestNeighbors

# 1. Load regular-season totals, one row per player-season, WRs only
ps = nfl.load_player_stats(list(range(2000, 2026)), summary_level="reg")
ps = ps.filter((pl.col("position") == "WR") & (pl.col("receptions") >= 20))
df = ps.to_pandas().reset_index(drop=True)

# selected_cols = [
#     'carries', 'rushing_yards', 'rushing_tds', 'rushing_fumbles',
#     'rushing_fumbles_lost', 'rushing_first_downs', 'rushing_epa',
#     'rushing_2pt_conversions', 'rushing_10', 'rushing_12', 'rushing_20',
#     'rushing_40', 'receptions', 'targets', 'receiving_yards',
#     'receiving_tds', 'receiving_fumbles', 'receiving_fumbles_lost',
#     'receiving_air_yards', 'receiving_yards_after_catch',
#     'receiving_first_downs', 'receiving_epa', 'receiving_2pt_conversions',
#     'receiving_10', 'receiving_16', 'receiving_20', 'receiving_40',
#     'racr', 'target_share', 'air_yards_share', 'wopr'
# ]

selected_cols = [
    'receptions', 'targets', 'receiving_yards',
    'receiving_tds', 'receiving_fumbles', 'receiving_fumbles_lost',
    'receiving_air_yards', 'receiving_yards_after_catch',
    'receiving_first_downs', 'receiving_epa', 'receiving_2pt_conversions',
    'receiving_10', 'receiving_16', 'receiving_20', 'receiving_40',
    'racr', 'target_share', 'air_yards_share', 'wopr'
]

# 2. Clean and standardize
X = df[selected_cols].replace([np.inf, -np.inf], np.nan).fillna(0).to_numpy(dtype=float)
X_scaled = StandardScaler().fit_transform(X)

# 3. Create labels (LDA is supervised). Change k to taste.
k = 5
labels = KMeans(n_clusters=k, n_init=10, random_state=42).fit_predict(X_scaled)
df["cluster"] = labels

# 4. LDA (max components = k - 1, so k must be at least 3 for a 2D plot)
lda = LinearDiscriminantAnalysis(n_components=2)
Z = lda.fit_transform(X_scaled, labels)
df["ld1"], df["ld2"] = Z[:, 0], Z[:, 1]
print("Explained variance ratio:", lda.explained_variance_ratio_)


# 5. Players to track: (name, season)
top_idx = df.groupby("cluster")["receptions"].idxmax()

# 6. Nearest neighbors in the FULL standardized feature space
n_comps = 5
nn = NearestNeighbors(n_neighbors=n_comps + 1).fit(X_scaled)  # self + comps
cmap = plt.cm.tab10

neighbor_idx = {}
for c, i in top_idx.items():
    _, idx = nn.kneighbors(X_scaled[i].reshape(1, -1))
    neighbor_idx[c] = idx[0]
    r = df.loc[i]
    print(f"\nCluster {c} top target season: {r['player_display_name']} {int(r['season'])} "
          f"({int(r['receptions'])} receptions, {int(r['receiving_yards'])} yds)")
    for j in idx[0][1:]:
        n = df.loc[j]
        print(f"  {n['player_display_name']} {int(n['season'])}  "
              f"(cluster {n['cluster']}, {int(n['receptions'])} receptions, {int(n['receiving_yards'])} yds)")


# 7. Plot
fig, ax = plt.subplots(figsize=(13, 10))
ax.scatter(df["ld1"], df["ld2"], c=df["cluster"], cmap="tab10",
           vmin=0, vmax=9, alpha=0.2, s=12)

for c, idx in neighbor_idx.items():
    color = cmap(c)
    # neighbors: outlined circles in the cluster's color, labeled
    for j in idx[1:]:
        ax.scatter(df.loc[j, "ld1"], df.loc[j, "ld2"], facecolors="none",
                   edgecolors=color, linewidths=1.5, s=70)
        ax.annotate(f"{df.loc[j, 'player_display_name']} {int(df.loc[j, 'season'])}",
                    (df.loc[j, "ld1"], df.loc[j, "ld2"]), fontsize=7, alpha=0.85)
    # cluster leader: big star
    i = idx[0]
    ax.scatter(df.loc[i, "ld1"], df.loc[i, "ld2"], marker="*", s=400,
               color=color, edgecolors="black", zorder=5)
    ax.annotate(f"{df.loc[i, 'player_display_name']} {int(df.loc[i, 'season'])}",
                (df.loc[i, "ld1"], df.loc[i, "ld2"]),
                fontsize=10, fontweight="bold")

ax.set_title("LDA of WR Player-Seasons: Top-Target Player per Cluster and Nearest Comps")
ax.set_xlabel("LD1")
ax.set_ylabel("LD2")
ax.grid(True)
plt.show()

