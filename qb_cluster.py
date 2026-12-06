"""QB style clustering: PCA (90% variance) -> k-means.

The pipeline (fit on 2016-2024, 2025 holdout, k rule) lives in cluster_pipeline.
This script sets the QB choices and adds the per-QB trajectory plot.
"""

import matplotlib.pyplot as plt

from cluster_pipeline import Position, plot_and_compare, run, trajectories
from features import QB_EFFICIENCY, QB_STYLE, qb_features

K = 4  # rule picks 2 (silhouette 0.235); 4 chosen for interpretability (0.170)
TRACK_QBS = ["Lamar Jackson", "Josh Allen", "Patrick Mahomes", "Joe Burrow", "Russell Wilson",
             "Aaron Rodgers", "Tom Brady", "Drew Brees", "Brock Purdy", "Matthew Stafford"]

res = run(Position("qb", qb_features, QB_STYLE, QB_EFFICIENCY, k=K))
plot_and_compare(res, names = TRACK_QBS)
trajectories(res, TRACK_QBS, nrows=2, ncols=5)

plt.show()
