"""WR style clustering: PCA (90% variance) -> k-means.

The pipeline (fit on 2016-2024, 2025 holdout, k rule) lives in cluster_pipeline.
Replaces the earlier production-stat LDA prototype (wr_lda_prototype.py).
"""

import matplotlib.pyplot as plt

from cluster_pipeline import Position, run, plot_and_compare
from features import WR_EFFICIENCY, WR_STYLE, wr_features

K = 3  # rule pick (shortlist k = 2, 3; silhouette 0.225 vs 0.206)

res = run(Position("wr", wr_features, WR_STYLE, WR_EFFICIENCY, k=K))
plot_and_compare(res)

plt.show()
