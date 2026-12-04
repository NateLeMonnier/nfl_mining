"""WR style clustering: PCA (90% variance) -> k-means.

The pipeline (fit on 2016-2024, 2025 holdout, k rule) lives in cluster_pipeline.
Replaces the earlier production-stat LDA prototype (wr_lda_prototype.py).
"""

import matplotlib.pyplot as plt

from cluster_pipeline import Position, run
from features import WR_EFFICIENCY, WR_STYLE, wr_features

K = 2  # rule pick (silhouette 0.201; k=3 drops to 0.179)

run(Position("wr", wr_features, WR_STYLE, WR_EFFICIENCY, k=K))

plt.show()
