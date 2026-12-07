"""TE style clustering: PCA (90% variance) -> k-means.

The pipeline (fit on 2016-2024, 2025 holdout, k rule) lives in cluster_pipeline.
"""

import matplotlib.pyplot as plt

from cluster_pipeline import Position, plot_and_compare, run
from features import TE_EFFICIENCY, TE_STYLE, te_features

K = 2  # rule pick (silhouette 0.239; k=3 drops to 0.177)

res = run(Position("te", te_features, TE_STYLE, TE_EFFICIENCY, k=K))
plot_and_compare(res)

plt.show()
