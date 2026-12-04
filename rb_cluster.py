"""RB style clustering: PCA (90% variance) -> k-means.

The pipeline (fit on 2016-2024, 2025 holdout, k rule) lives in cluster_pipeline.
"""

import matplotlib.pyplot as plt

from cluster_pipeline import Position, run
from features import RB_EFFICIENCY, RB_STYLE, rb_features

K = 3  # rule pick (shortlist k = 2, 3; silhouette 0.151 vs 0.136)

run(Position("rb", rb_features, RB_STYLE, RB_EFFICIENCY, k=K))

plt.show()
