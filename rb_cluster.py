"""RB style clustering: PCA (90% variance) -> k-means.

The pipeline (fit on 2016-2024, 2025 holdout, k rule) lives in cluster_pipeline.
"""

import matplotlib.pyplot as plt

from cluster_pipeline import Position, plot_and_compare, run
from features import RB_EFFICIENCY, RB_STYLE, rb_features

K = 3  # rule picks 2 (silhouette 0.160); 3 kept for interpretability (0.133)

#run(Position("rb", rb_features, RB_STYLE, RB_EFFICIENCY, k=K))
res = run(Position("rb", rb_features, RB_STYLE, RB_EFFICIENCY, k=K))
plot_and_compare(res)

plt.show()
