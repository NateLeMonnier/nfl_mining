"""Experiment: recluster RB, WR, TE without field-position features.

inside_10_rate, inside_20_rate and short_yardage_rate depend on where the
offense is on the field, which depends on how good the offense is. Leaving
them in lets team success leak into the style clusters. This run drops them
and writes <pos>_nofield_* outputs next to the originals; k is left to the
rule. Rebuild the team table on these with `python team_model.py nofield`.
"""

import matplotlib.pyplot as plt

from cluster_pipeline import Position, run
from features import (RB_EFFICIENCY, RB_STYLE, TE_EFFICIENCY, TE_STYLE,
                      WR_EFFICIENCY, WR_STYLE, load_raw, rb_features,
                      te_features, wr_features)

FIELD_POSITION = ["inside_10_rate", "inside_20_rate", "short_yardage_rate"]


def drop_field(style):
    return [c for c in style if c not in FIELD_POSITION]


raw = load_raw()
for name, features, style, efficiency, k in [
    ("rb", rb_features, RB_STYLE, RB_EFFICIENCY, 3),
    ("wr", wr_features, WR_STYLE, WR_EFFICIENCY, 3),
    ("te", te_features, TE_STYLE, TE_EFFICIENCY, 2),
]:
    print(f"\n==== {name}: dropped {[c for c in style if c in FIELD_POSITION]}")
    run(Position(f"{name}_nofield", features, drop_field(style), efficiency, k=k), raw)
    plt.close("all")
