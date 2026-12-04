# nfl_mining

This repository contains all of the work for the DS 4140 Data Mining group project.

## Decisions

- **Scope:** QB, RB, WR, TE. Unit = player-season. Seasons 2016-2025 (NGS era); train on 2016-2024, hold out 2025.
- **Features:** built in `features.py` (supersedes `data_collection.py`). Style features only for clustering; efficiency features (EPA, CPOE, RYOE, catch over expected, YAC over expected) kept for profiling and outcomes. Volume shares (snap share, target share, air-yards share) excluded from clustering and used only as team-mix weights. Every feature z-scored within season.
- **Samples:** QB, RB, WR = NGS season qualifiers. TE = offensive snap share >= 40% so blocking TEs are included (no NGS features for TE).
- **Data gaps:** no slot/inline alignment in free nflverse data; route data covers the targeted receiver only.
- **Method:** standardized style features -> PCA/SVD (~90% variance) -> k-means, per position. k chosen per position by elbow, silhouette, and interpretability. No LDA (it would bias toward known styles).
- **Validation / naming:** no anchor lists. Clusters are named after clustering from their feature profiles and member players; the report states that names were assigned post hoc. Published archetype work (PFF, Harvard Sports Analysis RB study, TE Y/F/H-back framework) used as naming vocabulary and related work, not as a test.
- **Team success:** offensive EPA/play (z-scored within season), point differential as a check. Team = usage-weighted style mix; unlabeled players dropped and shares renormalized; team-seasons under 70% coverage flagged. Linear regression (one reference style per position) plus archetype group means for the poster. Association only, not causation.
- **Limitations to report:** QB style shapes receiver features; talent and coaching confounds.
- **Work split:** by position, on the shared `features.py`.

## Open Questions

- **Cluster stability check.** Not covered in class, so not required. Options: (a) bootstrap stability (resample 80% of player-seasons 50-100 times, compare assignments with Adjusted Rand Index), run only for positions where we claim a new style; (b) lighter check: rerun k-means with ~10 random seeds and confirm the same clusters appear; (c) skip and rely on silhouette, elbow, interpretability, and held-out anchor players.
- **Cluster naming procedure.** Proposed per-cluster summary: (1) mean within-season z-score of each style feature (heatmap), (2) 5 player-seasons closest to the centroid, (3) efficiency means, (4) cluster size and distinct-player count. Proposed rule: name from the top 2-3 profile features; unmatched profiles named descriptively as candidate new styles. Not yet decided.
