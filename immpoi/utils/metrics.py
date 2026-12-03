"""All-ranking evaluation metrics for Next POI Recommendation (Section V-B): HR@K & NDCG@K."""

from __future__ import annotations

import math
from typing import Dict, Sequence, Tuple


def compute_ranking_metrics(
    ranked_poi_lists: Sequence[Sequence[int]],
    ground_truth_pois: Sequence[int],
    ks: Tuple[int, ...] = (5, 10, 20),
) -> Dict[str, float]:
    """Compute HR@K and NDCG@K under the all-ranking protocol (Table III)."""
    n = len(ground_truth_pois)
    if n == 0:
        return {f"{m}@{k}": 0.0 for k in ks for m in ("HR", "NDCG")}

    hr_sums = {k: 0.0 for k in ks}
    ndcg_sums = {k: 0.0 for k in ks}

    for ranked, target in zip(ranked_poi_lists, ground_truth_pois):
        for k in ks:
            top_k = ranked[:k]
            if target in top_k:
                rank_idx = top_k.index(target)
                hr_sums[k] += 1.0
                ndcg_sums[k] += 1.0 / math.log2(rank_idx + 2.0)

    metrics: Dict[str, float] = {}
    for k in ks:
        metrics[f"HR@{k}"] = hr_sums[k] / n
        metrics[f"NDCG@{k}"] = ndcg_sums[k] / n
    return metrics
