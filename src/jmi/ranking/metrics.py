"""Ranking metrics with graded relevance (0 = not relevant, 1 = somewhat, 2 = very relevant)."""
from __future__ import annotations

import math


def precision_at_k(ranked: list, rel: dict, k: int, threshold: int = 1) -> float:
    top = ranked[:k]
    return sum(rel.get(d, 0) >= threshold for d in top) / k if k else 0.0


def recall_at_k(ranked: list, rel: dict, k: int, threshold: int = 1) -> float:
    relevant = {d for d, r in rel.items() if r >= threshold}
    if not relevant:
        return 0.0
    return len(relevant & set(ranked[:k])) / len(relevant)


def ndcg_at_k(ranked: list, rel: dict, k: int) -> float:
    def dcg(gains):
        return sum((2**g - 1) / math.log2(i + 2) for i, g in enumerate(gains))
    actual = dcg([rel.get(d, 0) for d in ranked[:k]])
    ideal = dcg(sorted(rel.values(), reverse=True)[:k])
    return actual / ideal if ideal > 0 else 0.0
