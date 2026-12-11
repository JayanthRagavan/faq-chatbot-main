"""
Cosine-similarity module

  cos(theta) = (A . B) / (|A| |B|)

  1.0 -> identical direction (perfect match), 0.0 -> nothing in common.
Works for sparse TF-IDF matrices and dense embedding matrices.

Public API:
  get_top_k(query_vec, matrix, k=3) -> [(index, score), ...]  best first
  get_best_match(query_vec, matrix) -> (index, score)
"""

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity


def get_all_scores(query_vec, matrix) -> np.ndarray:
    """Return 1-D cosine similarity scores against every row in *matrix*."""
    return np.clip(cosine_similarity(query_vec, matrix).flatten(), 0.0, 1.0)


def rank_scores(scores: np.ndarray, k: int = 3) -> list[tuple[int, float]]:
    """Return the top *k* (row_index, score) pairs from a 1-D score array, best first."""
    k = min(k, len(scores))
    if k <= 0:
        return []
    order = np.argsort(-scores, kind="stable")[:k]
    return [(int(i), float(scores[i])) for i in order]


def get_top_k(query_vec, matrix, k: int = 3) -> list[tuple[int, float]]:
    """Return the *k* most similar rows as (row_index, score), best first."""
    return rank_scores(get_all_scores(query_vec, matrix), k=k)


def get_best_match(query_vec, matrix) -> tuple[int, float]:
    """Index and cosine score of the single closest row."""
    return get_top_k(query_vec, matrix, 1)[0]
