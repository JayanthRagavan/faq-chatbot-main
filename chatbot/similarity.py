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
from scipy import sparse
from sklearn.metrics.pairwise import cosine_similarity


def get_all_scores(query_vec, matrix) -> np.ndarray:
    """Return 1-D cosine similarity scores against every row in *matrix*."""
    if not sparse.issparse(matrix) and not sparse.issparse(query_vec):
        # Fast-path dot product for L2-normalized dense embedding matrices
        q = np.asarray(query_vec, dtype=np.float32).reshape(-1)
        m = np.asarray(matrix, dtype=np.float32)
        return np.clip(m @ q, 0.0, 1.0)
    return np.clip(cosine_similarity(query_vec, matrix).flatten(), 0.0, 1.0)


def reciprocal_rank_fusion(score_arrays: list[np.ndarray], k: int = 60) -> np.ndarray:
    """Compute normalized Reciprocal Rank Fusion (RRF) scores across multiple rankers."""
    if not score_arrays:
        return np.array([], dtype=float)
    n = len(score_arrays[0])
    rrf = np.zeros(n, dtype=float)
    for scores in score_arrays:
        order = np.argsort(-scores, kind="stable")
        ranks = np.empty(n, dtype=float)
        ranks[order] = np.arange(1, n + 1)
        rrf += 1.0 / (k + ranks)
    max_possible = len(score_arrays) / (k + 1.0)
    return np.clip(rrf / max_possible, 0.0, 1.0) if max_possible > 0 else rrf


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
