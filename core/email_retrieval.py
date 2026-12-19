"""Shared selection policy for live reply examples and numerical replay."""
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from math import isfinite

MAX_SELECTED_EXAMPLES = 2
SIMILARITY_TOLERANCE = 1e-9


@dataclass(frozen=True)
class RetrievalPolicy:
    """Initial BGE-M3 thresholds, pending calibration on labeled examples."""

    min_score: float = 0.55
    max_gap: float = 0.20
    prior_window: float = 0.03
    duplicate_score: float = 0.98


def select_examples(
    scores: Sequence[float],
    pairwise: Sequence[Sequence[float]],
    policy: RetrievalPolicy = RetrievalPolicy(),
) -> tuple[list[int], list[str]]:
    """Return selected indices in order and a reason for each input candidate.

    The matrix must be symmetric with one row per score and a diagonal of 1.
    Input order is the caller's preference order. A candidate receives the
    reason for the first rule that excluded it, or ``selected`` if chosen.
    """
    size = len(scores)
    if len(pairwise) != size or any(len(row) != size for row in pairwise):
        raise ValueError("invalid_pairwise_matrix")
    for index, row in enumerate(pairwise):
        if row[index] != 1 or any(
            not isfinite(row[other]) or row[other] != pairwise[other][index]
            for other in range(index + 1, size)
        ):
            raise ValueError("invalid_pairwise_matrix")
    return _select_examples(scores, lambda left, right: pairwise[left][right], policy)


def select_vector_examples(
    query_vector: Sequence[float],
    vectors: Sequence[Sequence[float]],
    policy: RetrievalPolicy = RetrievalPolicy(),
) -> list[int]:
    """Select examples while computing only the pairwise cosines the rules need."""
    scores = _query_scores(query_vector, vectors)
    selected, _ = _select_examples(
        scores, lambda left, right: _cosine(vectors[left], vectors[right]), policy
    )
    return selected


def build_replay_inputs(
    query_vector: Sequence[float], vectors: Sequence[Sequence[float]]
) -> tuple[list[float], list[list[float]]]:
    """Build ordered query scores and a symmetric matrix from embedding vectors."""
    scores = [_replay_score(score) for score in _query_scores(query_vector, vectors)]
    size = len(vectors)
    pairwise = [[0.0] * size for _ in vectors]
    for index, vector in enumerate(vectors):
        pairwise[index][index] = 1.0
        for other in range(index + 1, size):
            similarity = _replay_score(_cosine(vector, vectors[other]))
            pairwise[index][other] = similarity
            pairwise[other][index] = similarity
    return scores, pairwise


def _replay_score(score: float) -> float:
    if not -1.0 - SIMILARITY_TOLERANCE <= score <= 1.0 + SIMILARITY_TOLERANCE:
        raise ValueError("invalid_embedding_score")
    return max(-1.0, min(1.0, score))


def _select_examples(
    scores: Sequence[float],
    pairwise_score: Callable[[int, int], float],
    policy: RetrievalPolicy,
) -> tuple[list[int], list[str]]:
    if len(scores) == 0:
        return [], []
    if not all(isfinite(score) for score in scores):
        raise ValueError("invalid_embedding_score")
    best_score = max(scores)
    candidates = []
    reasons = []
    for index, score in enumerate(scores):
        if score < policy.min_score - SIMILARITY_TOLERANCE:
            reasons.append("below_min_score")
        elif best_score - score > policy.max_gap + SIMILARITY_TOLERANCE:
            reasons.append("beyond_max_gap")
        else:
            candidates.append(index)
            reasons.append("selection_limit")

    selected = []
    while candidates:
        best_remaining_score = max(scores[index] for index in candidates)
        chosen = next(
            index for index in candidates
            if best_remaining_score - scores[index] <= policy.prior_window + SIMILARITY_TOLERANCE
        )
        selected.append(chosen)
        reasons[chosen] = "selected"
        if len(selected) == MAX_SELECTED_EXAMPLES:
            break

        candidates.remove(chosen)
        distinct = []
        for index in candidates:
            if pairwise_score(chosen, index) < policy.duplicate_score - SIMILARITY_TOLERANCE:
                distinct.append(index)
            else:
                reasons[index] = "near_duplicate"
        candidates = distinct
    return selected, reasons


def _query_scores(query_vector: Sequence[float], vectors: Sequence[Sequence[float]]) -> list[float]:
    _validate_vector(query_vector)
    for vector in vectors:
        _validate_vector(vector)
    if any(len(vector) != len(query_vector) for vector in vectors):
        raise ValueError("embedding_dimension_mismatch")
    return [_cosine(query_vector, vector) for vector in vectors]


def _validate_vector(vector: Sequence[float]) -> None:
    if not isinstance(vector, (list, tuple)) or not vector or any(
        type(value) not in (int, float) or not isfinite(value) for value in vector
    ):
        raise ValueError("invalid_embedding_vector")
    squared_norm = sum(value * value for value in vector)
    if not isfinite(squared_norm) or squared_norm == 0:
        raise ValueError("invalid_embedding_norm")


def _cosine(left: Sequence[float], right: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(left, right))
    left_norm = sum(x * x for x in left) ** 0.5
    right_norm = sum(y * y for y in right) ** 0.5
    return dot / (left_norm * right_norm)
