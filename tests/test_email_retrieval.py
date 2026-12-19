from math import sqrt
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from core import email_reply_enhance, email_retrieval
from core.email_retrieval import RetrievalPolicy, build_replay_inputs, select_examples


def pairwise_for(size, first_pair_similarity=0.0):
    pairwise = [[float(left == right) for right in range(size)] for left in range(size)]
    if size >= 2:
        pairwise[0][1] = pairwise[1][0] = first_pair_similarity
    return pairwise


def test_retrieval_reasons_follow_the_selection_rules():
    scores = [0.82, 0.85, 0.84, 0.64, 0.54, 0.79]
    pairwise = pairwise_for(len(scores), first_pair_similarity=0.98)

    assert select_examples(scores, pairwise) == (
        [0, 2], ["selected", "near_duplicate", "selected", "beyond_max_gap", "below_min_score", "selection_limit"]
    )


@pytest.mark.parametrize(
    ("scores", "similarity", "selected", "reasons"),
    [
        ([], 0.0, [], []),
        ([0.55], 0.0, [0], ["selected"]),
        ([0.55 - 0.5e-9], 0.0, [0], ["selected"]),
        ([0.55 - 2e-9], 0.0, [], ["below_min_score"]),
        ([0.80, 0.60], 0.0, [0, 1], ["selected", "selected"]),
        ([0.80, 0.60 - 0.5e-9], 0.0, [0, 1], ["selected", "selected"]),
        ([0.80, 0.60 - 2e-9], 0.0, [0], ["selected", "beyond_max_gap"]),
        ([0.82, 0.85 + 0.5e-9], 0.0, [0, 1], ["selected", "selected"]),
        ([0.82, 0.85 + 2e-9], 0.0, [1, 0], ["selected", "selected"]),
        ([0.82, 0.85], 0.98 - 0.5e-9, [0], ["selected", "near_duplicate"]),
        ([0.82, 0.85], 0.98 - 2e-9, [0, 1], ["selected", "selected"]),
    ],
)
def test_retrieval_threshold_boundaries(scores, similarity, selected, reasons):
    assert select_examples(scores, pairwise_for(len(scores), similarity)) == (selected, reasons)


def test_second_pick_recomputes_the_prior_window_after_removing_duplicates():
    scores = [0.73, 0.82, 0.85, 0.75]
    pairwise = pairwise_for(len(scores))
    pairwise[1][2] = pairwise[2][1] = 0.99

    assert select_examples(scores, pairwise) == (
        [1, 0], ["selected", "selected", "near_duplicate", "selection_limit"]
    )


def test_replay_accepts_a_custom_policy():
    scores = [0.54, 0.59]
    pairwise = pairwise_for(len(scores), first_pair_similarity=0.97)
    policy = RetrievalPolicy(min_score=0.50, max_gap=0.06, prior_window=0.05, duplicate_score=0.96)

    assert select_examples(scores, pairwise, policy) == ([0], ["selected", "near_duplicate"])
    assert select_examples(scores, pairwise) == ([1], ["below_min_score", "selected"])


@pytest.mark.parametrize(
    "pairwise",
    [[], [[1], [0, 1]], [[0, 0], [0, 1]], [[1, 0.1], [0.2, 1]], [[1, float("nan")], [float("nan"), 1]]],
)
def test_replay_rejects_an_invalid_pairwise_matrix(pairwise):
    with pytest.raises(ValueError, match="invalid_pairwise_matrix"):
        select_examples([0.80, 0.81], pairwise)


def test_replay_rejects_a_nonfinite_query_score():
    with pytest.raises(ValueError, match="invalid_embedding_score"):
        select_examples([float("inf")], [[1]])


@pytest.mark.parametrize(
    ("query_vector", "vectors", "reason"),
    [([1.0], [[0.0]], "invalid_embedding_norm"), ([1.0], [[1.0, 0.0]], "embedding_dimension_mismatch")],
)
def test_replay_rejects_invalid_embedding_vectors(query_vector, vectors, reason):
    with pytest.raises(ValueError, match=reason):
        build_replay_inputs(query_vector, vectors)


@pytest.mark.asyncio
async def test_live_retrieval_and_replay_agree_using_the_same_vectors(monkeypatch):
    query_vector = (1.0, 0.0, 0.0)
    vectors = [
        (0.82, sqrt(1 - 0.82**2), 0.0),
        (0.85, sqrt(1 - 0.85**2), 0.0),
        (0.79, 0.0, sqrt(1 - 0.79**2)),
        (0.54, 0.0, -sqrt(1 - 0.54**2)),
    ]
    examples = [{"id": index + 10, "text": f"example {index}"} for index in range(len(vectors))]
    encoder = SimpleNamespace(vectors=AsyncMock(return_value=(
        {"examples": vectors}, query_vector, "siliconflow/BAAI/bge-m3"
    )))
    monkeypatch.setattr(email_reply_enhance, "IntentEmbedding", lambda: encoder)
    cosine_calls = []
    cosine = email_retrieval._cosine

    def tracking_cosine(left, right):
        cosine_calls.append((left, right))
        return cosine(left, right)

    monkeypatch.setattr(email_retrieval, "_cosine", tracking_cosine)
    live = await email_reply_enhance.retrieve_examples("synthetic query", examples)

    assert cosine_calls == [(query_vector, vector) for vector in vectors] + [
        (vectors[0], vectors[1]), (vectors[0], vectors[2])
    ]
    scores, pairwise = build_replay_inputs(query_vector, vectors)
    assert scores == pytest.approx([0.82, 0.85, 0.79, 0.54])
    assert pairwise[0][1] == pairwise[1][0] == pytest.approx(cosine(vectors[0], vectors[1]))
    assert all(pairwise[index][index] == 1 for index in range(len(vectors)))
    selected, reasons = select_examples(scores, pairwise)
    assert selected == [0, 2]
    assert reasons == ["selected", "near_duplicate", "selected", "below_min_score"]
    assert live == {
        "retrieval": "bge_m3",
        "selected_ids": [examples[index]["id"] for index in selected],
        "examples": [examples[index] for index in selected],
    }
