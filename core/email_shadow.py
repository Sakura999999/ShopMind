"""Compare reply retrieval policies using numerical data from the live request."""
import os
from collections.abc import Sequence
from typing import Literal, TypedDict

from core.email_retrieval import RetrievalPolicy, build_replay_inputs, select_examples

SHADOW_VERSION = "similarity_v1"
SHADOW_POLICY = RetrievalPolicy(prior_window=0.0)


class ShadowTrace(TypedDict):
    version: Literal["similarity_v1"]
    ids: list[int]
    scores: list[float]
    pairwise: list[list[float]]
    selected_ids: list[int]


def build_shadow_trace(
    ids: list[int],
    query_vector: Sequence[float],
    example_vectors: Sequence[Sequence[float]],
    selected_indices: list[int],
) -> ShadowTrace | None:
    enabled = os.getenv("SHOPMIND_REPLY_SHADOW_ENABLED", "true").strip().lower()
    if enabled in {"false", "0", "no", "off"} or not 1 <= len(ids) <= 8:
        return None

    scores, pairwise = build_replay_inputs(query_vector, example_vectors)
    replayed_indices, _ = select_examples(scores, pairwise)
    if replayed_indices != selected_indices:
        return None

    shadow_indices, _ = select_examples(scores, pairwise, SHADOW_POLICY)
    return {
        "version": SHADOW_VERSION,
        "ids": ids,
        "scores": scores,
        "pairwise": pairwise,
        "selected_ids": [ids[index] for index in shadow_indices],
    }
