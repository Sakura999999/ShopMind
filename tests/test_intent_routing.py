"""Offline regressions for V6 advisory semantic routing."""

import asyncio
import json
from math import sqrt
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
import pytest_asyncio

import api.main as api
from core import email_intent_candidates as candidates
from core import email_reply_enhance, intent_classify
from core.email_intent_examples import SECONDARY_EXAMPLES
from core.email_intent_routing import (
    ROUTING_VERSION,
    SEMANTIC_SOURCE,
    RoutingThresholds,
    _select_rules,
    routing_hints,
    secondary_routing_trace,
)
from core.intent_embedding import IntentEmbedding

V6_RETRIEVAL_ENV = "SHOPMIND_EMAIL_INTENT_V6_RETRIEVAL_ENABLED"
EMBEDDING_ENV = "SHOPMIND_EMAIL_EMBEDDING_ENABLED"
SHARED_VERSIONS = ["email-intent-v6", "email-intent-v7"]
ADMIN_TOKEN = "x" * 32
REQUEST_HINT = "Please refund my purchase"
STATUS_HINT = "When will my approved refund arrive?"


def _vector(score):
    return [score, sqrt(1 - score**2)]


@pytest.fixture
def sidecar(monkeypatch):
    # Exercise the real batching and caching implementation with an in-memory
    # transport stub. No provider key or network calls are needed.
    monkeypatch.setenv("INTENT_EMBEDDING_PROVIDER", "local")
    encoder = IntentEmbedding()
    encoder.enabled = True
    template_scores = {
        example: score
        for intent, score in {"refund_status": 0.84, "refund_request": 0.82, "delay": 0.70}.items()
        for example in SECONDARY_EXAMPLES[intent]
    }

    async def request(_client, texts, purpose):
        if purpose == "query":
            return [[1.0, 0.0]]
        return [_vector(template_scores.get(example, 0.25)) for example in texts]

    requests = AsyncMock(side_effect=request)
    monkeypatch.setattr(encoder, "_request", requests)

    def get_encoder(secondary):
        assert secondary
        return encoder

    monkeypatch.setattr(candidates, "_encoder", get_encoder)
    return requests


@pytest_asyncio.fixture
async def endpoint(monkeypatch):
    monkeypatch.setattr(intent_classify, "CLASSIFIER_VERSION", "email-intent-v6")
    monkeypatch.setenv("SHOPMIND_ENV", "development")
    monkeypatch.setenv("SHOPMIND_API_TOKENS", json.dumps({
        ADMIN_TOKEN: {"user_id": "test-admin", "role": "admin", "email_store_scopes": ["1:2"]},
    }))
    monkeypatch.delenv("SHOPMIND_EMAIL_CASES_FILE", raising=False)
    monkeypatch.delenv(V6_RETRIEVAL_ENV, raising=False)
    monkeypatch.delenv(EMBEDDING_ENV, raising=False)
    monkeypatch.delenv("SHOPMIND_EMAIL_PROMPT_V7", raising=False)
    monkeypatch.setattr(api, "_classify_model", "test-classifier")
    monkeypatch.setattr(api, "_skill_manager", None)

    response = {
        "primary_category": "payment_dispute",
        "intents": ["duplicate_charge", "refund_status", "delay"],
        "secondary_intent": "duplicate_charge",
        "sub_tags": [],
        "language": "en",
        "confidence": 0.9,
        "rationale": "Three issues were reported.",
        "intent_quotes": {
            "duplicate_charge": "You charged me twice for the same order",
            "refund_status": "Please tell me when my refund will arrive",
            "delay": "The parcel missed the promised date",
        },
    }
    text = ". ".join(response["intent_quotes"].values()) + "."
    create_message = AsyncMock(return_value=SimpleNamespace(
        content=[{"type": "text", "text": json.dumps(response)}], stop_reason="end_turn",
    ))
    monkeypatch.setattr(api, "_classify_client", SimpleNamespace(messages=SimpleNamespace(create=create_message)))
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=api.app),
        base_url="http://test",
        headers={"Authorization": f"Bearer {ADMIN_TOKEN}"},
    ) as http:
        yield http, create_message, text


@pytest.mark.asyncio
async def test_v6_encodes_each_query_once_and_reuses_templates(sidecar):
    first = await candidates.email_intent_candidates("First synthetic query", secondary=True)
    second = await candidates.email_intent_candidates("Second synthetic query", secondary=True)

    purpose_and_texts = [(call.args[2], call.args[1]) for call in sidecar.await_args_list]
    examples = [text for purpose, batch in purpose_and_texts if purpose == "examples" for text in batch]
    assert examples == [
        text for group in (*SECONDARY_EXAMPLES.values(), candidates.EXAMPLES["out_of_scope"]) for text in group
    ]
    assert [batch for purpose, batch in purpose_and_texts if purpose == "query"] == [
        ["First synthetic query"], ["Second synthetic query"],
    ]
    assert first == second
    assert first["candidates"] == [
        {"category": "returns_refund", "score": 0.84},
        {"category": "logistics", "score": 0.70},
    ]
    assert first["margin"] == pytest.approx(0.14)
    assert first["secondary"]["margin"] == pytest.approx(0.02)
    assert first["secondary"]["version"] == ROUTING_VERSION
    assert first["secondary"]["candidates"][:2] == [
        {"intent": "refund_status", "score": 0.84},
        {"intent": "refund_request", "score": 0.82},
    ]
    assert REQUEST_HINT in routing_hints(first)


@pytest.mark.asyncio
async def test_v6_cold_index_timeout_does_not_restart_remote_batches(sidecar, monkeypatch):
    request = sidecar.side_effect

    async def slow_second_batch(client, texts, purpose):
        if sidecar.await_count == 2:
            await asyncio.sleep(10)
        return await request(client, texts, purpose)

    sidecar.side_effect = slow_second_batch
    monkeypatch.setattr(candidates, "_SECONDARY_TIMEOUT", 0.01)
    first = await candidates.email_intent_candidates("First synthetic query", secondary=True)
    second = await candidates.email_intent_candidates("Second synthetic query", secondary=True)

    assert first["secondary"]["reason"] == "timeout"
    assert second["source"] == "local-ngram"
    assert second["secondary"]["reason"] == "local_ngram"
    assert routing_hints(second) == ""
    assert [call.args[2] for call in sidecar.await_args_list] == ["examples", "examples"]


def test_overlapping_confusions_use_at_most_the_two_strongest_pairs():
    ranked = [
        ("refund_request", 0.81),
        ("refund_status", 0.80),
        ("refund_amount_dispute", 0.79),
        ("return_instructions", 0.78),
    ]
    secondary = secondary_routing_trace(SEMANTIC_SOURCE, ranked, scope_score=0.10)
    assert secondary["rules"] == ["request_vs_refund_status", "status_vs_refund_amount"]
    assert secondary["hints_applied"] is True
    hints = routing_hints({"source": SEMANTIC_SOURCE, "secondary": secondary})
    assert len(hints.splitlines()) == 2
    assert "return_instructions" not in hints


@pytest.mark.parametrize(("source", "ranked", "scope_score", "reason"), [
    ("local-ngram", [("refund_request", 0.95), ("refund_status", 0.94)], 0.2, "local_ngram"),
    ("other-provider", [("refund_request", 0.95), ("refund_status", 0.94)], 0.2, "embedding_unavailable"),
    (SEMANTIC_SOURCE, [("refund_request", 0.62), ("refund_status", 0.59)], 0.2, "low_signal"),
    (SEMANTIC_SOURCE, [("refund_request", 0.81), ("refund_status", 0.80)], 0.8, "scope_conflict"),
    (SEMANTIC_SOURCE, [("refund_request", 0.81), ("refund_status", 0.70)], 0.2, "clear_margin"),
    (SEMANTIC_SOURCE, [("refund_request", 0.81), ("delay", 0.80)], 0.2, "no_known_confusion"),
])
def test_unreliable_or_unneeded_hints_are_skipped(source, ranked, scope_score, reason):
    secondary = secondary_routing_trace(source, ranked, scope_score=scope_score)
    assert secondary["reason"] == reason
    assert secondary["rules"] == []
    assert secondary["hints_applied"] is False
    assert routing_hints({"source": source, "secondary": secondary}) == ""


def test_routing_never_renders_unrecognized_rule_text():
    embedding = {
        "source": SEMANTIC_SOURCE,
        "secondary": {
            "version": ROUTING_VERSION,
            "reason": "applied",
            "hints_applied": True,
            "rules": ["request_vs_refund_status", "injected example text"],
        },
    }
    assert routing_hints(embedding) == ""


def test_routing_thresholds_default_to_existing_values_and_are_immutable():
    thresholds = RoutingThresholds()
    assert thresholds.min_score == 0.60
    assert thresholds.max_pair_gap == 0.05
    assert thresholds.top_window == 0.08
    with pytest.raises(Exception):
        thresholds.min_score = 0.5

    ranked = [("refund_request", 0.81), ("refund_status", 0.80)]
    trace = secondary_routing_trace(SEMANTIC_SOURCE, ranked, scope_score=0.10)
    assert trace["scope_score"] == 0.10
    assert trace["thresholds"] == {
        "min_score": 0.60,
        "max_pair_gap": 0.05,
        "top_window": 0.08,
    }
    assert trace["reason"] == "applied"
    assert trace["rules"] == ["request_vs_refund_status"]
    assert routing_hints({"source": SEMANTIC_SOURCE, "secondary": trace}) != ""


def test_routing_thresholds_affect_decisions_and_trace_replay_fields():
    ranked = [("refund_request", 0.81), ("refund_status", 0.80)]

    strict_margin = secondary_routing_trace(
        SEMANTIC_SOURCE, ranked, scope_score=0.10,
        thresholds=RoutingThresholds(max_pair_gap=0.005, top_window=0.01),
    )
    assert strict_margin["reason"] == "clear_margin"
    assert strict_margin["rules"] == []
    assert strict_margin["thresholds"]["max_pair_gap"] == 0.005

    strict_score = secondary_routing_trace(
        SEMANTIC_SOURCE, ranked, scope_score=0.10,
        thresholds=RoutingThresholds(min_score=0.85, max_pair_gap=0.05, top_window=0.08),
    )
    assert strict_score["reason"] == "low_signal"
    assert strict_score["rules"] == []

    wide = secondary_routing_trace(
        SEMANTIC_SOURCE, [("refund_request", 0.81), ("refund_status", 0.74)], scope_score=0.10,
        thresholds=RoutingThresholds(max_pair_gap=0.08, top_window=0.08),
    )
    assert wide["reason"] == "applied"
    assert wide["rules"] == ["request_vs_refund_status"]

    rules, reason = _select_rules(
        SEMANTIC_SOURCE, ranked, 0.10,
        thresholds=RoutingThresholds(max_pair_gap=0.005, top_window=0.01),
    )
    assert (rules, reason) == ([], "clear_margin")


def test_routing_trace_scope_score_and_thresholds_are_numeric_replay_only():
    ranked = [("refund_request", 0.81), ("refund_status", 0.80)]
    trace = secondary_routing_trace(SEMANTIC_SOURCE, ranked, scope_score=0.72)
    assert trace["scope_score"] == 0.72
    assert trace["thresholds"] == {
        "min_score": 0.60,
        "max_pair_gap": 0.05,
        "top_window": 0.08,
    }
    assert isinstance(trace["scope_score"], float)
    assert all(isinstance(value, float) for value in trace["thresholds"].values())
    # Replay fields are metadata only: no raw query or hint text is emitted.
    assert "refund_request" not in json.dumps({
        "scope_score": trace["scope_score"], "thresholds": trace["thresholds"],
    })


@pytest.mark.parametrize("kwargs", [
    {"min_score": True},
    {"min_score": False},
    {"max_pair_gap": True},
    {"top_window": True},
    {"min_score": -0.01},
    {"min_score": 1.01},
    {"max_pair_gap": -0.01},
    {"max_pair_gap": 1.01},
    {"top_window": -0.01},
    {"top_window": 1.01},
    {"min_score": float("nan")},
    {"max_pair_gap": float("inf")},
    {"top_window": float("-inf")},
    {"min_score": "0.5"},
    {"max_pair_gap": None},
    {"max_pair_gap": 0.2, "top_window": 0.1},
])
def test_routing_thresholds_reject_invalid_values(kwargs):
    with pytest.raises((ValueError, TypeError)):
        RoutingThresholds(**kwargs)


def test_scope_conflict_respects_custom_thresholds_and_never_hints():
    ranked = [("refund_request", 0.81), ("refund_status", 0.80)]
    conflict = secondary_routing_trace(SEMANTIC_SOURCE, ranked, scope_score=0.78)
    assert conflict["reason"] == "scope_conflict"
    assert conflict["rules"] == []
    assert conflict["hints_applied"] is False
    assert routing_hints({"source": SEMANTIC_SOURCE, "secondary": conflict}) == ""

    resolved = secondary_routing_trace(
        SEMANTIC_SOURCE, ranked, scope_score=0.78,
        thresholds=RoutingThresholds(max_pair_gap=0.02, top_window=0.08),
    )
    assert resolved["reason"] == "applied"
    assert resolved["scope_score"] == 0.78


@pytest.mark.parametrize("source", ["local-ngram", "other-provider"])
def test_non_bge_sources_never_emit_hints_even_with_custom_thresholds(source):
    ranked = [("refund_request", 0.95), ("refund_status", 0.94)]
    trace = secondary_routing_trace(
        source, ranked, scope_score=0.10,
        thresholds=RoutingThresholds(min_score=0.10, max_pair_gap=0.20, top_window=0.20),
    )
    assert trace["rules"] == []
    assert trace["hints_applied"] is False
    assert trace["reason"] in {"local_ngram", "embedding_unavailable"}
    assert routing_hints({"source": source, "secondary": trace}) == ""


def test_routing_hints_stays_source_controlled_and_ignores_embedded_parameters():
    ranked = [("refund_request", 0.81), ("refund_status", 0.80)]
    trace = secondary_routing_trace(SEMANTIC_SOURCE, ranked, scope_score=0.10)
    embedding = {
        "source": SEMANTIC_SOURCE,
        "secondary": {
            **trace,
            "thresholds": {"min_score": 0.01, "max_pair_gap": 0.5, "top_window": 0.5},
            "scope_score": 0.0,
            "rules": ["request_vs_refund_status"],
        },
    }
    hints = routing_hints(embedding)
    assert hints == routing_hints({"source": SEMANTIC_SOURCE, "secondary": trace})
    assert "Please refund my purchase" in hints
    assert "When will my approved refund arrive?" in hints


@pytest.mark.asyncio
@pytest.mark.parametrize("version", SHARED_VERSIONS)
async def test_real_endpoint_uses_controlled_hints_and_preserves_other_intents(
    endpoint, sidecar, monkeypatch, version
):
    monkeypatch.setattr(intent_classify, "CLASSIFIER_VERSION", version)
    http, llm, text = endpoint
    response = await http.post("/intent/classify", json={"text": text})
    assert response.status_code == 200
    result = response.json()
    trace = result["trace"]
    assert trace["route"] == "llm"
    secondary = trace["embedding"]["secondary"]
    assert secondary["reason"] == "applied"
    assert secondary["rules"] == ["request_vs_refund_status"]
    assert secondary["hints_applied"] is True
    assert result["intents"] == ["duplicate_charge", "refund_status", "delay"]
    assert result["priority_level"] == "p0"
    assert result["primary_category"] == "payment_dispute"
    assert text not in json.dumps(trace)
    assert llm.await_count == 1
    prompt = llm.await_args.kwargs["messages"][0]["content"]
    assert REQUEST_HINT in prompt and STATUS_HINT in prompt
    assert prompt.count(text) == 1
    assert [call.args[1] for call in sidecar.await_args_list if call.args[2] == "query"] == [[text]]


@pytest.mark.asyncio
@pytest.mark.parametrize("version", SHARED_VERSIONS)
@pytest.mark.parametrize("switch", [V6_RETRIEVAL_ENV, EMBEDDING_ENV])
async def test_v6_retrieval_switch_disables_sidecar(endpoint, monkeypatch, sidecar, switch, version):
    monkeypatch.setattr(intent_classify, "CLASSIFIER_VERSION", version)
    http, llm, text = endpoint
    monkeypatch.setenv(switch, "off")
    response = await http.post("/intent/classify", json={"text": text})
    assert response.status_code == 200
    assert response.json()["trace"]["embedding"]["secondary"]["reason"] == "disabled"
    sidecar.assert_not_awaited()
    llm.assert_awaited_once()
    assert REQUEST_HINT not in llm.await_args.kwargs["messages"][0]["content"]


@pytest.mark.asyncio
@pytest.mark.parametrize("version", SHARED_VERSIONS)
async def test_v6_switch_does_not_disable_reply_enhancement(endpoint, monkeypatch, version):
    monkeypatch.setattr(intent_classify, "CLASSIFIER_VERSION", version)
    http, llm, _ = endpoint
    monkeypatch.setenv(V6_RETRIEVAL_ENV, "false")
    llm.return_value = SimpleNamespace(
        content=[{"type": "text", "text": '{"opening":"empathy","focus":"refund_status"}'}],
        stop_reason="end_turn",
    )
    vectors = AsyncMock(return_value=(
        {"examples": [[1.0, 0.0]]}, [1.0, 0.0], SEMANTIC_SOURCE,
    ))
    monkeypatch.setattr(email_reply_enhance, "IntentEmbedding", lambda: SimpleNamespace(vectors=vectors))

    response = await http.post("/intent/reply_enhance", json={
        "language": "en",
        "intents": ["refund_status"],
        "query": "Synthetic refund question",
        "examples": [{"id": 1, "text": "When will my refund arrive?"}],
    })

    assert response.status_code == 200
    assert response.json()["retrieval"] == "bge_m3"
    assert response.json()["selected_ids"] == [1]
    vectors.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("version", SHARED_VERSIONS)
@pytest.mark.parametrize(
    ("failure", "reason"),
    [("timeout", "timeout"), ("malformed", "embedding_error"), ("local-ngram", "local_ngram")],
)
async def test_v6_embedding_failure_still_classifies(endpoint, monkeypatch, failure, reason, version):
    monkeypatch.setattr(intent_classify, "CLASSIFIER_VERSION", version)
    http, llm, text = endpoint

    async def vectors(_text, templates, _local_embed):
        if failure == "timeout":
            await asyncio.sleep(10)
        if failure == "malformed":
            groups = {intent: [[float("nan"), 0.0]] for intent in templates}
            return groups, [1.0, 0.0], SEMANTIC_SOURCE
        groups = {intent: [[1.0, 0.0]] for intent in templates}
        return groups, [1.0, 0.0], "local-ngram"

    monkeypatch.setattr(candidates, "_SECONDARY_TIMEOUT", 0.01)
    monkeypatch.setattr(candidates, "_encoder", lambda _secondary: SimpleNamespace(vectors=vectors))
    response = await http.post("/intent/classify", json={"text": text})
    assert response.status_code == 200
    assert response.json()["trace"]["embedding"]["secondary"]["reason"] == reason
    assert response.json()["priority_level"] == "p0"
    assert llm.await_count == 1
    assert REQUEST_HINT not in llm.await_args.kwargs["messages"][0]["content"]


@pytest.mark.asyncio
@pytest.mark.parametrize("version", SHARED_VERSIONS)
async def test_v6_exact_approved_route_still_skips_both_providers(
    endpoint, sidecar, monkeypatch, tmp_path, version
):
    monkeypatch.setattr(intent_classify, "CLASSIFIER_VERSION", version)
    http, llm, _ = endpoint
    case_file = tmp_path / "synthetic_cases.json"
    case_file.write_text(json.dumps({
        "version": 1,
        "cases": [{"id": "thanks-1", "approved": True, "scope": "1:2",
                   "text": "Thank you!", "intent": "out_of_scope"}],
    }))
    monkeypatch.setenv("SHOPMIND_EMAIL_CASES_FILE", str(case_file))
    monkeypatch.setenv("SHOPMIND_EMAIL_EXACT_ENABLED", "true")

    response = await http.post("/intent/classify", json={"text": "Thank you!", "store_scope": "1:2"})
    assert response.status_code == 200
    assert response.json()["trace"]["route"] == "approved_exact"
    assert response.json()["trace"]["embedding"] is None
    assert response.json()["primary_category"] == "out_of_scope"
    sidecar.assert_not_awaited()
    llm.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("version", ["email-intent-v5", "email-intent-v5.1"])
async def test_older_versions_keep_legacy_embedding_trace(endpoint, monkeypatch, version):
    http, llm, text = endpoint
    monkeypatch.setattr(intent_classify, "CLASSIFIER_VERSION", version)
    legacy_trace = {"source": "local-ngram", "candidates": [{"category": "logistics", "score": 0.5}], "margin": 0.1}
    retrieve = AsyncMock(return_value=legacy_trace)
    monkeypatch.setattr(candidates, "email_intent_candidates", retrieve)

    response = await http.post("/intent/classify", json={"text": text})
    assert response.status_code == 200
    assert response.json()["trace"]["embedding"] == legacy_trace
    retrieve.assert_awaited_once_with(text)
    assert REQUEST_HINT not in llm.await_args.kwargs["messages"][0]["content"]
