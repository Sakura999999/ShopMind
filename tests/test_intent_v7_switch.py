"""V7 prompt switch and API semantic-routing compatibility regressions."""
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from core import intent_classify as classifier


@pytest.mark.parametrize(
    ("v7", "v6", "v51", "expected"),
    [
        (None, None, None, "email-intent-v5"),
        (None, None, "true", "email-intent-v5.1"),
        (None, "true", None, "email-intent-v6"),
        (" TrUe ", None, None, "email-intent-v7"),
        ("true", "true", "true", "email-intent-v7"),
        ("false", "true", "true", "email-intent-v6"),
        ("false", None, "true", "email-intent-v5.1"),
    ],
)
def test_v7_prompt_version_precedence(monkeypatch, v7, v6, v51, expected):
    for name, value in (
        ("SHOPMIND_EMAIL_PROMPT_V7", v7),
        ("SHOPMIND_EMAIL_PROMPT_V6", v6),
        ("SHOPMIND_EMAIL_PROMPT_V51", v51),
    ):
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)
    assert classifier._configured_classifier_version() == expected


def test_prompt_dispatch_uses_real_builders(monkeypatch):
    body = "My parcel is late."
    monkeypatch.setattr(classifier, "CLASSIFIER_VERSION", "email-intent-v7")
    prompt = classifier.build_prompt(body, "Late", "en", "Policy", "Previous", "logistics:delay")
    assert "V7 rules:" in prompt
    assert json.loads(prompt.split("Email data:\n", 1)[1]) == {
        "candidate_hints": "logistics:delay", "subject": "Late", "declared_language": "en",
        "previous_reply": "Previous", "body": body,
    }

    monkeypatch.setattr(classifier, "CLASSIFIER_VERSION", "email-intent-v6")
    v6 = classifier.build_prompt(body, None, None, candidate_hints="returns_refund:other")
    assert "V7 rules:" not in v6
    assert json.loads(v6.split("Email data:\n", 1)[1])["candidate_hints"] == "returns_refund:other"

    monkeypatch.setattr(classifier, "CLASSIFIER_VERSION", "email-intent-v5.1")
    old = classifier.build_prompt(body, None, None, candidate_hints="returns_refund:other")
    assert "邮件正文:" in old and "returns_refund:other" not in old


def _fake_client(**result):
    message = SimpleNamespace(type="text", text=json.dumps(result))
    response = SimpleNamespace(content=[message])
    return SimpleNamespace(messages=SimpleNamespace(create=AsyncMock(return_value=response)))


@pytest.mark.asyncio
async def test_v7_api_keeps_secondary_routing_and_independent_evidence(monkeypatch):
    import api.main as api

    monkeypatch.setattr(classifier, "CLASSIFIER_VERSION", "email-intent-v7")
    monkeypatch.setenv("INTENT_EMBEDDING_PROVIDER", "local")
    monkeypatch.setenv("SHOPMIND_EMAIL_EMBEDDING_ENABLED", "true")
    monkeypatch.setenv("SHOPMIND_EMAIL_INTENT_V6_RETRIEVAL_ENABLED", "true")
    monkeypatch.delenv("SHOPMIND_EMAIL_CASES_FILE", raising=False)
    monkeypatch.setattr(api, "_skill_manager", None)
    body = "The parcel is late. I filed a chargeback yesterday."
    client = _fake_client(
        primary_category="payment_dispute", intents=["delay", "chargeback"],
        intent_quotes={"delay": "The parcel is late", "chargeback": "I filed a chargeback yesterday"},
        language="en", confidence=0.98,
    )
    req = api.ClassifyRequest(text=f" {body} ", subject="Late")
    response = await api.classify_email_with_trace(req, client, "fake-model", "anthropic")
    assert response.classifier_version == "email-intent-v7"
    assert response.trace["embedding"]["source"] == "local-ngram"
    assert response.trace["embedding"]["secondary"]["reason"] == "local_ngram"
    prompt = client.messages.create.await_args.kwargs["messages"][0]["content"]
    assert "V7 rules:" in prompt
    assert response.intents == ["delay", "chargeback"]
    assert response.priority_level == "p0" and response.red_line is True
    for code, quote in (("delay", "The parcel is late"), ("chargeback", "I filed a chargeback yesterday")):
        span = response.trace["intent_evidence"][code]
        assert body[span["start"]:span["end"]] == quote
