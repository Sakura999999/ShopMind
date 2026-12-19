"""Synthetic V9 rollout recovery and failure-recovery isolation regressions.

Only synthetic email text, mocked model clients and httpx ASGI real routes are
used. No real configuration, customer data or other directories are read.
"""
import json
import uuid
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest

V9_SCOPES_ENV = "SHOPMIND_EMAIL_V9_SCOPES"
TOKEN = "r" * 32
SCOPE = "12:34"
BODY = "Where is it? If lost, refund me."
TRACKING_QUOTE = "Where is it?"
REFUND_QUOTE = "refund me"
CONDITIONAL_PAYLOAD = {
    "primary_category": "logistics",
    "intents": ["tracking_request", "refund_request"],
    "intent_roles": {"tracking_request": "request", "refund_request": "conditional"},
    "intent_quotes": {"tracking_request": TRACKING_QUOTE, "refund_request": REFUND_QUOTE},
    "language": "en",
    "confidence": 0.97,
    "rationale": "Customer asks about tracking and a conditional refund.",
}


def _response(payload):
    return SimpleNamespace(
        content=[SimpleNamespace(type="text", text=json.dumps(payload))],
    )


def _fake_client(create):
    return SimpleNamespace(messages=SimpleNamespace(create=create))


def _configure_api(monkeypatch):
    """Configure synthetic development auth and disable real external lookups."""
    monkeypatch.setattr("core.intent_classify.CLASSIFIER_VERSION", "email-intent-v7")
    monkeypatch.delenv("SHOPMIND_EMAIL_PROMPT_V8", raising=False)
    monkeypatch.delenv("SHOPMIND_EMAIL_PROMPT_V6", raising=False)
    monkeypatch.delenv("SHOPMIND_EMAIL_PROMPT_V51", raising=False)
    monkeypatch.setenv("SHOPMIND_EMAIL_PROMPT_V7", "true")
    monkeypatch.delenv("SHOPMIND_EMAIL_PROMPT_V9", raising=False)
    monkeypatch.delenv("SHOPMIND_EMAIL_CASES_FILE", raising=False)
    monkeypatch.delenv("SHOPMIND_EMAIL_POLICIES_DIR", raising=False)
    monkeypatch.delenv("SHOPMIND_EMAIL_EXACT_ENABLED", raising=False)
    monkeypatch.setenv("SHOPMIND_EMAIL_EMBEDDING_ENABLED", "false")
    monkeypatch.setenv("SHOPMIND_EMAIL_INTENT_V6_RETRIEVAL_ENABLED", "false")
    monkeypatch.setenv("SHOPMIND_ENV", "development")
    monkeypatch.setenv(
        "SHOPMIND_API_TOKENS",
        json.dumps({
            TOKEN: {
                "user_id": "synthetic-triage",
                "role": "admin",
                "email_store_scopes": [SCOPE],
            }
        }),
    )
    # Never read a real .env configuration while importing the API module.
    import dotenv

    monkeypatch.setattr(dotenv, "load_dotenv", lambda *args, **kwargs: False)
    import api.main as api

    monkeypatch.setattr(api, "_skill_manager", None)
    monkeypatch.setattr(api, "_classify_model", "fake-model")
    return api


def _conditional_span(text, quote):
    start = text.index(quote)
    return {"code": "refund_request", "start": start, "end": start + len(quote)}


@pytest.mark.asyncio
async def test_v9_scope_toggle_recovers_with_isolated_versions_alternatives_and_traces(monkeypatch):
    api = _configure_api(monkeypatch)
    client = _fake_client(AsyncMock(return_value=_response(CONDITIONAL_PAYLOAD)))
    monkeypatch.setattr(api, "_classify_client", client)
    headers = {"Authorization": f"Bearer {TOKEN}"}
    request_ids = [str(uuid.uuid4()) for _ in range(3)]

    responses = []
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api.app), base_url="http://test") as http:
        for scope, request_id in zip((SCOPE, "", SCOPE), request_ids):
            monkeypatch.setenv(V9_SCOPES_ENV, scope)
            response = await http.post(
                "/intent/classify",
                json={"text": BODY, "store_scope": SCOPE, "request_id": request_id},
                headers=headers,
            )
            responses.append(response)

    v9_first, fallback, v9_again = responses
    assert client.messages.create.await_count == 3
    for response, request_id in zip((v9_first, fallback, v9_again), request_ids):
        assert response.status_code == 200
        assert response.json()["trace"]["request_id"] == request_id
        assert response.json()["trace"]["route"] == "llm"
        assert response.json()["trace"]["case_route"]["scope"] == SCOPE

    expected_conditional = [_conditional_span(BODY, REFUND_QUOTE)]
    for response in (v9_first, v9_again):
        body = response.json()
        assert body["classifier_version"] == "email-intent-v9"
        assert body["trace"]["classifier_version"] == "email-intent-v9"
        assert body["trace"]["classifier_revision"] == "v9.1"
        assert body["intents"] == ["tracking_request"]
        assert body["secondary_intent"] == "tracking_request"
        assert body["trace"]["conditional_intents"] == expected_conditional
        assert REFUND_QUOTE not in json.dumps(body["trace"]["conditional_intents"])
        assert [item["code"] for item in body["trace"]["intent_attribution"]["items"]] == [
            "tracking_request"
        ]
        assert "refund_request" not in json.dumps(body["trace"]["intent_attribution"])
        assert set(body["trace"]["intent_evidence"]) == {"tracking_request"}

    fallback_body = fallback.json()
    assert fallback_body["classifier_version"] == "email-intent-v7"
    assert fallback_body["trace"]["classifier_version"] == "email-intent-v7"
    assert "classifier_revision" not in fallback_body["trace"]
    assert fallback_body["intents"] == ["tracking_request", "refund_request"]
    assert fallback_body["secondary_intent"] == "tracking_request"
    assert "conditional_intents" not in fallback_body["trace"]
    assert "intent_attribution" not in fallback_body["trace"]
    assert set(fallback_body["trace"]["intent_evidence"]) == {
        "tracking_request",
        "refund_request",
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("failure", "expected_status", "expected_call_status"),
    [
        ("timeout", 504, "error"),
        # The provider call itself succeeds; schema validation fails afterwards.
        ("schema", 422, "success"),
    ],
)
async def test_v9_failure_success_failure_recovers_with_request_ids_and_no_leak(
    monkeypatch, failure, expected_status, expected_call_status
):
    api = _configure_api(monkeypatch)
    monkeypatch.setenv(V9_SCOPES_ENV, SCOPE)
    secret_marker = "SYNTHETIC-CUSTOMER-SECRET-9F3A"
    body_text = f"{BODY} Reference {secret_marker}."

    if failure == "timeout":
        failed = TimeoutError()
    else:
        failed = _response({
            "primary_category": secret_marker,
            "confidence": 0.5,
            "rationale": secret_marker,
        })

    create = AsyncMock(side_effect=[failed, _response(CONDITIONAL_PAYLOAD), failed])
    monkeypatch.setattr(api, "_classify_client", _fake_client(create))
    headers = {"Authorization": f"Bearer {TOKEN}"}
    request_ids = [str(uuid.uuid4()) for _ in range(3)]

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api.app), base_url="http://test") as http:
        first, recovered, last = [
            await http.post(
                "/intent/classify",
                json={"text": body_text, "store_scope": SCOPE, "request_id": request_id},
                headers=headers,
            )
            for request_id in request_ids
        ]

    assert create.await_count == 3
    assert first.status_code == expected_status
    assert last.status_code == expected_status
    assert recovered.status_code == 200

    for response, request_id in zip((first, last), (request_ids[0], request_ids[2])):
        body = response.json()
        assert body["trace"]["request_id"] == request_id
        assert body["trace"]["classifier_version"] == "email-intent-v9"
        assert len(body["trace"]["llm_calls"]) == 1
        assert body["trace"]["llm_calls"][0]["status"] == expected_call_status
        assert "conditional_intents" not in body["trace"]
        assert "intent_attribution" not in body["trace"]
        assert "primary_category" not in body
        assert "intents" not in body
        assert secret_marker not in response.text
        assert BODY not in response.text

    recovered_body = recovered.json()
    assert recovered_body["trace"]["request_id"] == request_ids[1]
    assert recovered_body["trace"]["classifier_version"] == "email-intent-v9"
    assert recovered_body["classifier_version"] == "email-intent-v9"
    assert len(recovered_body["trace"]["llm_calls"]) == 1
    assert recovered_body["trace"]["llm_calls"][0]["status"] == "success"
    assert recovered_body["intents"] == ["tracking_request"]
    assert recovered_body["trace"]["conditional_intents"] == [
        _conditional_span(body_text, REFUND_QUOTE)
    ]
    assert secret_marker not in recovered.text
    assert BODY not in recovered.text
    assert REFUND_QUOTE not in json.dumps(recovered_body["trace"]["conditional_intents"])
