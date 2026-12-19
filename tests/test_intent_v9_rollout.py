"""Synthetic V9 scoped rollout, conditional intent and isolation regressions."""
import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest

from core import intent_classify as classifier

V9_SCOPES_ENV = "SHOPMIND_EMAIL_V9_SCOPES"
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
}
RISK_TEXT = "The parcel is late. I filed a chargeback yesterday."
RISK_PAYLOAD = {
    "primary_category": "payment_dispute",
    "intents": ["delay", "chargeback"],
    "intent_roles": {"delay": "request", "chargeback": "cause"},
    "intent_quotes": {"delay": "The parcel is late", "chargeback": "I filed a chargeback yesterday"},
    "language": "en",
    "confidence": 0.98,
}


def _set_global_version(monkeypatch, version):
    monkeypatch.setattr(classifier, "CLASSIFIER_VERSION", version)
    for name in (
        "SHOPMIND_EMAIL_PROMPT_V8",
        "SHOPMIND_EMAIL_PROMPT_V7",
        "SHOPMIND_EMAIL_PROMPT_V6",
        "SHOPMIND_EMAIL_PROMPT_V51",
    ):
        monkeypatch.delenv(name, raising=False)
    env_name = {
        "email-intent-v7": "SHOPMIND_EMAIL_PROMPT_V7",
        "email-intent-v8": "SHOPMIND_EMAIL_PROMPT_V8",
    }[version]
    monkeypatch.setenv(env_name, "true")


def _configure_api(monkeypatch, version="email-intent-v7"):
    _set_global_version(monkeypatch, version)
    monkeypatch.delenv(V9_SCOPES_ENV, raising=False)
    monkeypatch.delenv("SHOPMIND_EMAIL_PROMPT_V9", raising=False)
    monkeypatch.delenv("SHOPMIND_EMAIL_CASES_FILE", raising=False)
    monkeypatch.setenv("SHOPMIND_EMAIL_EMBEDDING_ENABLED", "false")
    monkeypatch.setenv("SHOPMIND_EMAIL_INTENT_V6_RETRIEVAL_ENABLED", "false")
    import api.main as api

    monkeypatch.setattr(api, "_skill_manager", None)
    return api


def _fake_client(result):
    response = SimpleNamespace(
        content=[SimpleNamespace(type="text", text=json.dumps(result))],
    )
    return SimpleNamespace(messages=SimpleNamespace(create=AsyncMock(return_value=response)))


def _barrier_client(payloads_by_marker, barrier, entered):
    class BarrierClient:
        def __init__(self):
            self.messages = SimpleNamespace(create=self.create)

        async def create(self, **kwargs):
            prompt = kwargs["messages"][0]["content"]
            marker = next(marker for marker in payloads_by_marker if marker in prompt)
            entered.append(marker)
            if len(entered) == len(payloads_by_marker):
                barrier.set()
            await asyncio.wait_for(barrier.wait(), timeout=2)
            return SimpleNamespace(
                content=[SimpleNamespace(type="text", text=json.dumps(payloads_by_marker[marker]))],
            )

    return BarrierClient()


def _conditional_span(text, quote):
    start = text.index(quote)
    return {"code": "refund_request", "start": start, "end": start + len(quote)}


@pytest.mark.parametrize(
    ("raw", "scope", "expected"),
    [
        (None, "12:34", False),
        ("", "12:34", False),
        ("   ", "12:34", False),
        ("12:34", "12:34", True),
        ("12:34,56:78", "12:34", True),
        ("12:34,56:78", "56:78", True),
        ("12:34,56:78", "12:35", False),
        ("12:34", None, False),
        ("12:34", "", False),
        ("12:34", "0:34", False),
        ("12:34", "01:2", False),
        ("12:34", "12:34:56", False),
    ],
)
def test_v9_scope_enabled_whitelist(monkeypatch, raw, scope, expected):
    if raw is None:
        monkeypatch.delenv(V9_SCOPES_ENV, raising=False)
    else:
        monkeypatch.setenv(V9_SCOPES_ENV, raw)
    assert classifier.v9_scope_enabled(scope) is expected


@pytest.mark.parametrize(
    "raw",
    [
        "12:34,",
        ",12:34",
        "12:34,,56:78",
        "12:34,bad",
        "12:34,0:1",
        "12:34,1:0",
        "12:34,01:2",
        "12:34,1:2:3",
        "12:34,1/2",
        "12:34, 12:34x",
    ],
)
def test_v9_scope_enabled_disables_all_when_any_entry_invalid(monkeypatch, raw):
    monkeypatch.setenv(V9_SCOPES_ENV, raw)
    assert classifier.v9_scope_enabled("12:34") is False
    assert classifier.v9_scope_enabled("56:78") is False


def test_v9_scopes_are_not_a_global_version_switch(monkeypatch):
    _set_global_version(monkeypatch, "email-intent-v7")
    monkeypatch.setenv(V9_SCOPES_ENV, "12:34")
    monkeypatch.setenv("SHOPMIND_EMAIL_PROMPT_V9", "true")
    assert classifier._configured_classifier_version() == "email-intent-v7"


@pytest.mark.asyncio
async def test_authenticated_v9_scope_selects_v9_and_falls_back_to_default(monkeypatch):
    api = _configure_api(monkeypatch)
    monkeypatch.setenv(V9_SCOPES_ENV, "12:34,56:78")
    monkeypatch.setenv("SHOPMIND_EMAIL_PROMPT_V9", "true")
    token = "v" * 32
    monkeypatch.setenv("SHOPMIND_ENV", "development")
    monkeypatch.setenv(
        "SHOPMIND_API_TOKENS",
        json.dumps({
            token: {
                "user_id": "triage",
                "role": "admin",
                "email_store_scopes": ["12:34"],
            }
        }),
    )
    client = _fake_client(CONDITIONAL_PAYLOAD)
    monkeypatch.setattr(api, "_classify_client", client)
    monkeypatch.setattr(api, "_classify_model", "fake-model")
    headers = {"Authorization": f"Bearer {token}"}

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api.app), base_url="http://test") as http:
        v9_response = await http.post(
            "/intent/classify",
            json={"text": BODY, "store_scope": "12:34"},
            headers={**headers, "X-ShopMind-Knowledge": "inbox"},
        )
        fallback_response = await http.post(
            "/intent/classify",
            json={"text": BODY, "store_scope": "56:78"},
            headers=headers,
        )
        plain_response = await http.post(
            "/intent/classify",
            json={"text": BODY},
            headers=headers,
        )

    assert v9_response.status_code == 200
    v9 = v9_response.json()
    assert v9["classifier_version"] == "email-intent-v9"
    assert v9["trace"]["classifier_version"] == "email-intent-v9"
    assert v9["trace"]["case_route"] == {"decision": "inbox_managed"}
    assert v9["trace"]["policy_review"]["reason"] == "inbox_managed"
    assert v9["review_reason"] == "conditional_request"
    assert v9["trace"]["workflow"] == {"review": True, "version": "email-sop-v1", "steps": []}
    assert v9["intents"] == ["tracking_request"]
    assert v9["secondary_intent"] == "tracking_request"
    assert "conditional_intents" not in v9
    assert v9["trace"]["conditional_intents"] == [_conditional_span(BODY, REFUND_QUOTE)]
    assert REFUND_QUOTE not in json.dumps(v9["trace"]["conditional_intents"])
    attribution = v9["trace"]["intent_attribution"]
    assert [item["code"] for item in attribution["items"]] == ["tracking_request"]
    assert attribution["items"][0]["role"] == "request"
    assert attribution["items"][0]["preferred"] is True
    assert "refund_request" not in json.dumps(attribution)

    for response in (fallback_response, plain_response):
        assert response.status_code == 200
        body = response.json()
        assert body["classifier_version"] == "email-intent-v7"
        assert body["trace"]["classifier_version"] == "email-intent-v7"
        assert body["intents"] == ["tracking_request", "refund_request"]
        assert body["secondary_intent"] == "tracking_request"
        assert set(body["trace"]["intent_evidence"]) == {"tracking_request", "refund_request"}
        assert "conditional_intents" not in body["trace"]
        assert "role_contract_version" not in body["trace"]
        assert "intent_attribution" not in body["trace"]


@pytest.mark.asyncio
async def test_parallel_v9_and_v7_requests_keep_version_and_attribution_isolated(monkeypatch):
    api = _configure_api(monkeypatch)
    monkeypatch.setenv(V9_SCOPES_ENV, "12:34,56:78")
    token = "p" * 32
    monkeypatch.setenv("SHOPMIND_ENV", "development")
    monkeypatch.setenv(
        "SHOPMIND_API_TOKENS",
        json.dumps({
            token: {
                "user_id": "triage",
                "role": "admin",
                "email_store_scopes": ["12:34"],
            }
        }),
    )
    barrier = asyncio.Event()
    entered = []
    payloads = {BODY: CONDITIONAL_PAYLOAD, RISK_TEXT: RISK_PAYLOAD}
    client = _barrier_client(payloads, barrier, entered)
    monkeypatch.setattr(api, "_classify_client", client)
    monkeypatch.setattr(api, "_classify_model", "fake-model")
    headers = {"Authorization": f"Bearer {token}"}

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api.app), base_url="http://test") as http:
        v9_response, v7_response = await asyncio.gather(
            http.post(
                "/intent/classify",
                json={"text": BODY, "store_scope": "12:34"},
                headers=headers,
            ),
            http.post(
                "/intent/classify",
                json={"text": RISK_TEXT, "store_scope": "56:78"},
                headers=headers,
            ),
        )

    assert set(entered) == {BODY, RISK_TEXT}
    assert v9_response.status_code == 200
    assert v7_response.status_code == 200
    v9 = v9_response.json()
    v7 = v7_response.json()

    assert v9["classifier_version"] == "email-intent-v9"
    assert v9["intents"] == ["tracking_request"]
    assert v9["trace"]["conditional_intents"] == [_conditional_span(BODY, REFUND_QUOTE)]
    assert [item["code"] for item in v9["trace"]["intent_attribution"]["items"]] == ["tracking_request"]

    assert v7["classifier_version"] == "email-intent-v7"
    assert v7["intents"] == ["delay", "chargeback"]
    assert v7["secondary_intent"] == "chargeback"
    assert v7["priority_level"] == "p0"
    assert v7["suggested_tier"] == "t0"
    assert v7["red_line"] is True
    assert "intent:chargeback" in v7["red_line_reasons"]
    assert "conditional_intents" not in v7["trace"]
    assert "intent_attribution" not in v7["trace"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("version", "expected_intents", "expect_attribution"),
    [
        ("email-intent-v7", ["delay", "chargeback"], False),
        ("email-intent-v8", ["chargeback", "delay"], True),
    ],
)
async def test_non_v9_risk_behavior_is_unchanged(
    monkeypatch, version, expected_intents, expect_attribution
):
    api = _configure_api(monkeypatch, version=version)
    monkeypatch.setenv(V9_SCOPES_ENV, "12:34")
    monkeypatch.setenv("SHOPMIND_ENV", "development")
    monkeypatch.delenv("SHOPMIND_API_TOKENS", raising=False)
    client = _fake_client(RISK_PAYLOAD)
    monkeypatch.setattr(api, "_classify_client", client)
    monkeypatch.setattr(api, "_classify_model", "fake-model")

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api.app), base_url="http://test") as http:
        response = await http.post("/intent/classify", json={"text": RISK_TEXT})

    assert response.status_code == 200
    body = response.json()
    assert body["classifier_version"] == version
    assert body["intents"] == expected_intents
    assert body["secondary_intent"] == "chargeback"
    assert body["priority_level"] == "p0"
    assert body["suggested_tier"] == "t0"
    assert body["red_line"] is True
    assert "intent:chargeback" in body["red_line_reasons"]
    assert "conditional_intents" not in body["trace"]
    if expect_attribution:
        items = body["trace"]["intent_attribution"]["items"]
        assert [item["code"] for item in items] == ["chargeback", "delay"]
        assert [item["role"] for item in items] == ["risk", "request"]
        assert items[0]["preferred"] is True
    else:
        assert "intent_attribution" not in body["trace"]


@pytest.mark.asyncio
async def test_semantic_threshold_is_scoped_and_failure_preserves_conditional_review(monkeypatch):
    from core.email_intent_routing import RoutingThresholds

    api = _configure_api(monkeypatch, version="email-intent-v8")
    monkeypatch.setenv(V9_SCOPES_ENV, "12:34")
    monkeypatch.setenv("SHOPMIND_EMAIL_EMBEDDING_ENABLED", "true")
    monkeypatch.setenv("SHOPMIND_EMAIL_INTENT_V6_RETRIEVAL_ENABLED", "true")
    retrieve = AsyncMock(side_effect=TimeoutError())
    monkeypatch.setattr("core.email_intent_candidates.email_intent_candidates", retrieve)
    client = _fake_client(CONDITIONAL_PAYLOAD)
    req = api.ClassifyRequest(text=BODY)
    for scope in ("12:34", "12:56"):
        result = await api.classify_email_with_trace(req, client, "fake-model", "anthropic", store_scope=scope)
        if scope == "12:34":
            assert result.review_reason == "conditional_request"
            assert result.intents == ["tracking_request"]
    threshold = RoutingThresholds(min_score=0.70)
    assert [call.kwargs for call in retrieve.await_args_list] == [
        {"secondary": True, "thresholds": threshold},
        {"secondary": True, "shadow_thresholds": threshold},
    ]
    assert client.messages.create.await_count == 2


@pytest.mark.asyncio
async def test_v9_trace_contains_only_controlled_evidence_issue_codes(monkeypatch):
    api = _configure_api(monkeypatch)
    monkeypatch.setenv(V9_SCOPES_ENV, "12:34")
    secret = "untrusted-model-value"
    payload = {
        "primary_category": "logistics",
        "intents": ["tracking_request"],
        "intent_quotes": {"tracking_request": secret, secret: "Where"},
        "evidence_issues": {secret: secret},
        "confidence": 0.99,
    }
    result = await api.classify_email_with_trace(
        api.ClassifyRequest(text="Where is my package?"),
        _fake_client(payload), "fake-model", "anthropic", store_scope="12:34",
    )
    assert result.review_reason == "missing_or_invalid_evidence"
    assert result.trace["classifier_revision"] == "v9.1"
    assert result.trace["role_contract_version"] == "r2"
    assert result.trace["role_issues"] == {"tracking_request": "missing"}
    assert "role_issues" not in result.model_dump(exclude={"trace"})
    assert result.trace["evidence_issues"] == {"tracking_request": "not_found"}
    assert secret not in json.dumps(result.trace)
    assert "evidence_issues" not in result.model_dump(exclude={"trace"})


@pytest.mark.asyncio
async def test_v9_failure_keeps_contract_version_without_input(monkeypatch):
    api = _configure_api(monkeypatch)
    monkeypatch.setenv(V9_SCOPES_ENV, "12:34")
    client = _fake_client({})
    client.messages.create.side_effect = TimeoutError()
    response = await api.classify_email_with_trace(
        api.ClassifyRequest(text="Sensitive body"),
        client, "fake-model", "anthropic", store_scope="12:34",
    )
    trace = json.loads(response.body)["trace"]
    assert trace["role_contract_version"] == "r2"
    assert "Sensitive body" not in json.dumps(trace)
    assert "role_issues" not in trace
