"""Synthetic endpoint tests for email triage readiness and restricted Bearer access."""
import json
import uuid
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest

SCOPE = "6:6"
OTHER_SCOPE = "7:7"
ADMIN = "a" * 32
TRIAGE = "t" * 32
USER = "u" * 32
V9_ENV = "SHOPMIND_EMAIL_V9_SCOPES"


def _token_config(triage_scopes=(SCOPE,), admin_scopes=(SCOPE,)):
    return {
        ADMIN: {"user_id": "admin", "role": "admin", "email_store_scopes": admin_scopes},
        TRIAGE: {"user_id": "triage", "role": "email_triage", "email_store_scopes": triage_scopes},
        USER: {"user_id": "user", "role": "user"},
    }


def _configure_api(monkeypatch, *, triage_scopes=(SCOPE,), admin_scopes=(SCOPE,)):
    monkeypatch.setattr("core.intent_classify.CLASSIFIER_VERSION", "email-intent-v7")
    monkeypatch.setenv("SHOPMIND_EMAIL_PROMPT_V7", "true")
    monkeypatch.delenv("SHOPMIND_EMAIL_PROMPT_V8", raising=False)
    monkeypatch.delenv("SHOPMIND_EMAIL_PROMPT_V6", raising=False)
    monkeypatch.delenv("SHOPMIND_EMAIL_PROMPT_V51", raising=False)
    monkeypatch.delenv(V9_ENV, raising=False)
    monkeypatch.delenv("SHOPMIND_EMAIL_CASES_FILE", raising=False)
    monkeypatch.delenv("SHOPMIND_EMAIL_POLICIES_DIR", raising=False)
    monkeypatch.delenv("SHOPMIND_EMAIL_EXACT_ENABLED", raising=False)
    monkeypatch.setenv("SHOPMIND_EMAIL_EMBEDDING_ENABLED", "false")
    monkeypatch.setenv("SHOPMIND_EMAIL_INTENT_V6_RETRIEVAL_ENABLED", "false")
    monkeypatch.setenv("SHOPMIND_ENV", "development")
    monkeypatch.setenv(
        "SHOPMIND_API_TOKENS",
        json.dumps(_token_config(triage_scopes, admin_scopes)),
    )
    import dotenv

    monkeypatch.setattr(dotenv, "load_dotenv", lambda *args, **kwargs: False)
    import api.main as api

    monkeypatch.setattr(api, "_skill_manager", None)
    monkeypatch.setattr(api.app, "state", SimpleNamespace(email_triage_only=False))
    return api


def _headers(token, **extra):
    return {"Authorization": f"Bearer {token}", **extra}


def _client(api):
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=api.app), base_url="http://test")


def _unused_model():
    create = AsyncMock(side_effect=AssertionError("model must not be called"))
    return SimpleNamespace(messages=SimpleNamespace(create=create)), create


def test_email_triage_identity_requires_non_empty_valid_scope_pairs(monkeypatch):
    from core import access

    monkeypatch.setenv("SHOPMIND_ENV", "development")
    monkeypatch.setenv("SHOPMIND_API_TOKENS", json.dumps(_token_config()))
    assert access.identity(f"Bearer {TRIAGE}")["role"] == "email_triage"

    for scopes in ((), ["6:6", "0:1"], ["6:6", "1:0"], ["6:6", 6], "6:6", None):
        monkeypatch.setenv("SHOPMIND_API_TOKENS", json.dumps(_token_config(triage_scopes=scopes)))
        with pytest.raises(ValueError):
            access.identity("")


@pytest.mark.asyncio
async def test_malformed_scope_is_rejected_before_model(monkeypatch):
    api = _configure_api(monkeypatch)
    client, create = _unused_model()
    monkeypatch.setattr(api, "_classify_client", client)
    monkeypatch.setattr(api, "_classify_model", "fake-model")
    async with _client(api) as http:
        readiness = await http.post(
            "/intent/readiness",
            json={"store_scope": 6, "request_id": str(uuid.uuid4())},
            headers=_headers(TRIAGE),
        )
        classify = await http.post(
            "/intent/classify",
            json={"text": "hello", "store_scope": 6},
            headers=_headers(TRIAGE),
        )
    assert readiness.status_code == 422
    assert classify.status_code == 422
    assert create.await_count == 0


@pytest.mark.asyncio
async def test_readiness_body_is_strict(monkeypatch):
    api = _configure_api(monkeypatch)
    request_id = str(uuid.uuid4())
    async with _client(api) as http:
        for body in (
            {"store_scope": SCOPE},
            {"request_id": request_id},
            {"store_scope": SCOPE, "request_id": request_id, "extra": 1},
            {"store_scope": SCOPE, "request_id": "not-a-uuid"},
        ):
            response = await http.post("/intent/readiness", json=body, headers=_headers(TRIAGE))
            assert response.status_code == 422


@pytest.mark.asyncio
async def test_email_triage_is_limited_to_four_post_routes_and_health_is_public(monkeypatch):
    api = _configure_api(monkeypatch)
    monkeypatch.setattr(api.app.state, "email_triage_only", True, raising=False)
    async with _client(api) as http:
        assert (await http.get("/health")).status_code == 200
        for method, path in (
            ("post", "/chat"),
            ("get", "/skills"),
            ("post", "/skills/reload"),
            ("get", "/intent/readiness"),
            ("get", "/intent/classify"),
            ("get", "/intent/reply_plan"),
            ("get", "/intent/reply_enhance"),
        ):
            response = await getattr(http, method)(path, headers=_headers(TRIAGE))
            assert response.status_code == 403


@pytest.mark.asyncio
async def test_email_triage_body_scope_is_strict_and_rejected_before_model(monkeypatch):
    api = _configure_api(monkeypatch)
    client, create = _unused_model()
    monkeypatch.setattr(api, "_classify_client", client)
    monkeypatch.setattr(api, "_classify_model", "fake-model")
    async with _client(api) as http:
        for path, body in (
            ("/intent/classify", {"text": "hello"}),
            ("/intent/classify", {"text": "hello", "store_scope": OTHER_SCOPE}),
            ("/intent/readiness", {"request_id": str(uuid.uuid4()), "store_scope": OTHER_SCOPE}),
        ):
            response = await http.post(path, json=body, headers=_headers(TRIAGE))
            assert response.status_code == 403
    assert create.await_count == 0


@pytest.mark.asyncio
async def test_readiness_requires_explicit_scope_for_admin_and_triage(monkeypatch):
    api = _configure_api(monkeypatch, admin_scopes=())
    client, create = _unused_model()
    monkeypatch.setattr(api, "_classify_client", client)
    monkeypatch.setattr(api, "_classify_model", "fake-model")
    body = {"store_scope": SCOPE, "request_id": str(uuid.uuid4())}
    async with _client(api) as http:
        assert (await http.post("/intent/readiness", json=body, headers=_headers(ADMIN))).status_code == 403
        assert (await http.post("/intent/readiness", json=body, headers=_headers(USER))).status_code == 403
        unauthorized = {"store_scope": OTHER_SCOPE, "request_id": str(uuid.uuid4())}
        assert (await http.post("/intent/readiness", json=unauthorized, headers=_headers(TRIAGE))).status_code == 403
    assert create.await_count == 0


@pytest.mark.asyncio
async def test_readiness_echoes_only_contract_fields_without_model_or_key(monkeypatch):
    api = _configure_api(monkeypatch)
    client, create = _unused_model()
    monkeypatch.setattr(api, "_classify_client", client)
    monkeypatch.setattr(api, "_classify_model", "default-model")
    request_id = str(uuid.uuid4())
    provider = {
        "protocol": "openai",
        "base_url": "https://provider.example/v1",
        "model": "custom-model",
    }
    body = {"store_scope": SCOPE, "request_id": request_id, "provider": provider}
    async with _client(api) as http:
        without_key = await http.post("/intent/readiness", json=body, headers=_headers(TRIAGE))
        with_key = await http.post(
            "/intent/readiness",
            json=body,
            headers=_headers(TRIAGE, **{"x-shopmind-provider-key": "super-secret-key"}),
        )
    for response in (without_key, with_key):
        assert response.status_code == 200
        assert response.json() == {
            "request_id": request_id,
            "store_scope": SCOPE,
            "model": "custom-model",
            "protocol": "openai",
            "classifier_version": "email-intent-v7",
        }
        assert "super-secret-key" not in response.text
        assert "provider.example" not in response.text
    assert create.await_count == 0


@pytest.mark.asyncio
async def test_email_triage_only_missing_default_model_returns_provider_not_configured(monkeypatch):
    api = _configure_api(monkeypatch)
    monkeypatch.setattr(api.app.state, "email_triage_only", True, raising=False)
    monkeypatch.setattr(api, "_classify_client", None)
    monkeypatch.setattr(api, "_classify_model", "")
    async with _client(api) as http:
        readiness = await http.post(
            "/intent/readiness",
            json={"store_scope": SCOPE, "request_id": str(uuid.uuid4())},
            headers=_headers(TRIAGE),
        )
        assert readiness.status_code == 422
        assert readiness.json()["code"] == "provider_not_configured"
        classify = await http.post(
            "/intent/classify",
            json={"text": "hello", "store_scope": SCOPE},
            headers=_headers(TRIAGE),
        )
        assert classify.status_code == 422
        assert classify.json()["code"] == "provider_not_configured"
        provider = {
            "protocol": "anthropic",
            "base_url": "https://provider.example",
            "model": "custom-model",
        }
        ready = await http.post(
            "/intent/readiness",
            json={"store_scope": SCOPE, "request_id": str(uuid.uuid4()), "provider": provider},
            headers=_headers(TRIAGE),
        )
        assert ready.status_code == 200


@pytest.mark.asyncio
async def test_not_ready_without_email_triage_only_still_returns_503(monkeypatch):
    api = _configure_api(monkeypatch)
    monkeypatch.setattr(api.app, "state", SimpleNamespace(email_triage_only=False))
    monkeypatch.setattr(api, "_classify_client", None)
    monkeypatch.setattr(api, "_classify_model", "")
    async with _client(api) as http:
        readiness = await http.post(
            "/intent/readiness",
            json={"store_scope": SCOPE, "request_id": str(uuid.uuid4())},
            headers=_headers(TRIAGE),
        )
        assert readiness.status_code == 503
        classify = await http.post(
            "/intent/classify",
            json={"text": "hello", "store_scope": SCOPE},
            headers=_headers(TRIAGE),
        )
        assert classify.status_code == 503


@pytest.mark.asyncio
async def test_readiness_v9_revision_and_failed_classify_trace_share_contract(monkeypatch):
    api = _configure_api(monkeypatch)
    monkeypatch.setenv(V9_ENV, SCOPE)
    create = AsyncMock(side_effect=TimeoutError())
    monkeypatch.setattr(api, "_classify_client", SimpleNamespace(messages=SimpleNamespace(create=create)))
    monkeypatch.setattr(api, "_classify_model", "fake-model")
    async with _client(api) as http:
        ready = await http.post(
            "/intent/readiness",
            json={"store_scope": SCOPE, "request_id": str(uuid.uuid4())},
            headers=_headers(ADMIN),
        )
        assert ready.status_code == 200
        ready_body = ready.json()
        assert ready_body["classifier_version"] == "email-intent-v9"
        assert ready_body["classifier_revision"] == "v9.1"

        request_id = str(uuid.uuid4())
        failed = await http.post(
            "/intent/classify",
            json={"text": "hello", "store_scope": SCOPE, "request_id": request_id},
            headers=_headers(ADMIN),
        )
        assert failed.status_code == 504
        trace = failed.json()["trace"]
        assert trace["request_id"] == request_id
        assert trace["classifier_version"] == "email-intent-v9"
        assert trace["classifier_revision"] == "v9.1"
        assert create.await_count == 1


@pytest.mark.asyncio
async def test_email_triage_reply_routes_require_store_scope_header(monkeypatch):
    api = _configure_api(monkeypatch)
    monkeypatch.setattr(api, "_classify_client", None)
    reply_plan_body = {
        "language": "en",
        "intents": ["refund_request"],
        "policy_intents": [],
        "case_intents": [],
        "order_status": "matched",
    }
    reply_enhance_body = {"language": "en", "intents": ["refund_request"], "query": "hello"}
    async with _client(api) as http:
        for path, body in (
            ("/intent/reply_plan", reply_plan_body),
            ("/intent/reply_enhance", reply_enhance_body),
        ):
            missing = await http.post(path, json=body, headers=_headers(TRIAGE))
            assert missing.status_code == 403
            wrong = await http.post(
                path,
                json=body,
                headers=_headers(TRIAGE, **{"X-ShopMind-Store-Scope": OTHER_SCOPE}),
            )
            assert wrong.status_code == 403
        allowed_plan = await http.post(
            "/intent/reply_plan",
            json=reply_plan_body,
            headers=_headers(TRIAGE, **{"X-ShopMind-Store-Scope": SCOPE}),
        )
        assert allowed_plan.status_code == 503
        allowed_enhance = await http.post(
            "/intent/reply_enhance",
            json=reply_enhance_body,
            headers=_headers(TRIAGE, **{"X-ShopMind-Store-Scope": SCOPE}),
        )
        assert allowed_enhance.status_code == 503


@pytest.mark.asyncio
async def test_email_triage_can_use_custom_provider_for_classify_and_reply_enhance(monkeypatch):
    api = _configure_api(monkeypatch)
    calls = []

    async def fake_classify(req, client, model, protocol, store_scope=None, *, inbox_knowledge=False):
        calls.append(("classify", model, protocol, store_scope))
        return {
            "primary_category": "returns_refund",
            "intents": ["refund_request"],
            "suggested_tier": "t1",
            "priority_level": "p1",
            "language": "en",
            "confidence": 0.9,
            "rationale": "ok",
        }

    async def fake_enhance(req, client, model):
        calls.append(("enhance", model))
        return {"retrieval": "none", "trace": {}}

    monkeypatch.setattr(api, "classify_email_with_trace", fake_classify)
    import core.email_reply_enhance as email_reply_enhance

    monkeypatch.setattr(email_reply_enhance, "enhance_reply", fake_enhance)
    provider = {
        "protocol": "openai",
        "base_url": "https://provider.example/v1",
        "model": "custom-model",
    }
    async with _client(api) as http:
        classified = await http.post(
            "/intent/classify",
            json={"text": "hello", "store_scope": SCOPE, "provider": provider},
            headers=_headers(TRIAGE, **{"x-shopmind-provider-key": "provider-key"}),
        )
        enhanced = await http.post(
            "/intent/reply_enhance",
            json={"language": "en", "intents": ["refund_request"], "query": "hello", "provider": provider},
            headers=_headers(
                TRIAGE,
                **{"X-ShopMind-Store-Scope": SCOPE, "x-shopmind-provider-key": "provider-key"},
            ),
        )
    assert classified.status_code == 200
    assert enhanced.status_code == 200
    assert calls == [
        ("classify", "custom-model", "openai", SCOPE),
        ("enhance", "custom-model"),
    ]


@pytest.mark.asyncio
async def test_admin_legacy_calls_without_scope_or_header_remain_compatible(monkeypatch):
    api = _configure_api(monkeypatch)
    monkeypatch.setattr(api, "_classify_client", None)
    reply_plan_body = {
        "language": "en",
        "intents": ["refund_request"],
        "policy_intents": [],
        "case_intents": [],
        "order_status": "matched",
    }
    reply_enhance_body = {"language": "en", "intents": ["refund_request"], "query": "hello"}
    async with _client(api) as http:
        classify = await http.post(
            "/intent/classify",
            json={"text": "hello"},
            headers=_headers(ADMIN),
        )
        assert classify.status_code == 503
        reply_plan = await http.post(
            "/intent/reply_plan",
            json=reply_plan_body,
            headers=_headers(ADMIN),
        )
        assert reply_plan.status_code == 503
        reply_enhance = await http.post(
            "/intent/reply_enhance",
            json=reply_enhance_body,
            headers=_headers(ADMIN),
        )
        assert reply_enhance.status_code == 503


@pytest.mark.asyncio
async def test_provider_key_belongs_to_classify_only(monkeypatch):
    api = _configure_api(monkeypatch)
    provider = {"protocol": "openai", "base_url": "https://provider.example/v1", "model": "custom-model"}
    async with _client(api) as http:
        response = await http.post(
            "/intent/classify",
            json={"text": "hello", "store_scope": SCOPE, "provider": provider},
            headers=_headers(TRIAGE),
        )
    assert response.status_code == 422
    assert response.json()["code"] == "provider_not_configured"
