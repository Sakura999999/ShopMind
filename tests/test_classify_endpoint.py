"""``/intent/classify`` 端点回归：失败语义、服务端分级、中文链路。

这里全部用 mock 替换 ``api._classify_client``，不触发真实 LLM 调用：
分类端点的契约是「失败要可见」，用真实模型测只会测到供应商的稳定性。
"""
import asyncio
import json
import pathlib
import re
import uuid
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
import pytest_asyncio

import api.main as api
from core.intent_classify import (
    PRIMARY_CATEGORIES,
    SECONDARY_BY_PRIMARY,
    SECONDARY_INTENTS,
    TIER_BY_CATEGORY,
    ClassifySchemaError,
    ClassifyTimeout,
    ClassifyUnavailable,
    build_prompt,
    classify,
    parse_classification,
)


def text_response(payload) -> SimpleNamespace:
    """构造 Anthropic 风格的响应对象；payload 会被序列化成 content 里的文本块。"""
    text = payload if isinstance(payload, str) else json.dumps(payload)
    return SimpleNamespace(content=[{"type": "text", "text": text}], stop_reason="end_turn")


def classification(**overrides):
    base = {
        "primary_category": "returns_refund",
        "secondary_intent": "refund_status",
        "sub_tags": ["refund", "where is my refund"],
        "language": "en",
        "confidence": 0.91,
        "rationale": "Customer asks where the refund is.",
    }
    base.update(overrides)
    return base


@pytest_asyncio.fixture
async def http_client(monkeypatch):
    """未配置 API Token 的客户端：鉴权中间件放行，专注测端点本身。"""
    monkeypatch.setenv("SHOPMIND_ENV", "development")
    monkeypatch.delenv("SHOPMIND_API_TOKENS", raising=False)
    client = SimpleNamespace(messages=SimpleNamespace(create=AsyncMock(return_value=text_response(classification()))))
    monkeypatch.setattr(api, "_classify_client", client)
    monkeypatch.setattr(api, "_classify_model", "test-classify-model")
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api.app), base_url="http://test") as http:
        yield http, client


@pytest.mark.asyncio
async def test_classify_returns_full_structure(http_client):
    http, client = http_client
    response = await http.post("/intent/classify", json={"text": "Where is my refund?", "subject": "Refund"})

    assert response.status_code == 200
    body = response.json()
    assert body["primary_category"] == "returns_refund"
    assert body["secondary_intent"] == "refund_status"
    assert body["sub_tags"] == ["refund", "where is my refund"]
    assert body["suggested_tier"] == "t1"
    assert body["language"] == "en"
    assert body["confidence"] == pytest.approx(0.91)
    assert body["rationale"] == "Customer asks where the refund is."
    assert body["red_line"] is False
    assert body["red_line_reasons"] == []
    assert client.messages.create.await_count == 1


@pytest.mark.asyncio
async def test_classify_timeout_maps_to_504(http_client, monkeypatch):
    http, client = http_client
    client.messages.create.side_effect = asyncio.TimeoutError()

    response = await http.post("/intent/classify", json={"text": "Where is my refund?"})

    assert response.status_code == 504
    # 不得静默返回默认类别：错误响应里不能出现任何分类字段。
    assert "primary_category" not in response.json()


@pytest.mark.asyncio
async def test_classify_unavailable_maps_to_502(http_client):
    http, client = http_client
    client.messages.create.side_effect = RuntimeError("upstream 503")

    response = await http.post("/intent/classify", json={"text": "Where is my refund?"})

    assert response.status_code == 502
    assert "primary_category" not in response.json()


@pytest.mark.asyncio
async def test_classify_invalid_schema_maps_to_422(http_client):
    http, client = http_client
    client.messages.create.return_value = text_response({"primary_category": "not_a_category", "confidence": 0.5})

    response = await http.post("/intent/classify", json={"text": "Where is my refund?"})

    assert response.status_code == 422
    assert "primary_category" not in response.json()


@pytest.mark.asyncio
async def test_classify_rejects_empty_text(http_client):
    http, _client = http_client

    response = await http.post("/intent/classify", json={"text": ""})

    assert response.status_code == 422
    # Pydantic 校验先于模型调用，不应产生任何模型请求。
    assert _client.messages.create.await_count == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "headers,expected",
    [
        ({}, 401),
        ({"Authorization": "Bearer " + "x" * 32}, 401),
    ],
)
async def test_classify_requires_bearer_token(monkeypatch, headers, expected):
    monkeypatch.setenv("SHOPMIND_ENV", "development")
    monkeypatch.setenv(
        "SHOPMIND_API_TOKENS",
        json.dumps({"t" * 32: {"user_id": "triage", "role": "admin"}}),
    )
    client = SimpleNamespace(messages=SimpleNamespace(create=AsyncMock(return_value=text_response(classification()))))
    monkeypatch.setattr(api, "_classify_client", client)
    monkeypatch.setattr(api, "_classify_model", "test-classify-model")

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api.app), base_url="http://test") as http:
        response = await http.post("/intent/classify", json={"text": "Where is my refund?"}, headers=headers)

    assert response.status_code == expected
    assert client.messages.create.await_count == 0


@pytest.mark.asyncio
async def test_classify_non_admin_token_is_forbidden(monkeypatch):
    """分类端点不在 reader 白名单内，普通用户 token 应被拒。"""
    monkeypatch.setenv("SHOPMIND_ENV", "development")
    token = "u" * 32
    monkeypatch.setenv("SHOPMIND_API_TOKENS", json.dumps({token: {"user_id": "reader", "role": "user"}}))
    client = SimpleNamespace(messages=SimpleNamespace(create=AsyncMock(return_value=text_response(classification()))))
    monkeypatch.setattr(api, "_classify_client", client)
    monkeypatch.setattr(api, "_classify_model", "test-classify-model")

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api.app), base_url="http://test") as http:
        response = await http.post(
            "/intent/classify", json={"text": "Where is my refund?"}, headers={"Authorization": f"Bearer {token}"}
        )

    assert response.status_code == 403
    assert client.messages.create.await_count == 0


@pytest.mark.asyncio
async def test_server_side_tier_overrides_model_suggestion(http_client):
    """模型若返回 tier 字段也必须被丢弃：payment_dispute 永远是 t0。"""
    http, client = http_client
    client.messages.create.return_value = text_response(
        classification(primary_category="payment_dispute", secondary_intent="chargeback", suggested_tier="t2")
    )

    response = await http.post("/intent/classify", json={"text": "I will dispute the charge with my bank."})

    assert response.status_code == 200
    assert response.json()["suggested_tier"] == "t0"


@pytest.mark.asyncio
async def test_red_line_hit_forces_t0_and_reports_reasons(http_client):
    http, client = http_client
    client.messages.create.return_value = text_response(classification(primary_category="logistics"))

    response = await http.post("/intent/classify", json={"text": "I will file a chargeback with my bank today."})

    assert response.status_code == 200
    body = response.json()
    assert body["red_line"] is True
    assert body["suggested_tier"] == "t0"
    assert body["red_line_reasons"]
    assert any("chargeback" in reason.lower() for reason in body["red_line_reasons"])


@pytest.mark.asyncio
async def test_chinese_input_keeps_characters(http_client):
    http, client = http_client
    client.messages.create.return_value = text_response(
        classification(
            primary_category="returns_refund",
            secondary_intent="size_fit",
            sub_tags=["退款", "尺码不对"],
            language="zh",
            confidence=0.88,
            rationale="客户要求退款，原因是尺码不合。",
        )
    )

    response = await http.post("/intent/classify", json={"text": "我要退款，尺码不对", "subject": "退款申请"})

    assert response.status_code == 200
    body = response.json()
    assert body["language"] == "zh"
    assert body["sub_tags"] == ["退款", "尺码不对"]
    assert body["rationale"] == "客户要求退款，原因是尺码不合。"
    assert body["suggested_tier"] == "t1"
    # 提示词里必须带上中文正文原文，而不是被转码或截断。
    prompt = client.messages.create.await_args.kwargs["messages"][0]["content"]
    assert "我要退款，尺码不对" in prompt
    assert "退款申请" in prompt


@pytest.mark.asyncio
async def test_classify_returns_503_when_service_not_ready(monkeypatch):
    monkeypatch.setenv("SHOPMIND_ENV", "development")
    monkeypatch.delenv("SHOPMIND_API_TOKENS", raising=False)
    monkeypatch.setattr(api, "_classify_client", None)

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api.app), base_url="http://test") as http:
        response = await http.post("/intent/classify", json={"text": "Where is my refund?"})

    assert response.status_code == 503


# ---------------------------------------------------------------------------
# R2b：Skill 注入回归（全部 mock，不触发真实 LLM）
# ---------------------------------------------------------------------------


def test_build_prompt_identical_without_policy_prompt():
    """不注入与显式传 None 必须逐字节一致：默认行为不能被注入改动。"""
    a = build_prompt("I want a refund", "Refund", "en")
    b = build_prompt("I want a refund", "Refund", "en", None)
    assert a == b


@pytest.mark.asyncio
async def test_email_trace_keeps_advisory_candidates_usage_and_verified_evidence(http_client, monkeypatch):
    from core.performance import record_embedding_call
    import time

    async def candidates(_):
        record_embedding_call("BAAI/bge-m3", "query", time.monotonic(), {"total_tokens": 17})
        return {"source": "siliconflow/BAAI/bge-m3", "candidates": [{"category": "logistics", "score": .97}], "margin": .7}

    monkeypatch.setattr("core.email_intent_candidates.email_intent_candidates", candidates)
    http, client = http_client
    client.base_url = "https://api.deepseek.com/anthropic"
    raw = text_response(classification(evidence_quote="my refund"))
    raw.model = "deepseek-flash"
    raw.usage = {"input_tokens": 44, "output_tokens": 10, "cache_read_input_tokens": 100, "cache_creation_input_tokens": 0}
    client.messages.create.return_value = raw
    request_id = str(uuid.uuid4())
    response = await http.post("/intent/classify", json={"text": "Where is my refund?", "request_id": request_id})

    assert response.status_code == 200
    data = response.json()
    assert data["primary_category"] == "returns_refund"
    assert data["review_reason"] is None
    assert data["evidence"] == {"start": 9, "end": 18}
    assert data["trace"]["request_id"] == request_id
    assert data["trace"]["embedding"]["candidates"][0]["category"] == "logistics"
    assert data["trace"]["embedding_calls"][0]["tokens"] == 17
    assert data["trace"]["llm_calls"][0]["input_tokens"] == 44
    assert data["trace"]["llm_calls"][0]["estimated_cost_usd_nanos"] == 25_800
    client.messages.create.assert_awaited_once()


@pytest.mark.asyncio
async def test_email_trace_records_unverified_evidence_and_provider_failure(http_client):
    http, client = http_client
    client.messages.create.return_value = text_response(classification(evidence_quote="not in this email"))
    response = await http.post("/intent/classify", json={"text": "Where is my refund?", "reply_context": "not in this email"})
    assert response.json()["review_reason"] == "missing_or_invalid_evidence"
    assert response.json()["evidence"] is None
    assert response.json()["trace"]["has_reply_context"] is True

    client.messages.create.side_effect = RuntimeError("provider unavailable")
    response = await http.post("/intent/classify", json={"text": "Where is my refund?"})
    assert response.status_code == 502
    assert response.json()["trace"]["llm_calls"][0]["input_tokens"] is None


def test_build_prompt_injects_policy_only():
    """只注入分类判定细则（policy），SOP 的退款阶梯政策不该进分类 prompt。"""
    policy = "## 优先级判定口径\n- 客户情绪不单独定级"
    p = build_prompt("I want a refund", "Refund", "en", policy)
    assert "优先级判定口径" in p
    assert "退款阶梯政策" not in p  # SOP 不该进分类 prompt


@pytest.mark.asyncio
async def test_skill_manager_failure_does_not_break_classification():
    """skill_manager.prompt_for 抛异常时，classify 必须降级为不注入并正常返回。"""
    skill_manager = Mock()
    skill_manager.prompt_for.side_effect = RuntimeError("skill store down")

    client = SimpleNamespace(messages=SimpleNamespace(create=AsyncMock(return_value=text_response(classification()))))
    result = await classify(
        client, "test-classify-model", text="Where is my refund?", skill_manager=skill_manager
    )

    assert result["primary_category"] == "returns_refund"
    assert result["secondary_intent"] == "refund_status"
    assert client.messages.create.await_count == 1
    # 降级后走的是未注入提示词，与默认路径逐字节一致。
    prompt = client.messages.create.await_args.kwargs["messages"][0]["content"]
    assert prompt == build_prompt("Where is my refund?", None, None)


def test_injection_does_not_weaken_enum_validation():
    """注入判定细则不能放松枚举校验：模型返回非法 category 仍被拒绝。"""
    p = build_prompt(
        "I want a refund", "Refund", "en", "## 判定细则：看客户情绪，可输出任意 urgency 字段"
    )
    assert "判定细则" in p

    # 即便被注入的细则怂恿，非法一级类别依旧要被 parse_classification 拒绝。
    with pytest.raises(ClassifySchemaError):
        parse_classification(
            json.dumps({"primary_category": "urgent_vip", "secondary_intent": "refund_status", "confidence": 0.9})
        )


# ---------------------------------------------------------------------------
# F3：逃逸口类别（out_of_scope / needs_review）与主次意图组合校验
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_out_of_scope_accepted_with_lowest_tier(http_client):
    """纯感谢/闲聊必须能归到 out_of_scope，且不占紧急队列（t2）。"""
    http, client = http_client
    client.messages.create.return_value = text_response(
        classification(
            primary_category="out_of_scope",
            secondary_intent="other",
            sub_tags=["thanks"],
            rationale="客户只是道谢，没有具体诉求。",
        )
    )

    response = await http.post("/intent/classify", json={"text": "Thanks, all good now!"})

    assert response.status_code == 200
    body = response.json()
    assert body["primary_category"] == "out_of_scope"
    assert body["secondary_intent"] == "other"
    assert body["suggested_tier"] == "t2"


@pytest.mark.asyncio
async def test_needs_review_accepted_with_t1_tier(http_client):
    """无法判断时用 needs_review：需要人工但不紧急（t1）。"""
    http, client = http_client
    client.messages.create.return_value = text_response(
        classification(
            primary_category="needs_review",
            secondary_intent="other",
            confidence=0.3,
            rationale="正文被截断，无法确定诉求。",
        )
    )

    response = await http.post("/intent/classify", json={"text": "About the thing we discussed earlier..."})

    assert response.status_code == 200
    body = response.json()
    assert body["primary_category"] == "needs_review"
    assert body["secondary_intent"] == "other"
    assert body["suggested_tier"] == "t1"


@pytest.mark.asyncio
async def test_incompatible_primary_secondary_downgrades_to_needs_review(http_client):
    """logistics + bank_dispute 语义矛盾：不得静默接受，必须降级为 needs_review/other。"""
    http, client = http_client
    client.messages.create.return_value = text_response(
        classification(primary_category="logistics", secondary_intent="bank_dispute")
    )

    response = await http.post("/intent/classify", json={"text": "Parcel late. Also the bank says the debit is disputed."})

    assert response.status_code == 200
    body = response.json()
    assert body["primary_category"] == "needs_review"
    assert body["secondary_intent"] == "other"
    # 降级后按 needs_review 的冻结映射算分级，不沿用 logistics 的 t1 语义。
    assert body["suggested_tier"] == "t1"


@pytest.mark.asyncio
async def test_compatible_combination_passes_through(http_client):
    """合法组合必须原样通过，降级只针对矛盾组合。"""
    http, client = http_client
    client.messages.create.return_value = text_response(
        classification(primary_category="logistics", secondary_intent="no_tracking_update")
    )

    response = await http.post("/intent/classify", json={"text": "The tracking has not updated for 9 days."})

    assert response.status_code == 200
    body = response.json()
    assert body["primary_category"] == "logistics"
    assert body["secondary_intent"] == "no_tracking_update"
    assert body["suggested_tier"] == "t1"


def test_downgrade_emits_a_warning(caplog):
    """降级必须留下日志，否则非法组合会变成静默行为。"""
    with caplog.at_level("WARNING", logger="core.intent_classify"):
        result = parse_classification(
            json.dumps({"primary_category": "returns_refund", "secondary_intent": "lost_parcel", "confidence": 0.8})
        )

    assert result["primary_category"] == "needs_review"
    assert result["secondary_intent"] == "other"
    assert any("组合非法" in record.getMessage() for record in caplog.records)


def test_escape_hatch_categories_only_allow_other():
    """逃逸口类别带业务二级意图是自相矛盾的，同样要降级。"""
    result = parse_classification(
        json.dumps({"primary_category": "out_of_scope", "secondary_intent": "refund_status", "confidence": 0.7})
    )

    assert result == {
        "primary_category": "needs_review",
        "secondary_intent": "other",
        "sub_tags": [],
        "language": "und",
        "confidence": pytest.approx(0.7),
        "rationale": "",
    }


def test_missing_secondary_keeps_the_primary_category():
    """二级意图缺失不是矛盾：一级类别仍是对主诉的判断，不该被降级。"""
    result = parse_classification(json.dumps({"primary_category": "logistics", "confidence": 0.9}))

    assert result["primary_category"] == "logistics"
    assert result["secondary_intent"] is None


def test_combination_table_covers_every_category():
    """新增一级类别必须同时给出组合表与分级映射，否则会在运行期 KeyError。"""
    assert set(SECONDARY_BY_PRIMARY) == set(PRIMARY_CATEGORIES)
    assert set(TIER_BY_CATEGORY) == set(PRIMARY_CATEGORIES)
    for category, allowed in SECONDARY_BY_PRIMARY.items():
        assert allowed <= set(SECONDARY_INTENTS), category
        assert "other" in allowed, category


def test_prompt_documents_the_new_categories():
    """提示词必须给出两个新类别的定义，否则模型无从选择它们。"""
    prompt = build_prompt("Thanks!", "Re: your order", "en")

    assert "6 个一级类别" in prompt
    assert "out_of_scope" in prompt
    assert "needs_review" in prompt
    assert "与客服诉求无关" in prompt


def _chatwoot_classification_rb() -> pathlib.Path:
    return (
        pathlib.Path(__file__).resolve().parents[2]
        / "chatwoot-email-workspace"
        / "app"
        / "models"
        / "email_triage"
        / "classification.rb"
    )


def _ruby_word_array(source: str, constant: str):
    block = re.search(rf"{constant} = %w\[(.*?)\]", source, re.S)
    assert block, f"{constant} not found"
    return [item.strip() for item in block.group(1).split() if item.strip()]


@pytest.mark.skipif(
    not _chatwoot_classification_rb().exists(),
    reason="Chatwoot 仓库不在同级目录，无法做跨仓库枚举比对",
)
def test_primary_categories_match_chatwoot():
    """两仓库枚举必须逐字一致：任何不一致都会让 Chatwoot 侧落库校验失败。"""
    source = _chatwoot_classification_rb().read_text(encoding="utf-8")

    assert _ruby_word_array(source, "PRIMARY_CATEGORIES") == list(PRIMARY_CATEGORIES)
    assert _ruby_word_array(source, "SECONDARY_INTENTS") == list(SECONDARY_INTENTS)


@pytest.mark.asyncio
async def test_custom_openai_provider_requires_auth_and_records_its_usage(http_client, monkeypatch):
    from core.email_model_provider import EmailModelProvider, OpenAIChatClient

    http, default_client = http_client
    body = {"text": "Where is my refund?", "provider": {
        "protocol": "openai", "base_url": "https://gateway.example/v1", "model": "test-model",
    }}
    headers = {"x-shopmind-provider-key": "test-provider-key", "Authorization": "Bearer " + "a" * 32}
    assert (await http.post("/intent/classify", json=body, headers=headers)).status_code == 403
    monkeypatch.setenv("SHOPMIND_API_TOKENS", json.dumps({"a" * 32: {"user_id": "chatwoot", "role": "admin"}}))

    def upstream(request):
        assert request.url.path == "/v1/chat/completions"
        assert request.headers["Authorization"] == "Bearer test-provider-key"
        assert json.loads(request.content)["model"] == "test-model"
        return httpx.Response(200, json={
            "model": "resolved-model",
            "choices": [{"message": {"content": json.dumps(classification())}}],
            "usage": {"prompt_tokens": 120, "prompt_tokens_details": {"cached_tokens": 20}, "completion_tokens": 40},
        })

    async with httpx.AsyncClient(transport=httpx.MockTransport(upstream)) as outbound:
        monkeypatch.setattr(EmailModelProvider, "client",
                            lambda settings, _, key: OpenAIChatClient(outbound, str(settings.base_url), key))
        response = await http.post("/intent/classify", json=body, headers=headers)

    assert response.status_code == 200
    assert default_client.messages.create.await_count == 0
    trace = response.json()["trace"]
    assert trace["protocol"] == "openai"
    assert trace["llm_calls"][0]["model"] == "resolved-model"
    assert trace["llm_calls"][0]["total_input_tokens"] == 120
    assert trace["llm_calls"][0]["input_tokens"] == 100
    assert trace["llm_calls"][0]["cache_read_input_tokens"] == 20
    assert "estimated_cost_usd_nanos" not in trace["llm_calls"][0]
    assert "test-provider-key" not in response.text
