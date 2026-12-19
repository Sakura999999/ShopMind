"""``/intent/classify`` 端点回归：失败语义、服务端分级、中文链路。

这里全部用 mock 替换 ``api._classify_client``，不触发真实 LLM 调用：
分类端点的契约是「失败要可见」，用真实模型测只会测到供应商的稳定性。
"""
import asyncio
import json
import os
import pathlib
import re
import uuid
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
import pytest_asyncio

import api.main as api
import core.intent_classify as intent_classify
from core.intent_classify import (
    HIGH_RISK_INTENTS,
    P1_INTENTS,
    PRIMARY_CATEGORIES,
    SECONDARY_BY_PRIMARY,
    SECONDARY_INTENTS,
    TIER_BY_CATEGORY,
    ClassifySchemaError,
    build_prompt,
    classify,
    classifier_version,
    parse_classification,
    resolve_priority,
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
async def test_out_of_scope_with_legacy_high_risk_secondary_downgrades_to_needs_review(http_client):
    """out_of_scope/other 与旧字段高危意图冲突时必须升级人工并保留 P0 红线。"""
    http, client = http_client
    client.messages.create.return_value = text_response(
        classification(
            primary_category="out_of_scope",
            intents=["other"],
            secondary_intent="duplicate_charge",
            sub_tags=["charged twice"],
            confidence=0.75,
        )
    )

    response = await http.post("/intent/classify", json={"text": "Please see the note below."})

    assert response.status_code == 200
    body = response.json()
    assert body["primary_category"] == "needs_review"
    assert body["intents"] == ["other"]
    assert body["secondary_intent"] == "other"
    assert body["red_line"] is True
    assert "intent:duplicate_charge" in body["red_line_reasons"]
    assert body["suggested_tier"] == "t0"
    assert body["priority_level"] == "p0"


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
    # 组合虽降级为 needs_review，但 bank_dispute 属于高风险意图，风险证据与 P0/t0 必须保留。
    assert body["red_line"] is True
    assert "intent:bank_dispute" in body["red_line_reasons"]
    assert body["suggested_tier"] == "t0"
    assert body["priority_level"] == "p0"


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
        "intents": ["other"],
        "secondary_intent": "other",
        "sub_tags": [],
        "language": "und",
        "confidence": pytest.approx(0.7),
        "rationale": "",
    }


def test_empty_intents_for_business_category_downgrades_to_needs_review():
    """业务类别缺少任何二级意图时必须降级为 needs_review/other。"""
    result = parse_classification(json.dumps({"primary_category": "logistics", "confidence": 0.9}))

    assert result["primary_category"] == "needs_review"
    assert result["intents"] == ["other"]
    assert result["secondary_intent"] == "other"


def test_combination_table_covers_every_category():
    """新增一级类别必须同时给出组合表与分级映射，否则会在运行期 KeyError。"""
    assert set(SECONDARY_BY_PRIMARY) == set(PRIMARY_CATEGORIES)
    assert set(TIER_BY_CATEGORY) == set(PRIMARY_CATEGORIES)
    for category, allowed in SECONDARY_BY_PRIMARY.items():
        assert allowed <= set(SECONDARY_INTENTS), category
        assert "other" in allowed, category


def test_prompt_documents_escape_hatch_categories():
    prompt = build_prompt("Thanks!", "Re: your order", "en")

    assert "out_of_scope" in prompt
    assert "needs_review" in prompt
    assert "与客服诉求无关" in prompt


def test_secondary_intent_mappings_and_priorities():
    expected_version = (
        "email-intent-v5.1"
        if os.getenv("SHOPMIND_EMAIL_PROMPT_V51", "").strip().lower() == "true"
        else "email-intent-v5"
    )
    assert intent_classify.CLASSIFIER_VERSION == expected_version
    assert len(SECONDARY_INTENTS) == len(set(SECONDARY_INTENTS))

    mapped = {
        "payment_dispute": {"duplicate_charge"},
        "returns_refund": {"return_instructions", "return_shipping_fee", "refund_request"},
        "logistics": {"tracking_request", "delivery_estimate", "shipping_coverage", "missing_item"},
        "complaint_experience": {"unresolved_issue"},
    }
    for category, codes in mapped.items():
        assert codes <= SECONDARY_BY_PRIMARY[category]

    assert "duplicate_charge" in HIGH_RISK_INTENTS
    assert resolve_priority(["payment_dispute"], ["duplicate_charge"], False) == "p0"
    for category, codes in mapped.items():
        for code in codes - {"duplicate_charge", "unresolved_issue"}:
            assert code in P1_INTENTS
            assert resolve_priority([category], [code], False) == "p1"
    assert "unresolved_issue" not in P1_INTENTS
    assert resolve_priority(["complaint_experience"], ["unresolved_issue"], False) == "p2"


def test_prompt_groups_secondary_intents_by_category_deterministically():
    prompt = build_prompt("I need help with my order", "Order", "en")

    assert prompt == build_prompt("I need help with my order", "Order", "en")
    for category in PRIMARY_CATEGORIES:
        line = next(
            (line for line in prompt.splitlines() if line.startswith(f"  {category}: ")),
            None,
        )
        assert line is not None
        expected = [code for code in SECONDARY_INTENTS if code in SECONDARY_BY_PRIMARY[category]]
        assert [code.strip() for code in line.split(": ", 1)[1].split(",")] == expected


def test_prompt_documents_boundaries_cross_category_example_and_negation(monkeypatch):
    monkeypatch.setattr(intent_classify, "CLASSIFIER_VERSION", "email-intent-v5")
    prompt = build_prompt("I don't want a refund, I just want an exchange", "Exchange", "en")

    assert "易混二级意图边界" in prompt
    for code in (
        "duplicate_charge", "return_instructions", "return_shipping_fee", "refund_request",
        "tracking_request", "delivery_estimate", "shipping_coverage", "missing_item", "unresolved_issue",
    ):
        assert code in prompt
    assert "物流延误又被重复扣款" in prompt
    assert "delay" in prompt
    assert "P0" in prompt
    assert "归 payment_dispute" in prompt
    assert '"delay", "duplicate_charge"' in prompt
    assert "归 logistics" not in prompt
    assert "否定" in prompt
    assert "I don't want a refund, I just want an exchange" in prompt
    assert "我不要退款，我要换货" in prompt
    assert "支付争议无更细匹配时优先 dispute" not in prompt
    assert "按原因与具体诉求选择" not in prompt
    assert "固有质量缺陷" not in prompt
    assert "报销单据" not in prompt


def test_prompt_documents_invoice_return_payment_and_defect_boundaries(monkeypatch):
    monkeypatch.setattr(intent_classify, "CLASSIFIER_VERSION", "email-intent-v5")
    default_prompt = build_prompt("I need an invoice", "Invoice", "en")
    assert (
        "- duplicate_charge 是同一订单重复扣款；unauthorized_transaction 是未授权交易；"
        "chargeback/dispute/bank_dispute 是正式拒付或银行争议。"
    ) in default_prompt
    assert "支付争议无更细匹配时优先 dispute" not in default_prompt
    assert "发票" not in default_prompt
    assert "报销单据" not in default_prompt
    assert "不得归 out_of_scope" not in default_prompt
    assert "按原因与具体诉求选择" not in default_prompt
    assert "枚举外编码" not in default_prompt
    assert "固有质量缺陷" not in default_prompt
    assert "外力造成的破损" not in default_prompt

    monkeypatch.setattr(intent_classify, "CLASSIFIER_VERSION", "email-intent-v5.1")
    prompt = build_prompt("I need an invoice", "Invoice", "en")

    assert "发票" in prompt and "报销单据" in prompt
    assert "不得归 out_of_scope" in prompt
    assert "按原因与具体诉求选择" in prompt
    assert "return_instructions" in prompt
    assert "枚举外编码" in prompt
    assert "无更细匹配时优先 dispute" in prompt
    assert "固有质量缺陷" in prompt
    assert "外力造成的破损" in prompt


def test_classifier_version_switches_with_prompt_env(monkeypatch):
    monkeypatch.setattr(intent_classify, "CLASSIFIER_VERSION", "email-intent-v5")
    assert intent_classify.CLASSIFIER_VERSION == "email-intent-v5"
    assert classifier_version() == "email-intent-v5"

    monkeypatch.setattr(intent_classify, "CLASSIFIER_VERSION", "email-intent-v5.1")
    assert classifier_version() == "email-intent-v5.1"
    assert intent_classify.CLASSIFIER_VERSION == "email-intent-v5.1"


def test_invoice_request_maps_to_returns_refund_other_and_rejects_unknown_return_code():
    assert "return_request" not in SECONDARY_INTENTS
    result = parse_classification(
        json.dumps({"primary_category": "returns_refund", "intents": ["other"], "confidence": 0.85})
    )
    assert result["primary_category"] == "returns_refund"
    assert result["intents"] == ["other"]
    assert result["secondary_intent"] == "other"
    with pytest.raises(ClassifySchemaError):
        parse_classification(
            json.dumps({"primary_category": "returns_refund", "intents": ["return_request"], "confidence": 0.8})
        )


def test_classify_skill_policy_allows_cross_category_intents():
    """注入的业务细则必须允许跨类多意图，且与 prompt 示例一致。"""
    skill = (
        pathlib.Path(__file__).resolve().parents[1]
        / "skills"
        / "email_triage_classify"
        / "SKILL.md"
    ).read_text(encoding="utf-8")

    assert "不要跨类组合" not in skill
    assert "至少一项（非 other）属于 primary_category" in skill
    assert "primary_category=payment_dispute" in skill
    assert '["delay", "duplicate_charge"]' in skill


def test_multi_intent_accepts_compatible_intents_and_keeps_first_for_legacy():
    text = "How do I return this? Also, who pays the return shipping?"
    quote = "do I return this"
    result = parse_classification(
        json.dumps(
            {
                "primary_category": "returns_refund",
                "intents": ["return_instructions", "return_shipping_fee"],
                "secondary_intent": "return_shipping_fee",
                "confidence": 0.88,
                "evidence_quote": quote,
            }
        ),
        text,
    )

    assert result["primary_category"] == "returns_refund"
    assert result["intents"] == ["return_instructions", "return_shipping_fee"]
    assert result["secondary_intent"] == "return_instructions"
    start = text.find(quote)
    assert result["evidence"] == {"start": start, "end": start + len(quote)}
    assert result["review_reason"] == "missing_or_invalid_evidence"


def test_multi_intent_cross_category_preserves_all_and_risk():
    result = parse_classification(
        json.dumps(
            {
                "primary_category": "returns_refund",
                "intents": ["refund_status", "bank_dispute"],
                "secondary_intent": "bank_dispute",
                "confidence": 0.8,
            }
        )
    )

    assert result["primary_category"] == "returns_refund"
    assert result["intents"] == ["refund_status", "bank_dispute"]
    assert result["secondary_intent"] == "refund_status"
    assert result["red_line_reasons"] == ["intent:bank_dispute"]


def test_secondary_intent_skips_cross_category_and_other_to_first_matching_primary():
    result = parse_classification(
        json.dumps(
            {
                "primary_category": "logistics",
                "intents": ["duplicate_charge", "other", "delay"],
                "secondary_intent": "duplicate_charge",
                "confidence": 0.8,
            }
        )
    )

    assert result["primary_category"] == "logistics"
    assert result["intents"] == ["duplicate_charge", "other", "delay"]
    assert result["secondary_intent"] == "delay"


def test_multi_intent_without_matching_primary_downgrades_without_red_line():
    result = parse_classification(
        json.dumps(
            {
                "primary_category": "logistics",
                "intents": ["refund_request", "return_instructions"],
                "secondary_intent": "refund_request",
                "confidence": 0.8,
            }
        )
    )

    assert result["primary_category"] == "needs_review"
    assert result["intents"] == ["other"]
    assert result["secondary_intent"] == "other"
    assert "red_line_reasons" not in result


@pytest.mark.asyncio
async def test_duplicate_charge_accepted_as_payment_dispute_p0(http_client):
    http, client = http_client
    client.messages.create.return_value = text_response(
        classification(
            primary_category="payment_dispute",
            intents=["duplicate_charge"],
            secondary_intent="duplicate_charge",
        )
    )

    response = await http.post("/intent/classify", json={"text": "You charged my card twice for the same order."})

    assert response.status_code == 200
    body = response.json()
    assert body["primary_category"] == "payment_dispute"
    assert body["intents"] == ["duplicate_charge"]
    assert body["secondary_intent"] == "duplicate_charge"
    assert body["suggested_tier"] == "t0"
    assert body["priority_level"] == "p0"


@pytest.mark.asyncio
async def test_logistics_delay_and_duplicate_charge_preserves_both_and_is_p0(http_client):
    http, client = http_client
    client.messages.create.return_value = text_response(
        classification(
            primary_category="logistics",
            intents=["delay", "duplicate_charge"],
            secondary_intent="delay",
        )
    )

    response = await http.post("/intent/classify", json={"text": "物流延误又被重复扣款"})

    assert response.status_code == 200
    body = response.json()
    assert body["primary_category"] == "logistics"
    assert body["intents"] == ["delay", "duplicate_charge"]
    assert body["secondary_intent"] == "delay"
    assert body["red_line"] is True
    assert "intent:duplicate_charge" in body["red_line_reasons"]
    assert body["suggested_tier"] == "t0"
    assert body["priority_level"] == "p0"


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


# ---------------------------------------------------------------------------
# 集成回归：Skill 启动、store_scope 信任边界、路由直达与旁路容错
# ---------------------------------------------------------------------------


def _install_email_modules(monkeypatch, route_email, plan_email_experts):
    import sys
    import types

    router = types.ModuleType("core.email_case_router")
    router.route_email = route_email
    experts = types.ModuleType("core.email_experts")
    experts.plan_email_experts = plan_email_experts
    monkeypatch.setitem(sys.modules, "core.email_case_router", router)
    monkeypatch.setitem(sys.modules, "core.email_experts", experts)


@pytest.mark.asyncio
async def test_email_triage_lifespan_initializes_skill_manager(monkeypatch, tmp_path):
    monkeypatch.setenv("SHOPMIND_ENV", "development")
    monkeypatch.setenv("SHOPMIND_API_TOKENS", json.dumps({"s" * 32: {"user_id": "chatwoot", "role": "admin"}}))
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setenv("SHOPMIND_SKILLS_DIR", str(tmp_path))
    monkeypatch.setattr(api, "_skill_manager", None)

    async with api.lifespan(api.app):
        assert api._skill_manager is not None
        assert api._skill_manager.root_dir == tmp_path.resolve()


def test_classify_skill_skips_keywords_without_changing_chat():
    from core.skill_loader import Skill

    classify_skill = Skill(
        name="triage", description="", content="分类规则", path="triage", keywords=["退款"], agents=["classify"]
    )
    chat_skill = Skill(
        name="general", description="", content="通用规则", path="general", keywords=["退款"], agents=["general"]
    )

    assert classify_skill.matches("hello without any keyword", "classify") is True
    assert classify_skill.matches("hello without any keyword", "general") is False
    assert classify_skill.matches("我要退款", "general") is False
    assert chat_skill.matches("我要退款", "general") is True
    assert chat_skill.matches("hello without any keyword", "classify") is False


def test_skill_logs_do_not_contain_message_body(caplog, tmp_path):
    from core.skill_loader import Skill, SkillManager

    manager = SkillManager(str(tmp_path))
    manager._skills = [
        Skill(name="triage", description="", content="分类规则", path="triage", keywords=["refund"], agents=["classify"])
    ]
    body = "PRIVATE EMAIL BODY 987654"

    with caplog.at_level("DEBUG", logger="core.skill_loader"):
        assert "分类规则" in manager.prompt_for(body, "classify")
        assert manager.prompt_for(body, "general") == ""

    assert body not in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("scope", ["0:1", "1:0", "1/2", " 1:2", "1:2:3", "a:b", "1:", ":1"])
async def test_classify_rejects_invalid_store_scope(http_client, scope):
    http, client = http_client

    response = await http.post("/intent/classify", json={"text": "Where is my refund?", "store_scope": scope})

    assert response.status_code == 422
    assert client.messages.create.await_count == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "account",
    [
        {"user_id": "ops", "role": "admin"},
        {"user_id": "ops", "role": "admin", "email_store_scopes": []},
        {"user_id": "ops", "role": "admin", "email_store_scopes": ["56:78"]},
        {"user_id": "ops", "role": "admin", "email_store_scopes": "12:34"},
    ],
)
async def test_unauthorized_store_scope_falls_back_to_normal_classification(
    http_client, monkeypatch, account
):
    http, client = http_client
    seen = []

    def route_email(text, subject, reply_context, store_scope):
        seen.append(store_scope)
        return None, {"matched": False, "reason": "not_exact"}

    _install_email_modules(monkeypatch, route_email, lambda _result: {})
    token = "b" * 32
    monkeypatch.setenv("SHOPMIND_API_TOKENS", json.dumps({token: account}))

    response = await http.post(
        "/intent/classify",
        json={"text": "Where is my refund?", "store_scope": "12:34"},
        headers={"Authorization": "Bearer " + token},
    )

    assert response.status_code == 200
    assert seen == [None]
    assert client.messages.create.await_count == 1


@pytest.mark.asyncio
async def test_store_scope_without_account_falls_back_to_normal_classification(http_client, monkeypatch):
    http, client = http_client
    seen = []

    def route_email(text, subject, reply_context, store_scope):
        seen.append(store_scope)
        return None, {"matched": False, "reason": "not_exact"}

    _install_email_modules(monkeypatch, route_email, lambda _result: {})

    response = await http.post(
        "/intent/classify",
        json={"text": "Where is my refund?", "store_scope": "12:34"},
    )

    assert response.status_code == 200
    assert seen == [None]
    assert client.messages.create.await_count == 1


@pytest.mark.asyncio
async def test_admin_with_configured_email_store_scope_passes_scope_to_router(http_client, monkeypatch):
    http, client = http_client
    seen = {}

    def route_email(text, subject, reply_context, store_scope):
        seen["route"] = (text, subject, reply_context, store_scope)
        return None, {"matched": False, "reason": "not_exact"}

    _install_email_modules(monkeypatch, route_email, lambda _result: {})
    token = "d" * 32
    monkeypatch.setenv(
        "SHOPMIND_API_TOKENS",
        json.dumps({
            token: {
                "user_id": "legacy-ops",
                "role": "admin",
                "email_store_scopes": ["12:34", "56:78"],
            }
        }),
    )

    response = await http.post(
        "/intent/classify",
        json={"text": " Where is my refund? ", "subject": "Refund", "store_scope": "12:34"},
        headers={"Authorization": "Bearer " + token},
    )

    assert response.status_code == 200
    assert seen["route"] == (" Where is my refund? ", "Refund", None, "12:34")
    assert client.messages.create.await_count == 1


@pytest.mark.asyncio
async def test_approved_exact_route_skips_embedding_and_llm(http_client, monkeypatch):
    http, client = http_client
    calls = {}
    plan_calls = []

    def route_email(text, subject, reply_context, store_scope):
        calls["route"] = (text, subject, reply_context, store_scope)
        approved = {
            "primary_category": "out_of_scope",
            "intents": ["other"],
            "secondary_intent": "other",
            "sub_tags": ["thanks"],
            "suggested_tier": "t2",
            "priority_level": "p3",
            "language": "en",
            "confidence": 1.0,
            "rationale": "approved pure thanks",
            "red_line": False,
            "red_line_reasons": [],
            "intent_evidence": {"other": {"start": 0, "end": 9, "quote": "Thank you"}},
        }
        return approved, {"matched": True, "rule": "thanks"}

    def plan_email_experts(result):
        plan_calls.append(result)
        return {"experts": ["general"], "requires_human": False}

    async def candidates(_):
        raise AssertionError("approved_exact must skip embedding")

    _install_email_modules(monkeypatch, route_email, plan_email_experts)
    monkeypatch.setattr("core.email_intent_candidates.email_intent_candidates", candidates)
    monkeypatch.setenv(
        "SHOPMIND_API_TOKENS",
        json.dumps({
            "c" * 32: {
                "user_id": "ops",
                "role": "admin",
                "email_store_scopes": ["12:34"],
            }
        }),
    )

    response = await http.post(
        "/intent/classify",
        json={"text": "Thank you!", "subject": "Re: order", "store_scope": "12:34"},
        headers={"Authorization": "Bearer " + "c" * 32},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["primary_category"] == "out_of_scope"
    assert body["suggested_tier"] == "t2"
    assert body["priority_level"] == "p3"
    assert body["model"] is None
    trace = body["trace"]
    assert trace["route"] == "approved_exact"
    assert trace["case_route"] == {"matched": True, "rule": "thanks"}
    assert trace["intent_evidence"] == {"other": {"start": 0, "end": 9}}
    assert "Thank you" not in json.dumps(trace["intent_evidence"])
    assert trace["expert_plan"] == {"experts": ["general"], "requires_human": False}
    assert trace["model"] is None
    assert trace["llm_calls"] == []
    assert "estimated_cost_usd_nanos" not in response.text
    assert "price_version" not in response.text
    assert calls["route"] == ("Thank you!", "Re: order", None, "12:34")
    assert plan_calls[0]["primary_category"] == "out_of_scope"
    assert client.messages.create.await_count == 0


@pytest.mark.asyncio
async def test_llm_route_records_router_trace_and_expert_plan(http_client, monkeypatch):
    http, client = http_client
    seen = {}
    plan_seen = []

    def route_email(text, subject, reply_context, store_scope):
        seen["route"] = (text, subject, reply_context, store_scope)
        return None, {"matched": False, "reason": "not_exact"}

    def plan_email_experts(result):
        plan_seen.append(result)
        return {"experts": ["billing"], "requires_human": False}

    async def candidates(text):
        seen["embedding"] = text
        return {"source": "local", "candidates": [], "margin": 0.0}

    _install_email_modules(monkeypatch, route_email, plan_email_experts)
    monkeypatch.setattr("core.email_intent_candidates.email_intent_candidates", candidates)

    response = await http.post(
        "/intent/classify", json={"text": " Where is my refund? ", "subject": "Refund"}
    )

    assert response.status_code == 200
    body = response.json()
    trace = body["trace"]
    assert trace["route"] == "llm"
    assert trace["case_route"] == {"matched": False, "reason": "not_exact"}
    assert trace["embedding"]["source"] == "local"
    assert trace["intent_evidence"] == {}
    assert trace["expert_plan"] == {"experts": ["billing"], "requires_human": False}
    assert seen["route"] == (" Where is my refund? ", "Refund", None, None)
    assert seen["embedding"] == "Where is my refund?"
    assert plan_seen[0]["primary_category"] == "returns_refund"
    assert client.messages.create.await_count == 1


@pytest.mark.asyncio
async def test_llm_trace_intent_evidence_keeps_only_offsets(http_client, monkeypatch):
    http, _client = http_client
    plan_seen = []

    def route_email(*_args):
        return None, {"matched": False}

    def plan_email_experts(result):
        plan_seen.append(result)
        return {"experts": ["general"]}

    async def fake_classify(*_args, **_kwargs):
        return {
            "primary_category": "returns_refund",
            "intents": ["refund_status"],
            "secondary_intent": "refund_status",
            "sub_tags": [],
            "suggested_tier": "t1",
            "priority_level": "p1",
            "language": "en",
            "confidence": 0.9,
            "rationale": "refund question",
            "red_line": False,
            "red_line_reasons": [],
            "intent_evidence": {
                "refund_status": {"start": 3, "end": 9, "quote": "private email text"},
                "invalid_without_offsets": {"quote": "private email text"},
            },
        }

    async def candidates(_):
        return {"source": "local", "candidates": [], "margin": 0.0}

    _install_email_modules(monkeypatch, route_email, plan_email_experts)
    monkeypatch.setattr("core.email_intent_candidates.email_intent_candidates", candidates)
    monkeypatch.setattr("core.intent_classify.classify", fake_classify)

    response = await http.post("/intent/classify", json={"text": "Where is my refund?"})

    assert response.status_code == 200
    trace = response.json()["trace"]
    assert trace["intent_evidence"] == {"refund_status": {"start": 3, "end": 9}}
    assert "private email text" not in response.text
    assert plan_seen[0]["intent_evidence"]["refund_status"]["quote"] == "private email text"
    assert trace["expert_plan"] == {"experts": ["general"]}


@pytest.mark.asyncio
async def test_multi_intent_end_to_end_with_real_router_experts_and_parser(http_client, monkeypatch):
    """真实 router/experts/parse_classification，仅 mock LLM 返回多意图原文引文。"""
    http, client = http_client
    monkeypatch.delenv("SHOPMIND_EMAIL_CASES_FILE", raising=False)
    monkeypatch.delenv("SHOPMIND_EMAIL_EXACT_ENABLED", raising=False)
    monkeypatch.setenv("SHOPMIND_EMAIL_EMBEDDING_ENABLED", "false")

    text = "How do I return this? Also, who pays the return shipping?"
    quote_return = "How do I return this"
    quote_shipping = "who pays the return shipping"
    client.messages.create.return_value = text_response(
        {
            "primary_category": "returns_refund",
            "intents": ["return_instructions", "return_shipping_fee"],
            "secondary_intent": "return_instructions",
            "sub_tags": ["return", "return shipping"],
            "language": "en",
            "confidence": 0.88,
            "rationale": "Customer asks how to return and who pays return shipping.",
            "intent_quotes": {
                "return_instructions": quote_return,
                "return_shipping_fee": quote_shipping,
            },
        }
    )

    response = await http.post("/intent/classify", json={"text": text})

    assert response.status_code == 200
    body = response.json()
    assert body["primary_category"] == "returns_refund"
    assert body["intents"] == ["return_instructions", "return_shipping_fee"]
    assert body["secondary_intent"] == "return_instructions"
    assert body["suggested_tier"] == "t1"
    assert body["priority_level"] == "p1"
    assert body["model"] == "test-classify-model"
    assert body["review_reason"] is None
    trace = body["trace"]
    assert trace["route"] == "llm"
    assert trace["case_route"]["router"] == "email_case_router"
    assert trace["case_route"]["decision"] == "llm"
    assert trace["case_route"]["scope"] is None
    assert trace["case_route"]["recall"] == []
    assert trace["case_route"]["exact"]["matched"] is False
    assert trace["embedding"] is None
    start_return = text.find(quote_return)
    start_shipping = text.find(quote_shipping)
    assert trace["intent_evidence"] == {
        "return_instructions": {"start": start_return, "end": start_return + len(quote_return)},
        "return_shipping_fee": {"start": start_shipping, "end": start_shipping + len(quote_shipping)},
    }
    assert quote_return not in json.dumps(trace["intent_evidence"])
    assert quote_shipping not in json.dumps(trace["intent_evidence"])
    assert trace["expert_plan"] == {
        "experts": [
            {
                "role": "after_sales",
                "intents": ["return_instructions", "return_shipping_fee"],
                "checks": [
                    "confirm_order_reference",
                    "verify_purchase_reference",
                    "provide_return_instructions",
                    "verify_return_label_requirement",
                    "verify_return_fee_policy",
                    "check_shipping_fee_responsibility",
                ],
            }
        ],
        "states": {
            "return_instructions": "return_guidance",
            "return_shipping_fee": "return_fee_review",
        },
        "requires_human": False,
    }
    assert client.messages.create.await_count == 1


@pytest.mark.asyncio
async def test_real_tmp_cases_file_pure_thanks_skips_llm_and_embedding(
    http_client, monkeypatch, tmp_path
):
    http, client = http_client
    cases = tmp_path / "cases.json"
    cases.write_text(
        json.dumps(
            {
                "version": 1,
                "cases": [
                    {
                        "id": "thanks-1",
                        "scope": "12:34",
                        "intent": "out_of_scope",
                        "text": "Thank you!",
                        "approved": True,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("SHOPMIND_EMAIL_CASES_FILE", str(cases))
    monkeypatch.setenv("SHOPMIND_EMAIL_EXACT_ENABLED", "true")
    token = "e" * 32
    monkeypatch.setenv(
        "SHOPMIND_API_TOKENS",
        json.dumps({
            token: {
                "user_id": "legacy-ops",
                "role": "admin",
                "email_store_scopes": ["12:34"],
            }
        }),
    )

    async def candidates(_):
        raise AssertionError("approved_exact must skip embedding")

    monkeypatch.setattr("core.email_intent_candidates.email_intent_candidates", candidates)

    response = await http.post(
        "/intent/classify",
        json={"text": "Thank you!", "store_scope": "12:34"},
        headers={"Authorization": "Bearer " + token},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["primary_category"] == "out_of_scope"
    assert body["intents"] == ["other"]
    assert body["suggested_tier"] == "t2"
    assert body["priority_level"] == "p3"
    assert body["model"] is None
    trace = body["trace"]
    assert trace["route"] == "approved_exact"
    assert trace["case_route"]["decision"] == "exact"
    assert trace["case_route"]["scope"] == "12:34"
    assert trace["case_route"]["exact"]["case_id"] == "thanks-1"
    assert trace["case_route"]["recall"] == [
        {"id": "thanks-1", "score": 1.0, "intent": "out_of_scope"}
    ]
    assert trace["intent_evidence"] == {}
    assert trace["expert_plan"] == {
        "experts": [],
        "states": {"other": "no_action_required"},
        "requires_human": False,
    }
    assert trace["model"] is None
    assert trace["llm_calls"] == []
    assert "estimated_cost_usd_nanos" not in json.dumps(trace)
    assert "price_version" not in json.dumps(trace)
    assert client.messages.create.await_count == 0


@pytest.mark.asyncio
async def test_real_cases_are_not_used_without_authorized_store_scope(
    http_client, monkeypatch, tmp_path
):
    http, client = http_client
    cases = tmp_path / "cases.json"
    cases.write_text(
        json.dumps(
            {
                "version": 1,
                "cases": [
                    {
                        "id": "thanks-1",
                        "scope": "12:34",
                        "intent": "out_of_scope",
                        "text": "Thank you!",
                        "approved": True,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("SHOPMIND_EMAIL_CASES_FILE", str(cases))
    monkeypatch.setenv("SHOPMIND_EMAIL_EXACT_ENABLED", "true")
    monkeypatch.setenv("SHOPMIND_EMAIL_EMBEDDING_ENABLED", "false")
    token = "f" * 32
    monkeypatch.setenv(
        "SHOPMIND_API_TOKENS",
        json.dumps({token: {"user_id": "legacy-ops", "role": "admin"}}),
    )

    response = await http.post(
        "/intent/classify",
        json={"text": "Thank you!", "store_scope": "12:34"},
        headers={"Authorization": "Bearer " + token},
    )

    assert response.status_code == 200
    body = response.json()
    trace = body["trace"]
    assert trace["route"] == "llm"
    assert trace["case_route"]["scope"] is None
    assert trace["case_route"]["cases"]["approved_scoped"] == 0
    assert trace["case_route"]["recall"] == []
    assert trace["case_route"]["exact"]["matched"] is False
    assert client.messages.create.await_count == 1


@pytest.mark.asyncio
async def test_email_embedding_can_be_disabled(http_client, monkeypatch):
    http, client = http_client

    async def candidates(_):
        raise AssertionError("embedding must be skipped when disabled")

    _install_email_modules(monkeypatch, lambda *_args: (None, {"matched": False}), lambda _result: {})
    monkeypatch.setattr("core.email_intent_candidates.email_intent_candidates", candidates)
    monkeypatch.setenv("SHOPMIND_EMAIL_EMBEDDING_ENABLED", "false")

    response = await http.post("/intent/classify", json={"text": "Where is my refund?"})

    assert response.status_code == 200
    trace = response.json()["trace"]
    assert trace["embedding"] is None
    assert trace["route"] == "llm"
    assert client.messages.create.await_count == 1


@pytest.mark.asyncio
async def test_embedding_error_does_not_block_classification(http_client, monkeypatch):
    http, client = http_client

    async def candidates(_):
        raise RuntimeError("embedding sidecar down")

    _install_email_modules(monkeypatch, lambda *_args: (None, {"matched": False}), lambda _result: {})
    monkeypatch.setattr("core.email_intent_candidates.email_intent_candidates", candidates)

    response = await http.post("/intent/classify", json={"text": "Where is my refund?"})

    assert response.status_code == 200
    trace = response.json()["trace"]
    assert trace["route"] == "llm"
    assert trace["embedding"]["source"] == "unavailable"
    assert trace["embedding"]["candidates"] == []
    assert client.messages.create.await_count == 1


@pytest.mark.asyncio
async def test_postprocess_and_provider_errors_keep_trace(http_client, monkeypatch):
    http, client = http_client

    def plan_email_experts(_result):
        raise RuntimeError("expert planner unavailable")

    _install_email_modules(monkeypatch, lambda *_args: (None, {"matched": False}), plan_email_experts)

    async def candidates(_):
        raise RuntimeError("embedding sidecar down")

    monkeypatch.setattr("core.email_intent_candidates.email_intent_candidates", candidates)

    response = await http.post("/intent/classify", json={"text": "Where is my refund?"})
    assert response.status_code == 200
    trace = response.json()["trace"]
    assert trace["route"] == "llm"
    assert trace["case_route"] == {"matched": False}
    assert trace["expert_plan"] == {"error": "RuntimeError"}
    assert len(trace["llm_calls"]) == 1

    client.messages.create.side_effect = RuntimeError("provider unavailable")
    response = await http.post("/intent/classify", json={"text": "Where is my refund?"})
    assert response.status_code == 502
    trace = response.json()["trace"]
    assert trace["route"] == "llm"
    assert trace["case_route"] == {"matched": False}
    assert trace["intent_evidence"] == {}
    assert trace["expert_plan"] == {}
    assert trace["llm_calls"][0]["input_tokens"] is None


@pytest.mark.asyncio
@pytest.mark.parametrize("status,expected,code", [
    (401, 422, "provider_unauthorized"), (403, 422, "provider_unauthorized"),
    (400, 422, "provider_invalid_request"), (404, 422, "provider_invalid_request"),
    (422, 422, "provider_invalid_request"), (429, 502, None), (503, 502, None),
    (None, 504, None),
])
@pytest.mark.parametrize("sdk", ["openai_compatible", "anthropic"])
async def test_provider_failure_contract(http_client, status, expected, code, sdk):
    from anthropic import APIStatusError, APITimeoutError

    http, client = http_client
    request = httpx.Request("POST", "https://provider.example/v1/messages")
    secret = "synthetic-private-key"
    if status is None:
        error = APITimeoutError(request) if sdk == "anthropic" else httpx.ReadTimeout(secret, request=request)
    else:
        upstream = httpx.Response(status, request=request, text=secret)
        if sdk == "anthropic":
            error = APIStatusError(secret, response=upstream, body=secret)
        else:
            error = httpx.HTTPStatusError(secret, request=request, response=upstream)
    client.messages.create.side_effect = error
    request_id = str(uuid.uuid4())
    response = await http.post("/intent/classify", json={"text": "Where is my refund?", "request_id": request_id})
    assert response.status_code == expected
    assert response.json().get("code") == code
    assert response.json()["trace"]["request_id"] == request_id
    assert secret not in response.text
    client.messages.create.assert_awaited_once()


@pytest.mark.asyncio
async def test_slow_provider_cannot_outlive_the_http_budget(http_client, monkeypatch):
    http, client = http_client
    monkeypatch.setattr(api, "_EMAIL_CLASSIFY_DEADLINE_S", 0.04, raising=False)
    monkeypatch.setenv("SHOPMIND_CLASSIFY_TIMEOUT_S", "60")
    monkeypatch.setenv("SHOPMIND_EMAIL_EMBEDDING_ENABLED", "false")
    cancelled = asyncio.Event()

    async def slow_provider(**kwargs):
        try:
            await asyncio.sleep(0.2)
            return text_response(classification())
        except asyncio.CancelledError:
            cancelled.set()
            raise

    client.messages.create.side_effect = slow_provider
    request_id = str(uuid.uuid4())
    response = await http.post("/intent/classify", json={"text": "Where is my refund?", "request_id": request_id})
    assert response.status_code == 504
    assert cancelled.is_set()
    assert response.json()["trace"]["request_id"] == request_id
    assert response.json()["trace"]["llm_calls"][0]["status"] == "error"
    client.messages.create.assert_awaited_once()
