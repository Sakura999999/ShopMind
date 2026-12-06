"""红线层与意图识别器的集成测试。

这里不启动 LLM 和向量服务，只验证「红线命中时短路返回、不调用后续分支」。
"""
import asyncio

import pytest

from core.intent_recognizer import IntentCategory, IntentRecognizer, UrgencyLevel


def make_recognizer():
    """构造一个绕过 __init__ 的识别器，避免依赖外部客户端。"""
    recognizer = IntentRecognizer.__new__(IntentRecognizer)
    recognizer._embedding_enabled = True
    recognizer.threshold = 0.5
    recognizer._cache = {}
    recognizer._cache_expiries = {}
    recognizer.cache_hits = 0
    recognizer.cache_misses = 0

    # 记录后续分支是否被调用；红线命中时应当一次都不被调用。
    recognizer.llm_calls = 0
    recognizer.embedding_calls = 0

    async def fake_llm(message, history):
        recognizer.llm_calls += 1
        return {"intent": IntentCategory.QUERY, "confidence": 0.9, "reasoning": "mock"}

    async def fake_embedding(message):
        recognizer.embedding_calls += 1
        return {"intent": IntentCategory.OTHER, "confidence": 0.0, "source": "mock"}

    recognizer._llm_recognize = fake_llm
    recognizer._embedding_recognize = fake_embedding
    return recognizer


def test_redline_short_circuits_before_llm():
    """红线命中时，LLM 和向量分支都不应被调用。"""
    recognizer = make_recognizer()

    result = asyncio.run(
        recognizer.recognize("I will file a chargeback with my bank")
    )

    assert result.intent is IntentCategory.ESCALATION
    assert result.urgency is UrgencyLevel.CRITICAL
    assert result.confidence == 1.0
    assert result.redline is not None
    assert result.redline.must_escalate is True
    assert recognizer.llm_calls == 0
    assert recognizer.embedding_calls == 0


def test_normal_message_still_goes_through_pipeline():
    """普通邮件不应被红线拦截，仍走原有投票流程。"""
    recognizer = make_recognizer()

    result = asyncio.run(
        recognizer.recognize("When will my order arrive?")
    )

    assert result.redline is None or result.redline.triggered is False
    assert recognizer.llm_calls == 1
    assert recognizer.embedding_calls == 1


def test_redline_result_is_cached():
    """红线结果也走缓存，重复邮件不重复判定。"""
    recognizer = make_recognizer()
    message = "My lawyer will contact you"

    asyncio.run(recognizer.recognize(message))
    asyncio.run(recognizer.recognize(message))

    assert recognizer.cache_hits == 1


def test_redline_entities_are_extracted():
    """红线结果仍要提取订单号等实体，方便人工处理。"""
    recognizer = make_recognizer()

    result = asyncio.run(
        recognizer.recognize("Order #12345 - I will file a chargeback")
    )

    assert result.entities["order_id"] == ["12345"]


def test_weak_redline_does_not_short_circuit():
    """弱命中不升级，仍走正常分类流程。"""
    recognizer = make_recognizer()

    result = asyncio.run(
        recognizer.recognize("This is a dispute between us")
    )

    assert recognizer.llm_calls == 1
    assert result.intent is not IntentCategory.ESCALATION
