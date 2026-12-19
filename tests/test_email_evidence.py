"""邮件意图证据校验与红线否定边界回归测试。"""
import json

import core.intent_classify as intent_classify
from core.intent_classify import (
    build_prompt,
    classification_budget_seconds,
    classifier_version,
    parse_classification,
)
from core.redline import RedlineCategory, detect_redline


def test_redline_parallel_chargeback_sentence_stays_strong():
    result = detect_redline("I am not satisfied and I will file a chargeback with my bank.")

    assert result.highest_category is RedlineCategory.CHARGEBACK
    assert result.must_escalate is True


def test_redline_parallel_legal_threat_after_negation_stays_strong():
    result = detect_redline("I am not satisfied and my lawyer will contact you.")

    assert result.highest_category is RedlineCategory.LEGAL
    assert result.must_escalate is True


def test_redline_preserves_true_negation():
    for text in (
        "I am not going to file a chargeback",
        "I'm not going to file a chargeback",
        "I will not file a chargeback",
        "I don't want to take legal action",
        "I am not a lawyer",
        "I'm not a lawyer",
        "I am not reporting it as fraud",
    ):
        result = detect_redline(text)
        assert result.must_escalate is False, text


def test_prompt_requests_intent_quotes_and_distinguishes_negation_mention_request():
    prompt = build_prompt("I want a refund", "Refund", "en")

    assert "intent_quotes" in prompt
    assert "否定" in prompt
    assert "提及" in prompt
    assert "明确诉求" in prompt
    assert "不能复用同一片段" in prompt


def test_classifier_version_and_budget_updated(monkeypatch):
    monkeypatch.delenv("SHOPMIND_CLASSIFY_TIMEOUT_S", raising=False)
    monkeypatch.setattr(intent_classify, "CLASSIFIER_VERSION", "email-intent-v5")

    assert intent_classify.CLASSIFIER_VERSION == "email-intent-v5"
    assert classifier_version() == "email-intent-v5"
    assert classification_budget_seconds() == 8

    monkeypatch.setattr(intent_classify, "CLASSIFIER_VERSION", "email-intent-v5.1")
    assert intent_classify.CLASSIFIER_VERSION == "email-intent-v5.1"
    assert classifier_version() == "email-intent-v5.1"


def test_single_intent_accepts_legacy_evidence_quote():
    text = "Where is my refund?"
    result = parse_classification(
        json.dumps(
            {
                "primary_category": "returns_refund",
                "intents": ["refund_status"],
                "secondary_intent": "refund_status",
                "confidence": 0.9,
                "evidence_quote": "my refund",
            }
        ),
        text,
    )

    expected = {"start": 9, "end": 18}
    assert result["evidence"] == expected
    assert result["intent_evidence"] == {"refund_status": expected}
    assert "review_reason" not in result


def test_single_intent_accepts_intent_quotes_only():
    text = "Where is my refund?"
    result = parse_classification(
        json.dumps(
            {
                "primary_category": "returns_refund",
                "intents": ["refund_status"],
                "secondary_intent": "refund_status",
                "confidence": 0.9,
                "intent_quotes": {"refund_status": "my refund"},
            }
        ),
        text,
    )

    expected = {"start": 9, "end": 18}
    assert result["intent_evidence"] == {"refund_status": expected}
    assert result["evidence"] == expected
    assert "review_reason" not in result


def test_multi_intent_requires_distinct_original_quotes():
    text = "How do I return this? Also, who pays the return shipping?"
    result = parse_classification(
        json.dumps(
            {
                "primary_category": "returns_refund",
                "intents": ["return_instructions", "return_shipping_fee"],
                "secondary_intent": "return_instructions",
                "confidence": 0.9,
                "intent_quotes": {
                    "return_instructions": "How do I return this",
                    "return_shipping_fee": "who pays the return shipping",
                },
            }
        ),
        text,
    )

    assert set(result["intent_evidence"]) == {"return_instructions", "return_shipping_fee"}
    assert "review_reason" not in result
    assert "intent_quotes" not in result


def test_multi_intent_rejects_reused_quote():
    text = "How do I return this? Also, who pays the return shipping?"
    result = parse_classification(
        json.dumps(
            {
                "primary_category": "returns_refund",
                "intents": ["return_instructions", "return_shipping_fee"],
                "secondary_intent": "return_instructions",
                "confidence": 0.9,
                "intent_quotes": {
                    "return_instructions": "return",
                    "return_shipping_fee": "return",
                },
            }
        ),
        text,
    )

    assert result["review_reason"] == "missing_or_invalid_evidence"
    assert len(result["intent_evidence"]) == 1


def test_invalid_intent_evidence_keeps_high_risk_and_only_valid_offsets():
    text = "My refund is late and I will dispute the charge with my bank."
    result = parse_classification(
        json.dumps(
            {
                "primary_category": "returns_refund",
                "intents": ["refund_status", "bank_dispute"],
                "secondary_intent": "refund_status",
                "confidence": 0.9,
                "intent_quotes": {
                    "refund_status": "My refund is late",
                    "bank_dispute": "not in this email",
                },
            }
        ),
        text,
    )

    assert result["primary_category"] == "returns_refund"
    assert result["intents"] == ["refund_status", "bank_dispute"]
    assert result["red_line_reasons"] == ["intent:bank_dispute"]
    assert result["review_reason"] == "missing_or_invalid_evidence"
    assert set(result["intent_evidence"]) == {"refund_status"}
    assert set(result["intent_evidence"]["refund_status"]) == {"start", "end"}
    assert "My refund is late" not in json.dumps(result["intent_evidence"])


def test_invalid_legacy_evidence_marks_review_and_omits_offsets():
    result = parse_classification(
        json.dumps(
            {
                "primary_category": "returns_refund",
                "intents": ["refund_status"],
                "secondary_intent": "refund_status",
                "confidence": 0.9,
                "evidence_quote": "not in this email",
            }
        ),
        "Where is my refund?",
    )

    assert result["review_reason"] == "missing_or_invalid_evidence"
    assert result["intent_evidence"] == {}
    assert "evidence" not in result


def test_legacy_multi_intent_with_single_evidence_quote_requires_review():
    text = "How do I return this? Also, who pays the return shipping?"
    result = parse_classification(
        json.dumps(
            {
                "primary_category": "returns_refund",
                "intents": ["return_instructions", "return_shipping_fee"],
                "secondary_intent": "return_shipping_fee",
                "confidence": 0.88,
                "evidence_quote": "do I return this",
            }
        ),
        text,
    )

    assert result["review_reason"] == "missing_or_invalid_evidence"
    assert result["intent_evidence"] == {}
    start = text.find("do I return this")
    assert result["evidence"] == {"start": start, "end": start + len("do I return this")}
