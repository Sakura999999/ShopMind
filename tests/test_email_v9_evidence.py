import json

import pytest

from core.intent_classify import parse_classification


REFUND = "Please refund my order."
EXCHANGE = "If refunds are unavailable, please exchange the item."


def classify(text, *, use_v9=True, **fields):
    payload = {
        "primary_category": "returns_refund",
        "intents": ["refund_request"],
        "language": "en",
        "confidence": 0.9,
    }
    payload.update(fields)
    return parse_classification(json.dumps(payload), text=text, use_v9=use_v9)


def assert_evidence_review(result, issues):
    assert result["review_reason"] == "missing_or_invalid_evidence"
    assert result["evidence_issues"] == issues
    assert result["conditional_intents"] == []


@pytest.mark.parametrize(
    ("body", "quotes", "reason"),
    [
        (REFUND, {}, "missing"),
        (REFUND, {"refund_request": 17}, "malformed"),
        (REFUND, [REFUND], "malformed"),
        (REFUND, {"refund_request": "Please cancel my order."}, "not_found"),
        ("x" * 301, {"refund_request": "x" * 301}, "too_long"),
        (f"{REFUND} {REFUND}", {"refund_request": REFUND}, "ambiguous"),
        ("ababa", {"refund_request": "aba"}, "ambiguous"),
    ],
)
def test_v9_flags_unusable_active_evidence(body, quotes, reason):
    result = classify(body, intent_quotes=quotes)

    assert_evidence_review(result, {"refund_request": reason})
    assert result["intent_evidence"] == {}


def test_v9_flags_overlapping_active_evidence():
    result = classify(
        REFUND,
        intents=["refund_request", "refund_status"],
        intent_quotes={"refund_request": REFUND, "refund_status": "refund my order"},
    )

    assert_evidence_review(result, {"refund_status": "overlap"})
    assert result["intent_evidence"] == {"refund_request": {"start": 0, "end": len(REFUND)}}


@pytest.mark.parametrize("provide_current_quote", [False, True])
def test_v9_flags_invalid_legacy_evidence(provide_current_quote):
    quotes = {"refund_request": REFUND} if provide_current_quote else {}
    result = classify(REFUND, intent_quotes=quotes, evidence_quote="Please cancel my order.")

    assert_evidence_review(result, {"legacy": "not_found"})
    expected = {"refund_request": {"start": 0, "end": len(REFUND)}} if provide_current_quote else {}
    assert result["intent_evidence"] == expected


def test_v9_accepts_unique_legacy_quote_for_one_intent():
    result = classify(REFUND, evidence_quote=REFUND)

    span = {"start": 0, "end": len(REFUND)}
    assert result["evidence"] == span
    assert result["intent_evidence"] == {"refund_request": span}
    assert "evidence_issues" not in result
    assert "review_reason" not in result


@pytest.mark.parametrize(
    ("quote", "reason"),
    [
        (None, "missing"),
        (17, "malformed"),
        ("If allowed, exchange the item.", "not_found"),
        ("x" * 301, "too_long"),
        (EXCHANGE, "ambiguous"),
        ("refund my order", "overlap"),
    ],
)
def test_v9_flags_invalid_conditional_evidence(quote, reason):
    result = classify(
        f"{REFUND} {EXCHANGE} {EXCHANGE}",
        intents=["refund_request", "exchange"],
        intent_roles={"exchange": "conditional"},
        intent_quotes={"refund_request": REFUND, "exchange": quote},
    )

    assert_evidence_review(result, {"conditional": reason})
    assert result["intents"] == ["refund_request"]
    assert result["intent_evidence"] == {"refund_request": {"start": 0, "end": len(REFUND)}}


def test_v9_keeps_risk_when_the_model_marks_it_conditional_and_its_evidence_is_missing():
    result = classify(
        "I filed a chargeback.",
        primary_category="payment_dispute",
        intents=["chargeback"],
        intent_roles={"chargeback": "conditional"},
    )

    assert_evidence_review(result, {"conditional": "malformed", "chargeback": "missing"})
    assert result["intents"] == ["chargeback"]
    assert result["red_line_reasons"] == ["intent:chargeback"]


def test_v9_accepts_other_as_the_only_intent():
    body = "I need help with an unfamiliar return problem."
    result = classify(body, intents=["other"], intent_quotes={"other": body})

    assert result["primary_category"] == "returns_refund"
    assert result["secondary_intent"] == "other"
    assert result["intents"] == ["other"]
    assert result["intent_evidence"] == {"other": {"start": 0, "end": len(body)}}
    assert "evidence_issues" not in result
    assert "review_reason" not in result


def test_v9_removes_bare_other_placeholder():
    result = classify(
        REFUND,
        intents=["other", "refund_request"],
        intent_quotes={"refund_request": REFUND},
    )

    assert result["intents"] == ["refund_request"]
    assert result["secondary_intent"] == "refund_request"
    assert "evidence_issues" not in result
    assert "review_reason" not in result


@pytest.mark.parametrize(
    "other_fields",
    [
        {"intent_quotes": {"refund_request": REFUND, "other": "Something else"}},
        {"intent_quotes": {"refund_request": REFUND}, "intent_roles": {"other": "request"}},
    ],
)
def test_v9_reviews_mixed_other_with_quote_or_role(other_fields):
    result = classify(REFUND, intents=["other", "refund_request"], **other_fields)

    assert_evidence_review(result, {"other": "mixed_other"})
    assert result["intents"] == ["refund_request"]


def test_legacy_parser_accepts_first_occurrence_of_a_repeated_quote():
    result = classify(f"{REFUND} {REFUND}", use_v9=False, evidence_quote=REFUND)

    span = {"start": 0, "end": len(REFUND)}
    assert result["evidence"] == span
    assert result["intent_evidence"] == {"refund_request": span}
    assert "evidence_issues" not in result
    assert "review_reason" not in result
