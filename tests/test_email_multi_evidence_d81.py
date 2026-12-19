"""Synthetic multi-intent evidence regressions using the real parser."""
import json

from core.intent_classify import parse_classification


def _span(text, quote):
    start = text.index(quote)
    return {"start": start, "end": start + len(quote)}


def _parse(text, category, intents, quotes=None, **fields):
    data = {"primary_category": category, "intents": intents, "confidence": 0.9, **fields}
    if quotes is not None:
        data["intent_quotes"] = quotes
    return parse_classification(json.dumps(data), text)


def test_multi_intent_keeps_independent_evidence_per_intent():
    text = "The delivery is late and the item arrived damaged. Please send an exchange, and who pays the return shipping?"
    quotes = {
        "delay": "delivery is late",
        "damaged_item": "arrived damaged",
        "exchange": "send an exchange",
        "return_shipping_fee": "who pays the return shipping",
    }
    result = _parse(text, "returns_refund", ["damaged_item", "exchange", "return_shipping_fee", "delay"], quotes)
    assert result["primary_category"] == "returns_refund"
    assert result["intents"] == ["damaged_item", "exchange", "return_shipping_fee", "delay"]
    assert result["secondary_intent"] == "damaged_item"
    assert result["intent_evidence"] == {code: _span(text, quote) for code, quote in quotes.items()}
    assert "review_reason" not in result and "evidence" not in result


def test_missing_or_overlapping_evidence_requires_review():
    text = "The tracking has not updated for ten days."
    missing = _parse(text, "logistics", ["no_tracking_update", "delay"],
                     {"no_tracking_update": "not updated for ten days", "delay": "the parcel is lost somewhere"})
    assert missing["review_reason"] == "missing_or_invalid_evidence"
    assert missing["intent_evidence"] == {"no_tracking_update": _span(text, "not updated for ten days")}
    text = "The parcel is delayed and I want a refund."
    overlap = _parse(text, "logistics", ["delay", "refund_request"],
                     {"delay": "parcel is delayed", "refund_request": "delayed and I want a refund"})
    assert overlap["review_reason"] == "missing_or_invalid_evidence"
    assert overlap["intent_evidence"] == {"delay": _span(text, "parcel is delayed")}


def test_illegal_combinations_downgrade_without_dropping_high_risk():
    mismatch = _parse(
        "I never authorized this charge.", "returns_refund", ["unauthorized_transaction"],
        {"unauthorized_transaction": "never authorized this charge"},
    )
    assert mismatch["primary_category"] == "needs_review"
    assert mismatch["intents"] == ["other"]
    assert mismatch["red_line_reasons"] == ["intent:unauthorized_transaction"]
    assert "intent_evidence" not in mismatch
    escape = _parse(
        "Thanks for the update.", "out_of_scope", ["other"], secondary_intent="chargeback", confidence=0.8,
    )
    assert escape["primary_category"] == "needs_review"
    assert escape["red_line_reasons"] == ["intent:chargeback"]
