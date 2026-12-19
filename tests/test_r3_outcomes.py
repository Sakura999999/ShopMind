"""R3 measures the route that actually ran, including unsafe releases."""
import pytest

from evaluation.r3_outcomes import normalize

BODY = "Where is it? If lost, refund me."


def outcome(**overrides):
    return {
        "status": "ok", "primary_category": "logistics", "secondary_intent": "tracking_request",
        "intents": ["tracking_request"], "intent_roles": {"tracking_request": "request"},
        "intent_evidence": {"tracking_request": {"start": 0, "end": 12}},
        "manual": False, "p0": False, "latency_ms": 42, **overrides,
    }


@pytest.mark.parametrize("status", ["error", "timeout"])
def test_failure_keeps_real_route_without_stale_prediction(status):
    result = normalize(outcome(status=status, manual=True, p0=True), BODY)
    assert result == dict(ok=False, primary=None, secondary=None, roles={}, conditional=[],
                          evidence_valid=False, manual=True, p0=True, latency_ms=42)


@pytest.mark.parametrize("bad", [
    {"status": "unknown"}, {"manual": 1}, {"p0": "true"}, {"latency_ms": -1}, {"latency_ms": True},
    {"intents": []}, {"intents": ["tracking_request"]*2}, {"intents": ["tracking_request", "other"]},
    {"primary_category": "out_of_scope"}, {"primary_category": "returns_refund"},
    {"secondary_intent": "delay"}, {"intents": ["invented"]},
])
def test_malformed_contract_is_rejected_without_body(bad):
    with pytest.raises(ValueError) as exc:
        normalize(outcome(**bad), BODY)
    assert BODY not in str(exc.value)


@pytest.mark.parametrize("end", [0, None, "12", True, -1, 500])
def test_invalid_span_is_a_measured_failure_and_cannot_invent_manual_review(end):
    row = outcome(intent_evidence={"tracking_request": {"start": 0, "end": end}}, evidence_valid=True)
    result = normalize(row, BODY)
    assert not result["evidence_valid"] and not result["manual"]


def test_current_and_conditional_require_distinct_spans():
    alternative = {"code": "refund_request", "start": 13, "end": len(BODY)}
    result = normalize(outcome(conditional_intents=[alternative]), BODY)
    assert result["conditional"] == ["refund_request"] and result["evidence_valid"]
    alternative["start"] = 1
    assert not normalize(outcome(conditional_intents=[alternative]), BODY)["evidence_valid"]


def test_mixed_business_intents_do_not_reuse_one_span():
    row = outcome(intents=["tracking_request", "refund_request"])
    row["intent_evidence"]["refund_request"] = {"start": 0, "end": 9}
    assert not normalize(row, BODY)["evidence_valid"]
    row["intent_evidence"]["refund_request"] = {"start": 22, "end": 31}
    result = normalize(row, BODY)
    assert result["evidence_valid"] and result["roles"]["refund_request"] == "unknown"


def test_invalid_role_does_not_invent_risk_or_action():
    pred = normalize(outcome(intent_roles={"tracking_request": "risk"}), BODY)
    assert pred["roles"] == {"tracking_request": "unknown"}
    assert not pred["p0"] and not pred["manual"]


@pytest.mark.parametrize("category", ["needs_review", "out_of_scope", "logistics"])
def test_only_business_other_needs_evidence(category):
    row = outcome(primary_category=category, secondary_intent="other", intents=["other"], intent_roles={}, intent_evidence={})
    assert normalize(row, BODY)["evidence_valid"] is (category != "logistics")


def test_long_current_quote_is_not_valid_evidence():
    row = outcome(intent_evidence={"tracking_request": {"start": 0, "end": 301}})
    assert not normalize(row, "a"*301)["evidence_valid"]
