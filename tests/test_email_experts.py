"""Tests for the deterministic email expert planner."""
import json
import re

import pytest

from core.email_experts import (
    INTENT_CHECKS,
    INTENT_STATES,
    ROLE_ORDER,
    plan_email_experts,
)
from core.intent_classify import (
    HIGH_RISK_INTENTS,
    INTENT_CATEGORIES,
    PRIMARY_CATEGORIES,
    SECONDARY_BY_PRIMARY,
    SECONDARY_INTENTS,
)

ENUM_RE = re.compile(r"^[a-z][a-z0-9_]*$")


def _primary_for(code):
    if code == "other":
        return "returns_refund"
    for category in ("payment_dispute", "returns_refund", "logistics", "complaint_experience"):
        if category in INTENT_CATEGORIES[code]:
            return category
    raise AssertionError(code)


def _expert(plan, role):
    return next((expert for expert in plan["experts"] if expert["role"] == role), None)


def test_exactly_38_secondary_intents_are_covered():
    assert len(SECONDARY_INTENTS) == 38
    assert set(INTENT_CHECKS) == set(SECONDARY_INTENTS)
    assert set(INTENT_STATES) == set(SECONDARY_INTENTS)
    assert len(INTENT_CHECKS) == 38
    assert len(INTENT_STATES) == 38
    for checks in INTENT_CHECKS.values():
        assert checks
        assert all(ENUM_RE.fullmatch(check) for check in checks)
    for state in INTENT_STATES.values():
        assert ENUM_RE.fullmatch(state)


@pytest.mark.parametrize("code", SECONDARY_INTENTS)
def test_every_intent_code_produces_valid_plan(code):
    result = {
        "primary_category": _primary_for(code),
        "intents": [code],
        "confidence": 0.9,
    }
    before = json.loads(json.dumps(result))

    plan = plan_email_experts(result)

    assert set(plan) == {"experts", "states", "requires_human"}
    assert isinstance(plan["requires_human"], bool)
    assert code in plan["states"]
    assert ENUM_RE.fullmatch(plan["states"][code])
    assert plan["experts"]
    assert result == before
    for expert in plan["experts"]:
        assert ENUM_RE.fullmatch(expert["role"])
        assert expert["role"] in ROLE_ORDER
        assert expert["intents"]
        assert len(expert["intents"]) == len(set(expert["intents"]))
        assert expert["checks"]
        assert len(expert["checks"]) == len(set(expert["checks"]))
        assert all(ENUM_RE.fullmatch(check) for check in expert["checks"])
        assert all(intent in SECONDARY_INTENTS for intent in expert["intents"])
    json.dumps(plan)


def test_shipping_availability_does_not_require_an_existing_order():
    request = {"primary_category": "logistics", "intents": ["shipping_coverage"], "confidence": 0.94}
    plan = plan_email_experts(request)
    assert plan["experts"] == [{
        "role": "logistics", "intents": ["shipping_coverage"],
        "checks": ["verify_destination_region", "check_store_shipping_zones"],
    }]
    mixed = plan_email_experts({**request, "intents": ["shipping_coverage", "tracking_request"]})
    assert "verify_tracking_reference" in mixed["experts"][0]["checks"]


def test_simple_logistics_plan_is_deterministic_and_cross_category_ready():
    result = {
        "primary_category": "logistics",
        "intents": ["delay", "delay"],
        "secondary_intent": "delay",
        "confidence": 0.91,
    }
    first = plan_email_experts(result)
    second = plan_email_experts(result)

    assert first == second
    assert first["requires_human"] is False
    assert first["states"]["delay"] == "delivery_delay_review"
    assert [expert["role"] for expert in first["experts"]] == ["logistics"]
    logistics = _expert(first, "logistics")
    assert logistics["intents"] == ["delay"]
    assert "check_carrier_delay_reason" in logistics["checks"]


def test_delay_with_duplicate_charge_dispatches_logistics_payment_and_risk():
    result = {
        "primary_category": "payment_dispute",
        "intents": ["delay", "duplicate_charge", "delay"],
        "red_line": True,
        "red_line_reasons": ["intent:duplicate_charge"],
        "confidence": 0.88,
    }

    plan = plan_email_experts(result)

    assert [expert["role"] for expert in plan["experts"]] == ["logistics", "payment", "risk"]
    assert _expert(plan, "logistics")["intents"] == ["delay"]
    assert _expert(plan, "payment")["intents"] == ["duplicate_charge"]
    assert _expert(plan, "risk")["intents"] == ["duplicate_charge"]
    assert plan["states"]["delay"] == "delivery_delay_review"
    assert plan["states"]["duplicate_charge"] == "duplicate_charge_verification"
    assert plan["requires_human"] is True
    assert "verify_red_line_signal" in _expert(plan, "risk")["checks"]


def test_cross_category_intent_packaging_routes_to_both_experts_without_duplicates():
    result = {
        "primary_category": "logistics",
        "intents": ["packaging", "packaging", "delay"],
        "confidence": 0.9,
    }

    plan = plan_email_experts(result)

    logistics = _expert(plan, "logistics")
    complaint = _expert(plan, "complaint")
    assert logistics["intents"] == ["packaging", "delay"]
    assert complaint["intents"] == ["packaging"]
    assert "verify_packaging_condition_evidence" in logistics["checks"]
    assert "verify_packaging_condition_evidence" in complaint["checks"]
    assert "packaging" in plan["states"]


def test_legal_action_and_consumer_protection_dispatch_payment_complaint_and_risk():
    result = {
        "primary_category": "complaint_experience",
        "intents": ["legal_action", "consumer_protection", "legal_action"],
        "confidence": 0.85,
    }

    plan = plan_email_experts(result)

    assert [expert["role"] for expert in plan["experts"]] == ["payment", "complaint", "risk"]
    assert _expert(plan, "payment")["intents"] == ["legal_action", "consumer_protection"]
    assert _expert(plan, "complaint")["intents"] == ["legal_action", "consumer_protection"]
    assert _expert(plan, "risk")["intents"] == ["legal_action", "consumer_protection"]
    assert plan["states"]["legal_action"] == "legal_escalation"
    assert plan["states"]["consumer_protection"] == "regulatory_escalation"
    assert plan["requires_human"] is True


def test_high_risk_logistics_and_complaint_intents_trigger_risk_expert():
    for code, primary in (("delivered_not_received", "logistics"), ("safety_allergy", "complaint_experience")):
        plan = plan_email_experts({"primary_category": primary, "intents": [code], "confidence": 0.8})
        assert code in HIGH_RISK_INTENTS
        assert _expert(plan, "risk")["intents"] == [code]
        assert plan["requires_human"] is True


def test_red_line_reason_extends_risk_without_echoing_raw_text():
    result = {
        "primary_category": "out_of_scope",
        "intents": ["other"],
        "red_line": True,
        "red_line_reasons": ["intent:duplicate_charge", "ORIGINAL_SECRET_REASON"],
        "sub_tags": ["ORIGINAL_SECRET_TAG"],
        "rationale": "ORIGINAL_SECRET_RATIONALE",
        "confidence": 0.9,
    }

    plan = plan_email_experts(result)
    serialized = json.dumps(plan, ensure_ascii=False)

    assert plan["requires_human"] is True
    risk = _expert(plan, "risk")
    assert risk["intents"] == ["duplicate_charge"]
    assert plan["states"]["duplicate_charge"] == "duplicate_charge_verification"
    assert "ORIGINAL_SECRET" not in serialized
    assert "review_unknown_intent" not in risk["checks"]


def test_red_line_without_high_risk_code_routes_present_intents_to_risk():
    result = {
        "primary_category": "logistics",
        "intents": ["delay"],
        "red_line": True,
        "confidence": 0.9,
    }

    plan = plan_email_experts(result)

    assert plan["requires_human"] is True
    assert _expert(plan, "risk")["intents"] == ["delay"]
    assert "verify_red_line_signal" in _expert(plan, "risk")["checks"]
    assert "verify_red_line_context" in _expert(plan, "logistics")["checks"]


def test_escape_hatch_categories_are_handled_safely():
    out_of_scope = plan_email_experts(
        {"primary_category": "out_of_scope", "intents": ["other"], "confidence": 0.95}
    )
    assert out_of_scope == {
        "experts": [],
        "states": {"other": "no_action_required"},
        "requires_human": False,
    }

    needs_review = plan_email_experts(
        {"primary_category": "needs_review", "intents": ["other"], "confidence": 0.25}
    )
    assert needs_review["requires_human"] is True
    assert needs_review["states"]["other"] == "human_review_required"
    assert _expert(needs_review, "risk")["intents"] == ["other"]
    assert "confirm_manual_triage" in _expert(needs_review, "risk")["checks"]


def test_unknown_and_malformed_inputs_safely_degrade_to_human_review():
    malformed = plan_email_experts("not-a-dict")
    assert malformed["requires_human"] is True
    assert malformed["states"] == {"other": "human_review_required"}
    assert _expert(malformed, "risk") is not None
    assert "review_invalid_input" in _expert(malformed, "risk")["checks"]

    unknown = plan_email_experts(
        {"primary_category": "logistics", "intents": ["DROP_SECRET_UNKNOWN", "delay"], "confidence": 0.8}
    )
    dumped = json.dumps(unknown)
    assert unknown["requires_human"] is True
    assert "DROP_SECRET_UNKNOWN" not in dumped
    assert unknown["states"]["other"] == "human_review_required"
    assert "review_unknown_intent" in _expert(unknown, "risk")["checks"]
    assert _expert(unknown, "logistics")["intents"] == ["delay"]

    bad_intents = plan_email_experts(
        {"primary_category": "logistics", "intents": {"delay": True}, "confidence": 0.8}
    )
    assert bad_intents["requires_human"] is True
    assert "review_invalid_input" in _expert(bad_intents, "risk")["checks"]

    invalid_primary = plan_email_experts(
        {"primary_category": "SECRET_CATEGORY", "intents": ["delay"], "confidence": 0.8}
    )
    assert invalid_primary["requires_human"] is True
    assert "SECRET_CATEGORY" not in json.dumps(invalid_primary)
    assert "review_unknown_category" in _expert(invalid_primary, "risk")["checks"]

    only_other_no_primary = plan_email_experts({"intents": ["other"]})
    assert only_other_no_primary["requires_human"] is True
    assert only_other_no_primary["states"]["other"] == "human_review_required"


def test_missing_evidence_low_confidence_and_legacy_secondary_intent():
    with_review = plan_email_experts(
        {
            "primary_category": "returns_refund",
            "intents": ["refund_status"],
            "review_reason": "missing_or_invalid_evidence",
            "confidence": 0.9,
        }
    )
    assert with_review["requires_human"] is True
    assert "verify_required_evidence" in _expert(with_review, "after_sales")["checks"]
    assert "verify_required_evidence" in _expert(with_review, "risk")["checks"]

    low_conf = plan_email_experts(
        {"primary_category": "returns_refund", "intents": ["exchange"], "confidence": 0.3}
    )
    assert low_conf["requires_human"] is True
    assert "verify_low_confidence" in _expert(low_conf, "risk")["checks"]

    legacy = plan_email_experts(
        {"primary_category": "logistics", "secondary_intent": "tracking_request", "confidence": 0.9}
    )
    assert legacy["requires_human"] is False
    assert legacy["states"]["tracking_request"] == "tracking_lookup"
    assert _expert(legacy, "logistics")["intents"] == ["tracking_request"]


def test_input_is_not_mutated_and_all_primary_categories_are_accepted():
    for primary in PRIMARY_CATEGORIES:
        intents = [next(iter(SECONDARY_BY_PRIMARY[primary]))]
        result = {
            "primary_category": primary,
            "intents": intents,
            "confidence": 0.9,
        }
        snapshot = json.loads(json.dumps(result))
        plan_email_experts(result)
        assert result == snapshot
