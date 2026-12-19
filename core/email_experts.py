"""Deterministic, read-only expert planning for email triage results."""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

from core.intent_classify import (
    HIGH_RISK_INTENTS, INTENT_CATEGORIES, OTHER_INTENT, PRIMARY_CATEGORIES, SECONDARY_INTENTS,
)

ROLE_ORDER: Tuple[str, ...] = ("logistics", "after_sales", "payment", "complaint", "risk")
CATEGORY_ROLE: Dict[str, str] = {
    "logistics": "logistics", "returns_refund": "after_sales",
    "payment_dispute": "payment", "complaint_experience": "complaint",
}
BUSINESS_CATEGORIES = frozenset(CATEGORY_ROLE)
ROLE_BASE_CHECKS: Dict[str, Tuple[str, ...]] = {
    "logistics": ("confirm_order_reference", "verify_tracking_reference"),
    "after_sales": ("confirm_order_reference", "verify_purchase_reference"),
    "payment": ("confirm_payment_reference", "verify_transaction_reference"),
    "complaint": ("review_case_history", "preserve_interaction_context"),
    "risk": ("confirm_risk_signal", "confirm_human_escalation", "hold_automated_resolution"),
}

_INTENT_SPECS = {
    "chargeback": ("chargeback_evidence_review", ("verify_chargeback_claim", "check_dispute_deadline", "collect_payment_evidence")),
    "dispute": ("dispute_review_required", ("verify_dispute_reason", "collect_payment_evidence")),
    "unauthorized_transaction": ("unauthorized_payment_review", ("verify_authorization_record", "check_account_compromise_signal")),
    "fraud": ("fraud_review_required", ("verify_fraud_signal", "escalate_risk_queue")),
    "bank_dispute": ("bank_dispute_review", ("verify_bank_dispute_reference", "collect_payment_evidence")),
    "legal_action": ("legal_escalation", ("verify_legal_threat_signal", "escalate_risk_queue")),
    "consumer_protection": ("regulatory_escalation", ("verify_regulatory_threat_signal", "escalate_risk_queue")),
    "duplicate_charge": ("duplicate_charge_verification", ("verify_duplicate_charge_ledger", "check_payment_reference")),
    "size_fit": ("return_reason_verification", ("verify_return_reason", "check_return_window")),
    "quality_defect": ("defect_evidence_review", ("verify_defect_evidence", "check_return_window")),
    "wrong_item": ("wrong_item_verification", ("verify_item_mismatch_evidence", "check_fulfillment_reference")),
    "damaged_item": ("damage_evidence_review", ("verify_damage_evidence", "check_packaging_condition")),
    "no_longer_needed": ("return_eligibility_review", ("verify_return_eligibility", "check_return_window")),
    "exchange": ("exchange_request_review", ("verify_exchange_request", "check_exchange_eligibility")),
    "refund_status": ("refund_trace_verification", ("verify_refund_status_reference", "check_refund_ledger")),
    "refund_amount_dispute": ("refund_calculation_review", ("verify_refund_amount_breakdown", "check_refund_ledger")),
    "return_instructions": ("return_guidance", ("provide_return_instructions", "verify_return_label_requirement")),
    "return_shipping_fee": ("return_fee_review", ("verify_return_fee_policy", "check_shipping_fee_responsibility")),
    "refund_request": ("refund_request_review", ("verify_refund_request_reason", "check_refund_eligibility")),
    "no_tracking_update": ("carrier_trace_verification", ("verify_tracking_events", "check_carrier_update_gap")),
    "delay": ("delivery_delay_review", ("verify_delivery_promise_window", "check_carrier_delay_reason")),
    "delivered_not_received": ("delivery_proof_verification", ("verify_delivery_proof", "check_dropoff_location")),
    "lost_parcel": ("lost_parcel_investigation", ("verify_parcel_investigation_window", "check_carrier_trace")),
    "returned_to_sender": ("return_transit_review", ("verify_return_to_sender_reason", "check_address_validity")),
    "customs": ("customs_clearance_review", ("verify_customs_notice", "check_customs_documentation")),
    "address_change": ("address_change_review", ("verify_address_change_eligibility", "check_fulfillment_stage")),
    "pickup": ("pickup_coordination", ("verify_pickup_location_reference", "check_pickup_window")),
    "tracking_request": ("tracking_lookup", ("verify_tracking_reference", "check_carrier_status")),
    "shipping_coverage": ("shipping_coverage_review", ("verify_destination_region", "check_store_shipping_zones")),
    "delivery_estimate": ("delivery_eta_review", ("verify_delivery_estimate_window", "check_carrier_service_level")),
    "missing_item": ("missing_item_verification", ("verify_packing_list_reference", "check_fulfillment_quantity")),
    "packaging": ("packaging_evidence_review", ("verify_packaging_condition_evidence", "check_seal_integrity")),
    "service_attitude": ("service_quality_review", ("review_interaction_record", "check_service_policy")),
    "slow_response": ("response_timeliness_review", ("review_response_timeline", "check_response_sla")),
    "safety_allergy": ("safety_incident_escalation", ("verify_safety_incident_signal", "escalate_priority_queue")),
    "public_exposure": ("public_exposure_escalation", ("verify_public_exposure_signal", "escalate_priority_queue")),
    "unresolved_issue": ("unresolved_case_review", ("review_prior_contact_history", "check_resolution_ownership")),
    "other": ("general_review_required", ("triage_intent_clarification",)),
}
INTENT_CHECKS: Dict[str, Tuple[str, ...]] = {code: spec[1] for code, spec in _INTENT_SPECS.items()}
INTENT_STATES: Dict[str, str] = {code: spec[0] for code, spec in _INTENT_SPECS.items()}
if set(_INTENT_SPECS) != set(SECONDARY_INTENTS):
    raise RuntimeError("email expert mapping must cover every secondary intent exactly once")
_KNOWN = frozenset(SECONDARY_INTENTS)
_HIGH_RISK = frozenset(HIGH_RISK_INTENTS)
_RISK_SIGNALS = (
    ("has_redline", "verify_red_line_signal"), ("priority_risk", "verify_priority_handling"),
    ("needs_review", "confirm_manual_triage"), ("review_reason", "verify_required_evidence"),
    ("low_confidence", "verify_low_confidence"), ("invalid_primary", "review_unknown_category"),
    ("has_unknown", "review_unknown_intent"), ("invalid_input", "review_invalid_input"),
)
_OTHER_SIGNALS = (
    ("has_redline", "verify_red_line_context"), ("review_reason", "verify_required_evidence"),
    ("low_confidence", "verify_classification_confidence"), ("needs_review", "confirm_manual_triage"),
    ("input_issue", "verify_input_contract"),
)


def _has_text(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _parse_confidence(value: Any) -> Tuple[Optional[float], bool]:
    if value is None:
        return None, True
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None, False
    number = float(value)
    return (number, True) if math.isfinite(number) and 0 <= number <= 1 else (None, False)


def _extract_risk_codes(reasons: Any) -> Tuple[List[str], bool]:
    candidates = [reasons] if isinstance(reasons, str) else reasons if isinstance(reasons, (list, tuple)) else ()
    tokens = [reason.strip() for reason in candidates if isinstance(reason, str)]
    codes = [token[7:].strip() for token in tokens if token.startswith("intent:") and token[7:].strip() in _HIGH_RISK]
    return list(dict.fromkeys(codes)), "category:payment_dispute" in tokens


def _state_for(code: str, primary: Optional[str], force_human: bool) -> str:
    if code != OTHER_INTENT:
        return INTENT_STATES[code]
    if force_human or primary == "needs_review":
        return "human_review_required"
    if primary == "out_of_scope":
        return "no_action_required"
    return "general_review_required" if primary in BUSINESS_CATEGORIES else "human_review_required"


def plan_email_experts(result: dict) -> dict:
    if not isinstance(result, dict):
        checks = [*ROLE_BASE_CHECKS["risk"], *INTENT_CHECKS[OTHER_INTENT], "review_invalid_input"]
        return {"experts": [{"role": "risk", "intents": [OTHER_INTENT], "checks": checks}],
                "states": {OTHER_INTENT: "human_review_required"}, "requires_human": True}

    raw_primary = result.get("primary_category")
    primary = raw_primary.strip() if isinstance(raw_primary, str) and raw_primary.strip() in PRIMARY_CATEGORIES else None
    invalid_primary = raw_primary is not None and primary is None
    invalid_input = invalid_primary
    has_unknown = False

    raw_intents = result.get("intents")
    if raw_intents is not None and not isinstance(raw_intents, (list, tuple)):
        invalid_input = True
    items = [raw_intents] if isinstance(raw_intents, str) else raw_intents if isinstance(raw_intents, (list, tuple)) else ()

    known: List[str] = []
    for item in items:
        if not isinstance(item, str):
            invalid_input = True
        elif (code := item.strip()) in _KNOWN:
            known.append(code)
        elif code:
            has_unknown = True
        else:
            invalid_input = True

    secondary = result.get("secondary_intent")
    if isinstance(secondary, str) and (code := secondary.strip()) in _KNOWN:
        known.append(code)
    elif isinstance(secondary, str) and secondary.strip():
        has_unknown = True
    elif secondary is not None and not isinstance(secondary, str):
        invalid_input = True
    known = list(dict.fromkeys(known))
    if not known:
        known = [OTHER_INTENT]
        if primary not in {"out_of_scope", "needs_review"}:
            invalid_input = True
    uncertain_other = known == [OTHER_INTENT] and primary is None

    confidence, confidence_valid = _parse_confidence(result.get("confidence"))
    if not confidence_valid:
        invalid_input = True
    low_confidence = confidence is not None and confidence < 0.5

    reasons = result.get("red_line_reasons")
    reasons_present = _has_text(reasons) if isinstance(reasons, str) else (
        isinstance(reasons, (list, tuple)) and any(_has_text(reason) for reason in reasons)
    )
    has_redline = result.get("red_line") is True or reasons_present
    reason_codes, category_payment = _extract_risk_codes(reasons)

    priority, tier = result.get("priority_level"), result.get("suggested_tier")
    priority_risk = any(isinstance(v, str) and v.strip().lower() == p for v, p in ((priority, "p0"), (tier, "t0")))
    review_reason = _has_text(result.get("review_reason"))
    needs_review = primary == "needs_review"

    risk_codes = [code for code in dict.fromkeys(known + reason_codes) if code in _HIGH_RISK]
    risk_required = bool(
        risk_codes or has_redline or category_payment or primary == "payment_dispute"
        or priority_risk or needs_review or low_confidence or review_reason
        or result.get("requires_human") is True or invalid_input or has_unknown or uncertain_other
    )
    if risk_required and not risk_codes:
        risk_codes = list(known)

    routed: Dict[str, List[str]] = {role: [] for role in ROLE_ORDER}
    for code in known:
        if code == OTHER_INTENT:
            roles = [CATEGORY_ROLE[primary]] if primary in CATEGORY_ROLE else []
        else:
            roles = [CATEGORY_ROLE[cat] for cat in INTENT_CATEGORIES[code] if cat in CATEGORY_ROLE]
        for role in roles:
            routed[role].append(code)
    if risk_required:
        routed["risk"] = list(risk_codes)

    states = {code: _state_for(code, primary, invalid_input or has_unknown) for code in known}
    for code in risk_codes:
        states.setdefault(code, INTENT_STATES[code])
    if has_unknown or not states:
        states[OTHER_INTENT] = "human_review_required"

    flags = {
        "has_redline": has_redline, "priority_risk": priority_risk, "needs_review": needs_review,
        "review_reason": review_reason, "low_confidence": low_confidence, "invalid_primary": invalid_primary,
        "has_unknown": has_unknown, "invalid_input": invalid_input, "input_issue": invalid_input or has_unknown,
    }
    experts: List[Dict[str, Any]] = []
    for role in ROLE_ORDER:
        intents = routed[role]
        if not intents:
            continue
        signals = _RISK_SIGNALS if role == "risk" else _OTHER_SIGNALS
        checks = list(dict.fromkeys((
            *(() if role == "logistics" and intents == ["shipping_coverage"] else ROLE_BASE_CHECKS[role]),
            *(check for code in intents for check in INTENT_CHECKS[code]),
            *(check for flag, check in signals if flags[flag]),
        )))
        experts.append({"role": role, "intents": list(intents), "checks": checks})
    return {"experts": experts, "states": states, "requires_human": risk_required}
