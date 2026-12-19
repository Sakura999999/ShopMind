"""Read-only email SOP suggestions derived from ShopMind traces."""

from core.intent_classify import HIGH_RISK_INTENTS, PRIMARY_CATEGORIES, SECONDARY_INTENTS

VERSION = "email-sop-v1"
ALLOWED_INTENTS = frozenset(SECONDARY_INTENTS)

REVIEW_INTENTS = frozenset(HIGH_RISK_INTENTS) | {"address_change", "other"}

ORDER = ("shopify_read",)
TRACK = ("shopify_read", "yunexpress_read")

FLOWS = {
    "size_fit": (("check_size_guide", "check_return_exchange_policy"), ()),
    "quality_defect": (("verify_order", "request_photo_evidence", "check_quality_policy"), ORDER),
    "wrong_item": (("verify_order", "request_item_evidence", "check_fulfillment_policy"), ORDER),
    "damaged_item": (("verify_order", "request_damage_evidence", "check_quality_policy"), ORDER),
    "no_longer_needed": (("check_return_policy", "check_return_window"), ()),
    "exchange": (("verify_order", "check_exchange_policy", "check_item_availability"), ORDER),
    "refund_status": (("verify_order", "check_refund_status"), ORDER),
    "refund_amount_dispute": (("verify_order", "check_refund_amount", "check_payment_records"), ORDER),
    "return_instructions": (("check_return_policy", "check_return_instructions"), ()),
    "return_shipping_fee": (("check_return_policy", "check_return_shipping_fee"), ()),
    "refund_request": (("verify_order", "check_return_policy", "check_refund_eligibility"), ORDER),
    "no_tracking_update": (("verify_order", "verify_parcel", "check_tracking_status", "check_shipping_policy"), TRACK),
    "delay": (("verify_order", "verify_parcel", "check_tracking_status", "check_delivery_estimate"), TRACK),
    "lost_parcel": (("verify_order", "verify_parcel", "check_tracking_status", "check_carrier_claim_policy"), TRACK),
    "returned_to_sender": (("verify_order", "verify_parcel", "check_return_to_sender"), TRACK),
    "customs": (("verify_order", "verify_parcel", "check_customs_status"), TRACK),
    "pickup": (("verify_order", "verify_parcel", "check_pickup_status"), TRACK),
    "tracking_request": (("verify_order", "verify_parcel", "check_tracking_status"), TRACK),
    "delivery_estimate": (("verify_order", "verify_parcel", "check_delivery_estimate"), TRACK),
    "shipping_coverage": (("check_shipping_policy",), ()),
    "missing_item": (("verify_order", "verify_parcel", "check_packing_list"), TRACK),
    "service_attitude": (("check_service_record", "check_escalation_policy"), ()),
    "slow_response": (("check_response_time", "check_service_policy"), ()),
    "packaging": (("check_packaging_standard", "check_quality_policy"), ()),
    "unresolved_issue": (("check_resolution_history", "check_escalation_policy"), ()),
}


def _valid_offset(value):
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _valid_span(item):
    if not isinstance(item, dict):
        return None
    start = item.get("start")
    end = item.get("end")
    if not _valid_offset(start) or not _valid_offset(end) or start >= end:
        return None
    return (start, end)


def _collect_codes(result):
    codes = []

    def add(value):
        if isinstance(value, str) and value and value not in codes:
            codes.append(value)

    add(result.get("secondary_intent"))
    intents = result.get("intents")
    if isinstance(intents, list):
        for value in intents:
            add(value)
    return codes


def build_email_workflow(result: dict) -> dict:
    if not isinstance(result, dict):
        return {"version": VERSION, "review": True, "steps": []}

    trace = result.get("trace")
    if not isinstance(trace, dict):
        trace = {}

    plan = trace.get("expert_plan")
    codes = _collect_codes(result)
    primary = result.get("primary_category")

    review = (
        not codes
        or not isinstance(primary, str)
        or primary not in PRIMARY_CATEGORIES
        or primary in {"payment_dispute", "needs_review", "out_of_scope"}
        or any(code not in ALLOWED_INTENTS for code in codes)
        or any(code in REVIEW_INTENTS for code in codes)
        or result.get("red_line") is True
        or bool(trace.get("evidence_issues") or trace.get("role_issues"))
        or bool(result.get("needs_review"))
        or bool(trace.get("needs_review"))
        or bool(trace.get("conditional_intents"))
        or (isinstance(plan, dict) and plan.get("requires_human") is True)
        or bool(result.get("review_reason"))
    )

    requests = {}
    attributed = set()
    attribution = trace.get("intent_attribution")
    items = attribution.get("items") if isinstance(attribution, dict) else None

    if isinstance(items, list):
        for item in items:
            if not isinstance(item, dict):
                review = True
                continue

            role = item.get("role")
            code = item.get("code")

            if not isinstance(role, str) or not isinstance(code, str) or not code:
                review = True
                continue

            if code in attributed:
                review = True
                continue
            attributed.add(code)

            role = role.strip().lower()
            if role == "risk":
                review = True
            elif role == "request":
                span = _valid_span(item)
                if span is not None:
                    requests[code] = span
            elif role not in {"cause", "unknown"}:
                review = True

    evidence_spans = {}
    evidence = trace.get("intent_evidence")
    if isinstance(evidence, dict):
        for code, item in evidence.items():
            if not isinstance(code, str):
                continue
            span = _valid_span(item)
            if span is not None:
                evidence_spans[code] = span

    if review:
        return {"version": VERSION, "review": True, "steps": []}

    steps = []
    for code in codes:
        if code not in requests:
            continue
        if evidence_spans.get(code) != requests[code]:
            continue

        flow = FLOWS.get(code)
        if flow is None:
            return {"version": VERSION, "review": True, "steps": []}

        checks, tools = flow
        steps.append({
            "intent": code,
            "checks": list(checks),
            "tools": list(tools),
        })

    if not steps:
        return {"version": VERSION, "review": True, "steps": []}

    return {"version": VERSION, "review": False, "steps": steps}
