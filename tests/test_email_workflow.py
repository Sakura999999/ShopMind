import copy
import json

import pytest

from core.email_workflow import (
    ALLOWED_INTENTS,
    FLOWS,
    REVIEW_INTENTS,
    VERSION,
    build_email_workflow,
)


def make_result(intents, attribution=None, evidence=None, **extra):
    payload = {
        "primary_category": "logistics",
        "secondary_intent": intents[0] if intents else None,
        "intents": list(intents),
        "review_reason": "",
        "trace": {
            "intent_attribution": {"items": list(attribution or [])},
            "intent_evidence": {e["code"]: {"start": e["start"], "end": e["end"]} for e in evidence or []},
        },
    }
    payload.update(extra)
    return payload


def req(code):
    return {"code": code, "role": "request", "start": 0, "end": 5}


def ev(code, start=0, end=5):
    return {"code": code, "start": start, "end": end}


def test_request_with_matching_evidence_allows_candidate_tools():
    payload = make_result(
        ["tracking_request"],
        [req("tracking_request")],
        [ev("tracking_request")],
    )
    before = copy.deepcopy(payload)
    workflow = build_email_workflow(payload)

    assert payload == before
    assert set(workflow) == {"version", "review", "steps"}
    assert workflow["version"] == VERSION == "email-sop-v1"
    assert workflow["review"] is False
    assert workflow["steps"] == [{
        "intent": "tracking_request",
        "checks": ["verify_order", "verify_parcel", "check_tracking_status"],
        "tools": ["shopify_read", "yunexpress_read"],
    }]


@pytest.mark.parametrize("role", ["conditional", "cause", "unknown", "REQUESTED"])
def test_non_request_roles_never_allow_tools(role):
    payload = make_result(
        ["tracking_request"],
        [{"code": "tracking_request", "role": role}],
        [ev("tracking_request")],
    )
    workflow = build_email_workflow(payload)
    assert workflow["review"] is True
    assert workflow["steps"] == []


@pytest.mark.parametrize("role", ["risk", "RISK"])
def test_risk_role_forces_manual_review(role):
    payload = make_result(
        ["tracking_request"],
        [{"code": "tracking_request", "role": role}],
        [ev("tracking_request")],
    )
    workflow = build_email_workflow(payload)
    assert workflow == {"version": "email-sop-v1", "review": True, "steps": []}


@pytest.mark.parametrize("evidence", [
    {"code": "tracking_request", "start": 0, "end": 0},
    {"code": "tracking_request", "start": -1, "end": 2},
    {"code": "tracking_request", "start": 3, "end": 2},
    {"code": "tracking_request", "start": 0, "end": True},
    {"code": "tracking_request", "start": "0", "end": 2},
    {"code": "delay", "start": 0, "end": 2},
])
def test_invalid_or_mismatched_evidence_never_allows_tools(evidence):
    payload = make_result(
        ["tracking_request"],
        [req("tracking_request")],
        [evidence],
    )
    workflow = build_email_workflow(payload)
    assert workflow["review"] is True
    assert workflow["steps"] == []


def test_missing_trace_is_safe_and_read_only():
    payload = {
        "primary_category": "logistics",
        "secondary_intent": None,
        "intents": ["tracking_request"],
        "review_reason": "",
    }
    workflow = build_email_workflow(payload)
    assert workflow["review"] is True
    assert workflow["steps"] == []


def test_request_and_evidence_must_match_same_code():
    payload = make_result(
        ["tracking_request", "delay"],
        [req("tracking_request"), req("delay")],
        [ev("tracking_request")],
    )
    workflow = build_email_workflow(payload)
    by_intent = {step["intent"]: step for step in workflow["steps"]}
    assert by_intent["tracking_request"]["tools"] == ["shopify_read", "yunexpress_read"]
    assert "delay" not in by_intent


@pytest.mark.parametrize("intent", [
    "delivered_not_received",
    "chargeback",
    "dispute",
    "unauthorized_transaction",
    "fraud",
    "bank_dispute",
    "legal_action",
    "consumer_protection",
    "duplicate_charge",
    "safety_allergy",
    "public_exposure",
    "address_change",
    "other",
])
def test_manual_review_intents_have_no_steps(intent):
    payload = make_result([intent], [req(intent)], [ev(intent)])
    workflow = build_email_workflow(payload)
    assert workflow == {"version": "email-sop-v1", "review": True, "steps": []}


def test_unknown_intent_is_manual_and_not_echoed():
    sentinel = "free_text_intent_sentinel"
    payload = make_result([sentinel], [req(sentinel)], [ev(sentinel)])
    workflow = build_email_workflow(payload)
    assert workflow["review"] is True
    assert workflow["steps"] == []
    assert sentinel not in json.dumps(workflow)


def test_needs_review_flag_forces_manual_review():
    payload = make_result(
        ["tracking_request"],
        [req("tracking_request")],
        [ev("tracking_request")],
        needs_review=True,
    )
    workflow = build_email_workflow(payload)
    assert workflow == {"version": "email-sop-v1", "review": True, "steps": []}


def test_trace_needs_review_flag_forces_manual_review():
    payload = make_result(
        ["tracking_request"],
        [req("tracking_request")],
        [ev("tracking_request")],
    )
    payload["trace"]["needs_review"] = True
    workflow = build_email_workflow(payload)
    assert workflow == {"version": "email-sop-v1", "review": True, "steps": []}


def test_review_reason_forces_manual_review_without_echo():
    sentinel = "private_review_reason_sentinel"
    payload = make_result(
        ["tracking_request"],
        [req("tracking_request")],
        [ev("tracking_request")],
        review_reason=sentinel,
    )
    workflow = build_email_workflow(payload)
    assert workflow["review"] is True
    assert workflow["steps"] == []
    assert sentinel not in json.dumps(workflow)


def test_shipping_coverage_is_policy_only():
    payload = make_result(
        ["shipping_coverage"],
        [req("shipping_coverage")],
        [ev("shipping_coverage")],
    )
    workflow = build_email_workflow(payload)
    assert workflow["steps"] == [{
        "intent": "shipping_coverage",
        "checks": ["check_shipping_policy"],
        "tools": [],
    }]


@pytest.mark.parametrize("intent", [
    "tracking_request",
    "no_tracking_update",
    "delay",
    "lost_parcel",
    "returned_to_sender",
    "customs",
    "pickup",
    "delivery_estimate",
    "missing_item",
])
def test_logistics_verifies_order_and_parcel_before_tracking(intent):
    payload = make_result([intent], [req(intent)], [ev(intent)])
    workflow = build_email_workflow(payload)
    step = workflow["steps"][0]
    assert step["checks"][:2] == ["verify_order", "verify_parcel"]
    assert step["tools"] == ["shopify_read", "yunexpress_read"]


def _checks(intent):
    payload = make_result([intent], [req(intent)], [ev(intent)])
    return build_email_workflow(payload)["steps"][0]["checks"]


@pytest.mark.parametrize("left,right", [
    ("refund_status", "refund_request"),
    ("refund_request", "return_instructions"),
    ("return_instructions", "exchange"),
    ("exchange", "quality_defect"),
    ("quality_defect", "wrong_item"),
    ("wrong_item", "damaged_item"),
    ("service_attitude", "slow_response"),
    ("slow_response", "packaging"),
    ("packaging", "unresolved_issue"),
])
def test_related_flows_have_distinct_checks(left, right):
    assert _checks(left) != _checks(right)


def test_catalog_covers_only_allowed_intents_and_tools():
    assert set(FLOWS) | set(REVIEW_INTENTS) == set(ALLOWED_INTENTS)
    assert not (set(FLOWS) & set(REVIEW_INTENTS))
    for checks, tools in FLOWS.values():
        assert checks
        assert set(tools) <= {"shopify_read", "yunexpress_read"}


@pytest.mark.parametrize("intent", sorted(FLOWS))
def test_every_flow_builds_expected_step(intent):
    payload = make_result([intent], [req(intent)], [ev(intent)])
    workflow = build_email_workflow(payload)
    checks, tools = FLOWS[intent]
    assert workflow["review"] is False
    assert workflow["steps"] == [{
        "intent": intent,
        "checks": list(checks),
        "tools": list(tools),
    }]


def test_no_refund_ratio_or_auto_send_codes():
    payload = make_result(
        ["refund_request"],
        [req("refund_request")],
        [ev("refund_request")],
    )
    workflow = build_email_workflow(payload)
    dumped = json.dumps(workflow)
    assert "ratio" not in dumped
    assert "send" not in dumped
    assert set(workflow["steps"][0]["tools"]) <= {"shopify_read", "yunexpress_read"}


@pytest.mark.parametrize("update", [
    {"expert_plan": {"requires_human": True}},
    {"conditional_intents": [{"code": "refund_request"}]},
    {"intent_attribution": {"items": [req("tracking_request"), {"code": "tracking_request", "role": "cause"}]}},
])
def test_expert_hold_or_ambiguous_attribution_cannot_suggest_tools(update):
    payload = make_result(["tracking_request"], [req("tracking_request")], [ev("tracking_request")])
    payload["trace"].update(update)
    assert build_email_workflow(payload) == {"version": VERSION, "review": True, "steps": []}


@pytest.mark.parametrize("override", [
    {"primary_category": "invalid"},
    {"trace": {"intent_attribution": {"items": [req("tracking_request"), {"code": None, "role": "risk"}]},
               "intent_evidence": {"tracking_request": {"start": 0, "end": 5}}}},
    {"trace": {"intent_attribution": {"items": [req("tracking_request")]},
               "intent_evidence": {"tracking_request": {"start": 1, "end": 5}}}},
])
def test_inconsistent_risk_or_offsets_cannot_authorize_a_check(override):
    payload = make_result(["tracking_request"], [req("tracking_request")], [ev("tracking_request")])
    payload.update(override)
    assert build_email_workflow(payload) == {"version": VERSION, "review": True, "steps": []}
