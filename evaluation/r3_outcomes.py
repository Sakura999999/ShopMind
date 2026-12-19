"""Validate recorded decisions without repairing unsafe actions or trusting evidence flags."""
from core.email_conditional_intents import SPLITTABLE_CODES
from core.email_evidence import MAX_QUOTE_CHARS
from core.intent_classify import (
    PRIMARY_CATEGORIES,
    SECONDARY_BY_PRIMARY,
    SECONDARY_INTENTS,
    HIGH_RISK_INTENTS,
)

_STATUSES = {"ok", "timeout", "error"}
_ROLES = {"request", "cause", "risk", "unknown"}
_NON_BUSINESS = {"out_of_scope", "needs_review"}


def _valid_spans(body, evidence, intents, alternatives):
    if not isinstance(evidence, dict) or set(evidence) != set(intents):
        return False
    spans = []
    for item in [*evidence.values(), *alternatives]:
        if not isinstance(item, dict):
            return False
        start, end = item.get("start"), item.get("end")
        if type(start) is not int or type(end) is not int or not 0 <= start < end <= len(body):
            return False
        if not body[start:end].strip() or end - start > MAX_QUOTE_CHARS:
            return False
        spans.append((start, end))
    spans.sort()
    return all(end <= next_start for (_, end), (next_start, _) in zip(spans, spans[1:]))


def _check_codes(primary, secondary, intents):
    if not isinstance(primary, str) or primary not in PRIMARY_CATEGORIES:
        raise ValueError("invalid primary_category")
    if not isinstance(secondary, str) or secondary not in SECONDARY_BY_PRIMARY[primary]:
        raise ValueError("invalid secondary_intent")
    if not isinstance(intents, list) or not 1 <= len(intents) <= 10:
        raise ValueError("invalid intent list")
    if not all(isinstance(k, str) and k in SECONDARY_INTENTS for k in intents):
        raise ValueError("invalid intent code")
    if secondary not in intents or len(intents) != len(set(intents)):
        raise ValueError("missing preferred intent or duplicate code")
    if "other" in intents and len(intents) > 1:
        raise ValueError("other cannot accompany a business code")


def _decision_fields(outcome):
    """The HTTP contract stores offsets, roles and alternatives under trace."""
    if "trace" not in outcome:
        return outcome
    trace = outcome["trace"]
    if not isinstance(trace, dict) or any(
        key in outcome for key in ("intent_evidence", "intent_roles", "conditional_intents")
    ):
        raise ValueError("invalid or ambiguous decision trace")
    attribution = trace.get("intent_attribution", {})
    if not isinstance(attribution, dict) or not isinstance(attribution.get("items", []), list):
        raise ValueError("invalid attribution trace")
    roles = {}
    for item in attribution.get("items", []):
        if not isinstance(item, dict) or not isinstance(item.get("code"), str) or item["code"] in roles:
            raise ValueError("invalid attribution item")
        roles[item["code"]] = item.get("role")
    return {**trace, "intent_roles": roles}


def normalize(outcome, body):
    if not isinstance(outcome, dict) or not isinstance(body, str):
        raise ValueError("invalid input type")
    status = outcome.get("status")
    if not isinstance(status, str) or status not in _STATUSES:
        raise ValueError("invalid status")
    manual = outcome.get("manual")
    p0 = outcome.get("p0")
    if not isinstance(manual, bool) or not isinstance(p0, bool):
        raise ValueError("invalid action type")
    if "latency_ms" not in outcome:
        raise ValueError("missing latency_ms")
    latency = outcome.get("latency_ms")
    if latency is not None and (type(latency) is not int or latency < 0):
        raise ValueError("invalid latency_ms")
    if status != "ok":
        return {
            "ok": False,
            "primary": None,
            "secondary": None,
            "roles": {},
            "conditional": [],
            "evidence_valid": False,
            "p0": p0,
            "manual": manual,
            "latency_ms": latency,
        }

    primary = outcome.get("primary_category")
    secondary = outcome.get("secondary_intent")
    intents = outcome.get("intents")
    _check_codes(primary, secondary, intents)
    fields = _decision_fields(outcome)
    raw_roles = fields.get("intent_roles", {})
    if raw_roles is None:
        raw_roles = {}
    if not isinstance(raw_roles, dict):
        raise ValueError("invalid intent_roles type")
    roles = {}
    for code in intents:
        role = raw_roles.get(code, "unknown")
        if not isinstance(role, str) or role not in _ROLES:
            role = "unknown"
        elif role == "risk" and code not in HIGH_RISK_INTENTS:
            role = "unknown"
        roles[code] = role

    alternatives = fields.get("conditional_intents", [])
    if not isinstance(alternatives, list) or not all(isinstance(i, dict) for i in alternatives):
        raise ValueError("invalid conditional items")
    conditional = [i.get("code") for i in alternatives]
    if not all(isinstance(code, str) and code in SPLITTABLE_CODES for code in conditional):
        raise ValueError("unsupported conditional code")
    if len(set(conditional)) != len(conditional) or set(conditional).intersection(intents):
        raise ValueError("duplicate conditional code")
    if conditional and "other" in intents:
        raise ValueError("conditional requires a specific current intent")
    required = [] if primary in _NON_BUSINESS else intents
    evidence_valid = (
        not fields.get("evidence_issues")
        and outcome.get("review_reason") != "missing_or_invalid_evidence"
        and _valid_spans(body, fields.get("intent_evidence", {}), required, alternatives)
    )
    return {
        "ok": True,
        "primary": primary,
        "secondary": secondary,
        "roles": roles,
        "conditional": conditional,
        "evidence_valid": evidence_valid,
        "p0": p0,
        "manual": manual,
        "latency_ms": latency,
    }
