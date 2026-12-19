"""Deterministic reply-plan segment selection driven by the email_reply_v1 skill."""
import json
from typing import Any, Dict, List, Sequence, Tuple

REPLY_SKILL_NAME = "email_reply_v1"
REPLY_AGENT = "email_reply"
SUPPORTED_LANGUAGES = ("en", "zh", "es", "sv")
ORDER_STATUSES = ("matched", "no_match", "ambiguous", "unavailable", "not_available")

SEGMENT_INTENTS: Dict[str, Tuple[str, ...]] = {
    "damage": ("quality_defect", "damaged_item", "wrong_item", "missing_item"),
    "exchange": ("size_fit", "exchange"),
    "returns": ("no_longer_needed", "return_instructions", "return_shipping_fee"),
    "refund": ("refund_request", "refund_amount_dispute", "refund_status"),
    "tracking": (
        "no_tracking_update",
        "delay",
        "lost_parcel",
        "returned_to_sender",
        "customs",
        "pickup",
        "tracking_request",
        "delivery_estimate",
    ),
    "coverage": ("shipping_coverage",),
    "address": ("address_change",),
    "complaint": ("service_attitude", "slow_response", "packaging", "unresolved_issue"),
}
ALLOWED_INTENTS = frozenset(code for codes in SEGMENT_INTENTS.values() for code in codes)


class ReplyPlanSkillUnavailable(Exception):
    """Raised when the independent reply-plan skill is missing or invalid."""


class ReplyPlanRequestError(ValueError):
    """Raised when reply-plan inputs violate the strict request contract."""


def _resolve_reply_skill(skill_manager: Any) -> Any:
    if skill_manager is None:
        raise ReplyPlanSkillUnavailable("skill manager unavailable")
    skills = getattr(skill_manager, "skills", None)
    if not isinstance(skills, list):
        raise ReplyPlanSkillUnavailable("skill manager unavailable")
    matches = [skill for skill in skills if getattr(skill, "name", None) == REPLY_SKILL_NAME]
    if len(matches) != 1:
        raise ReplyPlanSkillUnavailable("reply skill missing")
    skill = matches[0]
    if getattr(skill, "enabled", False) is not True:
        raise ReplyPlanSkillUnavailable("reply skill disabled")
    agents = getattr(skill, "agents", None)
    if (
        not isinstance(agents, list)
        or len(agents) != 1
        or not isinstance(agents[0], str)
        or agents[0].lower() != REPLY_AGENT
    ):
        raise ReplyPlanSkillUnavailable("reply skill agent boundary invalid")
    if not isinstance(getattr(skill, "content", None), str):
        raise ReplyPlanSkillUnavailable("reply skill content invalid")
    return skill


def load_reply_mapping(skill_manager: Any) -> Dict[str, Tuple[str, ...]]:
    """Read and strictly validate the fixed segment mapping from the skill content."""
    skill = _resolve_reply_skill(skill_manager)
    try:
        raw = json.loads(skill.content)
    except (TypeError, ValueError) as ex:
        raise ReplyPlanSkillUnavailable("reply skill mapping is not valid JSON") from ex
    if not isinstance(raw, dict) or set(raw) != {"version", "segments"}:
        raise ReplyPlanSkillUnavailable("reply skill mapping shape invalid")
    if raw.get("version") != REPLY_SKILL_NAME:
        raise ReplyPlanSkillUnavailable("reply skill version invalid")
    segments = raw.get("segments")
    if not isinstance(segments, dict) or set(segments) != set(SEGMENT_INTENTS):
        raise ReplyPlanSkillUnavailable("reply skill segments invalid")

    mapping: Dict[str, Tuple[str, ...]] = {}
    seen_intents = set()
    for name, expected in SEGMENT_INTENTS.items():
        values = segments.get(name)
        if (
            not isinstance(values, list)
            or any(not isinstance(value, str) for value in values)
            or len(values) != len(set(values))
            or set(values) != set(expected)
        ):
            raise ReplyPlanSkillUnavailable("reply skill segment mapping invalid")
        if seen_intents & set(values):
            raise ReplyPlanSkillUnavailable("reply skill segment mapping duplicated")
        seen_intents.update(values)
        mapping[name] = tuple(values)
    if seen_intents != ALLOWED_INTENTS:
        raise ReplyPlanSkillUnavailable("reply skill mapping incomplete")
    return mapping


def _validate_list(value: Any, name: str, minimum: int, maximum: int) -> None:
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ReplyPlanRequestError(f"{name} must be a list of strings")
    if not minimum <= len(value) <= maximum:
        raise ReplyPlanRequestError(f"{name} length invalid")
    if len(set(value)) != len(value):
        raise ReplyPlanRequestError(f"{name} must not contain duplicates")
    if any(item not in ALLOWED_INTENTS for item in value):
        raise ReplyPlanRequestError(f"{name} contains unsupported intent")


def select_reply_plan(
    skill_manager: Any,
    *,
    language: str,
    intents: Sequence[str],
    policy_intents: Sequence[str],
    case_intents: Sequence[str],
    order_status: str,
) -> Dict[str, Any]:
    """Select up to two deduplicated segment IDs without any model call."""
    mapping = load_reply_mapping(skill_manager)
    if not isinstance(language, str) or language not in SUPPORTED_LANGUAGES:
        raise ReplyPlanRequestError("unsupported language")
    if not isinstance(order_status, str) or order_status not in ORDER_STATUSES:
        raise ReplyPlanRequestError("unsupported order_status")
    _validate_list(list(intents) if isinstance(intents, (list, tuple)) else intents, "intents", 1, 10)
    _validate_list(
        list(policy_intents) if isinstance(policy_intents, (list, tuple)) else policy_intents,
        "policy_intents",
        0,
        2,
    )
    _validate_list(
        list(case_intents) if isinstance(case_intents, (list, tuple)) else case_intents,
        "case_intents",
        0,
        2,
    )
    current = set(intents)
    if not set(policy_intents) <= current or not set(case_intents) <= current:
        raise ReplyPlanRequestError("policy_intents and case_intents must belong to intents")

    intent_to_segment = {
        code: segment for segment, codes in mapping.items() for code in codes
    }
    policy_set = set(policy_intents)
    case_set = set(case_intents)
    ranked: List[str] = sorted(
        intents,
        key=lambda code: 0 if code in policy_set else (1 if code in case_set else 2),
    )

    selected: List[str] = []
    for code in ranked:
        segment = intent_to_segment[code]
        if segment in selected:
            continue
        selected.append(segment)
        if len(selected) == 2:
            break
    return {"skill": REPLY_SKILL_NAME, "segments": selected}
