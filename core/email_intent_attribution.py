"""Read-only clause attribution for email intent tracking.

These helpers only describe where already-decided business intents occur; they
never change classification, priority, routing, or review decisions.
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Dict, List, Tuple

from core import intent_classify

_PUNCTUATION = frozenset(".,!?;:，。！？；：、…．")
_CLOSERS = frozenset("\"'”’」』）)]}")
_NEWLINES = frozenset("\r\n")
_PROTECTED_DOTS = frozenset(".．")
_BUSINESS_INTENTS = frozenset(intent_classify.SECONDARY_INTENTS) - {intent_classify.OTHER_INTENT}
_MODEL_ROLES = frozenset({"request", "cause"})
_UNKNOWN_ROLE = "unknown"


def _is_protected_dot(text: str, index: int) -> bool:
    """Decimal points and dots inside words/domains are not clause boundaries."""
    before = text[index - 1] if index > 0 else ""
    after = text[index + 1] if index + 1 < len(text) else ""
    if before.isalnum() and after.isalnum():
        return True
    return after.isdigit() and not before.isalnum()


def _absorb_punctuation(text: str, index: int) -> int:
    """Keep a trailing punctuation run (and closing quotes) with the clause."""
    length = len(text)
    while index < length:
        char = text[index]
        if char in _NEWLINES:
            break
        if char in _PUNCTUATION and not (
            char in _PROTECTED_DOTS and _is_protected_dot(text, index)
        ):
            index += 1
            continue
        if char in _CLOSERS and index > 0 and text[index - 1] in _PUNCTUATION:
            index += 1
            continue
        break
    return index


def split_clauses(text: str) -> List[Tuple[int, int]]:
    """Return whitespace-trimmed ``(start, end)`` spans split on CJK/Latin punctuation and newlines.

    Trailing punctuation stays inside the span. Decimal points and dots inside
    words or domains do not split. Offsets refer to the original ``text``.
    """
    if not isinstance(text, str) or not text:
        return []

    clauses: List[Tuple[int, int]] = []
    length = len(text)
    cursor = 0
    while cursor < length:
        while cursor < length and text[cursor].isspace():
            cursor += 1
        if cursor >= length:
            break

        start = cursor
        next_cursor = cursor
        end = length
        while cursor < length:
            char = text[cursor]
            if char in _NEWLINES:
                end = cursor
                next_cursor = cursor + 1
                break
            if char in _PUNCTUATION and not (
                char in _PROTECTED_DOTS and _is_protected_dot(text, cursor)
            ):
                end = _absorb_punctuation(text, cursor + 1)
                next_cursor = end
                break
            cursor += 1
        else:
            next_cursor = length

        while end > start and text[end - 1].isspace():
            end -= 1
        if end > start:
            clauses.append((start, end))
        cursor = next_cursor

    return clauses


def _valid_span(span: Any, text_length: int) -> Tuple[int, int] | None:
    if not isinstance(span, Mapping):
        return None
    start = span.get("start")
    end = span.get("end")
    # bool is an int subclass; type() rejects it as an index.
    if type(start) is not int or type(end) is not int:
        return None
    if start < 0 or end <= start or end > text_length:
        return None
    return start, end


def _role_for(code: str, roles: object) -> str:
    if code in intent_classify.HIGH_RISK_INTENTS:
        return "risk"
    if not isinstance(roles, Mapping):
        return _UNKNOWN_ROLE
    value = roles.get(code)
    if not isinstance(value, str):
        return _UNKNOWN_ROLE
    value = value.strip().lower()
    # Non-high-risk intents may not self-escalate to risk.
    return value if value in _MODEL_ROLES else _UNKNOWN_ROLE


def _clause_index(clauses: List[Tuple[int, int]], start: int, end: int) -> int | None:
    for index, (clause_start, clause_end) in enumerate(clauses):
        if clause_start <= start and end <= clause_end:
            return index
    return None


def attribute_intents(text: str, result: dict, roles: object) -> dict:
    """Attribute business intents to clauses without mutating ``result`` or echoing text.

    Only known non-``other`` intents are handled. Evidence that is missing,
    out of bounds, has bool indices, or overlaps an earlier accepted span is
    listed in ``unattributed``. Valid cross-clause evidence keeps
    ``clause_index=None``. High-risk intents always get ``role="risk"``.
    """
    source = text if isinstance(text, str) else ""
    if not isinstance(result, dict):
        return {"items": [], "unattributed": []}

    clauses = split_clauses(source)
    raw_intents = result.get("intents")
    if isinstance(raw_intents, str):
        raw_intents = [raw_intents]
    elif not isinstance(raw_intents, (list, tuple)):
        raw_intents = []

    codes: List[str] = []
    for item in raw_intents:
        if not isinstance(item, str):
            continue
        code = item.strip()
        if code in _BUSINESS_INTENTS and code not in codes:
            codes.append(code)

    evidence = result.get("intent_evidence")
    evidence = evidence if isinstance(evidence, Mapping) else {}
    secondary = result.get("secondary_intent")
    preferred_code = secondary.strip() if isinstance(secondary, str) else None

    items: List[Dict[str, Any]] = []
    unattributed: List[str] = []
    used_spans: List[Tuple[int, int]] = []
    for code in codes:
        span = _valid_span(evidence.get(code), len(source))
        if span is None:
            unattributed.append(code)
            continue
        start, end = span
        if any(start < used_end and used_start < end for used_start, used_end in used_spans):
            unattributed.append(code)
            continue
        used_spans.append(span)
        items.append(
            {
                "code": code,
                "role": _role_for(code, roles),
                "clause_index": _clause_index(clauses, start, end),
                "start": start,
                "end": end,
                "preferred": code == preferred_code,
            }
        )

    return {"items": items, "unattributed": unattributed}
