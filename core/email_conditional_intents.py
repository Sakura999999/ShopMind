"""Pure helpers for splitting conditional email intents.

The function in this module only inspects the canonical intent list, the
``raw_roles`` mapping, the per-code raw quote strings, and the source text.
It does not read files, logs, configuration, or any other external state.
"""

from __future__ import annotations

import re
from typing import Any

from core.email_evidence import quote_span


CONDITIONAL_ROLE = "conditional"
SPLITTABLE_CODES = frozenset(
    {"refund_request", "exchange", "return_instructions"}
)


_LOSS_CONDITION = (
    r"if\s+(?:(?:you\s+confirm\s+(?:that\s+)?)?"
    r"(?:it|(?:my|the)\s+(?:parcel|package|shipment))\s+(?:is|was|has\s+been)\s+)?lost"
)
_REFUND_ACTION = r"(?:please\s+)?(?:give\s+me\s+a\s+refund|refund\s+me|issue\s+(?:me\s+)?a\s+refund)"
_LOSS_REFUND = re.compile(
    rf"(?:^|[.!?]\s*)((?:{_LOSS_CONDITION}[, ]+{_REFUND_ACTION}|"
    rf"{_REFUND_ACTION}\s+(?:only\s+)?{_LOSS_CONDITION})(?:[.!?]|$))",
    re.IGNORECASE,
)


def _refund_requires_loss(text, quotes):
    """Correct an active refund role only for an explicit, fully bounded condition."""
    if not isinstance(text, str) or not isinstance(quotes, dict):
        return False
    if len(re.findall(r"\brefund\w*\b", text, re.IGNORECASE)) != 1:
        return False
    match = _LOSS_REFUND.search(text)
    if not match:
        return False
    span, _ = quote_span(text, quotes.get("refund_request"), require_unique=True, trim=False)
    if not span or not match.start(1) <= span[0] < span[1] <= match.end(1):
        return False
    return bool(re.search(r"\brefund\b", text[span[0]:span[1]], re.IGNORECASE))


def split_conditional_intents(
    intents: list[str],
    raw_roles: Any,
    raw_quotes: Any,
    text: str,
    *,
    issues: dict[str, str] | None = None,
) -> tuple[list[str], list[dict[str, Any]], bool]:
    """Split supported conditional intents out of the active intent list.

    ``raw_roles`` must be a dict for any conditional role to be recognized.
    A model-supplied candidate must be in ``intents``, have the role
    ``"conditional"`` (after trimming surrounding whitespace and ignoring case),
    and be one of ``SPLITTABLE_CODES``. A verified loss-contingent refund
    alongside a tracking request also qualifies. Every candidate is
    removed from ``active_codes`` even when its evidence is invalid.

    ``raw_quotes`` is expected to map a code to its raw quote string. A valid
    quote must be a non-blank string of at most 300 characters that occurs
    exactly once in ``text`` and whose half-open span does not overlap an
    already accepted candidate. Candidates are processed in ``intents`` order,
    so the first valid non-overlapping candidate wins.

    Non-splittable codes marked ``"conditional"`` stay active and set
    ``invalid`` to True. Fields for codes not present in ``intents`` are
    ignored. This function does not check overlap against primary or other
    active-intent evidence; that is the caller's responsibility.

    Returns:
        ``(active_codes, alternatives, invalid)`` where each alternative is
        ``{"code": str, "start": int, "end": int}`` and contains no quote text.
    """
    active_codes: list[str] = []
    alternatives: list[dict[str, Any]] = []
    invalid = False

    roles = raw_roles if isinstance(raw_roles, dict) else {}
    conditional_codes = {
        code.strip()
        for code, role in roles.items()
        if isinstance(code, str) and isinstance(role, str)
        and role.strip().lower() == CONDITIONAL_ROLE
    }
    quotes = raw_quotes if isinstance(raw_quotes, dict) else None
    if "refund_request" in intents and "tracking_request" in intents and _refund_requires_loss(text, quotes):
        conditional_codes.add("refund_request")

    accepted_spans: list[tuple[int, int]] = []
    processed_candidates: set[str] = set()

    for code in intents:
        if code not in conditional_codes:
            active_codes.append(code)
            continue

        if code not in SPLITTABLE_CODES:
            # Never drop an unsupported conditional intent; keep it active
            # and flag the input as invalid.
            active_codes.append(code)
            if issues is not None:
                issues.setdefault("conditional", "malformed")
            invalid = True
            continue

        # Supported conditional candidates are always removed from active,
        # regardless of whether their evidence can be accepted.
        if code in processed_candidates:
            continue
        processed_candidates.add(code)

        span, reason = quote_span(
            text, quotes.get(code) if quotes is not None else None,
            accepted_spans, require_unique=True, trim=False,
        )
        if span is None:
            if issues is not None:
                issues.setdefault("conditional", reason)
            invalid = True
            continue

        accepted_spans.append(span)
        start, end = span
        alternatives.append({"code": code, "start": start, "end": end})

    return active_codes, alternatives, invalid
