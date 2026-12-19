"""Offline, store-scoped case router for email triage.

Reads only an operator-reviewed, non-sensitive case JSON file configured by
``SHOPMIND_EMAIL_CASES_FILE`` using the single formal schema::

    {"version": 1, "cases": [
        {"id": "thanks-1", "approved": true, "scope": "12:34",
         "text": "Thank you!", "intent": "out_of_scope"}
    ]}

Lexical recall is advisory trace-only data; the exact-match shortcut can skip
the LLM only for a tiny literal English pure-thanks whitelist backed by an
approved, non-conflicting out_of_scope case in the caller's exact canonical
scope (positive integers ``a:b``). Invalid scopes never touch the file. Every
failure falls back to ``None`` so callers can use the normal LLM classifier.
"""
import json
import os
import re
import stat
import threading
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

from core.intent_classify import (
    OTHER_INTENT,
    PRIMARY_CATEGORIES,
    SECONDARY_INTENTS,
    resolve_priority,
    resolve_tier,
)

CASES_FILE_ENV = "SHOPMIND_EMAIL_CASES_FILE"
EXACT_ENABLED_ENV = "SHOPMIND_EMAIL_EXACT_ENABLED"
MAX_CASES_FILE_BYTES = 256 * 1024
MAX_CASES_FILE_SIZE = MAX_CASES_FILE_BYTES

# Deliberately tiny literal whitelist: standalone pure thanks only, no extra
# sentences, requests, or order references.
PURE_THANKS_WHITELIST = frozenset({
    "Thank you!",
    "Thank you.",
    "Thank you",
    "Thank you very much!",
    "Thank you very much.",
    "Thanks!",
    "Thanks.",
    "Thanks",
    "Thanks a lot!",
    "Many thanks!",
})

_CASE_KEYS = frozenset({"id", "approved", "scope", "text", "intent"})
_ALLOWED_INTENTS = (
    frozenset(PRIMARY_CATEGORIES) | frozenset(SECONDARY_INTENTS) | {OTHER_INTENT}
)
_CASE_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}")
_SCOPE_RE = re.compile(r"[1-9][0-9]*:[1-9][0-9]*")
_WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)
_CACHE_LOCK = threading.Lock()
_CACHE: Dict[str, Any] = {"key": None, "status": "unloaded", "cases": ()}


@dataclass(frozen=True)
class _Case:
    id: str
    scope: str
    intent: str
    text: str


def _is_valid_scope(value: Any) -> bool:
    return isinstance(value, str) and _SCOPE_RE.fullmatch(value) is not None


def _normalize_case(raw: Any) -> Optional[_Case]:
    if not isinstance(raw, dict) or set(raw) != _CASE_KEYS:
        return None
    if raw.get("approved") is not True:
        return None

    case_id = raw.get("id")
    if not isinstance(case_id, str) or _CASE_ID_RE.fullmatch(case_id) is None:
        return None

    case_scope = raw.get("scope")
    if not _is_valid_scope(case_scope):
        return None

    intent = raw.get("intent")
    if not isinstance(intent, str) or intent not in _ALLOWED_INTENTS:
        return None

    text = raw.get("text")
    if not isinstance(text, str) or not text.strip():
        return None

    return _Case(id=case_id, scope=case_scope, intent=intent, text=text)


def _normalize_cases(data: Any) -> Tuple[_Case, ...]:
    if not isinstance(data, dict) or set(data) != {"version", "cases"}:
        raise ValueError("invalid cases document")
    version = data.get("version")
    if type(version) is not int or version != 1:
        raise ValueError("unsupported cases version")
    raw_cases = data.get("cases")
    if not isinstance(raw_cases, list):
        raise ValueError("cases must be a list")

    cases = []
    for raw in raw_cases:
        case = _normalize_case(raw)
        if case is not None:
            cases.append(case)
    return tuple(cases)


def _load_approved_cases() -> Tuple[str, Tuple[_Case, ...]]:
    raw_path = os.getenv(CASES_FILE_ENV)
    if not isinstance(raw_path, str):
        return "disabled", ()
    path = raw_path.strip()
    if not path:
        return "disabled", ()

    try:
        st = os.stat(path)
    except FileNotFoundError:
        return "missing", ()
    except OSError:
        return "unreadable", ()
    if not stat.S_ISREG(st.st_mode):
        return "invalid", ()
    if st.st_size > MAX_CASES_FILE_BYTES:
        return "too_large", ()

    key = (path, st.st_mtime_ns)
    with _CACHE_LOCK:
        if _CACHE.get("key") == key:
            return _CACHE.get("status", "invalid"), tuple(_CACHE.get("cases", ()))

    status = "invalid"
    cases: Tuple[_Case, ...] = ()
    try:
        with open(path, "rb") as handle:
            fst = os.fstat(handle.fileno())
            if not stat.S_ISREG(fst.st_mode):
                status = "invalid"
            elif fst.st_size > MAX_CASES_FILE_BYTES:
                status = "too_large"
            else:
                raw = handle.read(MAX_CASES_FILE_BYTES + 1)
                if len(raw) > MAX_CASES_FILE_BYTES:
                    status = "too_large"
                else:
                    try:
                        data = json.loads(raw.decode("utf-8"))
                        cases = _normalize_cases(data)
                        status = "loaded"
                    except (UnicodeDecodeError, json.JSONDecodeError, ValueError, TypeError, RecursionError):
                        status, cases = "invalid", ()
    except OSError:
        status, cases = "unreadable", ()

    with _CACHE_LOCK:
        _CACHE["key"] = key
        _CACHE["status"] = status
        _CACHE["cases"] = cases if status == "loaded" else ()

    return status, cases if status == "loaded" else ()


def _filter_scope(cases: Tuple[_Case, ...], scope: Any) -> Tuple[_Case, ...]:
    if not _is_valid_scope(scope):
        return ()
    return tuple(case for case in cases if case.scope == scope)


def _tokens(value: str) -> frozenset:
    return frozenset(_WORD_RE.findall(value.casefold()))


def _recall(text: Any, subject: Any, reply_context: Any, cases: Tuple[_Case, ...]) -> list:
    parts = [
        value for value in (subject, text, reply_context)
        if isinstance(value, str) and value.strip()
    ]
    query_tokens = _tokens(" ".join(parts))
    if not query_tokens:
        return []

    scored = []
    for index, case in enumerate(cases):
        case_tokens = _tokens(case.text)
        if not case_tokens:
            continue
        union = query_tokens | case_tokens
        if not union:
            continue
        score = len(query_tokens & case_tokens) / len(union)
        if score <= 0:
            continue
        scored.append((score, index, case))

    scored.sort(key=lambda item: (-item[0], item[1]))
    return [
        {"id": case.id, "score": round(score, 4), "intent": case.intent}
        for score, _, case in scored[:2]
    ]


def _exact_enabled() -> bool:
    try:
        return os.getenv(EXACT_ENABLED_ENV, "").strip().lower() == "true"
    except Exception:
        return False


def _is_absent(value: Any) -> bool:
    return value is None or (isinstance(value, str) and not value.strip())


def _exact_info(enabled: bool, reason: str) -> Dict[str, Any]:
    return {
        "enabled": enabled,
        "eligible": False,
        "matched": False,
        "case_id": None,
        "reason": reason,
    }


def _trace(
    scope: Optional[str],
    status: str,
    approved_scoped: int,
    exact: Dict[str, Any],
    recall: Optional[list] = None,
    decision: str = "llm",
) -> Dict[str, Any]:
    return {
        "router": "email_case_router",
        "scope": scope,
        "cases": {"status": status, "approved_scoped": approved_scoped},
        "recall": recall if recall is not None else [],
        "exact": exact,
        "decision": decision,
    }


def _resolve_exact(
    text: Any,
    subject: Any,
    reply_context: Any,
    scope: Any,
    status: str,
    scoped_cases: Tuple[_Case, ...],
) -> Tuple[Dict[str, Any], Optional[_Case]]:
    enabled = _exact_enabled()
    info = _exact_info(enabled, "exact_disabled")
    if not enabled:
        return info, None
    if status != "loaded":
        info["reason"] = "cases_unavailable"
        return info, None
    if not _is_absent(subject) or not _is_absent(reply_context):
        info["reason"] = "subject_or_context_present"
        return info, None
    if not _is_valid_scope(scope):
        info["reason"] = "invalid_scope"
        return info, None
    if not isinstance(text, str) or not text:
        info["reason"] = "empty_text"
        return info, None
    if text not in PURE_THANKS_WHITELIST:
        info["reason"] = "not_whitelisted"
        return info, None

    info["eligible"] = True
    exact_cases = [case for case in scoped_cases if case.text == text]
    if not exact_cases:
        info["reason"] = "no_approved_case"
        return info, None

    conflicts = [case for case in exact_cases if case.intent != "out_of_scope"]
    if conflicts:
        info["reason"] = "out_of_scope_conflict"
        return info, None

    chosen = exact_cases[0]
    info.update(matched=True, case_id=chosen.id, reason="matched")
    return info, chosen


def _build_exact_result() -> Dict[str, Any]:
    return {
        "primary_category": "out_of_scope",
        "intents": [OTHER_INTENT],
        "secondary_intent": OTHER_INTENT,
        "sub_tags": [],
        "suggested_tier": resolve_tier(["out_of_scope"], False),
        "priority_level": resolve_priority(["out_of_scope"], [OTHER_INTENT], False),
        "language": "en",
        "confidence": 1.0,
        "rationale": "Approved exact-match pure-thanks phrase.",
        "red_line": False,
        "red_line_reasons": [],
    }


def route_email(
    text: Any,
    subject: Any = None,
    reply_context: Any = None,
    scope: Any = None,
) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any]]:
    """Route an email using only approved, strictly scoped cases.

    Returns ``(result, trace)``. ``result`` is populated only when the exact
    pure-thanks shortcut is enabled and fully matched; otherwise it is ``None``
    and the caller should use the LLM classifier. Missing or invalid caller
    scope returns a disabled trace without reading the cases file. All
    failures are swallowed into a trace indicating a fallback.
    """
    if not _is_valid_scope(scope):
        return None, _trace(
            None, "disabled", 0, _exact_info(_exact_enabled(), "invalid_scope")
        )

    enabled = _exact_enabled()
    trace = _trace(scope, "disabled", 0, _exact_info(enabled, "internal_error"))
    try:
        status, all_cases = _load_approved_cases()
        scoped_cases = _filter_scope(all_cases, scope)
        recall = _recall(text, subject, reply_context, scoped_cases)
        exact_info, matched_case = _resolve_exact(
            text, subject, reply_context, scope, status, scoped_cases
        )
        trace["cases"] = {"status": status, "approved_scoped": len(scoped_cases)}
        trace["recall"] = recall
        trace["exact"] = exact_info
        if matched_case is not None:
            trace["decision"] = "exact"
            return _build_exact_result(), trace
        return None, trace
    except Exception:
        return None, _trace(scope, "error", 0, _exact_info(enabled, "internal_error"))
