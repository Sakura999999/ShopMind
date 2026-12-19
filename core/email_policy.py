"""Read-only, store-scoped email policy review for expert plans.

Policies are operator-reviewed JSON arrays under ``SHOPMIND_EMAIL_POLICIES_DIR``
in files named ``<account>_<inbox>.json`` for strict positive-integer scopes.
The review only verifies evidence offsets and attaches safe policy identifiers,
versions, and checks; it never mutates classification results or echoes text.
"""
import asyncio
import json
import os
import re
import stat
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

from core.email_experts import INTENT_CHECKS

POLICIES_DIR_ENV = "SHOPMIND_EMAIL_POLICIES_DIR"
MAX_POLICY_FILE_BYTES = 64 * 1024
READ_TIMEOUT_SECONDS = 0.25

_SCOPE_RE = re.compile(r"^[1-9][0-9]*:[1-9][0-9]*$")
_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,63}$")
_LANGUAGE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,15}$")
_ENTRY_KEYS = frozenset({
    "scope", "approved", "language", "intent", "policy_id", "version", "checks",
})


@dataclass(frozen=True)
class _Policy:
    scope: str
    language: str
    intent: str
    policy_id: str
    version: str
    checks: Tuple[str, ...]


def _is_scope(value: Any) -> bool:
    return isinstance(value, str) and bool(_SCOPE_RE.fullmatch(value))


def _is_safe_id(value: Any) -> bool:
    return isinstance(value, str) and bool(_SAFE_ID_RE.fullmatch(value))


def _normalize_policy(raw: Any, scope: str) -> Optional[_Policy]:
    if not isinstance(raw, dict) or set(raw) != _ENTRY_KEYS:
        return None
    if raw.get("scope") != scope or not _is_scope(raw.get("scope")):
        return None
    if raw.get("approved") is not True:
        return None
    language = raw.get("language")
    if not isinstance(language, str) or not _LANGUAGE_RE.fullmatch(language):
        return None
    intent = raw.get("intent")
    if not isinstance(intent, str) or intent not in INTENT_CHECKS:
        return None
    policy_id = raw.get("policy_id")
    version = raw.get("version")
    if not _is_safe_id(policy_id) or not _is_safe_id(version):
        return None
    raw_checks = raw.get("checks")
    if not isinstance(raw_checks, list) or not raw_checks:
        return None
    if any(not isinstance(check, str) or check not in INTENT_CHECKS[intent] for check in raw_checks):
        return None
    if len(set(raw_checks)) != len(raw_checks):
        return None
    return _Policy(
        scope=scope,
        language=language,
        intent=intent,
        policy_id=policy_id,
        version=version,
        checks=tuple(raw_checks),
    )


def _load_policy_file(directory: str, scope: str) -> Tuple[str, Tuple[_Policy, ...]]:
    account, inbox = scope.split(":", 1)
    path = os.path.join(directory, f"{account}_{inbox}.json")
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        return "missing", ()
    except OSError:
        return "unreadable", ()
    if not stat.S_ISREG(st.st_mode):
        return "invalid", ()
    if st.st_size > MAX_POLICY_FILE_BYTES:
        return "too_large", ()

    try:
        with open(path, "rb") as handle:
            fst = os.fstat(handle.fileno())
            if not stat.S_ISREG(fst.st_mode):
                return "invalid", ()
            if fst.st_size > MAX_POLICY_FILE_BYTES:
                return "too_large", ()
            raw = handle.read(MAX_POLICY_FILE_BYTES + 1)
    except OSError:
        return "unreadable", ()
    if len(raw) > MAX_POLICY_FILE_BYTES:
        return "too_large", ()

    try:
        data = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError):
        return "invalid", ()
    if not isinstance(data, list):
        return "invalid", ()

    policies: List[_Policy] = []
    for item in data:
        policy = _normalize_policy(item, scope)
        if policy is not None:
            policies.append(policy)
    return "ok", tuple(policies)


def _valid_evidence(intent_evidence: Any, intent: str) -> bool:
    if not isinstance(intent_evidence, dict):
        return False
    span = intent_evidence.get(intent)
    if not isinstance(span, dict):
        return False
    start, end = span.get("start"), span.get("end")
    return type(start) is int and type(end) is int and start >= 0 and end > start


def _is_p0(result: Any) -> bool:
    if not isinstance(result, dict):
        return False
    priority = result.get("priority_level")
    tier = result.get("suggested_tier")
    if isinstance(priority, str) and priority.strip().lower() == "p0":
        return True
    if isinstance(tier, str) and tier.strip().lower() == "t0":
        return True
    return result.get("red_line") is True


def _clean_intents(raw: Any) -> List[str]:
    if not isinstance(raw, (list, tuple)):
        return []
    intents: List[str] = []
    for item in raw:
        if isinstance(item, str) and item in INTENT_CHECKS and item not in intents:
            intents.append(item)
    return intents


def _review_experts(
    plan: Any,
    result: Any,
    policies: Sequence[_Policy],
) -> List[Dict[str, Any]]:
    raw_experts = plan.get("experts") if isinstance(plan, dict) else None
    if not isinstance(raw_experts, list):
        return []
    language = result.get("language") if isinstance(result, dict) else None
    intent_evidence = result.get("intent_evidence") if isinstance(result, dict) else None
    reviewed: List[Dict[str, Any]] = []

    for expert in raw_experts:
        if not isinstance(expert, dict):
            continue
        role = expert.get("role")
        if not _is_safe_id(role):
            continue
        intents = _clean_intents(expert.get("intents"))
        missing = [code for code in intents if not _valid_evidence(intent_evidence, code)]
        matched_by_intent: Dict[str, List[_Policy]] = {}
        conflict = False

        for intent in intents:
            matches = [
                policy for policy in policies
                if policy.intent == intent and isinstance(language, str) and policy.language == language
            ]
            signatures = {
                (policy.policy_id, policy.version, policy.checks) for policy in matches
            }
            if len(signatures) > 1:
                conflict = True
            matched_by_intent[intent] = matches

        all_matches = [policy for matches in matched_by_intent.values() for policy in matches]
        identities = {(policy.policy_id, policy.version) for policy in all_matches}
        if len(identities) > 1:
            conflict = True

        policy_id: Optional[str] = None
        version: Optional[str] = None
        checks: List[str] = []
        if all_matches and not conflict:
            first = all_matches[0]
            policy_id, version = first.policy_id, first.version
            allowed_checks = {
                check for matches in matched_by_intent.values()
                for policy in matches for check in policy.checks
            }
            for intent in intents:
                for check in INTENT_CHECKS[intent]:
                    if check in allowed_checks and check not in checks:
                        checks.append(check)

        reviewed.append({
            "role": role,
            "policy_id": policy_id,
            "version": version,
            "checks": checks,
            "missing_evidence": missing,
        })
    return reviewed


async def review_email_policies(
    plan: Any,
    result: Any,
    store_scope: Any = None,
    route: Any = None,
) -> Dict[str, Any]:
    """Review expert intents against local approved policies without side effects."""
    if route == "approved_exact":
        return {"status": "skipped", "reason": "approved_exact", "experts": []}
    if _is_p0(result):
        return {"status": "skipped", "reason": "p0", "experts": []}

    directory = os.getenv(POLICIES_DIR_ENV)
    if not isinstance(directory, str) or not directory.strip():
        return {"status": "disabled", "experts": []}
    if not _is_scope(store_scope):
        return {"status": "skipped", "reason": "unauthorized", "experts": []}

    raw_experts = plan.get("experts") if isinstance(plan, dict) else None
    if not isinstance(raw_experts, list) or not raw_experts:
        return {"status": "ok", "experts": []}

    try:
        status, policies = await asyncio.wait_for(
            asyncio.to_thread(_load_policy_file, directory.strip(), store_scope),
            timeout=READ_TIMEOUT_SECONDS,
        )
    except (asyncio.TimeoutError, TimeoutError):
        return {"status": "timeout", "experts": []}
    except Exception:
        return {"status": "error", "experts": []}
    if status != "ok":
        return {"status": status, "experts": []}
    try:
        experts = _review_experts(plan, result, policies)
    except Exception:
        return {"status": "error", "experts": []}
    return {"status": "ok", "experts": experts}
