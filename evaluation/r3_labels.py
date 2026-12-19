"""Resolve R3 human labels without loading predictions or source data.

The module only validates the three reviewer submissions (first, second,
rulings) and combines them into a final label per id.  Every validation error
is a ``ValueError`` whose message is generic or contains only ids from the
validated batch, never raw submission values.
"""
from __future__ import annotations

import copy
import re
from typing import Any

from core.intent_classify import (
    PRIMARY_CATEGORIES,
    SECONDARY_BY_PRIMARY,
    SECONDARY_INTENTS,
)

_KINDS = frozenset({"customer", "other", "uncertain"})
_LANGUAGES = frozenset({"en", "sv", "es", "zh", "other"})
_ROLE_VALUES = frozenset({"request", "cause", "risk", "unknown"})
_CONDITIONAL_CODES = frozenset(
    {"refund_request", "exchange", "return_instructions"}
)
_LABEL_FIELDS = frozenset(
    {
        "id",
        "kind",
        "language",
        "risk",
        "primary",
        "secondary",
        "roles",
        "conditional",
        "needs_second",
    }
)
_SUBMISSION_FIELDS = frozenset({"batch", "reviewer", "labels"})
_REVIEWER_RE = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]*\Z")


def _validate_submission(submission: Any, name: str) -> tuple[str, str, list]:
    if not isinstance(submission, dict):
        raise ValueError(f"{name} submission must be an object")
    if set(submission) != _SUBMISSION_FIELDS:
        raise ValueError(f"{name} submission has invalid fields")

    batch = submission["batch"]
    if not isinstance(batch, str) or not batch:
        raise ValueError(f"{name} submission has invalid batch")

    reviewer = submission["reviewer"]
    if not isinstance(reviewer, str) or not _REVIEWER_RE.fullmatch(reviewer):
        raise ValueError(f"{name} submission has invalid reviewer")

    labels = submission["labels"]
    if not isinstance(labels, list):
        raise ValueError(f"{name} submission has invalid labels")
    return batch, reviewer, labels


def _validate_label(raw: Any, *, ruling: bool) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise ValueError("label must be an object")
    if set(raw) != _LABEL_FIELDS:
        raise ValueError("label has invalid fields")

    label_id = raw["id"]
    if not isinstance(label_id, str) or not label_id:
        raise ValueError("label has invalid id")

    kind = raw["kind"]
    if not isinstance(kind, str) or kind not in _KINDS:
        raise ValueError("label has invalid kind")

    language = raw["language"]
    if not isinstance(language, str) or language not in _LANGUAGES:
        raise ValueError("label has invalid language")

    risk = raw["risk"]
    if type(risk) is not bool:
        raise ValueError("label has invalid risk")

    needs_second = raw["needs_second"]
    if type(needs_second) is not bool:
        raise ValueError("label has invalid needs_second")

    primary = raw["primary"]
    secondary = raw["secondary"]
    roles = raw["roles"]
    conditional = raw["conditional"]

    if kind == "customer":
        if not isinstance(primary, str) or primary not in PRIMARY_CATEGORIES:
            raise ValueError("label has invalid primary")
        if not isinstance(secondary, str) or secondary not in SECONDARY_INTENTS:
            raise ValueError("label has invalid secondary")
        if secondary not in SECONDARY_BY_PRIMARY[primary]:
            raise ValueError("label secondary does not belong to primary")
        if not isinstance(roles, dict) or not 1 <= len(roles) <= 10:
            raise ValueError("label has invalid roles")
        for code, role in roles.items():
            if not isinstance(code, str) or code not in SECONDARY_INTENTS:
                raise ValueError("label has invalid roles")
            if not isinstance(role, str) or role not in _ROLE_VALUES:
                raise ValueError("label has invalid roles")
        if secondary not in roles:
            raise ValueError("label secondary must be present in roles")
        if not isinstance(conditional, list):
            raise ValueError("label has invalid conditional")
        seen_conditional: set[str] = set()
        for code in conditional:
            if not isinstance(code, str) or code not in _CONDITIONAL_CODES:
                raise ValueError("label has invalid conditional")
            if code in seen_conditional:
                raise ValueError("label has duplicate conditional")
            seen_conditional.add(code)
        if seen_conditional & set(roles):
            raise ValueError("label conditional overlaps current roles")
        if "other" in roles and (len(roles) != 1 or seen_conditional):
            raise ValueError("label other cannot be mixed")
    else:
        if primary is not None or secondary is not None:
            raise ValueError("non-customer label cannot have primary/secondary")
        if not isinstance(roles, dict) or roles:
            raise ValueError("non-customer label must have empty roles")
        if not isinstance(conditional, list) or conditional:
            raise ValueError("non-customer label must have empty conditional")

    if ruling:
        if kind == "uncertain":
            raise ValueError("ruling cannot be uncertain")
        if needs_second:
            raise ValueError("ruling cannot require second review")

    return {
        "id": label_id,
        "kind": kind,
        "language": language,
        "risk": risk,
        "primary": primary,
        "secondary": secondary,
        "roles": dict(roles),
        "conditional": list(conditional),
        "needs_second": needs_second,
    }


def _index_labels(labels: list, *, ruling: bool = False) -> dict[str, dict[str, Any]]:
    indexed: dict[str, dict[str, Any]] = {}
    for raw in labels:
        label = _validate_label(raw, ruling=ruling)
        label_id = label["id"]
        if label_id in indexed:
            raise ValueError("duplicate label id")
        indexed[label_id] = label
    return indexed


def _business_fields(label: dict[str, Any]) -> tuple:
    return (
        label["kind"],
        label["language"],
        label["risk"],
        label["primary"],
        label["secondary"],
        tuple(sorted(label["roles"].items())),
        tuple(sorted(label["conditional"])),
    )


def _clone(label: dict[str, Any]) -> dict[str, Any]:
    return copy.deepcopy(label)


def resolve(
    batch: str,
    ids: list[str],
    first: dict,
    second: dict | None = None,
    rulings: dict | None = None,
) -> tuple[dict[str, dict], dict]:
    """Validate and combine R3 submissions for one batch."""
    if not isinstance(batch, str) or not batch:
        raise ValueError("invalid batch")

    if not isinstance(ids, list):
        raise ValueError("invalid ids")
    seen_ids: set[str] = set()
    for label_id in ids:
        if not isinstance(label_id, str) or not label_id:
            raise ValueError("invalid ids")
        if label_id in seen_ids:
            raise ValueError("invalid ids")
        seen_ids.add(label_id)
    id_list = list(ids)
    id_set = set(id_list)

    first_batch, first_reviewer, first_raw = _validate_submission(first, "first")
    if first_batch != batch:
        raise ValueError("first submission batch does not match")
    first_index = _index_labels(first_raw)
    if any(label_id not in id_set for label_id in first_index):
        raise ValueError("first labels contain an id outside the batch")
    missing_first = [label_id for label_id in id_list if label_id not in first_index]
    if missing_first:
        raise ValueError("first labels missing ids: " + ", ".join(missing_first))

    second_index: dict[str, dict[str, Any]] = {}
    if second is not None:
        second_batch, second_reviewer, second_raw = _validate_submission(second, "second")
        if second_batch != batch:
            raise ValueError("second submission batch does not match")
        if second_reviewer == first_reviewer:
            raise ValueError("second reviewer must differ from first reviewer")
        second_index = _index_labels(second_raw)
        if any(label_id not in id_set for label_id in second_index):
            raise ValueError("second labels contain an id outside the batch")

    required_second = [
        label_id
        for label_id in id_list
        if first_index[label_id]["needs_second"]
        or first_index[label_id]["kind"] == "uncertain"
    ]
    missing_second = [
        label_id for label_id in required_second if label_id not in second_index
    ]
    if missing_second:
        raise ValueError(
            "second labels missing required ids: " + ", ".join(missing_second)
        )

    required_ruling: list[str] = []
    disagreements: list[str] = []
    for label_id in id_list:
        if label_id not in second_index:
            continue
        first_label = first_index[label_id]
        second_label = second_index[label_id]
        if _business_fields(first_label) != _business_fields(second_label):
            disagreements.append(label_id)
            required_ruling.append(label_id)
        elif (
            first_label["kind"] == "uncertain"
            or second_label["kind"] == "uncertain"
            or second_label["needs_second"]
        ):
            required_ruling.append(label_id)

    ruling_index: dict[str, dict[str, Any]] = {}
    if rulings is not None:
        ruling_batch, ruling_reviewer, ruling_raw = _validate_submission(
            rulings, "rulings"
        )
        if ruling_batch != batch:
            raise ValueError("rulings submission batch does not match")
        if ruling_reviewer == first_reviewer:
            raise ValueError("ruling reviewer cannot be the first reviewer")
        ruling_index = _index_labels(ruling_raw, ruling=True)
        if any(label_id not in id_set for label_id in ruling_index):
            raise ValueError("rulings contain an id outside the batch")

    required_ruling_set = set(required_ruling)
    missing_ruling = [
        label_id for label_id in required_ruling if label_id not in ruling_index
    ]
    if missing_ruling:
        raise ValueError("missing ruling for ids: " + ", ".join(missing_ruling))
    if any(label_id not in required_ruling_set for label_id in ruling_index):
        raise ValueError("rulings contain an id that does not require a ruling")

    final: dict[str, dict] = {}
    for label_id in id_list:
        if label_id in ruling_index:
            final[label_id] = _clone(ruling_index[label_id])
        elif label_id in second_index:
            final[label_id] = _clone(second_index[label_id])
        else:
            final[label_id] = _clone(first_index[label_id])

    stats = {
        "total": len(id_list),
        "customer": sum(
            1 for label in final.values() if label["kind"] == "customer"
        ),
        "other": sum(1 for label in final.values() if label["kind"] == "other"),
        "uncertain": sum(
            1 for label in final.values() if label["kind"] == "uncertain"
        ),
        "second_reviewed": len(second_index),
        "ruled": len(ruling_index),
        "disagreements": sorted(disagreements),
    }
    return final, stats
