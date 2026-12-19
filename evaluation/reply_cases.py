"""Strict JSONL loader for synthetic and labeled reply evaluation cases."""
from __future__ import annotations

import json
import re
from pathlib import PurePath
from typing import Any, NoReturn

MAX_CASE_FILE_BYTES = 1024 * 1024

_FIELDS = frozenset({
    "id",
    "group",
    "language",
    "split",
    "ids",
    "scores",
    "pairwise",
    "expected",
    "source",
})
_ENUMS = {
    "language": frozenset({"en", "zh", "es", "sv"}),
    "split": frozenset({"tune", "holdout"}),
    "source": frozenset({"synthetic", "labeled"}),
}
_SAFE_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,63}")
_MAX_CANDIDATES = 8
_MAX_EXPECTED = 2


class _RecordError(Exception):
    """A fixed reason code that is safe to report without input data."""


def _fail(line_no: int, code: str) -> NoReturn:
    raise ValueError(f"line {line_no}: {code}") from None


def _strict_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise _RecordError("duplicate_key")
        obj[key] = value
    return obj


def _reject_constant(_value: str) -> NoReturn:
    raise _RecordError("invalid_json")


def _is_positive_int(value: Any) -> bool:
    return type(value) is int and value > 0


def _is_unit_number(value: Any) -> bool:
    return type(value) in (int, float) and -1 <= value <= 1


def _validate_record(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, dict) or set(raw) != _FIELDS:
        raise _RecordError("invalid_schema")

    for field in ("id", "group"):
        value = raw[field]
        if not isinstance(value, str) or not _SAFE_ID_RE.fullmatch(value):
            raise _RecordError(f"invalid_{field}")
    for field, allowed in _ENUMS.items():
        value = raw[field]
        if not isinstance(value, str) or value not in allowed:
            raise _RecordError(f"invalid_{field}")

    ids = raw["ids"]
    if not isinstance(ids, list) or not 1 <= len(ids) <= _MAX_CANDIDATES:
        raise _RecordError("invalid_ids")
    if any(not _is_positive_int(candidate) for candidate in ids):
        raise _RecordError("invalid_ids")
    candidate_ids = set(ids)
    if len(candidate_ids) != len(ids):
        raise _RecordError("invalid_ids")

    scores = raw["scores"]
    if not isinstance(scores, list) or len(scores) != len(ids):
        raise _RecordError("invalid_scores")
    if any(not _is_unit_number(score) for score in scores):
        raise _RecordError("invalid_scores")

    pairwise = raw["pairwise"]
    size = len(ids)
    if not isinstance(pairwise, list) or len(pairwise) != size:
        raise _RecordError("invalid_pairwise")
    for row in pairwise:
        if not isinstance(row, list) or len(row) != size:
            raise _RecordError("invalid_pairwise")
        if any(not _is_unit_number(entry) for entry in row):
            raise _RecordError("invalid_pairwise")
    for i, row in enumerate(pairwise):
        if row[i] != 1 or any(row[j] != pairwise[j][i] for j in range(i + 1, size)):
            raise _RecordError("invalid_pairwise")

    expected = raw["expected"]
    if not isinstance(expected, list) or len(expected) > _MAX_EXPECTED:
        raise _RecordError("invalid_expected")
    if any(not _is_positive_int(item) or item not in candidate_ids for item in expected):
        raise _RecordError("invalid_expected")
    if len(set(expected)) != len(expected):
        raise _RecordError("invalid_expected")

    return raw


def load_cases(path: str | PurePath) -> list[dict[str, Any]]:
    """Load bounded UTF-8 JSONL and report errors by line number and reason code."""
    if not isinstance(path, (str, PurePath)):
        _fail(0, "invalid_path")

    try:
        with open(path, "rb") as handle:
            data = handle.read(MAX_CASE_FILE_BYTES + 1)
    except (OSError, ValueError):
        _fail(0, "unreadable_file")

    if len(data) > MAX_CASE_FILE_BYTES:
        _fail(0, "file_too_large")
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        _fail(0, "invalid_encoding")
    if not text.strip():
        _fail(0, "empty_file")

    lines = text.split("\n")
    if text.endswith("\n"):
        lines.pop()

    cases = []
    seen_ids = set()
    group_splits = {}

    for line_no, line in enumerate(lines, start=1):
        try:
            parsed = json.loads(line, object_pairs_hook=_strict_object, parse_constant=_reject_constant)
            record = _validate_record(parsed)
        except _RecordError as error:
            _fail(line_no, str(error))
        except (ValueError, RecursionError):
            _fail(line_no, "invalid_json")

        case_id = record["id"]
        if case_id in seen_ids:
            _fail(line_no, "duplicate_id")
        seen_ids.add(case_id)

        group, split = record["group"], record["split"]
        if group_splits.setdefault(group, split) != split:
            _fail(line_no, "group_split_conflict")
        cases.append(record)

    return cases
