"""Offline calibration of semantic email-routing thresholds.

The report contains aggregates only: no case IDs, groups, raw text or candidate
rows are emitted. Selection uses the tune split exclusively.
"""
from __future__ import annotations

from math import isfinite
from typing import Any

from core.email_intent_routing import (
    _CONFUSIONS,
    SEMANTIC_SOURCE,
    RoutingThresholds,
    secondary_routing_trace,
)
from core.intent_classify import OTHER_INTENT, SECONDARY_INTENTS

LOCAL_SOURCE = "local/BAAI/bge-m3"
_SOURCES = {LOCAL_SOURCE, SEMANTIC_SOURCE}
_CONCRETE_INTENTS = frozenset(SECONDARY_INTENTS) - {OTHER_INTENT}
_ALL_INTENTS = frozenset(SECONDARY_INTENTS)
_SPLITS = {"tune", "holdout"}
_MIN_SCORES = (0.55, 0.60, 0.65, 0.70)
_MAX_PAIR_GAPS = (0.03, 0.05, 0.07)
_TOP_WINDOW = 0.08
_DEFAULT_THRESHOLDS = RoutingThresholds()


def _number(value: Any, name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not isfinite(value)
        or not -1 <= value <= 1
    ):
        raise ValueError(f"{name} must be a finite cosine score in [-1, 1]")
    return float(value)


def _codes(raw: Any, allowed: frozenset[str], name: str) -> frozenset[str]:
    if not isinstance(raw, (list, tuple)) or not raw:
        raise ValueError(f"{name} must be a non-empty list of intent codes")
    if any(not isinstance(code, str) or code not in allowed for code in raw):
        raise ValueError(f"invalid intent code in {name}")
    codes = frozenset(raw)
    if len(codes) != len(raw):
        raise ValueError(f"duplicate intent code in {name}")
    return codes


def _ranked(raw: Any) -> list[tuple[str, float]]:
    if not isinstance(raw, list) or not 1 <= len(raw) <= 6:
        raise ValueError("ranked must contain between 1 and 6 candidates")
    result = []
    seen = set()
    previous = None
    for item in raw:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValueError("each ranked candidate must be [intent, score]")
        code, score = item
        if not isinstance(code, str) or code not in _CONCRETE_INTENTS:
            raise ValueError("invalid concrete intent code in ranked")
        if code in seen:
            raise ValueError("duplicate candidate in ranked")
        seen.add(code)
        score = _number(score, "ranked score")
        if previous is not None and score > previous:
            raise ValueError("ranked scores must be in descending order")
        previous = score
        result.append((code, score))
    return result


def _rows(rows: Any) -> tuple[list[dict[str, Any]], str]:
    if not isinstance(rows, list) or not rows:
        raise ValueError("rows must be a non-empty list")
    required = {"id", "group", "split", "source", "ranked", "scope_score", "expected_intents"}
    parsed = []
    ids = set()
    group_split: dict[str, str] = {}
    splits = set()
    source = None
    for index, row in enumerate(rows):
        if not isinstance(row, dict) or not required.issubset(row):
            raise ValueError(f"row {index}: missing required fields")
        case_id, group, split = row["id"], row["group"], row["split"]
        if not isinstance(case_id, str) or not case_id:
            raise ValueError(f"row {index}: invalid id")
        if case_id in ids:
            raise ValueError(f"row {index}: duplicate id")
        ids.add(case_id)
        if not isinstance(group, str) or not group:
            raise ValueError(f"row {index}: invalid group")
        if not isinstance(split, str) or split not in _SPLITS:
            raise ValueError(f"row {index}: invalid split")
        if group_split.setdefault(group, split) != split:
            raise ValueError(f"row {index}: group occurs in multiple splits")
        splits.add(split)

        row_source = row["source"]
        if not isinstance(row_source, str) or row_source not in _SOURCES:
            raise ValueError(f"row {index}: unsupported source")
        if source is None:
            source = row_source
        elif row_source != source:
            raise ValueError("sources must not be mixed")

        parsed.append({
            "split": split,
            "source": row_source,
            "ranked": _ranked(row["ranked"]),
            "scope_score": _number(row["scope_score"], "scope_score"),
            "expected": _codes(row["expected_intents"], _ALL_INTENTS, "expected_intents"),
        })
    if splits != _SPLITS:
        raise ValueError("rows must include both tune and holdout splits")
    return parsed, source


def _relevant(rule: str, expected: frozenset[str]) -> bool:
    left, right, _ = _CONFUSIONS[rule]
    return left in expected or right in expected


def _metrics(rows: list[dict[str, Any]], thresholds: RoutingThresholds) -> dict[str, Any]:
    total = hinted = relevant = irrelevant = matched = expected_total = 0
    for row in rows:
        total += 1
        candidates = {code for code, _ in row["ranked"]}
        expected = row["expected"] - {OTHER_INTENT}
        matched += len(candidates & expected)
        expected_total += len(expected)

        trace = secondary_routing_trace(
            SEMANTIC_SOURCE if row["source"] == LOCAL_SOURCE else row["source"],
            row["ranked"],
            scope_score=row["scope_score"],
            thresholds=thresholds,
        )
        rules = trace["rules"]
        if rules:
            hinted += 1
            hits = [_relevant(rule, row["expected"]) for rule in rules]
            relevant += any(hits)
            irrelevant += not all(hits)
    return {
        "total": total,
        "candidate_top6_recall": matched / expected_total if expected_total else None,
        "hinted_emails": hinted,
        "relevant_hint_emails": relevant,
        "irrelevant_hint_emails": irrelevant,
    }


def _selection_key(metrics: dict[str, Any], thresholds: RoutingThresholds) -> tuple[int, int, int]:
    return (
        metrics["irrelevant_hint_emails"],
        -metrics["relevant_hint_emails"],
        0 if thresholds == _DEFAULT_THRESHOLDS else 1,
    )


def calibrate(rows: list[dict]) -> dict:
    """Replay the fixed threshold grid offline and report aggregate comparisons."""
    parsed, source = _rows(rows)
    tune = [row for row in parsed if row["split"] == "tune"]
    holdout = [row for row in parsed if row["split"] == "holdout"]

    best = None
    best_key = None
    for min_score in _MIN_SCORES:
        for max_pair_gap in _MAX_PAIR_GAPS:
            thresholds = RoutingThresholds(
                min_score=min_score,
                max_pair_gap=max_pair_gap,
                top_window=_TOP_WINDOW,
            )
            metrics = _metrics(tune, thresholds)
            key = _selection_key(metrics, thresholds)
            if best_key is None or key < best_key:
                best, best_key = thresholds, key

    def report(thresholds: RoutingThresholds) -> dict[str, Any]:
        return {
            "thresholds": thresholds.as_dict(),
            "tune": _metrics(tune, thresholds),
            "holdout": _metrics(holdout, thresholds),
        }

    return {
        "source": source,
        "automatic_rollout": False,
        "grid": {
            "min_score": list(_MIN_SCORES),
            "max_pair_gap": list(_MAX_PAIR_GAPS),
            "top_window": _TOP_WINDOW,
        },
        "default": report(_DEFAULT_THRESHOLDS),
        "best": report(best),
    }
