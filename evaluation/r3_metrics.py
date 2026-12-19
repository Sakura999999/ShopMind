"""Aggregate baseline/candidate metrics from standardized paired records.

The caller supplies validated customer rows without message bodies.

    {
        "id": str,
        "group": str,
        "language": str,
        "primary": str,
        "secondary": str | None,
        "roles": {code: role, ...},   # all current intents, including primary
        "conditional": [code, ...],
        "risk": bool,
        "baseline": prediction,
        "candidate": prediction,
    }

A prediction is:

    {
        "ok": bool,
        "primary": str | None,
        "secondary": str | None,
        "roles": dict,
        "conditional": list,
        "evidence_valid": bool,
        "p0": bool,
        "manual": bool,
        "latency_ms": int | None,
    }

Failed predictions (``ok=False``, ``roles={}``) stay in every denominator and
earn no correctness or exact-match credit. A row is fully correct only when the
prediction succeeded, primary and preferred secondary match, the set of current
intent codes matches exactly, and evidence is valid. Role values, conditional
intents, manual routing, P0 interception, model failures and latency are
reported separately.

Confidence intervals use a paired cluster bootstrap over independent groups:
whole groups are resampled with replacement and the statistic is the difference
in proportions (candidate minus baseline). A fixed seed keeps results
reproducible. Intervals are withheld when fewer than two groups exist or when
neither side gained nor lost a fully correct case, so sparse data cannot claim
a precise or non-zero effect.
"""

from __future__ import annotations

import math
import random
from typing import Any

__all__ = ["summarize"]

_BOOTSTRAP_RESAMPLES = 2000
_BOOTSTRAP_SEED = 20240517
_CI_LOW = 0.025
_CI_HIGH = 0.975
_SIDES = ("baseline", "candidate")


def _rate(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def _percentile(values: list[float], fraction: float) -> float:
    """Linear-interpolated percentile; ``values`` must be sorted and non-empty."""
    position = fraction * (len(values) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return values[lower]
    weight = position - lower
    return values[lower] * (1.0 - weight) + values[upper] * weight


def _latency_p95(values: list[int]) -> float | None:
    """Nearest-rank 95th percentile, ignoring missing measurements."""
    if not values:
        return None
    ordered = sorted(values)
    rank = math.ceil(0.95 * len(ordered))
    return float(ordered[rank - 1])


def _is_correct(row: dict[str, Any], prediction: dict[str, Any]) -> bool:
    if not prediction.get("ok"):
        return False
    if not prediction.get("evidence_valid"):
        return False
    if prediction.get("primary") != row["primary"]:
        return False
    if prediction.get("secondary") != row["secondary"]:
        return False
    return set(prediction.get("roles") or ()) == set(row["roles"])


def _side_metrics(rows: list[dict[str, Any]], side: str) -> dict[str, Any]:
    correct = 0
    role_exact = 0
    role_code_correct = 0
    role_code_total = 0
    secondary_exact = 0
    conditional_exact = 0
    missed_by_code: dict[str, int] = {}
    extra_by_code: dict[str, int] = {}
    manual = 0
    risk_required = risk_caught = false_p0 = 0
    p0_total = 0
    p0_manual_intercept = 0
    model_failures = 0
    latencies: list[int] = []

    for row in rows:
        prediction = row[side]
        truth_roles = row["roles"]
        predicted_roles = prediction.get("roles") or {}
        ok = bool(prediction.get("ok"))

        if _is_correct(row, prediction):
            correct += 1

        if ok and predicted_roles == truth_roles:
            role_exact += 1
        for code, role in truth_roles.items():
            role_code_total += 1
            if ok and predicted_roles.get(code) == role:
                role_code_correct += 1
        if ok and prediction.get("secondary") == row["secondary"]:
            secondary_exact += 1
        if ok and set(prediction.get("conditional") or ()) == set(row["conditional"]):
            conditional_exact += 1

        for code in truth_roles:
            if not ok or code not in predicted_roles:
                missed_by_code[code] = missed_by_code.get(code, 0) + 1
        for code in predicted_roles:
            if code not in truth_roles:
                extra_by_code[code] = extra_by_code.get(code, 0) + 1

        is_manual = bool(prediction.get("manual"))
        is_p0 = bool(prediction.get("p0"))
        if is_manual:
            manual += 1
        if row["risk"]:
            risk_required += 1
            risk_caught += int(is_p0 and is_manual)
        elif is_p0:
            false_p0 += 1
        if is_p0:
            p0_total += 1
            if is_manual:
                p0_manual_intercept += 1
        if not ok:
            model_failures += 1
        latency = prediction.get("latency_ms")
        if latency is not None:
            latencies.append(int(latency))

    n = len(rows)
    return {
        "correct": correct,
        "rate": _rate(correct, n),
        "role_exact": role_exact,
        "role_exact_rate": _rate(role_exact, n),
        "role_code_correct": role_code_correct,
        "role_code_total": role_code_total,
        "role_code_rate": _rate(role_code_correct, role_code_total),
        "secondary_exact": secondary_exact,
        "secondary_exact_rate": _rate(secondary_exact, n),
        "conditional_exact": conditional_exact,
        "conditional_exact_rate": _rate(conditional_exact, n),
        "missed_by_code": missed_by_code,
        "extra_by_code": extra_by_code,
        "missed_total": sum(missed_by_code.values()),
        "extra_total": sum(extra_by_code.values()),
        "manual": manual,
        "manual_rate": _rate(manual, n),
        "risk_required": risk_required,
        "risk_caught": risk_caught,
        "risk_recall": _rate(risk_caught, risk_required),
        "false_p0": false_p0,
        "p0_total": p0_total,
        "p0_manual_intercept": p0_manual_intercept,
        "p0_manual_intercept_rate": _rate(p0_manual_intercept, p0_total),
        "model_failures": model_failures,
        "model_failure_rate": _rate(model_failures, n),
        "latency_p95_ms": _latency_p95(latencies),
    }


def _bootstrap_ci(
    rows: list[dict[str, Any]],
    wins: int,
    losses: int,
) -> list[float] | None:
    groups: dict[Any, list[int]] = {}
    for row in rows:
        baseline_correct = int(_is_correct(row, row["baseline"]))
        candidate_correct = int(_is_correct(row, row["candidate"]))
        bucket = groups.setdefault(row["group"], [0, 0])
        bucket[0] += candidate_correct - baseline_correct
        bucket[1] += 1
    if len(groups) < 2 or (wins == 0 and losses == 0):
        return None

    # Sort keys for reproducibility when group names are strings; fall back to
    # insertion order for heterogeneous keys.
    try:
        cluster_stats = [groups[key] for key in sorted(groups)]
    except TypeError:
        cluster_stats = list(groups.values())

    rng = random.Random(_BOOTSTRAP_SEED)
    count = len(cluster_stats)
    deltas: list[float] = []
    for _ in range(_BOOTSTRAP_RESAMPLES):
        delta_sum = 0
        size = 0
        for _ in range(count):
            diff, group_size = cluster_stats[rng.randrange(count)][:2]
            delta_sum += diff
            size += group_size
        deltas.append(delta_sum / size)
    deltas.sort()
    return [
        _percentile(deltas, _CI_LOW),
        _percentile(deltas, _CI_HIGH),
    ]


def _scope(rows: list[dict[str, Any]]) -> dict[str, Any]:
    baseline_metrics = _side_metrics(rows, "baseline")
    candidate_metrics = _side_metrics(rows, "candidate")
    wins = 0
    losses = 0
    for row in rows:
        baseline_ok = _is_correct(row, row["baseline"])
        candidate_ok = _is_correct(row, row["candidate"])
        if candidate_ok and not baseline_ok:
            wins += 1
        elif baseline_ok and not candidate_ok:
            losses += 1
    return {
        "n": len(rows),
        "groups": len({row["group"] for row in rows}),
        "baseline": baseline_metrics,
        "candidate": candidate_metrics,
        "wins": wins,
        "losses": losses,
        "delta_ci95": _bootstrap_ci(rows, wins, losses),
    }


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Return aggregate metrics for standardized paired baseline/candidate rows."""
    fixed: list[Any] = []
    new_errors: list[Any] = []
    for row in rows:
        baseline_ok = _is_correct(row, row["baseline"])
        candidate_ok = _is_correct(row, row["candidate"])
        if candidate_ok and not baseline_ok:
            fixed.append(row["id"])
        elif baseline_ok and not candidate_ok:
            new_errors.append(row["id"])

    multi_rows = [row for row in rows if len(row["roles"]) >= 2]
    by_language_rows: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_language_rows.setdefault(row["language"], []).append(row)

    return {
        "all": _scope(rows),
        "multi": _scope(multi_rows),
        "by_language": {
            language: _scope(language_rows)
            for language, language_rows in by_language_rows.items()
        },
        "changes": {
            "fixed": fixed,
            "new_errors": new_errors,
        },
    }
