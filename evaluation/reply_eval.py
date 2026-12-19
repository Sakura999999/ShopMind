"""Evaluate and tune reply example retrieval with an offline JSONL case file.

Run with `python -m evaluation.reply_eval DATA.jsonl [--replay ID] [--tune | --shadow]`.
Precision, recall and F1 are micro-averaged. Ordered exact match compares the
entire selection, and empty-set false recall is the share of expected-empty
cases returning at least one candidate.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass, field
from itertools import product
from typing import Any

from core.email_retrieval import RetrievalPolicy, select_examples
from core.email_shadow import SHADOW_POLICY, SHADOW_VERSION
from evaluation.reply_cases import load_cases

_LANGUAGES = ("en", "zh", "es", "sv")
_SOURCES = ("labeled", "synthetic")
_DEFAULT_POLICY = RetrievalPolicy()
_ALTERNATIVES = {
    "min_score": (0.50, 0.60),
    "max_gap": (0.15, 0.25),
    "prior_window": (0.02, 0.04),
    "duplicate_score": (0.96, 0.99),
}
_MIN_LABELED_GROUPS = 20
_ACCEPTANCE_METRICS = {
    "precision": 1,
    "recall": 1,
    "f1": 1,
    "ordered_exact_match": 1,
    "empty_set_false_recall": -1,
}

Case = dict[str, Any]


@dataclass
class _Metrics:
    cases: int = 0
    selected: int = 0
    expected: int = 0
    matched: int = 0
    exact: int = 0
    empty_cases: int = 0
    false_recalls: int = 0

    def add(self, actual: list[int], expected: list[int]) -> None:
        self.cases += 1
        self.selected += len(actual)
        self.expected += len(expected)
        self.matched += len(set(actual).intersection(expected))
        self.exact += actual == expected
        self.empty_cases += not expected
        self.false_recalls += not expected and bool(actual)

    def f1(self) -> float:
        return 2 * self.matched / (self.selected + self.expected or 1)

    def as_report(self) -> dict[str, int | float | None]:
        return {
            "cases": self.cases,
            "precision": self.matched / (self.selected or 1) if self.cases else None,
            "recall": self.matched / (self.expected or 1) if self.cases else None,
            "f1": self.f1() if self.cases else None,
            "ordered_exact_match": self.exact / self.cases if self.cases else None,
            "empty_set_false_recall": (
                self.false_recalls / self.empty_cases if self.empty_cases else None
            ),
        }


@dataclass
class _MetricsByLanguage:
    overall: _Metrics = field(default_factory=_Metrics)
    by_language: dict[str, _Metrics] = field(
        default_factory=lambda: {language: _Metrics() for language in _LANGUAGES},
    )

    def add(self, case: Case, actual: list[int]) -> None:
        self.overall.add(actual, case["expected"])
        self.by_language[case["language"]].add(actual, case["expected"])

    def as_report(self) -> dict[str, Any]:
        return {
            "overall": self.overall.as_report(),
            "by_language": {
                language: metrics.as_report() for language, metrics in self.by_language.items()
            },
        }


def _select(case: Case, policy: RetrievalPolicy) -> tuple[list[int], list[str]]:
    positions, reasons = select_examples(case["scores"], case["pairwise"], policy)
    return [case["ids"][position] for position in positions], reasons


def _measure(cases: list[Case], policy: RetrievalPolicy) -> dict[str, Any]:
    all_cases = _MetricsByLanguage()
    by_source = {source: _MetricsByLanguage() for source in _SOURCES}
    for case in cases:
        actual, _ = _select(case, policy)
        all_cases.add(case, actual)
        by_source[case["source"]].add(case, actual)
    return {
        **all_cases.as_report(),
        "by_source": {source: metrics.as_report() for source, metrics in by_source.items()},
    }


def _tune(cases: list[Case]) -> tuple[RetrievalPolicy, int]:
    if not cases:
        return _DEFAULT_POLICY, 0

    defaults = asdict(_DEFAULT_POLICY)
    choices = {
        name: tuple(dict.fromkeys((defaults[name], *alternatives)))
        for name, alternatives in _ALTERNATIVES.items()
    }
    best_policy = _DEFAULT_POLICY
    best_f1 = -1.0
    evaluated = 0
    for values in product(*choices.values()):
        policy = RetrievalPolicy(**dict(zip(choices, values)))
        metrics = _Metrics()
        for case in cases:
            actual, _ = _select(case, policy)
            metrics.add(actual, case["expected"])
        f1 = metrics.f1()
        if f1 > best_f1:
            best_policy = policy
            best_f1 = f1
        evaluated += 1
    return best_policy, evaluated


def _regressions(baseline: dict[str, Any], tuned: dict[str, Any]) -> list[str]:
    baseline_scopes = {"overall": baseline["overall"], **baseline["by_language"]}
    tuned_scopes = {"overall": tuned["overall"], **tuned["by_language"]}
    reasons = []
    for scope, metrics in baseline_scopes.items():
        for name, direction in _ACCEPTANCE_METRICS.items():
            before = metrics[name]
            after = tuned_scopes[scope][name]
            if before is not None and after is not None and direction * (after - before) < 0:
                reasons.append(f"holdout_regression.{scope}.{name}")
    return reasons


def _acceptance(
    labeled_tune: list[Case],
    labeled_holdout: list[Case],
    baseline_holdout: dict[str, Any],
    tuned_holdout: dict[str, Any],
    policy: RetrievalPolicy,
) -> dict[str, Any]:
    groups = {
        "tune": len({case["group"] for case in labeled_tune}),
        "holdout": len({case["group"] for case in labeled_holdout}),
    }
    reasons = []
    if not labeled_tune and not labeled_holdout:
        status = "observe_only"
        reasons.append("synthetic_only")
    else:
        for split, count in groups.items():
            if count < _MIN_LABELED_GROUPS:
                reasons.append(f"insufficient_labeled_groups.{split}")
        if labeled_holdout and {bool(case["expected"]) for case in labeled_holdout} != {False, True}:
            reasons.append("incomplete_labeled_holdout_coverage")
        if policy == _DEFAULT_POLICY:
            reasons.append("default_policy_retained")
        reasons.extend(_regressions(baseline_holdout, tuned_holdout))
        status = "rejected" if reasons else "eligible"
    return {
        "status": status,
        "reasons": reasons,
        "labeled_groups": groups,
        "minimum_labeled_groups_per_split": _MIN_LABELED_GROUPS,
        "automatic_release": False,
    }


def _trace(case: Case, policy: RetrievalPolicy) -> dict[str, Any]:
    actual, reasons = _select(case, policy)
    return {
        "selected": actual,
        "candidates": [
            {"id": candidate, "score": score, "reason": reason}
            for candidate, score, reason in zip(case["ids"], case["scores"], reasons, strict=True)
        ],
    }


def _report(
    cases: list[Case],
    replay: Case | None,
    tune: bool,
    shadow: bool = False,
) -> dict[str, Any]:
    if tune and shadow:
        raise ValueError("invalid_arguments")
    tune_cases = [case for case in cases if case["split"] == "tune"]
    holdout_cases = [case for case in cases if case["split"] == "holdout"]
    baseline = {
        "policy": asdict(_DEFAULT_POLICY),
        "tune": _measure(tune_cases, _DEFAULT_POLICY),
        "holdout": _measure(holdout_cases, _DEFAULT_POLICY),
    }
    tuning = None
    policy = _DEFAULT_POLICY
    if shadow:
        policy = SHADOW_POLICY
        labeled_tune = [case for case in tune_cases if case["source"] == "labeled"]
        labeled_holdout = [case for case in holdout_cases if case["source"] == "labeled"]
        tuned_holdout = _measure(holdout_cases, policy)
        tuning = {
            "policy": asdict(policy),
            "configurations_evaluated": 0,
            "selection_source": None,
            "tune": _measure(tune_cases, policy),
            "holdout": tuned_holdout,
            "acceptance": _acceptance(
                labeled_tune,
                labeled_holdout,
                baseline["holdout"]["by_source"]["labeled"],
                tuned_holdout["by_source"]["labeled"],
                policy,
            ),
        }
    elif tune:
        labeled_tune = [case for case in tune_cases if case["source"] == "labeled"]
        labeled_holdout = [case for case in holdout_cases if case["source"] == "labeled"]
        search_cases = labeled_tune if labeled_tune or labeled_holdout else tune_cases
        policy, evaluated = _tune(search_cases)
        tuned_holdout = _measure(holdout_cases, policy)
        tuning = {
            "policy": asdict(policy),
            "configurations_evaluated": evaluated,
            "selection_source": search_cases[0]["source"] if search_cases else None,
            "tune": _measure(tune_cases, policy),
            "holdout": tuned_holdout,
            "acceptance": _acceptance(
                labeled_tune,
                labeled_holdout,
                baseline["holdout"]["by_source"]["labeled"],
                tuned_holdout["by_source"]["labeled"],
                policy,
            ),
        }

    trace = None
    if replay is not None:
        trace = {
            name: replay[name] for name in ("id", "group", "language", "split", "source", "expected")
        }
        trace["baseline"] = _trace(replay, _DEFAULT_POLICY)
        trace["tuned"] = _trace(replay, policy) if tune or shadow else None
    report = {"baseline": baseline, "tuning": tuning, "replay": trace}
    if shadow:
        report["mode"] = "shadow"
        report["version"] = SHADOW_VERSION
    return report


class _Parser(argparse.ArgumentParser):
    def error(self, _message: str) -> None:
        self.exit(2, "reply_eval: invalid_arguments\n")


def main(argv: list[str] | None = None) -> int:
    parser = _Parser(
        prog="python -m evaluation.reply_eval",
        description=__doc__.splitlines()[0],
        allow_abbrev=False,
    )
    parser.add_argument("data", metavar="DATA.jsonl", help="path to the evaluation case file")
    parser.add_argument("--replay", metavar="ID", help="include the selected case and its decisions")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--tune", action="store_true", help="search the fixed policy grid offline")
    mode.add_argument(
        "--shadow",
        action="store_true",
        help="compare the fixed shadow policy offline without tuning",
    )
    args = parser.parse_args(argv)
    try:
        cases = load_cases(args.data)
    except ValueError as error:
        parser.exit(2, f"reply_eval: {error}\n")

    replay = None
    if args.replay is not None:
        replay = next((case for case in cases if case["id"] == args.replay), None)
        if replay is None:
            parser.exit(2, "reply_eval: unknown_replay_id\n")

    print(json.dumps(
        _report(cases, replay, args.tune, shadow=args.shadow),
        sort_keys=True,
        allow_nan=False,
    ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
