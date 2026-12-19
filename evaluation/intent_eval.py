"""Compare saved email triage predictions offline.

Synthetic replay (PyYAML is needed for the Chatwoot fixture):
    python -m evaluation.intent_eval ../chatwoot-email-workspace/spec/fixtures/email_triage/intent_eval_set.yml \\
        --baseline current=current.jsonl --candidate revised=revised.jsonl

Human-labeled validation (optional prices per million uncached input, cached input, output tokens):
    python -m evaluation.intent_eval labeled.jsonl --baseline current=current.jsonl \\
        --candidate revised=revised.jsonl --token-prices 1 0.2 3

Labels use id, language, expected_primary_category, expected_secondary_intent and
expected_red_line. Risk includes explicit red lines, payment disputes and high-risk
intent codes. Supply expected_intents when the full set has been annotated,
body for evidence and local rule diagnostics, and group/split (tune or holdout)
for human validation. Assign a shared group to related threads or variants. Use
source=public for publicly sourced text, and source=synthetic or --synthetic
for generated data. Both sources are observation-only. guard_blocks=true is skipped.

Predictions are JSONL with id, primary_category, secondary_intent, intents (code
list), review_required (the effective manual-routing decision), and optional
intent_evidence (code to span), intent_quotes (code to quote) and usage. Usage
input_tokens includes cached_input_tokens, which is a subset. Record measured
zeros explicitly. For a failed inference, keep its ID, error and effective
review_required in the file. Use opaque IDs and group names. Reports contain
aggregates, and the CLI performs no model calls or deployment actions.

Tune and holdout each require at least 20 groups, three risk-positive groups
and one fully labeled multi-intent case. The gate requires zero risk misses,
no drop in intent accuracy, full matches or per-language hierarchy matches,
and no increase in inference errors or evidence failures. Full matches require
the primary category, preferred secondary intent and complete intent set to match
on cases with expected_intents. Evidence must be verifiable against the body.
At least one accuracy, risk, inference or evidence measure must improve.
Estimated cost breaks quality ties on tune when available. Prompt and weak-rule
suggestions use tune data or unpartitioned synthetic cases. Holdout reports
provide validation metrics for the baseline and the selected strategy.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
from typing import Any

from core.email_intent_routing import confusion_guidance
from core.intent_classify import (
    BUSINESS_CATEGORIES, HIGH_RISK_INTENTS, OTHER_INTENT, PRIMARY_CATEGORIES, SECONDARY_BY_PRIMARY, SECONDARY_INTENTS,
    _locate_evidence_quote,
)
from core.redline import RedlineSeverity, detect_redline

_IDENTIFIER = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,127}")
_LANGUAGE = re.compile(r"[a-z]{2,3}(?:-[a-z0-9]{2,8})*")
_SPLITS = ("tune", "holdout")
_TOKEN_FIELDS = ("input_tokens", "cached_input_tokens", "output_tokens")
_MIN_GROUPS = 20
_MIN_RISK_GROUPS = 3
_QUALITY_FIELDS = ("hierarchy_correct", "primary_correct", "secondary_correct", "exact_intents_correct", "full_match_correct")
_FAILURE_FIELDS = ("inference_errors", "missing_or_invalid_intent_evidence")
_DIAGNOSTIC_LIMIT = 10
_PROMPT_SUGGESTION_LIMIT = 2


@dataclass(frozen=True)
class Case:
    id: str
    language: str
    primary: str
    secondary: str
    intents: frozenset[str] | None
    risk: bool
    group: str | None
    split: str | None
    body: str | None
    guard_blocks: bool
    synthetic: bool
    public: bool = False


@dataclass(frozen=True)
class Prediction:
    primary: str | None
    secondary: str | None
    intents: frozenset[str]
    review: bool
    evidence: dict[str, Any]
    usage: dict[str, int | None]


def _read_records(path: Path) -> list[dict[str, Any]]:
    """Read data and omit record contents from parse errors."""
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        with path.open(encoding="utf-8") as handle:
            data = []
            for number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                try:
                    data.append(json.loads(line))
                except ValueError:
                    raise ValueError(f"{path.name}: invalid JSON on line {number}") from None
    elif suffix in {".yml", ".yaml"}:
        try:
            import yaml
        except ImportError:
            raise ValueError("YAML labels require PyYAML. JSONL labels are also supported.") from None
        try:
            data = yaml.safe_load(path.read_text(encoding="utf-8"))
        except yaml.YAMLError:
            raise ValueError(f"{path.name}: invalid YAML") from None
    elif suffix == ".json":
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except ValueError:
            raise ValueError(f"{path.name}: invalid JSON") from None
    else:
        raise ValueError("use a .jsonl, .json, .yaml or .yml file")
    if not isinstance(data, list) or any(not isinstance(row, dict) for row in data):
        raise ValueError(f"{path.name}: expected a list of records")
    return data


def _indexed(path: Path) -> dict[str, dict[str, Any]]:
    records = {}
    for number, row in enumerate(_read_records(path), start=1):
        case_id = row.get("id")
        if not isinstance(case_id, str) or not _IDENTIFIER.fullmatch(case_id):
            raise ValueError(f"{path.name}: invalid id in record {number}")
        if case_id in records:
            raise ValueError(f"{path.name}: duplicate id {case_id}")
        records[case_id] = row
    return records


def _intent_codes(raw: Any) -> frozenset[str]:
    if not isinstance(raw, list) or not raw or any(code not in SECONDARY_INTENTS for code in raw):
        raise ValueError("invalid intent codes")
    codes = frozenset(raw)
    if len(codes) != len(raw):
        raise ValueError("duplicate intent codes")
    return codes


def _label(case_id: str, row: dict[str, Any], synthetic: bool) -> Case:
    language = row.get("language")
    if not isinstance(language, str) or not _LANGUAGE.fullmatch(language):
        raise ValueError("invalid language")
    primary, secondary = row.get("expected_primary_category"), row.get("expected_secondary_intent")
    if primary not in PRIMARY_CATEGORIES or secondary not in SECONDARY_BY_PRIMARY[primary]:
        raise ValueError("invalid expected category/intent")
    raw_intents = row.get("expected_intents")
    intents = _intent_codes(raw_intents) if raw_intents is not None else None
    if intents is not None and secondary not in intents:
        raise ValueError("expected_intents must include expected_secondary_intent")
    red_line, guard = row.get("expected_red_line"), row.get("guard_blocks", False)
    if type(red_line) is not bool or type(guard) is not bool:
        raise ValueError("expected_red_line and guard_blocks must be boolean")
    risk = red_line or primary == "payment_dispute" or bool(HIGH_RISK_INTENTS.intersection(intents or {secondary}))
    group, split = row.get("group"), row.get("split")
    if group is not None and (not isinstance(group, str) or not _IDENTIFIER.fullmatch(group)):
        raise ValueError("invalid group")
    if split is not None and (split not in _SPLITS or group is None):
        raise ValueError("split requires a group and must be tune or holdout")
    body = row.get("body")
    if body is not None and not isinstance(body, str):
        raise ValueError("invalid body")
    source = row.get("source")
    if source not in (None, "labeled", "synthetic", "public"):
        raise ValueError("source must be labeled, synthetic or public")
    public = source == "public"
    synthetic = not public and (
        synthetic or source == "synthetic" or row.get("annotator") in ("ai-draft", "shopmind-template-fewshot")
    )
    return Case(case_id, language, primary, secondary, intents, risk, group, split, body, guard, synthetic, public=public)


def load_labels(path: Path, synthetic: bool = False) -> list[Case]:
    cases = []
    split_by_group = {}
    for case_id, row in _indexed(path).items():
        try:
            case = _label(case_id, row, synthetic)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"label {case_id}: {exc}") from None
        if case.group is not None and split_by_group.setdefault(case.group, case.split) != case.split:
            raise ValueError(f"group {case.group} occurs in multiple splits")
        cases.append(case)
    if not any(not case.guard_blocks for case in cases):
        raise ValueError("no eligible labels after guard exclusions")
    return cases


def _usage(raw: Any) -> dict[str, int | None]:
    if raw is None:
        return dict.fromkeys(_TOKEN_FIELDS)
    if not isinstance(raw, dict):
        raise ValueError("invalid usage")
    values = {
        "input_tokens": raw.get("total_input_tokens", raw.get("input_tokens")),
        "cached_input_tokens": raw.get("cached_input_tokens", raw.get("cache_read_input_tokens")),
        "output_tokens": raw.get("output_tokens"),
    }
    if any(value is not None and (type(value) is not int or value < 0) for value in values.values()):
        raise ValueError("invalid token counts")
    total, cached = values["input_tokens"], values["cached_input_tokens"]
    if total is not None and cached is not None and cached > total:
        raise ValueError("cached input exceeds total input")
    return values


def _prediction(row: dict[str, Any]) -> Prediction:
    review = row.get("review_required")
    if type(review) is not bool:
        raise ValueError("review_required must be boolean")
    usage = _usage(row.get("usage"))
    error = row.get("error")
    if error is not None:
        if not isinstance(error, str) or not _IDENTIFIER.fullmatch(error):
            raise ValueError("error must be an error code")
        return Prediction(None, None, frozenset(), review, {}, usage)

    raw_intents = row.get("intents")
    if isinstance(raw_intents, list) and raw_intents and all(isinstance(item, dict) for item in raw_intents):
        primary, secondary = raw_intents[0].get("primary"), raw_intents[0].get("secondary")
        codes = _intent_codes([item.get("secondary") for item in raw_intents])
        evidence = {item["secondary"]: item.get("evidence") for item in raw_intents}
    else:
        primary, secondary = row.get("primary_category"), row.get("secondary_intent")
        codes = _intent_codes(raw_intents)
        evidence = {}
        for field in ("intent_quotes", "intent_evidence"):
            value = row.get(field)
            if value is None:
                continue
            if not isinstance(value, dict):
                raise ValueError(f"invalid {field}")
            evidence.update(value)
        required_codes = codes - {OTHER_INTENT} or {OTHER_INTENT}
        if len(required_codes) == 1:
            evidence.setdefault(next(iter(required_codes)), row.get("evidence") or row.get("evidence_quote"))
    if primary not in PRIMARY_CATEGORIES or secondary not in SECONDARY_BY_PRIMARY[primary] or secondary not in codes:
        raise ValueError("invalid predicted category/intent")
    return Prediction(primary, secondary, codes, review, evidence, usage)


def load_predictions(path: Path, cases: list[Case]) -> dict[str, Prediction]:
    if path.suffix.lower() != ".jsonl":
        raise ValueError("predictions must use .jsonl")
    records = _indexed(path)
    eligible = {case.id for case in cases if not case.guard_blocks}
    missing, extra = eligible - records.keys(), records.keys() - {case.id for case in cases}
    if missing or extra:
        raise ValueError(f"{path.name}: IDs do not match labels ({len(missing)} missing, {len(extra)} unexpected)")
    result = {}
    for case_id in sorted(eligible):
        try:
            result[case_id] = _prediction(records[case_id])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"prediction {case_id}: {exc}") from None
    return result


def _evidence_span(value: Any, body: str | None) -> tuple[int, int] | None:
    if isinstance(value, str):
        return _locate_evidence_quote(body if body is not None else value.strip(), value)
    if isinstance(value, dict):
        start, end = value.get("start"), value.get("end")
        if type(start) is int and type(end) is int and 0 <= start < end and (
            body is None or (end <= len(body) and bool(body[start:end].strip()))
        ):
            return start, end
    return None


def _evidence_counts(prediction: Prediction, body: str | None) -> tuple[int, int, int]:
    if prediction.primary not in BUSINESS_CATEGORIES:
        return 0, 0, 0
    codes = prediction.intents - {OTHER_INTENT} or {OTHER_INTENT}
    spans = {}
    for code in codes:
        evidence = prediction.evidence.get(code)
        values = evidence if isinstance(evidence, list) else [evidence]
        options = (_evidence_span(value, body) for value in values)
        span = next((option for option in options if option is not None), None)
        if span is not None:
            spans[code] = span
    if body is None:
        return 0, len(codes) - len(spans), len(spans)
    verified = sum(
        not any(code != other and start < other_end and other_start < end
                for other, (other_start, other_end) in spans.items())
        for code, (start, end) in spans.items()
    )
    return verified, len(codes) - verified, 0


def _rate(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def _metrics(pairs: list[tuple[Case, Prediction]]) -> dict[str, Any]:
    counts = Counter()
    counts["cases"] = len(pairs)
    for case, prediction in pairs:
        primary_correct = case.primary == prediction.primary
        secondary_correct = case.secondary == prediction.secondary
        hierarchy_correct = primary_correct and secondary_correct
        complete_intents = case.intents is not None
        exact_intents_correct = complete_intents and case.intents == prediction.intents
        counts["primary_correct"] += primary_correct
        counts["secondary_correct"] += secondary_correct
        counts["hierarchy_correct"] += hierarchy_correct
        counts["complete_intent_labels"] += complete_intents
        counts["exact_intents_correct"] += exact_intents_correct
        counts["full_match_correct"] += hierarchy_correct and exact_intents_correct
        counts["risk_cases"] += case.risk
        counts["risk_misses"] += case.risk and not prediction.review
        counts["reviewed"] += prediction.review
        counts["non_risk_reviewed"] += not case.risk and prediction.review
        counts["inference_errors"] += prediction.primary is None
        body = (case.body or "").strip() or None
        counts["evidence_body_unavailable_cases"] += not body
        verified, invalid, unverified = _evidence_counts(prediction, body)
        counts["verified_intent_evidence"] += verified
        counts["missing_or_invalid_intent_evidence"] += invalid
        counts["unverified_intent_evidence"] += unverified
        counts["intent_evidence_checks"] += verified + invalid
    return {
        **counts,
        "primary_accuracy": _rate(counts["primary_correct"], len(pairs)),
        "secondary_accuracy": _rate(counts["secondary_correct"], len(pairs)),
        "hierarchy_accuracy": _rate(counts["hierarchy_correct"], len(pairs)),
        "exact_intents_accuracy": _rate(counts["exact_intents_correct"], counts["complete_intent_labels"]),
        "full_match_accuracy": _rate(counts["full_match_correct"], counts["complete_intent_labels"]),
        "risk_miss_rate": _rate(counts["risk_misses"], counts["risk_cases"]),
        "manual_review_rate": _rate(counts["reviewed"], len(pairs)),
        "non_risk_manual_review_rate": _rate(counts["non_risk_reviewed"], len(pairs) - counts["risk_cases"]),
        "missing_intent_evidence_rate": _rate(counts["missing_or_invalid_intent_evidence"], counts["intent_evidence_checks"]),
    }


def _multi_intent_metrics(pairs: list[tuple[Case, Prediction]]) -> dict[str, Any]:
    """Score full labels on all multi-intent cases and concrete codes on valid responses."""
    missing, extra = Counter(), Counter()
    cases = inference_errors = full_match_correct = exact_intents_correct = preferred_only_errors = 0
    overlap_total = expected_total = predicted_total = 0
    for case, prediction in pairs:
        if case.intents is None:
            continue
        expected = case.intents - {OTHER_INTENT}
        if len(expected) < 2:
            continue
        cases += 1
        if prediction.primary is None:
            inference_errors += 1
            continue
        primary_correct = case.primary == prediction.primary
        secondary_correct = case.secondary == prediction.secondary
        intents_correct = case.intents == prediction.intents
        exact_intents_correct += intents_correct
        full_match_correct += primary_correct and secondary_correct and intents_correct
        preferred_only_errors += primary_correct and not secondary_correct and intents_correct
        predicted = prediction.intents - {OTHER_INTENT}
        missing.update(expected - predicted)
        extra.update(predicted - expected)
        overlap_total += len(expected & predicted)
        expected_total += len(expected)
        predicted_total += len(predicted)
    return {
        "cases": cases,
        "inference_errors": inference_errors,
        "full_match_correct": full_match_correct,
        "exact_intents_correct": exact_intents_correct,
        "preferred_only_errors": preferred_only_errors,
        "missing": dict(sorted(missing.items())),
        "extra": dict(sorted(extra.items())),
        "micro_precision": _rate(overlap_total, predicted_total),
        "micro_recall": _rate(overlap_total, expected_total),
    }


def _token_report(pairs: list[tuple[Case, Prediction]], prices: tuple[float, ...] | None) -> dict[str, Any]:
    totals, missing = {}, {}
    for field in _TOKEN_FIELDS:
        values = [prediction.usage[field] for _, prediction in pairs]
        missing[field] = values.count(None)
        totals[field] = sum(value for value in values if value is not None) if not missing[field] else None
    cost = None
    if prices is not None and None not in totals.values():
        total, cached, output = (totals[field] for field in _TOKEN_FIELDS)
        cost = ((total - cached) * prices[0] + cached * prices[1] + output * prices[2]) / 1_000_000
    return {"totals": totals, "missing_cases": missing, "estimated_cost": cost}


def _confusions(pairs: list[tuple[Case, Prediction]], label: str) -> list[dict[str, Any]]:
    errors = Counter(
        (case.language, getattr(case, label), getattr(prediction, label) or "inference_error")
        for case, prediction in pairs if getattr(case, label) != getattr(prediction, label)
    )
    return [
        {"language": language, "expected": expected, "predicted": predicted, "cases": count}
        for (language, expected, predicted), count in sorted(errors.items(), key=lambda item: (-item[1], item[0]))
    ]


def _rule_suggestions(pairs: list[tuple[Case, Prediction]]) -> list[dict[str, Any]]:
    misses, controls = Counter(), Counter()
    for case, prediction in pairs:
        if not case.body or (case.risk and prediction.review):
            continue
        weak_rules = {hit.rule_id for hit in detect_redline(case.body).hits if hit.severity is RedlineSeverity.WEAK}
        if case.risk:
            misses.update(weak_rules or {"no_weak_body_match"})
        else:
            controls.update(weak_rules)
    return [
        {
            "rule": rule,
            "missed_risk_cases": count,
            "non_risk_body_matches": controls[rule],
            "suggestion": (
                "Check localized risk phrases and retain matched non-risk controls before changing rule severity."
                if rule != "no_weak_body_match"
                else "Check missed risk language for specific phrases and add positive and negative fixtures."
            ),
        }
        for (rule, count) in sorted(misses.items(), key=lambda item: (-item[1], item[0]))[:_DIAGNOSTIC_LIMIT]
    ]


def _prompt_suggestions(confusions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    counts = Counter()
    for pair in confusions:
        guidance = confusion_guidance(pair["expected"], pair["predicted"])
        if guidance is not None:
            counts[guidance] += pair["cases"]
    ranked = sorted(counts.items(), key=lambda item: (-item[1], item[0][0]))
    return [
        {"rule_id": rule_id, "cases": count, "suggestion": guidance}
        for (rule_id, guidance), count in ranked[:_PROMPT_SUGGESTION_LIMIT]
    ]


def _report(cases: list[Case], predictions: dict[str, Prediction], prices: tuple[float, ...] | None) -> dict[str, Any]:
    pairs = [(case, predictions[case.id]) for case in cases]
    by_language = defaultdict(list)
    for case, prediction in pairs:
        by_language[case.language].append((case, prediction))
    primary, secondary = (_confusions(pairs, label) for label in ("primary", "secondary"))
    report = {
        "metrics": _metrics(pairs),
        "multi_intent": _multi_intent_metrics(pairs),
        "by_language": {language: _metrics(rows) for language, rows in sorted(by_language.items())},
        "tokens": _token_report(pairs, prices),
        "primary_confusions": primary,
        "secondary_confusions": secondary,
    }
    tuning_pairs = [
        (case, prediction) for case, prediction in pairs
        if case.split == "tune" or (case.split is None and case.synthetic)
    ]
    if tuning_pairs:
        report["prompt_suggestions"] = _prompt_suggestions(_confusions(tuning_pairs, "secondary"))
        report["weak_rule_suggestions"] = _rule_suggestions(tuning_pairs)
    return report


def _coverage(cases: list[Case]) -> dict[str, int]:
    return {
        "cases": len(cases),
        "independent_groups": len({case.group for case in cases if case.group is not None}),
        "risk_positive_groups": len({case.group for case in cases if case.group is not None and case.risk}),
        "multi_intent_cases": sum(case.intents is not None and len(case.intents) > 1 for case in cases),
    }


def _quality_rank(report: dict[str, Any]) -> tuple[int, ...]:
    metrics = report["metrics"]
    return (
        *(-metrics[field] for field in _QUALITY_FIELDS),
        metrics["risk_misses"],
        *(metrics[field] for field in _FAILURE_FIELDS),
    )


def _gate(baseline: dict[str, Any], candidate: dict[str, Any]) -> list[str]:
    reasons = []
    before, after = baseline["metrics"], candidate["metrics"]
    if after["risk_misses"]:
        reasons.append("risk_misses")
    reasons.extend(field for field in _QUALITY_FIELDS if after[field] < before[field])
    reasons.extend(
        f"language_hierarchy_correct:{language}"
        for language, metrics in baseline["by_language"].items()
        if candidate["by_language"][language]["hierarchy_correct"] < metrics["hierarchy_correct"]
    )
    reasons.extend(field for field in _FAILURE_FIELDS if after[field] > before[field])
    if after["unverified_intent_evidence"]:
        reasons.append("unverified_intent_evidence")
    if not reasons and _quality_rank(candidate) == _quality_rank(baseline):
        reasons.append("no_improvement")
    return reasons


def compare(
    cases: list[Case], predictions: dict[str, dict[str, Prediction]], baseline: str,
    prices: tuple[float, ...] | None = None,
) -> dict[str, Any]:
    eligible = [case for case in cases if not case.guard_blocks]
    split_cases = {split: [case for case in eligible if case.split == split] for split in _SPLITS}
    coverage = {split: _coverage(rows) for split, rows in split_cases.items()}
    observation_reasons = []
    if any(case.synthetic for case in cases):
        observation_reasons.append("synthetic_labels")
    if any(case.public for case in cases):
        observation_reasons.append("public_labels")
    if any(case.split is None for case in eligible):
        observation_reasons.append("unassigned_labels")
    for split, counts in coverage.items():
        if counts["independent_groups"] < _MIN_GROUPS:
            observation_reasons.append(f"{split}_insufficient_groups")
        if counts["risk_positive_groups"] < _MIN_RISK_GROUPS:
            observation_reasons.append(f"{split}_insufficient_risk_groups")
        if not counts["multi_intent_cases"]:
            observation_reasons.append(f"{split}_missing_multi_intent_labels")

    result = {
        "baseline": baseline,
        "eligible_cases": len(eligible),
        "guard_exclusions": len(cases) - len(eligible),
        "split_coverage": coverage,
        "prices_per_million": dict(zip(("uncached_input_tokens", *_TOKEN_FIELDS[1:]), prices)) if prices is not None else None,
        "automatic_rollout": False,
    }
    if observation_reasons:
        tune_only = bool(split_cases["tune"] and split_cases["holdout"])
        observed = split_cases["tune"] if tune_only else eligible
        return {**result, "status": "observation_only", "reasons": observation_reasons,
                "observation_scope": "tune" if tune_only else "all_eligible",
                "observations": {name: _report(observed, rows, prices) for name, rows in predictions.items()}}

    tune = {name: _report(split_cases["tune"], rows, prices) for name, rows in predictions.items()}
    result["tune"] = tune
    gates = {name: _gate(tune[baseline], report) for name, report in tune.items() if name != baseline}
    result["tune_candidate_gates"] = gates
    qualified = [name for name, reasons in gates.items() if not reasons]
    if not qualified:
        return {**result, "status": "no_qualified_candidate"}

    def rank(name: str) -> tuple[tuple[int, ...], float, str]:
        report = tune[name]
        cost = report["tokens"]["estimated_cost"]
        return _quality_rank(report), math.inf if cost is None else cost, name

    selected = min(qualified, key=rank)
    holdout = {name: _report(split_cases["holdout"], predictions[name], prices) for name in (baseline, selected)}
    reasons = _gate(holdout[baseline], holdout[selected])
    status = "holdout_rejected" if reasons else "holdout_passed_for_manual_review"
    return {**result, "status": status, "selected_on_tune": selected, "holdout": holdout, "reasons": reasons}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("labels", type=Path)
    parser.add_argument("--baseline", required=True, metavar="NAME=FILE")
    parser.add_argument("--candidate", action="append", required=True, metavar="NAME=FILE")
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--token-prices", nargs=3, type=float, metavar=("INPUT", "CACHED", "OUTPUT"))
    args = parser.parse_args(argv)
    prices = tuple(args.token_prices) if args.token_prices is not None else None
    if prices is not None and (any(not math.isfinite(price) or price < 0 for price in prices) or not any(prices)):
        parser.error("token prices must be finite and nonnegative, with at least one positive price")

    try:
        cases = load_labels(args.labels, args.synthetic)
        predictions = {}
        for option in [args.baseline, *args.candidate]:
            name, _, filename = option.partition("=")
            if not _IDENTIFIER.fullmatch(name) or not filename or name in predictions:
                raise ValueError("each strategy needs a unique NAME=FILE argument")
            predictions[name] = load_predictions(Path(filename), cases)
        report = compare(cases, predictions, next(iter(predictions)), prices)
    except (OSError, UnicodeError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
