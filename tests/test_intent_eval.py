import json

import pytest

from evaluation.intent_eval import compare, load_labels, load_predictions, main


PRICES = (1.0, 0.2, 2.0)


def _write(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


def _label(case_id, **overrides):
    return {
        "id": case_id,
        "language": "en",
        "expected_primary_category": "logistics",
        "expected_secondary_intent": "delay",
        "expected_red_line": False,
        "body": "Delivery is late. Send the tracking link.",
        **overrides,
    }


def _prediction(case_id, **overrides):
    return {
        "id": case_id,
        "primary_category": "logistics",
        "secondary_intent": "delay",
        "intents": ["delay"],
        "intent_quotes": {"delay": "Delivery is late"},
        "review_required": False,
        "usage": {"input_tokens": 100, "cached_input_tokens": 20, "output_tokens": 10},
        **overrides,
    }


def _strategies(tmp_path, rows, **strategies):
    labels = load_labels(_write(tmp_path / "labels.jsonl", rows))
    predictions = {
        name: load_predictions(_write(tmp_path / f"{name}.jsonl", raw), labels)
        for name, raw in strategies.items()
    }
    return labels, predictions


def _partitioned_rows():
    rows = []
    predictions = []
    for split in ("tune", "holdout"):
        for index in range(20):
            case_id = f"{split}-{index}"
            risk = index < 3
            intents = ["delay", "tracking_request"] if index == 3 else ["delay"]
            rows.append(_label(case_id, group=case_id, split=split, expected_red_line=risk, expected_intents=intents))
            predictions.append(_prediction(
                case_id, intents=intents, review_required=risk,
                intent_quotes={"delay": "Delivery is late", "tracking_request": "Send the tracking link"},
            ))
    return rows, predictions


def _with_wrong_intent(row):
    return {**row, "secondary_intent": "no_tracking_update", "intents": ["no_tracking_update"],
            "intent_quotes": {"no_tracking_update": "Delivery is late"}}


def test_synthetic_observation_reports_multilingual_confusions_evidence_risk_and_tokens(tmp_path):
    rows = [
        _label("blocked", guard_blocks=True),
        _label("risk", body="This is a dispute.", expected_red_line=True,
               expected_primary_category="payment_dispute", expected_secondary_intent="dispute"),
        _label("control", body="This is a dispute about the delivery estimate."),
        _label("multi", language="es", body="El envío va tarde. Quiero el enlace de seguimiento.",
               expected_intents=["delay", "tracking_request"]),
        _label("error", language="zh", body=None),
    ]
    rows = [{**row, "source": "synthetic"} for row in rows]
    recorded = [
        _prediction("multi", intents=["tracking_request", "delay"],
                    intent_evidence={"tracking_request": {"start": 100, "end": 110}},
                    intent_quotes={"delay": "El envío va tarde"}),
        {"id": "error", "error": "timeout", "review_required": True},
        _prediction("risk", intent_quotes={"delay": "previous message"}),
        _prediction("control", intents=[{"primary": "logistics", "secondary": "delay", "evidence": ["delivery estimate"]}],
                    usage={"total_input_tokens": 60, "input_tokens": 40, "cache_read_input_tokens": 20, "output_tokens": 6}),
    ]
    cases, strategies = _strategies(tmp_path, rows, baseline=recorded, candidate=recorded)
    report = compare(cases, strategies, "baseline", PRICES)
    assert report["status"] == "observation_only"
    assert report["eligible_cases"] == 4
    assert report["guard_exclusions"] == 1
    observed = report["observations"]["baseline"]
    assert observed["metrics"]["primary_accuracy"] == 0.5
    assert observed["metrics"]["secondary_accuracy"] == 0.5
    assert observed["metrics"]["exact_intents_accuracy"] == 1
    assert observed["metrics"]["complete_intent_labels"] == 1
    assert observed["metrics"]["manual_review_rate"] == 0.25
    assert observed["metrics"]["risk_miss_rate"] == 1
    assert observed["metrics"]["missing_or_invalid_intent_evidence"] == 2
    assert observed["metrics"]["evidence_body_unavailable_cases"] == 1
    assert observed["by_language"]["es"]["exact_intents_accuracy"] == 1
    assert observed["by_language"]["zh"]["risk_miss_rate"] is None
    assert observed["secondary_confusions"][0] == {
        "language": "en", "expected": "dispute", "predicted": "delay", "cases": 1,
    }
    assert observed["weak_rule_suggestions"][0]["rule"] == "cb_en_weak_dispute"
    assert observed["weak_rule_suggestions"][0]["non_risk_body_matches"] == 1
    assert observed["tokens"]["missing_cases"]["input_tokens"] == 1
    assert observed["tokens"]["totals"]["input_tokens"] is None
    assert observed["tokens"]["estimated_cost"] is None
    assert "previous message" not in json.dumps(report)


def test_prompt_candidates_count_known_pairs_across_directions_and_languages(tmp_path):
    errors = [
        ("en", "delay", "delivery_estimate"),
        ("es", "delivery_estimate", "delay"),
        ("sv", "delay", "delivery_estimate"),
        ("en", "delay", "no_tracking_update"),
        ("zh", "no_tracking_update", "delay"),
        ("en", "no_tracking_update", "tracking_request"),
        ("en", "delay", "tracking_request"),
    ]
    rows = [
        _label(f"example-{i}", source="synthetic", body="PRIVATE_BODY_SENTINEL", language=language,
               expected_secondary_intent=expected)
        for i, (language, expected, _) in enumerate(errors)
    ]
    recorded = [
        _prediction(f"example-{i}", secondary_intent=predicted, intents=[predicted],
                    intent_quotes={predicted: "PRIVATE_BODY_SENTINEL"})
        for i, (_, _, predicted) in enumerate(errors)
    ]
    cases, strategies = _strategies(tmp_path, rows, current=recorded, revised=recorded)
    report = compare(cases, strategies, "current", PRICES)["observations"]["revised"]
    assert report["prompt_suggestions"][0] == {
        "rule_id": "estimate_vs_delay",
        "cases": 3,
        "suggestion": 'delivery_estimate asks when the order is expected ("What day should it arrive?"). '
                      'delay reports a postponement or missed deadline ("It was due yesterday and is late").',
    }
    assert [(item["rule_id"], item["cases"]) for item in report["prompt_suggestions"]] == [
        ("estimate_vs_delay", 3), ("no_tracking_update_vs_delay", 2),
    ]
    assert {"language": "en", "expected": "delay", "predicted": "tracking_request", "cases": 1} in report["secondary_confusions"]
    assert "PRIVATE_BODY_SENTINEL" not in json.dumps(report)


@pytest.mark.parametrize("predictions, message", [
    ([], "1 missing"),
    ([_prediction("one"), _prediction("unknown")], "1 unexpected"),
    ([_prediction("one"), _prediction("one")], "duplicate id"),
    ([_prediction("one", review_required=None)], "review_required must be boolean"),
    ([_prediction("one", usage={"input_tokens": 1, "cached_input_tokens": 2})], "cached input exceeds total input"),
])
def test_refuses_incomplete_or_invalid_pairing(tmp_path, predictions, message):
    labels = load_labels(_write(tmp_path / "labels.jsonl", [_label("one")]))
    with pytest.raises(ValueError, match=message):
        load_predictions(_write(tmp_path / "predictions.jsonl", predictions), labels)


def test_rejects_group_split_leakage_even_when_a_guard_blocked_case_is_present(tmp_path):
    rows = [_label("one", group="thread", split="tune"),
            _label("two", group="thread", split="holdout", guard_blocks=True)]
    with pytest.raises(ValueError, match="group thread occurs in multiple splits"):
        load_labels(_write(tmp_path / "labels.jsonl", rows))


def test_manual_risk_includes_gold_payment_category_and_high_risk_codes(tmp_path):
    rows = [
        _label("explicit", expected_red_line=True),
        _label("payment", expected_primary_category="payment_dispute", expected_secondary_intent="other"),
        _label("delivery", expected_secondary_intent="delivered_not_received"),
        _label("multi", expected_intents=["delay", "duplicate_charge"]),
        _label("routine"),
    ]
    labels = load_labels(_write(tmp_path / "labels.jsonl", rows))
    assert {case.id for case in labels if case.risk} == {"explicit", "payment", "delivery", "multi"}


@pytest.mark.parametrize("source", ["public", "synthetic"])
def test_public_and_synthetic_sources_force_observation_with_sufficient_coverage(tmp_path, source):
    labels, revised = _partitioned_rows()
    labels[24].update(source=source, annotator="ai-draft")
    current = list(revised)
    current[4] = _with_wrong_intent(current[4])
    current[24] = _with_wrong_intent(current[24])
    cases, strategies = _strategies(tmp_path, labels, current=current, revised=revised)

    report = compare(cases, strategies, "current", PRICES)

    assert report["status"] == "observation_only"
    assert report["reasons"] == [f"{source}_labels"]
    assert report["observation_scope"] == "tune"
    assert "selected_on_tune" not in report


def test_hierarchy_regression_cannot_hide_behind_matching_marginal_accuracies(tmp_path):
    labels, current = _partitioned_rows()
    for index in (5, 6):
        labels[index]["expected_secondary_intent"] = "other"
        del labels[index]["expected_intents"]
    current[5] = _prediction("tune-5", primary_category="returns_refund", secondary_intent="refund_request",
                             intents=["refund_request"], intent_quotes={"refund_request": "Delivery is late"})
    current[6] = _prediction("tune-6", secondary_intent="other", intents=["other"],
                             intent_quotes={"other": "Delivery is late"})
    revised = list(current)
    revised[5] = {**current[6], "id": "tune-5", "primary_category": "returns_refund"}
    revised[6] = _prediction("tune-6")
    cases, strategies = _strategies(tmp_path, labels, current=current, revised=revised)
    report = compare(cases, strategies, "current", PRICES)
    assert report["status"] == "no_qualified_candidate"
    baseline, candidate = (report["tune"][name]["metrics"] for name in ("current", "revised"))
    assert baseline["primary_accuracy"] == candidate["primary_accuracy"] == 0.95
    assert baseline["secondary_accuracy"] == candidate["secondary_accuracy"] == 0.95
    assert baseline["hierarchy_accuracy"] == 0.95
    assert candidate["hierarchy_accuracy"] == 0.90
    assert report["tune_candidate_gates"]["revised"] == ["hierarchy_correct", "language_hierarchy_correct:en"]


def test_full_match_regression_blocks_candidate_with_unchanged_component_scores(tmp_path):
    labels, current = _partitioned_rows()
    labels[4].update(expected_secondary_intent="other", expected_intents=["other"])
    labels[6]["language"] = "es"
    del labels[6]["expected_intents"]
    current[0]["review_required"] = False
    current[3]["secondary_intent"] = "tracking_request"
    current[4] = _prediction(
        "tune-4", primary_category="returns_refund", secondary_intent="other", intents=["other", "refund_request"],
        intent_quotes={"refund_request": "Delivery is late"},
    )
    revised = list(current)
    revised[0] = {**current[0], "review_required": True}
    revised[4] = {**current[4], "intents": ["other"], "intent_quotes": {"other": "Delivery is late"}}
    revised[5] = {**current[5], "intents": ["delay", "tracking_request"]}
    cases, strategies = _strategies(tmp_path, labels, current=current, revised=revised)

    report = compare(cases, strategies, "current", PRICES)

    assert report["status"] == "no_qualified_candidate"
    assert report["tune_candidate_gates"]["revised"] == ["full_match_correct"]
    baseline, candidate = (report["tune"][name]["metrics"] for name in ("current", "revised"))
    assert baseline["complete_intent_labels"] == candidate["complete_intent_labels"] == 19
    assert baseline["full_match_correct"] == 17
    assert candidate["full_match_correct"] == 16
    assert baseline["full_match_accuracy"] == 17 / 19
    assert candidate["full_match_accuracy"] == 16 / 19
    partial = report["tune"]["revised"]["by_language"]["es"]
    assert partial["full_match_correct"] == 0
    assert partial["full_match_accuracy"] is None


@pytest.mark.parametrize("stage, offset", [("tune", 0), ("holdout", 20)])
def test_language_hierarchy_regression_blocks_overall_accuracy_gain(tmp_path, stage, offset):
    labels, current = _partitioned_rows()
    revised = list(current)
    for start in (0, 20):
        current[start + 4] = _with_wrong_intent(current[start + 4])
        current[start + 6] = _with_wrong_intent(current[start + 6])
    labels[offset + 5]["language"] = "es"
    revised[offset + 5] = _with_wrong_intent(revised[offset + 5])
    cases, strategies = _strategies(tmp_path, labels, current=current, revised=revised)
    report = compare(cases, strategies, "current", PRICES)
    baseline, candidate = (report[stage][name] for name in ("current", "revised"))
    assert baseline["metrics"]["hierarchy_correct"] == 18
    assert candidate["metrics"]["hierarchy_correct"] == 19
    assert baseline["by_language"]["es"]["hierarchy_correct"] == 1
    assert candidate["by_language"]["es"]["hierarchy_correct"] == 0
    if stage == "tune":
        assert report["status"] == "no_qualified_candidate"
        assert report["tune_candidate_gates"]["revised"] == ["language_hierarchy_correct:es"]
        assert "holdout" not in report
    else:
        assert report["status"] == "holdout_rejected"
        assert report["reasons"] == ["language_hierarchy_correct:es"]


def test_selects_on_tune_and_rejects_holdout_risk_without_falling_back(tmp_path):
    labels, current = _partitioned_rows()
    cheap = {"input_tokens": 80, "cached_input_tokens": 20, "output_tokens": 10}
    cheaper = {"input_tokens": 60, "cached_input_tokens": 20, "output_tokens": 10}
    winner = [{**row, "usage": cheaper} for row in current]
    winner[20] = {**winner[20], "review_required": False}
    runner_up = [{**row, "usage": cheap} for row in current]
    current[4] = _with_wrong_intent(current[4])
    current[5] = _with_wrong_intent(current[5])
    runner_up[5] = _with_wrong_intent(runner_up[5])
    fails_tune = [{**row, "usage": cheaper} for row in current]
    fails_tune[0] = {**fails_tune[0], "review_required": False}
    current[24] = _with_wrong_intent(current[24])
    winner[24] = _with_wrong_intent(winner[24])
    cases, strategies = _strategies(tmp_path, labels, current=current, winner=winner,
                                  runner_up=runner_up, fails_tune=fails_tune)
    report = compare(cases, strategies, "current", PRICES)
    assert report["status"] == "holdout_rejected"
    assert report["selected_on_tune"] == "winner"
    assert set(report["holdout"]) == {"current", "winner"}
    assert report["tune_candidate_gates"]["runner_up"] == []
    assert report["tune_candidate_gates"]["fails_tune"] == ["risk_misses"]
    assert report["reasons"] == ["risk_misses"]
    assert report["holdout"]["winner"]["metrics"]["risk_misses"] == 1
    assert report["holdout"]["winner"]["secondary_confusions"] == [
        {"language": "en", "expected": "delay", "predicted": "no_tracking_update", "cases": 1},
    ]
    assert "prompt_suggestions" not in report["holdout"]["winner"]
    assert "weak_rule_suggestions" not in report["holdout"]["winner"]
    assert report["tune"]["winner"]["prompt_suggestions"] == []
    assert report["automatic_rollout"] is False


def test_cost_uses_uncached_input_and_higher_cost_allows_quality_improvement(tmp_path):
    labels, current = _partitioned_rows()
    revised = [
        {**row, "usage": {"input_tokens": 180, "cached_input_tokens": 60, "output_tokens": 10}}
        for row in current
    ]
    current[4] = _with_wrong_intent(current[4])
    current[24] = _with_wrong_intent(current[24])
    cases, strategies = _strategies(tmp_path, labels, current=current, revised=revised)
    report = compare(cases, strategies, "current", PRICES)
    assert report["status"] == "holdout_passed_for_manual_review"
    assert report["selected_on_tune"] == "revised"
    baseline_cost = report["holdout"]["current"]["tokens"]["estimated_cost"]
    revised_cost = report["holdout"]["revised"]["tokens"]["estimated_cost"]
    assert revised_cost == pytest.approx(20 * (120 + 60 * 0.2 + 20) / 1_000_000)
    assert revised_cost > baseline_cost
    assert report["automatic_rollout"] is False


def test_cheaper_or_fewer_non_risk_reviews_alone_do_not_qualify(tmp_path):
    labels, current = _partitioned_rows()
    fewer_reviews = list(current)
    current[4] = {**current[4], "review_required": True}
    cheaper = [{**row, "usage": {"input_tokens": 80, "cached_input_tokens": 20, "output_tokens": 10}} for row in current]
    cases, strategies = _strategies(tmp_path, labels, current=current, cheaper=cheaper, fewer_reviews=fewer_reviews)
    report = compare(cases, strategies, "current", PRICES)
    assert report["status"] == "no_qualified_candidate"
    assert report["tune_candidate_gates"] == {"cheaper": ["no_improvement"], "fewer_reviews": ["no_improvement"]}
    assert report["tune"]["current"]["metrics"]["non_risk_reviewed"] == 1
    assert report["tune"]["fewer_reviews"]["metrics"]["non_risk_reviewed"] == 0


@pytest.mark.parametrize("fewer_evidence_errors", [True, False])
def test_tune_ranks_evidence_before_cost_at_equal_accuracy(tmp_path, fewer_evidence_errors):
    labels, current = _partitioned_rows()
    revised = list(current)
    current[4] = _with_wrong_intent(current[4])
    current[24] = _with_wrong_intent(current[24])
    current[5] = {**current[5], "intent_quotes": {"delay": "not in body"}}
    if not fewer_evidence_errors:
        revised[5] = current[5]
    cheaper = [{**row, "usage": {"input_tokens": 80, "cached_input_tokens": 20, "output_tokens": 10}} for row in revised]
    cheaper[5] = {**cheaper[5], "intent_quotes": current[5]["intent_quotes"]}
    cases, strategies = _strategies(tmp_path, labels, current=current, revised=revised, cheaper=cheaper)
    report = compare(cases, strategies, "current", PRICES)
    assert report["status"] == "holdout_passed_for_manual_review"
    assert report["tune_candidate_gates"] == {"revised": [], "cheaper": []}
    assert report["selected_on_tune"] == ("revised" if fewer_evidence_errors else "cheaper")


def test_holdout_gate_rejects_overlapping_multi_intent_evidence(tmp_path):
    labels, current = _partitioned_rows()
    revised = [
        {**row, "usage": {"input_tokens": 80, "cached_input_tokens": 20, "output_tokens": 10}}
        for row in current
    ]
    current[4] = _with_wrong_intent(current[4])
    revised[23]["intent_evidence"] = {
        "delay": {"start": 0, "end": 16},
        "tracking_request": {"start": 12, "end": 26},
    }
    cases, strategies = _strategies(tmp_path, labels, current=current, revised=revised)
    report = compare(cases, strategies, "current", PRICES)
    assert report["status"] == "holdout_rejected"
    assert report["reasons"] == ["missing_or_invalid_intent_evidence"]
    assert report["holdout"]["revised"]["metrics"]["missing_or_invalid_intent_evidence"] == 2
    assert report["holdout"]["revised"]["metrics"]["exact_intents_accuracy"] == 1


def test_business_other_needs_evidence_and_missing_body_is_unverified(tmp_path):
    rows = [_label(case_id, expected_secondary_intent="other") for case_id in ("missing", "valid", "no-body")]
    rows[-1]["body"] = None
    recorded = [
        _prediction(case_id, secondary_intent="other", intents=["other"], intent_quotes=None)
        for case_id in ("missing", "valid", "no-body")
    ]
    recorded[1]["intent_evidence"] = {"other": {"start": 0, "end": 16}}
    recorded[2]["intent_evidence"] = {"other": {"start": 0, "end": 16}}
    cases, strategies = _strategies(tmp_path, rows, current=recorded, revised=recorded)
    observed = compare(cases, strategies, "current", PRICES)["observations"]["revised"]
    assert "prompt_suggestions" not in observed
    assert "weak_rule_suggestions" not in observed
    metrics = observed["metrics"]
    assert metrics["verified_intent_evidence"] == 1
    assert metrics["missing_or_invalid_intent_evidence"] == 1
    assert metrics["unverified_intent_evidence"] == 1
    assert metrics["intent_evidence_checks"] == 2


@pytest.mark.parametrize("prices, missing_index", [(None, None), (PRICES, 0), (PRICES, 20)])
def test_missing_prices_or_usage_still_allow_quality_improvement(tmp_path, prices, missing_index):
    labels, current = _partitioned_rows()
    revised = list(current)
    current[4] = _with_wrong_intent(current[4])
    current[24] = _with_wrong_intent(current[24])
    if missing_index is not None:
        row = revised[missing_index]
        revised[missing_index] = {**row, "usage": {"input_tokens": 100, "output_tokens": 10}}
    cases, strategies = _strategies(tmp_path, labels, current=current, revised=revised)
    report = compare(cases, strategies, "current", prices)
    assert report["status"] == "holdout_passed_for_manual_review"
    assert report["selected_on_tune"] == "revised"
    for stage, start in (("tune", 0), ("holdout", 20)):
        tokens = report[stage]["revised"]["tokens"]
        missing_usage = missing_index == start
        assert tokens["missing_cases"]["cached_input_tokens"] == int(missing_usage)
        assert (tokens["estimated_cost"] is None) == (prices is None or missing_usage)


def test_yaml_cli_skips_blocked_predictions_and_never_selects_small_holdout(tmp_path, capsys):
    pytest.importorskip("yaml")
    rows, predictions = _partitioned_rows()
    labels = tmp_path / "labels.yml"
    labels.write_text(json.dumps([rows[0], rows[20], dict(rows[21], guard_blocks=True)]), encoding="utf-8")
    baseline = _write(tmp_path / "baseline.jsonl", [predictions[20], predictions[0]])
    candidate = _write(tmp_path / "candidate.jsonl", [predictions[0], predictions[20], {"id": rows[21]["id"]}])
    result = main([str(labels), "--baseline", f"baseline={baseline}", "--candidate", f"candidate={candidate}"])
    report = json.loads(capsys.readouterr().out)
    assert result == 0
    assert report["status"] == "observation_only"
    assert report["observation_scope"] == "tune"
    assert report["guard_exclusions"] == 1
    assert report["split_coverage"]["holdout"]["cases"] == 1
    assert report["observations"]["candidate"]["metrics"]["cases"] == 1
    assert "holdout" not in report
    assert "selected_on_tune" not in report


def test_multi_intent_metrics_exclude_single_intent_and_aggregate_code_errors(tmp_path):
    rows = [
        _label("single", source="synthetic", expected_intents=["delay"]),
        _label("other-single", source="synthetic", expected_intents=["other", "delay"]),
        _label("multi-exact", source="synthetic", expected_intents=["delay", "tracking_request"]),
        _label("multi-preferred", source="synthetic", expected_intents=["delay", "tracking_request"]),
        _label("multi-missing-extra", source="synthetic", expected_intents=["delay", "tracking_request"]),
        _label("multi-cross-category", source="synthetic", expected_intents=["other", "delay", "tracking_request"]),
    ]
    recorded = [
        {"id": "single", "error": "timeout", "review_required": True},
        _prediction("other-single", intents=["other", "delay"]),
        _prediction("multi-exact", intents=["delay", "tracking_request"],
                    intent_quotes={"delay": "Delivery is late", "tracking_request": "Send the tracking link"}),
        _prediction("multi-preferred", secondary_intent="tracking_request",
                    intents=["delay", "tracking_request"],
                    intent_quotes={"delay": "Delivery is late", "tracking_request": "Send the tracking link"}),
        _prediction("multi-missing-extra", intents=["delay", "no_tracking_update"],
                    intent_quotes={"delay": "Delivery is late", "no_tracking_update": "Send the tracking link"}),
        _prediction("multi-cross-category", primary_category="returns_refund", secondary_intent="other",
                    intents=["other", "delay", "tracking_request"],
                    intent_quotes={"other": "Delivery is late", "delay": "Delivery is late",
                                   "tracking_request": "Send the tracking link"}),
    ]
    cases, strategies = _strategies(tmp_path, rows, current=recorded, revised=recorded)

    multi = compare(cases, strategies, "current", PRICES)["observations"]["current"]["multi_intent"]

    assert multi["cases"] == 4
    assert multi["inference_errors"] == 0
    assert multi["full_match_correct"] == 1
    assert multi["exact_intents_correct"] == 3
    assert multi["preferred_only_errors"] == 1
    assert multi["missing"] == {"tracking_request": 1}
    assert multi["extra"] == {"no_tracking_update": 1}
    assert multi["micro_precision"] == pytest.approx(7 / 8)
    assert multi["micro_recall"] == pytest.approx(7 / 8)
    assert "multi-cross-category" not in json.dumps(multi)


def test_multi_intent_inference_failure_stays_in_case_denominator_only(tmp_path):
    rows = [
        _label("multi-ok", source="synthetic", expected_intents=["delay", "tracking_request"]),
        _label("multi-error", source="synthetic", expected_intents=["delay", "tracking_request"]),
    ]
    recorded = [
        _prediction("multi-ok", intents=["delay", "tracking_request"],
                    intent_quotes={"delay": "Delivery is late", "tracking_request": "Send the tracking link"}),
        {"id": "multi-error", "error": "timeout", "review_required": True},
    ]
    cases, strategies = _strategies(tmp_path, rows, current=recorded, revised=recorded)

    multi = compare(cases, strategies, "current", PRICES)["observations"]["current"]["multi_intent"]

    assert multi["cases"] == 2
    assert multi["inference_errors"] == 1
    assert multi["full_match_correct"] == 1
    assert multi["exact_intents_correct"] == 1
    assert multi["preferred_only_errors"] == 0
    assert multi["missing"] == {}
    assert multi["extra"] == {}
    assert multi["micro_precision"] == 1
    assert multi["micro_recall"] == 1


def test_multi_intent_metrics_handle_zero_denominators(tmp_path):
    no_multi_dir, all_errors_dir = tmp_path / "no-multi", tmp_path / "all-errors"
    no_multi_dir.mkdir()
    all_errors_dir.mkdir()

    no_multi_rows = [
        _label("single", source="synthetic", expected_intents=["delay"]),
        _label("other-single", source="synthetic", expected_intents=["other", "delay"]),
    ]
    no_multi_recorded = [
        _prediction("single"),
        _prediction("other-single", intents=["other", "delay"]),
    ]
    cases, strategies = _strategies(no_multi_dir, no_multi_rows, current=no_multi_recorded,
                                    revised=no_multi_recorded)
    no_multi = compare(cases, strategies, "current", PRICES)["observations"]["current"]["multi_intent"]
    assert no_multi == {
        "cases": 0,
        "inference_errors": 0,
        "full_match_correct": 0,
        "exact_intents_correct": 0,
        "preferred_only_errors": 0,
        "missing": {},
        "extra": {},
        "micro_precision": None,
        "micro_recall": None,
    }

    error_rows = [
        _label("error-one", source="synthetic", expected_intents=["delay", "tracking_request"]),
        _label("error-two", source="synthetic", expected_intents=["delay", "tracking_request"]),
    ]
    error_recorded = [
        {"id": "error-one", "error": "timeout", "review_required": True},
        {"id": "error-two", "error": "timeout", "review_required": True},
    ]
    cases, strategies = _strategies(all_errors_dir, error_rows, current=error_recorded,
                                    revised=error_recorded)
    all_errors = compare(cases, strategies, "current", PRICES)["observations"]["current"]["multi_intent"]
    assert all_errors["cases"] == 2
    assert all_errors["inference_errors"] == 2
    assert all_errors["full_match_correct"] == 0
    assert all_errors["exact_intents_correct"] == 0
    assert all_errors["preferred_only_errors"] == 0
    assert all_errors["missing"] == {}
    assert all_errors["extra"] == {}
    assert all_errors["micro_precision"] is None
    assert all_errors["micro_recall"] is None
