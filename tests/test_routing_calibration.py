"""Offline isolation and validation tests for routing calibration."""
import json

import pytest

from core.email_intent_routing import SEMANTIC_SOURCE, RoutingThresholds, secondary_routing_trace
from evaluation.routing_calibration import calibrate

LOCAL_SOURCE = "local/BAAI/bge-m3"


def _row(case_id, *, group=None, split="tune", source=LOCAL_SOURCE, ranked=None, scope_score=0.10, expected=None):
    return {
        "id": case_id,
        "group": group or f"group-{case_id}",
        "split": split,
        "source": source,
        "ranked": ranked if ranked is not None else [["refund_request", 0.81], ["refund_status", 0.80]],
        "scope_score": scope_score,
        "expected_intents": expected if expected is not None else ["refund_request"],
    }


def _paired_rows(**overrides):
    tune = [_row("tune-1"), _row("tune-2", expected=["refund_status"])]
    holdout = [
        _row("holdout-1", split="holdout"),
        _row("holdout-2", split="holdout", expected=["refund_status"]),
    ]
    for index, row in enumerate((*tune, *holdout)):
        row.update(overrides)
    return [*tune, *holdout]


def test_report_is_aggregate_only_and_local_source_replay_preserves_real_source():
    report = calibrate(_paired_rows())
    assert report["source"] == LOCAL_SOURCE
    assert report["automatic_rollout"] is False
    assert report["grid"] == {
        "min_score": [0.55, 0.60, 0.65, 0.70],
        "max_pair_gap": [0.03, 0.05, 0.07],
        "top_window": 0.08,
    }
    assert set(report["default"]) == {"thresholds", "tune", "holdout"}
    assert set(report["best"]) == {"thresholds", "tune", "holdout"}
    for thresholds in (report["default"]["thresholds"], report["best"]["thresholds"]):
        assert RoutingThresholds(**thresholds).as_dict() == thresholds
    metrics = report["best"]["tune"]
    assert metrics == {
        "total": 2,
        "candidate_top6_recall": 1.0,
        "hinted_emails": 2,
        "relevant_hint_emails": 2,
        "irrelevant_hint_emails": 0,
    }
    rendered = json.dumps(report, ensure_ascii=False)
    for sentinel in ("tune-1", "holdout-1", "group-tune-1"):
        assert sentinel not in rendered
    assert "expected_intents" not in rendered and "ranked" not in rendered


def test_semantic_source_is_reported_unchanged():
    report = calibrate(_paired_rows(source=SEMANTIC_SOURCE))
    assert report["source"] == SEMANTIC_SOURCE
    assert report["automatic_rollout"] is False


def test_tune_chooses_best_and_holdout_is_never_used_for_selection():
    # Default thresholds hint on the 0.66/0.65 pair; a stricter min_score avoids
    # that irrelevant hint on tune. The holdout rows only validate the choice.
    rows = [
        _row("tune-good", ranked=[["refund_request", 0.81], ["refund_status", 0.80]], expected=["refund_request"]),
        _row("tune-bad", ranked=[["refund_request", 0.66], ["refund_status", 0.65]], expected=["other"]),
        _row("holdout-a", split="holdout", ranked=[["refund_request", 0.81], ["refund_status", 0.80]], expected=["refund_request"]),
        _row("holdout-b", split="holdout", ranked=[["refund_request", 0.66], ["refund_status", 0.65]], expected=["refund_request"]),
    ]
    report = calibrate(rows)
    assert report["best"]["thresholds"]["min_score"] == 0.70
    assert report["default"]["tune"]["irrelevant_hint_emails"] == 1
    assert report["best"]["tune"]["irrelevant_hint_emails"] == 0
    assert report["best"]["tune"]["relevant_hint_emails"] == 1
    # Holdout is reported for both strategies, not used to pick the best.
    assert report["default"]["holdout"]["total"] == 2
    assert report["best"]["holdout"]["total"] == 2
    assert report["best"]["holdout"]["irrelevant_hint_emails"] == 0


def test_default_thresholds_win_ties_and_order_is_deterministic():
    report = calibrate(_paired_rows(ranked=[["refund_request", 0.40], ["refund_status", 0.39]]))
    assert report["best"]["thresholds"] == RoutingThresholds().as_dict()
    assert report["best"]["thresholds"] == report["default"]["thresholds"]


def test_any_rule_endpoint_hitting_expected_counts_as_relevant():
    # A multi-intent label can be relevant through either endpoint of a rule.
    rows = [
        _row("tune-1", expected=["refund_request", "delay"]),
        _row("holdout-1", split="holdout", expected=["refund_status"]),
    ]
    report = calibrate(rows)
    assert report["best"]["tune"]["relevant_hint_emails"] == 1
    assert report["best"]["tune"]["irrelevant_hint_emails"] == 0


def test_candidate_top6_recall_ignores_other_and_uses_all_candidates():
    ranked = [
        ["refund_request", 0.81],
        ["refund_status", 0.80],
        ["delay", 0.70],
        ["lost_parcel", 0.60],
        ["exchange", 0.50],
        ["pickup", 0.40],
    ]
    rows = [
        _row("tune-1", ranked=ranked, expected=["refund_request", "delay", "other"]),
        _row("holdout-1", split="holdout", expected=["refund_status"]),
    ]
    metrics = calibrate(rows)["best"]["tune"]
    assert metrics["candidate_top6_recall"] == 1.0


def test_replay_uses_same_rule_selection_as_core():
    ranked = [("refund_request", 0.81), ("refund_status", 0.80)]
    trace = secondary_routing_trace(SEMANTIC_SOURCE, ranked, scope_score=0.10)
    assert trace["rules"] == ["request_vs_refund_status"]
    assert calibrate([_row("tune-1", ranked=ranked), _row("holdout-1", split="holdout")])["best"]["tune"]["hinted_emails"] == 1


def test_rejects_duplicate_ids():
    rows = _paired_rows()
    rows[1]["id"] = rows[0]["id"]
    with pytest.raises(ValueError, match="duplicate id"):
        calibrate(rows)


def test_rejects_group_leakage_across_splits():
    rows = _paired_rows()
    rows[2]["group"] = rows[0]["group"]
    with pytest.raises(ValueError, match="group occurs in multiple splits"):
        calibrate(rows)


@pytest.mark.parametrize("code", ["not_an_intent", "other", 1, None])
def test_rejects_invalid_ranked_codes(code):
    rows = _paired_rows()
    rows[0]["ranked"] = [[code, 0.81]]
    with pytest.raises(ValueError):
        calibrate(rows)


@pytest.mark.parametrize("expected", [[], ["not_an_intent"], ["refund_request", "refund_request"], "refund_request"])
def test_rejects_invalid_expected_sets(expected):
    rows = _paired_rows()
    rows[0]["expected_intents"] = expected
    with pytest.raises(ValueError):
        calibrate(rows)


@pytest.mark.parametrize("score", [float("nan"), float("inf"), float("-inf"), True, "0.5", None, -1.1, 1.1])
def test_rejects_nonfinite_and_non_numeric_scores(score):
    rows = _paired_rows()
    rows[0]["ranked"] = [["refund_request", score]]
    with pytest.raises(ValueError, match="finite"):
        calibrate(rows)


def test_rejects_nonfinite_scope_score():
    rows = _paired_rows()
    rows[0]["scope_score"] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        calibrate(rows)


def test_rejects_ascending_or_duplicate_ranked_candidates():
    rows = _paired_rows()
    rows[0]["ranked"] = [["refund_request", 0.70], ["refund_status", 0.80]]
    with pytest.raises(ValueError, match="descending"):
        calibrate(rows)

    rows = _paired_rows()
    rows[0]["ranked"] = [["refund_request", 0.80], ["refund_request", 0.70]]
    with pytest.raises(ValueError, match="duplicate candidate"):
        calibrate(rows)


def test_rejects_too_many_ranked_candidates_and_empty_ranked():
    rows = _paired_rows()
    rows[0]["ranked"] = [[code, 0.9 - index * 0.01] for index, code in enumerate(
        ("refund_request", "refund_status", "delay", "lost_parcel", "exchange", "pickup", "customs")
    )]
    with pytest.raises(ValueError, match="between 1 and 6"):
        calibrate(rows)

    rows = _paired_rows()
    rows[0]["ranked"] = []
    with pytest.raises(ValueError, match="between 1 and 6"):
        calibrate(rows)


@pytest.mark.parametrize("source", ["local-ngram", "other", None, 1])
def test_rejects_unsupported_sources(source):
    rows = _paired_rows()
    rows[0]["source"] = source
    with pytest.raises(ValueError, match="unsupported source"):
        calibrate(rows)


def test_rejects_mixed_sources():
    rows = _paired_rows()
    rows[1]["source"] = SEMANTIC_SOURCE
    with pytest.raises(ValueError, match="mixed"):
        calibrate(rows)


def test_rejects_missing_split():
    rows = [row for row in _paired_rows() if row["split"] == "tune"]
    with pytest.raises(ValueError, match="both tune and holdout"):
        calibrate(rows)


def test_rejects_missing_fields_and_non_list_rows():
    rows = _paired_rows()
    del rows[0]["scope_score"]
    with pytest.raises(ValueError, match="missing required fields"):
        calibrate(rows)
    with pytest.raises(ValueError):
        calibrate([None])
    with pytest.raises(ValueError):
        calibrate([])
