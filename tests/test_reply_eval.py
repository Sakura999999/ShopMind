"""End-to-end checks for the offline reply retrieval evaluator."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _case(case_id, *, score=0.52, expected=None, **overrides):
    case = {
        "id": case_id,
        "group": case_id,
        "language": "zh",
        "split": "tune",
        "source": "synthetic",
        "ids": [11],
        "scores": [score],
        "pairwise": [[1]],
        "expected": [] if expected is None else expected,
    }
    case.update(overrides)
    return case


def _write(path, cases):
    path.write_text("".join(f"{json.dumps(case)}\n" for case in cases), encoding="utf-8")
    return path


def _run(*args):
    return subprocess.run(
        [sys.executable, "-B", "-S", "-m", "evaluation.reply_eval", *map(str, args)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )


def _report(*args):
    result = _run(*args)
    assert result.returncode == 0, result.stderr
    assert not result.stderr
    return json.loads(result.stdout)


def test_reports_micro_metrics_and_ordered_replay_deterministically(tmp_path):
    filepath = _write(
        tmp_path / "synthetic.jsonl",
        [
            _case(
                "order",
                ids=[11, 12],
                scores=[0.8, 0.85],
                pairwise=[[1, 0.3], [0.3, 1]],
                expected=[11, 12],
            ),
            _case("false", score=0.8, language="en"),
            _case("miss", score=0.52, expected=[11], language="en"),
            _case("abstain", score=0.3),
        ],
    )
    original = filepath.read_bytes()

    first = _run(filepath, "--replay", "order")
    second = _run(filepath, "--replay", "order")
    assert first.returncode == second.returncode == 0
    assert first.stdout == second.stdout
    assert not first.stderr
    assert filepath.read_bytes() == original
    report = json.loads(first.stdout)
    assert report["tuning"] is None
    assert report["baseline"]["tune"]["overall"] == {
        "cases": 4,
        "precision": 2 / 3,
        "recall": 2 / 3,
        "f1": 2 / 3,
        "ordered_exact_match": 0.25,
        "empty_set_false_recall": 0.5,
    }
    assert report["baseline"]["tune"]["by_language"]["zh"]["ordered_exact_match"] == 0.5
    assert report["baseline"]["tune"]["by_language"]["en"]["empty_set_false_recall"] == 1
    assert report["baseline"]["holdout"]["overall"]["f1"] is None
    assert report["replay"] == {
        "id": "order",
        "group": "order",
        "language": "zh",
        "source": "synthetic",
        "split": "tune",
        "expected": [11, 12],
        "baseline": {
            "selected": [12, 11],
            "candidates": [
                {"id": 11, "score": 0.8, "reason": "selected"},
                {"id": 12, "score": 0.85, "reason": "selected"},
            ],
        },
        "tuned": None,
    }


def test_synthetic_tuning_is_observational_and_replays_both_decisions(tmp_path):
    path = _write(tmp_path / "synthetic.jsonl", [_case("target", expected=[11])])
    report = _report(path, "--tune", "--replay", "target")
    tuning = report["tuning"]
    assert tuning["configurations_evaluated"] == 81
    assert tuning["selection_source"] == "synthetic"
    assert tuning["policy"]["min_score"] == 0.5
    assert report["baseline"]["tune"]["overall"]["f1"] == 0
    assert tuning["tune"]["overall"]["f1"] == 1
    assert tuning["acceptance"]["status"] == "observe_only"
    assert tuning["acceptance"]["reasons"] == ["synthetic_only"]
    assert tuning["acceptance"]["automatic_release"] is False
    assert report["replay"]["baseline"] == {
        "selected": [],
        "candidates": [{"id": 11, "score": 0.52, "reason": "below_min_score"}],
    }
    assert report["replay"]["tuned"] == {
        "selected": [11],
        "candidates": [{"id": 11, "score": 0.52, "reason": "selected"}],
    }


def test_ties_keep_default_using_only_tune_split(tmp_path):
    path = _write(
        tmp_path / "cases.jsonl",
        [
            _case("tune", score=0.8, expected=[11], source="labeled"),
            _case("holdout", expected=[11], source="labeled", split="holdout"),
        ],
    )
    report = _report(path, "--tune")

    assert report["tuning"]["policy"] == report["baseline"]["policy"]
    assert report["tuning"]["tune"]["overall"]["f1"] == 1
    assert report["tuning"]["holdout"]["overall"]["f1"] == 0
    assert report["tuning"]["acceptance"]["status"] == "rejected"
    assert "default_policy_retained" in report["tuning"]["acceptance"]["reasons"]


@pytest.mark.parametrize("synthetic_tune", [False, True])
def test_labeled_holdout_without_labeled_tune_keeps_default(tmp_path, synthetic_tune):
    cases = [_case("holdout", expected=[11], split="holdout", source="labeled")]
    if synthetic_tune:
        cases.append(_case("synthetic-tune", expected=[11]))
    path = _write(tmp_path / "holdout.jsonl", cases)
    report = _report(path, "--tune")

    assert report["tuning"]["policy"] == report["baseline"]["policy"]
    assert report["tuning"]["configurations_evaluated"] == 0
    assert report["tuning"]["selection_source"] is None
    assert report["tuning"]["acceptance"]["status"] == "rejected"
    assert "insufficient_labeled_groups.tune" in report["tuning"]["acceptance"]["reasons"]


@pytest.mark.parametrize("holdout_empty_score", [0.3, 0.52])
def test_mixed_data_search_and_acceptance_only_use_labeled_groups(
    tmp_path, holdout_empty_score,
):
    tune = [_case(f"tune-{i}", expected=[11], source="labeled") for i in range(20)]
    tune += [_case(f"synthetic-{i}") for i in range(21)]
    holdout = [
        _case(f"holdout-{i}", expected=[11], source="labeled", split="holdout")
        for i in range(19)
    ]
    holdout += [
        _case(
            "holdout-empty",
            score=holdout_empty_score,
            source="labeled",
            split="holdout",
            language="sv",
        ),
        _case("synthetic-holdout", split="holdout"),
    ]
    path = _write(tmp_path / "mixed.jsonl", [*tune, *holdout])

    report = _report(path, "--tune")
    assert report["tuning"]["policy"]["min_score"] == 0.5
    assert report["tuning"]["selection_source"] == "labeled"
    assert report["tuning"]["holdout"]["overall"]["empty_set_false_recall"] > 0
    acceptance = report["tuning"]["acceptance"]
    assert acceptance["labeled_groups"] == {"holdout": 20, "tune": 20}
    assert acceptance["automatic_release"] is False
    if holdout_empty_score == 0.3:
        assert acceptance["status"] == "eligible"
        assert acceptance["reasons"] == []
    else:
        assert acceptance["status"] == "rejected"
        assert "holdout_regression.overall.empty_set_false_recall" in acceptance["reasons"]
        assert "holdout_regression.sv.empty_set_false_recall" in acceptance["reasons"]


def test_repeated_cases_in_one_group_do_not_meet_sample_minimum(tmp_path):
    cases = [
        _case(f"tune-{i}", expected=[11], group="tune", source="labeled")
        for i in range(20)
    ]
    cases += [
        _case(
            f"holdout-{i}",
            score=0.52 if i else 0.3,
            expected=[11] if i else [],
            group="holdout",
            source="labeled",
            split="holdout",
        )
        for i in range(20)
    ]
    path = _write(tmp_path / "repeated.jsonl", cases)
    acceptance = _report(path, "--tune")["tuning"]["acceptance"]

    assert acceptance["status"] == "rejected"
    assert acceptance["labeled_groups"] == {"holdout": 1, "tune": 1}
    assert acceptance["reasons"] == [
        "insufficient_labeled_groups.tune",
        "insufficient_labeled_groups.holdout",
    ]


def test_invalid_input_does_not_echo_arguments_or_file_contents(tmp_path):
    valid = _write(tmp_path / "valid.jsonl", [_case("case")])
    invalid = tmp_path / "opaque-path.jsonl"
    invalid.write_text("private line content", encoding="utf-8")
    for args, error in [
        ((invalid,), "line 1: invalid_json"),
        ((tmp_path / "private-path.jsonl",), "line 0: unreadable_file"),
        ((valid, "--replay", "private ID"), "unknown_replay_id"),
        ((valid, "--private-argument"), "invalid_arguments"),
    ]:
        result = _run(*args)
        assert result.returncode == 2
        assert not result.stdout
        assert result.stderr == f"reply_eval: {error}\n"
