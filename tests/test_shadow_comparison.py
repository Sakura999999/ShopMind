"""Checks for the fixed offline shadow comparison and its report rendering."""
import json
import os
from pathlib import Path
import subprocess
import sys

from core.email_retrieval import RetrievalPolicy
from core.email_shadow import SHADOW_POLICY, SHADOW_VERSION

ROOT = Path(__file__).resolve().parents[1]
PAIRWISE = [[1, 0.40], [0.40, 1]]


def _case(
    case_id,
    *,
    ids=(101, 102),
    scores=(0.70, 0.72),
    expected=(102, 101),
    split="tune",
    source="synthetic",
    language="en",
):
    return {
        "id": case_id,
        "group": f"synthetic-group-{case_id}",
        "language": language,
        "split": split,
        "source": source,
        "ids": list(ids),
        "scores": list(scores),
        "pairwise": PAIRWISE,
        "expected": list(expected),
    }


def _write(path, cases):
    path.write_text("".join(f"{json.dumps(case)}\n" for case in cases), encoding="utf-8")
    return path


def _ordered_cases():
    return [
        _case("syn-asc", ids=(101, 102), scores=(0.70, 0.72)),
        _case("syn-desc", ids=(102, 101), scores=(0.72, 0.70)),
    ]


def _run_eval(*args):
    return subprocess.run(
        [sys.executable, "-B", "-S", "-m", "evaluation.reply_eval", *map(str, args)],
        cwd=ROOT,
        env={**os.environ, "PYTHON_DOTENV_DISABLED": "1"},
        capture_output=True,
        text=True,
        check=False,
    )


def _eval_report(*args):
    result = _run_eval(*args)
    assert result.returncode == 0, result.stderr
    assert not result.stderr
    return json.loads(result.stdout)


def _run_report(*args):
    return subprocess.run(
        [sys.executable, "-B", "-S", "-m", "evaluation.reply_report", *map(str, args)],
        cwd=ROOT,
        env={**os.environ, "PYTHON_DOTENV_DISABLED": "1"},
        capture_output=True,
        encoding="utf-8",
        check=False,
    )


def test_shadow_uses_fixed_highest_first_policy_for_both_score_orders(tmp_path):
    assert SHADOW_POLICY == RetrievalPolicy(prior_window=0.0)
    assert SHADOW_VERSION == "similarity_v1"
    path = _write(tmp_path / "synthetic-shadow.jsonl", _ordered_cases())

    report = _eval_report(path, "--shadow")

    assert report["mode"] == "shadow"
    assert report["version"] == SHADOW_VERSION
    assert report["baseline"]["policy"]["prior_window"] == 0.03
    tuning = report["tuning"]
    assert tuning["policy"] == {
        "min_score": 0.55,
        "max_gap": 0.20,
        "prior_window": 0.0,
        "duplicate_score": 0.98,
    }
    assert tuning["configurations_evaluated"] == 0
    assert tuning["selection_source"] is None
    assert tuning["acceptance"]["automatic_release"] is False
    assert tuning["acceptance"]["status"] == "observe_only"
    assert tuning["acceptance"]["reasons"] == ["synthetic_only"]
    assert report["baseline"]["tune"]["overall"]["ordered_exact_match"] == 0.5
    assert tuning["tune"]["overall"]["ordered_exact_match"] == 1.0

    ascending = _eval_report(path, "--shadow", "--replay", "syn-asc")
    assert ascending["replay"]["baseline"]["selected"] == [101, 102]
    assert ascending["replay"]["tuned"]["selected"] == [102, 101]
    descending = _eval_report(path, "--shadow", "--replay", "syn-desc")
    assert descending["replay"]["baseline"]["selected"] == [102, 101]
    assert descending["replay"]["tuned"]["selected"] == [102, 101]


def test_tune_cli_is_unchanged_and_mutually_exclusive_with_shadow(tmp_path):
    path = _write(tmp_path / "synthetic-tune.jsonl", _ordered_cases())

    tuned = _eval_report(path, "--tune")
    assert "mode" not in tuned and "version" not in tuned
    assert tuned["tuning"]["configurations_evaluated"] == 81
    assert tuned["tuning"]["selection_source"] == "synthetic"
    assert tuned["tuning"]["policy"] == {
        "min_score": 0.55,
        "max_gap": 0.20,
        "prior_window": 0.03,
        "duplicate_score": 0.98,
    }
    assert tuned["tuning"]["tune"]["overall"]["ordered_exact_match"] == 0.5

    default = _eval_report(path)
    assert default["tuning"] is None
    assert "mode" not in default and "version" not in default

    for flags in (("--shadow", "--tune"), ("--tune", "--shadow")):
        result = _run_eval(path, *flags)
        assert result.returncode == 2
        assert not result.stdout
        assert result.stderr == "reply_eval: invalid_arguments\n"


def test_shadow_acceptance_rejects_holdout_regression_without_auto_release(tmp_path):
    cases = [
        _case(
            f"syn-tune-{index:02d}",
            expected=(101, 102),
            split="tune",
            source="labeled",
        )
        for index in range(20)
    ]
    cases += [
        _case(
            f"syn-holdout-{index:02d}",
            expected=() if index == 19 else (101, 102),
            split="holdout",
            source="labeled",
        )
        for index in range(20)
    ]
    path = _write(tmp_path / "synthetic-labeled.jsonl", cases)

    acceptance = _eval_report(path, "--shadow")["tuning"]["acceptance"]

    assert acceptance["status"] == "rejected"
    assert acceptance["labeled_groups"] == {"holdout": 20, "tune": 20}
    assert "holdout_regression.overall.ordered_exact_match" in acceptance["reasons"]
    assert "holdout_regression.en.ordered_exact_match" in acceptance["reasons"]
    assert acceptance["automatic_release"] is False


def test_shadow_report_shows_mode_version_and_observation_only(tmp_path):
    path = _write(tmp_path / "synthetic-report.jsonl", _ordered_cases())

    result = _run_report(path, "--shadow")

    assert result.returncode == 0, result.stderr
    assert not result.stderr
    page = result.stdout
    assert page.startswith('<!doctype html>\n<html lang="zh-CN">')
    assert "<script" not in page and "https://" not in page and "http://" not in page
    assert "影子比较（shadow）" in page
    assert "<dt>评估模式</dt><dd>影子比较（shadow）</dd>" in page
    assert "<dt>策略版本</dt><dd>similarity_v1</dd>" in page
    assert "<code>shadow</code>" in page
    assert "<code>similarity_v1</code>" in page
    assert "固定策略仅观测" in page
    assert "不自动上线" in page
    assert "调参来源" not in page
    assert "试验策略数" not in page
    assert "<td>0.03</td><td>0.0</td>" in page
