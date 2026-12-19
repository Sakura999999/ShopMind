"""Tests for the offline synthetic agent replay harness."""
import json
from dataclasses import replace

from evaluation import agent_replay


def test_builtin_replay_passes_all_twelve_scenarios_and_covers_languages():
    report = agent_replay.replay()

    assert set(report) == {"total", "passed", "failed", "cases"}
    assert report["total"] == 12
    assert report["passed"] == 12
    assert report["failed"] == 0
    assert len({case["id"] for case in report["cases"]}) == 12
    assert {case["language"] for case in report["cases"]} == {"en", "zh", "es", "sv"}
    for case in report["cases"]:
        assert set(case) == {"id", "language", "expected", "actual", "passed"}
        assert set(case["expected"]) == {"roles", "requires_human", "segments"}
        assert set(case["actual"]) == {"roles", "requires_human", "segments"}
        assert case["passed"] is True


def test_single_replay_via_cli(capsys):
    target = agent_replay.SCENARIOS[0].id

    exit_code = agent_replay.main(["--replay", target])
    output = json.loads(capsys.readouterr().out)

    assert exit_code == 0
    assert output["total"] == 1
    assert output["passed"] == 1
    assert output["failed"] == 0
    assert [case["id"] for case in output["cases"]] == [target]


def test_unknown_replay_id_fails_nonzero(capsys):
    exit_code = agent_replay.main(["--replay", "missing-scenario"])
    output = json.loads(capsys.readouterr().out)

    assert exit_code != 0
    assert output["failed"] >= 1
    assert output["cases"] == []


def test_mismatch_is_reported_and_exits_nonzero(monkeypatch, capsys):
    bad = replace(
        agent_replay.SCENARIOS[0],
        expected_requires_human=False,
        expected_segments=("tracking",),
    )
    monkeypatch.setattr(agent_replay, "SCENARIOS", (bad,))

    exit_code = agent_replay.main([])
    output = json.loads(capsys.readouterr().out)

    assert exit_code == 1
    assert output["total"] == 1
    assert output["passed"] == 0
    assert output["failed"] == 1
    case = output["cases"][0]
    assert case["passed"] is False
    assert case["expected"] != case["actual"]
    assert case["actual"] == {
        "roles": ["logistics", "risk"],
        "requires_human": True,
        "segments": [],
    }


def test_human_required_scenarios_skip_reply_planning(monkeypatch):
    calls = []

    def forbidden(*args, **kwargs):
        calls.append((args, kwargs))
        raise AssertionError("reply planning must not run")

    monkeypatch.setattr(agent_replay, "select_reply_plan", forbidden)
    human_ids = [
        scenario.id for scenario in agent_replay.SCENARIOS
        if scenario.expected_requires_human
    ]
    assert len(human_ids) >= 4

    for scenario_id in human_ids:
        report = agent_replay.replay(scenario_id)
        assert report["failed"] == 0, scenario_id
    assert calls == []


def test_non_human_scenario_uses_reply_planner_errors_are_reported(monkeypatch, capsys):
    def boom(*args, **kwargs):
        raise RuntimeError("planner failed")

    monkeypatch.setattr(agent_replay, "select_reply_plan", boom)
    non_human = next(
        scenario for scenario in agent_replay.SCENARIOS
        if not scenario.expected_requires_human
    )
    monkeypatch.setattr(agent_replay, "SCENARIOS", (non_human,))

    exit_code = agent_replay.main([])
    output = json.loads(capsys.readouterr().out)

    assert exit_code == 1
    assert output["failed"] == 1
    case = output["cases"][0]
    assert case["passed"] is False
    assert case["actual"]["roles"] == []
    assert case["actual"]["requires_human"] is None
    assert case["actual"]["segments"] == []
    assert case["actual"]["error"] == "RuntimeError"


def test_run_scenario_is_reusable_with_explicit_skill_manager():
    manager = agent_replay.load_skill_manager()
    scenario = next(s for s in agent_replay.SCENARIOS if s.id == "policy-case-cap-en")

    outcome = agent_replay.run_scenario(scenario, manager)

    assert outcome["passed"] is True
    assert outcome["actual"] == {
        "roles": ["logistics", "after_sales"],
        "requires_human": False,
        "segments": ["refund", "exchange"],
    }
