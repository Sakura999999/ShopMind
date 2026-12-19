import pytest

from evaluation.r3_metrics import summarize


def _pred(**overrides):
    value = {
        "ok": True,
        "primary": "billing",
        "secondary": "refund",
        "roles": {"billing": "primary", "refund": "secondary"},
        "conditional": [],
        "evidence_valid": True,
        "p0": False,
        "manual": False,
        "latency_ms": 100,
    }
    value.update(overrides)
    return value


def _row(
    row_id,
    *,
    group=None,
    language="en",
    primary="billing",
    secondary="refund",
    roles=None,
    conditional=None,
    risk=False,
    baseline=None,
    candidate=None,
):
    if roles is None:
        roles = {"billing": "primary", "refund": "secondary"}
    if conditional is None:
        conditional = []
    return {
        "id": row_id,
        "group": row_id if group is None else group,
        "language": language,
        "primary": primary,
        "secondary": secondary,
        "roles": roles,
        "conditional": conditional,
        "risk": risk,
        "baseline": _pred() if baseline is None else baseline,
        "candidate": _pred() if candidate is None else candidate,
    }


def test_empty_input_avoids_division_by_zero_and_fake_ci():
    result = summarize([])

    assert result["by_language"] == {}
    assert result["changes"] == {"fixed": [], "new_errors": []}
    for scope_name in ("all", "multi"):
        scope = result[scope_name]
        assert scope["n"] == 0
        assert scope["groups"] == 0
        assert scope["baseline"]["correct"] == 0
        assert scope["baseline"]["rate"] is None
        assert scope["candidate"]["correct"] == 0
        assert scope["candidate"]["rate"] is None
        assert scope["wins"] == 0
        assert scope["losses"] == 0
        assert scope["delta_ci95"] is None
        for side in ("baseline", "candidate"):
            metrics = scope[side]
            assert metrics["role_exact_rate"] is None
            assert metrics["role_code_rate"] is None
            assert metrics["role_code_total"] == 0
            assert metrics["role_code_correct"] == 0
            assert metrics["secondary_exact_rate"] is None
            assert metrics["conditional_exact_rate"] is None
            assert metrics["manual_rate"] is None
            assert metrics["p0_manual_intercept_rate"] is None
            assert metrics["model_failure_rate"] is None
            assert metrics["latency_p95_ms"] is None


def test_correctness_requires_all_fields_and_failed_rows_remain_in_denominator():
    rows = [
        _row(
            "ok-fail",
            candidate=_pred(
                ok=False,
                primary=None,
                secondary=None,
                roles={},
                evidence_valid=False,
            ),
        ),
        _row("evidence-fail", candidate=_pred(evidence_valid=False)),
        _row("primary-fail", candidate=_pred(primary="other")),
        _row("secondary-fail", candidate=_pred(secondary="other")),
        _row("missing-intent", candidate=_pred(roles={"billing": "primary"})),
        _row(
            "extra-intent",
            candidate=_pred(
                roles={"billing": "primary", "refund": "secondary", "extra": "aux"}
            ),
        ),
        _row(
            "role-value-diff",
            candidate=_pred(roles={"billing": "primary", "refund": "aux"}),
        ),
    ]

    scope = summarize(rows)["all"]

    assert scope["n"] == 7
    assert scope["baseline"]["correct"] == 7
    assert scope["baseline"]["rate"] == 1.0
    # Role values are scored separately; only the intent-key set affects correctness.
    assert scope["candidate"]["correct"] == 1
    assert scope["candidate"]["rate"] == pytest.approx(1 / 7)
    assert scope["candidate"]["model_failures"] == 1
    assert scope["candidate"]["model_failure_rate"] == pytest.approx(1 / 7)
    assert scope["wins"] == 0
    assert scope["losses"] == 6


def test_multi_scope_uses_true_intent_count_and_language_scopes():
    single_roles = {"billing": "primary"}
    single_pred = _pred(secondary=None, roles=single_roles)
    three_roles = {
        "billing": "primary",
        "refund": "secondary",
        "other": "aux",
    }
    rows = [
        _row(
            "g1",
            group="g1",
            language="en",
            baseline=_pred(primary="other"),
            candidate=_pred(),
        ),
        _row(
            "g2",
            group="g2",
            language="en",
            baseline=_pred(),
            candidate=_pred(primary="other"),
        ),
        _row(
            "g3",
            group="g3",
            language="zh",
            secondary=None,
            roles=single_roles,
            baseline=single_pred,
            candidate=single_pred,
        ),
        _row(
            "g4",
            group="g4",
            language="zh",
            roles=three_roles,
            baseline=_pred(primary="other", roles=three_roles),
            candidate=_pred(roles=three_roles),
        ),
    ]

    result = summarize(rows)

    all_scope = result["all"]
    assert all_scope["n"] == 4
    assert all_scope["groups"] == 4
    assert all_scope["wins"] == 2
    assert all_scope["losses"] == 1

    multi = result["multi"]
    assert multi["n"] == 3
    assert multi["groups"] == 3
    assert multi["baseline"]["correct"] == 1
    assert multi["baseline"]["rate"] == pytest.approx(1 / 3)
    assert multi["candidate"]["correct"] == 2
    assert multi["candidate"]["rate"] == pytest.approx(2 / 3)
    assert multi["wins"] == 2
    assert multi["losses"] == 1

    assert result["by_language"]["en"]["n"] == 2
    assert result["by_language"]["en"]["wins"] == 1
    assert result["by_language"]["en"]["losses"] == 1
    assert result["by_language"]["zh"]["n"] == 2
    assert result["by_language"]["zh"]["wins"] == 1
    assert result["by_language"]["zh"]["losses"] == 0

    assert result["changes"]["fixed"] == ["g1", "g4"]
    assert result["changes"]["new_errors"] == ["g2"]


def test_role_secondary_and_conditional_metrics_are_separate():
    roles = {"billing": "primary", "refund": "secondary"}
    rows = [
        _row(
            "r1",
            conditional=["refund"],
            baseline=_pred(roles=roles, conditional=["refund"]),
            candidate=_pred(
                roles={"billing": "primary", "refund": "aux"},
                conditional=["refund", "other"],
            ),
        ),
        _row(
            "r2",
            baseline=_pred(
                ok=False,
                secondary=None,
                roles={},
                conditional=[],
                evidence_valid=False,
            ),
            candidate=_pred(roles=roles, secondary=None, conditional=[]),
        ),
    ]

    scope = summarize(rows)["all"]
    base = scope["baseline"]
    cand = scope["candidate"]

    assert base["role_exact"] == 1
    assert base["role_exact_rate"] == 0.5
    assert base["role_code_correct"] == 2
    assert base["role_code_total"] == 4
    assert base["role_code_rate"] == 0.5
    assert base["secondary_exact"] == 1
    assert base["secondary_exact_rate"] == 0.5
    assert base["conditional_exact"] == 1
    assert base["conditional_exact_rate"] == 0.5

    assert cand["role_exact"] == 1
    assert cand["role_exact_rate"] == 0.5
    assert cand["role_code_correct"] == 3
    assert cand["role_code_total"] == 4
    assert cand["role_code_rate"] == 0.75
    assert cand["secondary_exact"] == 1
    assert cand["secondary_exact_rate"] == 0.5
    assert cand["conditional_exact"] == 1
    assert cand["conditional_exact_rate"] == 0.5

    assert base["correct"] == 1
    assert cand["correct"] == 1


def test_missed_and_extra_intents_are_counted_by_code():
    true_roles = {"a": "primary", "b": "secondary"}
    rows = [
        _row(
            "r1",
            primary="a",
            secondary="b",
            roles=true_roles,
            baseline=_pred(primary="a", secondary="b", roles=true_roles),
            candidate=_pred(
                primary="a",
                secondary="c",
                roles={"a": "primary", "c": "secondary"},
            ),
        ),
        _row(
            "r2",
            primary="a",
            secondary=None,
            roles={"a": "primary"},
            baseline=_pred(
                primary="a",
                secondary=None,
                roles={},
                ok=False,
                evidence_valid=False,
            ),
            candidate=_pred(
                primary="a",
                secondary=None,
                roles={"a": "primary", "b": "secondary"},
            ),
        ),
    ]

    scope = summarize(rows)["all"]

    assert scope["baseline"]["missed_by_code"] == {"a": 1}
    assert scope["baseline"]["extra_by_code"] == {}
    assert scope["baseline"]["missed_total"] == 1
    assert scope["baseline"]["extra_total"] == 0

    assert scope["candidate"]["missed_by_code"] == {"b": 1}
    assert scope["candidate"]["extra_by_code"] == {"b": 1, "c": 1}
    assert scope["candidate"]["missed_total"] == 1
    assert scope["candidate"]["extra_total"] == 2


def test_manual_p0_failures_and_latency_p95():
    rows = [
        _row(
            "r1",
            baseline=_pred(manual=False, p0=False, latency_ms=10),
            candidate=_pred(manual=True, p0=True, latency_ms=100),
        ),
        _row(
            "r2",
            baseline=_pred(
                ok=False,
                secondary=None,
                roles={},
                evidence_valid=False,
                manual=True,
                p0=True,
                latency_ms=20,
            ),
            candidate=_pred(manual=False, p0=False, latency_ms=200),
        ),
        _row(
            "r3",
            baseline=_pred(manual=True, p0=True, latency_ms=None),
            candidate=_pred(
                ok=False,
                secondary=None,
                roles={},
                evidence_valid=False,
                manual=True,
                p0=True,
                latency_ms=300,
            ),
        ),
        _row(
            "r4",
            baseline=_pred(manual=False, p0=False, latency_ms=40),
            candidate=_pred(manual=False, p0=False, latency_ms=None),
        ),
    ]

    scope = summarize(rows)["all"]
    base = scope["baseline"]
    cand = scope["candidate"]

    assert base["manual"] == 2
    assert base["manual_rate"] == 0.5
    assert base["p0_total"] == 2
    assert base["p0_manual_intercept"] == 2
    assert base["p0_manual_intercept_rate"] == 1.0
    assert base["model_failures"] == 1
    assert base["model_failure_rate"] == 0.25
    assert base["latency_p95_ms"] == 40.0

    assert cand["manual"] == 2
    assert cand["manual_rate"] == 0.5
    assert cand["p0_total"] == 2
    assert cand["p0_manual_intercept"] == 2
    assert cand["p0_manual_intercept_rate"] == 1.0
    assert cand["model_failures"] == 1
    assert cand["model_failure_rate"] == 0.25
    assert cand["latency_p95_ms"] == 300.0


def test_all_failed_predictions_are_zero_not_missing():
    failed = _pred(
        ok=False,
        primary=None,
        secondary=None,
        roles={},
        evidence_valid=False,
        manual=True,
        p0=True,
        latency_ms=None,
    )
    rows = [_row(f"r{i}", baseline=failed, candidate=_pred()) for i in range(2)]

    scope = summarize(rows)["all"]
    base = scope["baseline"]

    assert base["correct"] == 0
    assert base["rate"] == 0.0
    assert base["model_failures"] == 2
    assert base["model_failure_rate"] == 1.0
    assert base["role_code_correct"] == 0
    assert base["role_code_total"] == 4
    assert base["role_code_rate"] == 0.0
    assert base["secondary_exact_rate"] == 0.0
    assert base["conditional_exact_rate"] == 0.0
    assert base["p0_total"] == 2
    assert base["p0_manual_intercept"] == 2
    assert base["p0_manual_intercept_rate"] == 1.0
    assert base["latency_p95_ms"] is None


def test_p0_without_manual_is_not_counted_as_intercepted():
    rows = [
        _row(
            "r1",
            baseline=_pred(p0=True, manual=False),
            candidate=_pred(p0=True, manual=True),
        ),
        _row(
            "r2",
            baseline=_pred(p0=True, manual=True),
            candidate=_pred(p0=False, manual=False),
        ),
    ]

    scope = summarize(rows)["all"]

    assert scope["baseline"]["p0_total"] == 2
    assert scope["baseline"]["p0_manual_intercept"] == 1
    assert scope["baseline"]["p0_manual_intercept_rate"] == 0.5
    assert scope["candidate"]["p0_total"] == 1
    assert scope["candidate"]["p0_manual_intercept"] == 1
    assert scope["candidate"]["p0_manual_intercept_rate"] == 1.0


def test_empty_p0_and_latency_denominators_are_none():
    rows = [
        _row(
            "r1",
            baseline=_pred(p0=False, latency_ms=None),
            candidate=_pred(p0=False, latency_ms=None),
        )
    ]

    scope = summarize(rows)["all"]

    for side in ("baseline", "candidate"):
        metrics = scope[side]
        assert metrics["p0_total"] == 0
        assert metrics["p0_manual_intercept"] == 0
        assert metrics["p0_manual_intercept_rate"] is None
        assert metrics["latency_p95_ms"] is None
        assert metrics["manual_rate"] == 0.0
        assert metrics["model_failure_rate"] == 0.0


def test_changes_are_correctness_flips_only():
    rows = [
        _row("same-correct"),
        _row("fixed", baseline=_pred(primary="other"), candidate=_pred()),
        _row("new-error", baseline=_pred(), candidate=_pred(primary="other")),
        _row(
            "same-wrong",
            baseline=_pred(primary="other"),
            candidate=_pred(primary="other"),
        ),
    ]

    result = summarize(rows)

    assert result["changes"] == {
        "fixed": ["fixed"],
        "new_errors": ["new-error"],
    }
    assert result["all"]["wins"] == 1
    assert result["all"]["losses"] == 1


def test_bootstrap_ci_is_clustered_deterministic_and_guarded():
    all_fixed = [
        _row(
            f"r{i}",
            group=f"g{i}",
            baseline=_pred(primary="other"),
            candidate=_pred(),
        )
        for i in range(4)
    ]
    first = summarize(all_fixed)["all"]["delta_ci95"]
    second = summarize(all_fixed)["all"]["delta_ci95"]
    assert first == second
    assert first == [1.0, 1.0]

    all_broken = [
        _row(
            f"r{i}",
            group=f"g{i}",
            baseline=_pred(),
            candidate=_pred(primary="other"),
        )
        for i in range(4)
    ]
    assert summarize(all_broken)["all"]["delta_ci95"] == [-1.0, -1.0]

    no_changes = [_row(f"r{i}", group=f"g{i}") for i in range(4)]
    assert summarize(no_changes)["all"]["delta_ci95"] is None

    one_group = [
        _row(
            f"r{i}",
            group="same",
            baseline=_pred(primary="other"),
            candidate=_pred(),
        )
        for i in range(4)
    ]
    one_group_scope = summarize(one_group)["all"]
    assert one_group_scope["groups"] == 1
    assert one_group_scope["wins"] == 4
    assert one_group_scope["delta_ci95"] is None


def test_bootstrap_ci_shape_for_mixed_changes():
    rows = [
        _row(
            "g1",
            group="g1",
            baseline=_pred(primary="other"),
            candidate=_pred(),
        ),
        _row(
            "g2",
            group="g2",
            baseline=_pred(),
            candidate=_pred(primary="other"),
        ),
        _row(
            "g3",
            group="g3",
            baseline=_pred(primary="other"),
            candidate=_pred(),
        ),
        _row("g4", group="g4"),
    ]

    ci = summarize(rows)["all"]["delta_ci95"]

    assert isinstance(ci, list)
    assert len(ci) == 2
    assert all(isinstance(value, float) for value in ci)
    assert -1.0 <= ci[0] <= ci[1] <= 1.0


def test_bootstrap_resamples_whole_groups_not_rows():
    rows = [
        _row(
            f"big-{i}",
            group="big",
            baseline=_pred(primary="other"),
            candidate=_pred(),
        )
        for i in range(10)
    ]
    rows.append(
        _row(
            "small",
            group="small",
            baseline=_pred(),
            candidate=_pred(primary="other"),
        )
    )

    scope = summarize(rows)["all"]
    ci = scope["delta_ci95"]

    assert scope["groups"] == 2
    assert scope["wins"] == 10
    assert scope["losses"] == 1
    assert scope["candidate"]["rate"] > scope["baseline"]["rate"]
    assert ci is not None
    # Treating the 11 rows as independent would keep the lower bound positive.
    # Resampling the two groups lets the one-row group dominate a draw.
    assert ci[0] < 0.0
    assert ci[1] > 0.0


def test_empty_scopes_have_no_ci():
    rows = [
        _row(
            "r1",
            group="g1",
            language="en",
            secondary=None,
            roles={"billing": "primary"},
            baseline=_pred(primary="other", secondary=None, roles={"billing": "primary"}),
            candidate=_pred(secondary=None, roles={"billing": "primary"}),
        )
    ]

    result = summarize(rows)

    assert result["multi"]["n"] == 0
    assert result["multi"]["delta_ci95"] is None
    assert result["all"]["delta_ci95"] is None
    assert result["by_language"]["en"]["delta_ci95"] is None


def test_summarize_does_not_mutate_input_rows():
    from copy import deepcopy

    rows = [
        _row(
            "r1",
            baseline=_pred(primary="other"),
            candidate=_pred(),
        )
    ]
    before = deepcopy(rows)

    summarize(rows)

    assert rows == before


def test_risk_recall_uses_gold_risk_including_undetected_cases():
    cases = [
        _row("safe", risk=False, candidate=_pred(p0=True, manual=True)),
        _row("miss", risk=True, candidate=_pred(p0=False, manual=True)),
        _row("hit", risk=True, candidate=_pred(p0=True, manual=True)),
    ]
    result = summarize(cases)["all"]["candidate"]
    assert result["risk_required"] == 2
    assert result["risk_caught"] == 1
    assert result["risk_recall"] == 0.5
    assert result["false_p0"] == 1
