import copy

import pytest

from evaluation.r3_labels import resolve


def make_label(lid="a", **overrides):
    label = {
        "id": lid,
        "kind": "customer",
        "language": "en",
        "risk": False,
        "primary": "logistics",
        "secondary": "delay",
        "roles": {"delay": "cause"},
        "conditional": [],
        "needs_second": False,
    }
    label.update(overrides)
    return label


def other_label(lid="a", **overrides):
    return make_label(
        lid, kind="other", primary=None, secondary=None, roles={}, conditional=[], **overrides
    )


def uncertain_label(lid="a", **overrides):
    return make_label(
        lid, kind="uncertain", primary=None, secondary=None, roles={}, conditional=[], **overrides
    )


def submission(batch="b1", reviewer="r1", labels=()):
    return {"batch": batch, "reviewer": reviewer, "labels": list(labels)}


def test_first_only_customer_and_other():
    ids = ["safe-a", "safe-b"]
    first = submission(labels=[make_label("safe-a"), other_label("safe-b")])

    final, stats = resolve("b1", ids, first)

    assert list(final) == ids
    assert final["safe-a"] == make_label("safe-a")
    assert final["safe-b"] == other_label("safe-b")
    assert stats == {
        "total": 2,
        "customer": 1,
        "other": 1,
        "uncertain": 0,
        "second_reviewed": 0,
        "ruled": 0,
        "disagreements": [],
    }


def test_empty_batch_is_valid():
    final, stats = resolve("b1", [], submission(labels=[]))
    assert final == {}
    assert stats == {
        "total": 0,
        "customer": 0,
        "other": 0,
        "uncertain": 0,
        "second_reviewed": 0,
        "ruled": 0,
        "disagreements": [],
    }


def test_first_needs_second_second_agrees_no_ruling():
    first = submission(labels=[make_label("a", needs_second=True)])
    second = submission(reviewer="r2", labels=[make_label("a")])

    final, stats = resolve("b1", ["a"], first, second)

    assert final["a"] == make_label("a")
    assert stats["second_reviewed"] == 1
    assert stats["ruled"] == 0
    assert stats["disagreements"] == []


def test_missing_second_for_needs_second_reports_safe_id():
    first = submission(
        labels=[make_label("safe-a", needs_second=True), make_label("safe-b")]
    )

    with pytest.raises(ValueError) as exc:
        resolve("b1", ["safe-a", "safe-b"], first)

    assert "safe-a" in str(exc.value)


def test_first_uncertain_without_second_reports_safe_id():
    first = submission(labels=[uncertain_label("safe-u")])

    with pytest.raises(ValueError) as exc:
        resolve("b1", ["safe-u"], first)

    assert "safe-u" in str(exc.value)


def test_second_reviewer_must_differ_from_first():
    first = submission(labels=[make_label("a", needs_second=True)])
    second = submission(reviewer="r1", labels=[make_label("a")])

    with pytest.raises(ValueError):
        resolve("b1", ["a"], first, second)


def test_disagreement_requires_ruling_and_final_uses_ruling():
    first = submission(labels=[make_label("a")])
    other_business = make_label(
        "a", primary="returns_refund", secondary="refund_request",
        roles={"refund_request": "request"},
    )
    second = submission(reviewer="r2", labels=[other_business])

    with pytest.raises(ValueError) as exc:
        resolve("b1", ["a"], first, second)
    assert "a" in str(exc.value)

    ruling_label = make_label(
        "a", primary="returns_refund", secondary="refund_request",
        roles={"refund_request": "request"},
    )
    # The supervisor may be the second reviewer.
    rulings = submission(reviewer="r2", labels=[ruling_label])

    final, stats = resolve("b1", ["a"], first, second, rulings)

    assert final["a"] == ruling_label
    assert stats["disagreements"] == ["a"]
    assert stats["ruled"] == 1
    assert stats["customer"] == 1


def test_ruling_by_third_reviewer_allowed():
    first = submission(labels=[make_label("a")])
    second = submission(reviewer="r2", labels=[other_label("a")])
    rulings = submission(reviewer="r3", labels=[make_label("a")])

    final, _ = resolve("b1", ["a"], first, second, rulings)

    assert final["a"] == make_label("a")


def test_ruling_missing_required_id_reports_safe_id():
    first = submission(labels=[make_label("safe-a")])
    second = submission(reviewer="r2", labels=[other_label("safe-a")])
    rulings = submission(reviewer="r3", labels=[])

    with pytest.raises(ValueError) as exc:
        resolve("b1", ["safe-a"], first, second, rulings)

    assert "safe-a" in str(exc.value)


def test_extra_ruling_rejected():
    first = submission(labels=[make_label("a"), make_label("b")])
    rulings = submission(reviewer="r2", labels=[make_label("a")])

    with pytest.raises(ValueError):
        resolve("b1", ["a", "b"], first, None, rulings)


def test_first_uncertain_requires_second_then_ruling():
    first = submission(labels=[uncertain_label("safe-a")])
    second = submission(reviewer="r2", labels=[make_label("safe-a")])

    with pytest.raises(ValueError) as exc:
        resolve("b1", ["safe-a"], first, second)
    assert "safe-a" in str(exc.value)

    rulings = submission(reviewer="r2", labels=[make_label("safe-a")])
    final, stats = resolve("b1", ["safe-a"], first, second, rulings)

    assert final["safe-a"] == make_label("safe-a")
    assert stats["disagreements"] == ["safe-a"]
    assert stats["ruled"] == 1


def test_second_uncertain_requires_ruling():
    first = submission(labels=[make_label("a")])
    second = submission(reviewer="r2", labels=[uncertain_label("a")])
    rulings = submission(reviewer="r3", labels=[make_label("a")])

    final, stats = resolve("b1", ["a"], first, second, rulings)

    assert final["a"] == make_label("a")
    assert stats["disagreements"] == ["a"]
    assert stats["ruled"] == 1


def test_ruling_cannot_be_uncertain_or_need_second():
    first = submission(labels=[make_label("a")])
    second = submission(reviewer="r2", labels=[other_label("a")])

    for bad_ruling in (uncertain_label("a"), make_label("a", needs_second=True)):
        rulings = submission(reviewer="r2", labels=[bad_ruling])
        with pytest.raises(ValueError):
            resolve("b1", ["a"], first, second, rulings)


def test_ruling_reviewer_cannot_be_first():
    first = submission(labels=[make_label("a")])
    second = submission(reviewer="r2", labels=[other_label("a")])
    rulings = submission(reviewer="r1", labels=[make_label("a")])

    with pytest.raises(ValueError):
        resolve("b1", ["a"], first, second, rulings)


def test_optional_second_agreement_has_no_ruling():
    first = submission(labels=[make_label("a")])
    second = submission(reviewer="r2", labels=[make_label("a")])

    final, stats = resolve("b1", ["a"], first, second)

    assert final["a"] == make_label("a")
    assert stats["ruled"] == 0
    assert stats["disagreements"] == []


def test_optional_second_disagreement_requires_ruling():
    first = submission(labels=[make_label("a")])
    second = submission(reviewer="r2", labels=[make_label("a", risk=True)])

    with pytest.raises(ValueError) as exc:
        resolve("b1", ["a"], first, second)
    assert "a" in str(exc.value)


def test_second_needs_second_requires_ruling_even_if_fields_agree():
    first = submission(labels=[make_label("a")])
    second = submission(reviewer="r2", labels=[make_label("a", needs_second=True)])

    with pytest.raises(ValueError) as exc:
        resolve("b1", ["a"], first, second)
    assert "a" in str(exc.value)

    rulings = submission(reviewer="r3", labels=[make_label("a")])
    final, stats = resolve("b1", ["a"], first, second, rulings)

    assert final["a"] == make_label("a")
    assert stats["disagreements"] == []
    assert stats["ruled"] == 1


def test_first_coverage_missing_duplicate_and_extra_ids():
    first = submission(labels=[make_label("safe-a")])
    with pytest.raises(ValueError) as exc:
        resolve("b1", ["safe-a", "missing-safe"], first)
    assert "missing-safe" in str(exc.value)

    duplicate = submission(
        labels=[make_label("safe-a"), make_label("safe-a"), make_label("safe-b")]
    )
    with pytest.raises(ValueError):
        resolve("b1", ["safe-a", "safe-b"], duplicate)

    extra = submission(labels=[make_label("safe-a"), make_label("SECRET_ID_XYZ")])
    with pytest.raises(ValueError) as exc:
        resolve("b1", ["safe-a"], extra)
    assert "SECRET_ID_XYZ" not in str(exc.value)


def test_ids_must_be_unique_strings():
    with pytest.raises(ValueError):
        resolve("b1", ["a", "a"], submission(labels=[]))
    with pytest.raises(ValueError):
        resolve("b1", ["a", 1], submission(labels=[]))


def test_non_customer_valid_with_risk_and_needs_second():
    first = submission(labels=[other_label("a", risk=True, needs_second=True)])
    second = submission(reviewer="r2", labels=[other_label("a", risk=True)])

    final, stats = resolve("b1", ["a"], first, second)

    assert final["a"] == other_label("a", risk=True)
    assert stats["other"] == 1
    assert stats["second_reviewed"] == 1


def test_cross_category_roles_allowed_up_to_ten():
    logistics_codes = [
        "no_tracking_update", "delay", "delivered_not_received", "lost_parcel",
        "returned_to_sender", "customs", "address_change", "pickup",
        "tracking_request", "delivery_estimate", "shipping_coverage",
    ]
    roles_11 = {code: "cause" for code in logistics_codes}
    with pytest.raises(ValueError):
        resolve("b1", ["a"], submission(labels=[make_label("a", roles=roles_11)]))

    roles_10 = {code: "cause" for code in logistics_codes[:9]}
    roles_10["duplicate_charge"] = "risk"
    final, _ = resolve("b1", ["a"], submission(labels=[make_label("a", roles=roles_10)]))
    assert final["a"]["roles"] == roles_10


def test_conditional_and_other_alone_valid():
    label = make_label(
        "a", conditional=["refund_request", "exchange", "return_instructions"]
    )
    final, _ = resolve("b1", ["a"], submission(labels=[label]))
    assert final["a"]["conditional"] == [
        "refund_request", "exchange", "return_instructions",
    ]

    other_only = make_label("a", secondary="other", roles={"other": "unknown"})
    final, _ = resolve("b1", ["a"], submission(labels=[other_only]))
    assert final["a"] == other_only


def test_other_cannot_mix_with_conditional():
    label = make_label(
        "a", secondary="other", roles={"other": "unknown"},
        conditional=["refund_request"],
    )
    with pytest.raises(ValueError):
        resolve("b1", ["a"], submission(labels=[label]))


def test_conditional_cannot_overlap_current():
    label = make_label(
        "a", primary="returns_refund", secondary="refund_request",
        roles={"refund_request": "request"}, conditional=["refund_request"],
    )
    with pytest.raises(ValueError):
        resolve("b1", ["a"], submission(labels=[label]))


def test_business_comparison_ignores_dict_and_conditional_order():
    first_label = make_label(
        "a",
        roles={"delay": "cause", "duplicate_charge": "risk"},
        conditional=["refund_request", "exchange"],
    )
    second_label = make_label(
        "a",
        roles={"duplicate_charge": "risk", "delay": "cause"},
        conditional=["exchange", "refund_request"],
    )
    first = submission(labels=[first_label])
    second = submission(reviewer="r2", labels=[second_label])

    final, stats = resolve("b1", ["a"], first, second)

    assert stats["disagreements"] == []
    assert stats["ruled"] == 0
    assert final["a"] == second_label


@pytest.mark.parametrize(
    "overrides",
    [
        {"language": "sv"},
        {"risk": True},
        {"primary": "returns_refund", "secondary": "refund_request",
         "roles": {"refund_request": "request"}},
    ],
)
def test_business_field_disagreements_require_ruling(overrides):
    first = submission(labels=[make_label("a")])
    second = submission(reviewer="r2", labels=[make_label("a", **overrides)])

    with pytest.raises(ValueError) as exc:
        resolve("b1", ["a"], first, second)
    assert "a" in str(exc.value)


@pytest.mark.parametrize(
    "bad_label",
    [
        make_label("a", extra="x"),
        {k: v for k, v in make_label("a").items() if k != "risk"},
        make_label("a", kind="SECRET_KIND"),
        make_label("a", language="SECRET_LANG"),
        make_label("a", risk=1),
        make_label("a", needs_second=0),
        make_label("a", primary="SECRET_PRIMARY"),
        make_label("a", primary="logistics", secondary="refund_request"),
        make_label("a", primary="logistics", secondary="other",
                   roles={"delay": "cause"}),
        make_label("a", roles={"delay": "SECRET_ROLE"}),
        make_label("a", roles={"SECRET_CODE": "cause"}),
        make_label("a", roles={}),
        make_label("a", conditional=["SECRET_COND"]),
        make_label("a", conditional=["refund_request", "refund_request"]),
        make_label("a", conditional=["delay"]),
        make_label("a", roles={"delay": "cause", "other": "unknown"}),
        make_label("a", primary="returns_refund", secondary="refund_request",
                   roles={"refund_request": "request"},
                   conditional=["refund_request"]),
    ],
)
def test_invalid_customer_labels(bad_label):
    first = submission(labels=[bad_label])
    with pytest.raises(ValueError):
        resolve("b1", ["a"], first)


@pytest.mark.parametrize(
    "bad_label",
    [
        make_label("a", kind="other", primary="logistics", secondary=None, roles={}),
        make_label("a", kind="other", primary=None, secondary="delay", roles={}),
        make_label("a", kind="other", primary=None, secondary=None,
                   roles={"delay": "cause"}),
        make_label("a", kind="other", primary=None, secondary=None, roles={},
                   conditional=["refund_request"]),
        make_label("a", kind="uncertain", primary="logistics", secondary=None,
                   roles={}),
        make_label("a", kind="uncertain", primary=None, secondary=None, roles={},
                   conditional=["exchange"]),
    ],
)
def test_invalid_non_customer_labels(bad_label):
    first = submission(labels=[bad_label])
    with pytest.raises(ValueError):
        resolve("b1", ["a"], first)


def test_submission_schema_errors():
    first = submission(labels=[make_label("a")])
    first["extra"] = "SECRET_EXTRA"
    with pytest.raises(ValueError) as exc:
        resolve("b1", ["a"], first)
    assert "SECRET_EXTRA" not in str(exc.value)

    missing = submission(labels=[make_label("a")])
    del missing["reviewer"]
    with pytest.raises(ValueError):
        resolve("b1", ["a"], missing)

    for bad in (None, [], "SECRET_FIRST"):
        with pytest.raises(ValueError) as exc:
            resolve("b1", ["a"], bad)
        assert "SECRET_FIRST" not in str(exc.value)


def test_batch_mismatch_does_not_leak_input():
    first = submission(batch="SECRET_BATCH", labels=[make_label("a")])
    with pytest.raises(ValueError) as exc:
        resolve("b1", ["a"], first)
    assert "SECRET_BATCH" not in str(exc.value)

    first = submission(labels=[make_label("a", needs_second=True)])
    second = submission(batch="SECRET_BATCH2", reviewer="r2", labels=[make_label("a")])
    with pytest.raises(ValueError) as exc:
        resolve("b1", ["a"], first, second)
    assert "SECRET_BATCH2" not in str(exc.value)


def test_reviewer_must_be_anonymous_ascii():
    first = submission(reviewer="审核员SECRET", labels=[make_label("a")])
    with pytest.raises(ValueError) as exc:
        resolve("b1", ["a"], first)
    assert "审核员SECRET" not in str(exc.value)


def test_invalid_values_are_not_leaked_in_errors():
    cases = [
        make_label("a", kind="SECRET_KIND"),
        make_label("a", language="SECRET_LANG"),
        make_label("a", primary="SECRET_PRIMARY"),
        make_label("a", secondary="SECRET_SECONDARY"),
        make_label("a", roles={"SECRET_ROLE_KEY": "cause"}),
        make_label("a", roles={"delay": "SECRET_ROLE_VALUE"}),
        make_label("a", conditional=["SECRET_COND"]),
    ]
    for bad_label in cases:
        first = submission(labels=[bad_label])
        with pytest.raises(ValueError) as exc:
            resolve("b1", ["a"], first)
        message = str(exc.value)
        for secret in (
            "SECRET_KIND", "SECRET_LANG", "SECRET_PRIMARY",
            "SECRET_SECONDARY", "SECRET_ROLE_KEY", "SECRET_ROLE_VALUE",
            "SECRET_COND",
        ):
            assert secret not in message


def test_stats_contain_only_counts_and_disagreement_ids():
    first = submission(labels=[make_label("a"), make_label("b", needs_second=True)])
    second = submission(reviewer="SECRET_REVIEWER", labels=[make_label("b")])

    _, stats = resolve("b1", ["a", "b"], first, second)

    assert set(stats) == {
        "total", "customer", "other", "uncertain",
        "second_reviewed", "ruled", "disagreements",
    }
    assert all(isinstance(value, (int, list)) for value in stats.values())
    assert "SECRET_REVIEWER" not in repr(stats)


def test_inputs_are_not_mutated():
    first_label = make_label("a", needs_second=True)
    first = submission(labels=[first_label])
    second_label = make_label("a")
    second = submission(reviewer="r2", labels=[second_label])
    before_first = copy.deepcopy(first)
    before_second = copy.deepcopy(second)

    final, _ = resolve("b1", ["a"], first, second)

    assert first == before_first
    assert second == before_second
    final["a"]["roles"]["delay"] = "request"
    assert first_label["roles"]["delay"] == "cause"


@pytest.mark.parametrize("primary", ["out_of_scope", "needs_review"])
def test_customer_email_can_be_out_of_scope_or_ambiguous(primary):
    record = make_label("a", primary=primary, secondary="other", roles={"other": "unknown"})
    final, _ = resolve("b1", ["a"], submission(labels=[record]))
    assert final["a"] == record
