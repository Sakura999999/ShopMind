"""Offline tests for the store-scoped email case router.

Only temporary JSON files are used; no network, model, secret, or real
customer data is touched.
"""
import json
import os

import pytest

from core import email_case_router as router

BUSINESS_RESULT_KEYS = {
    "primary_category",
    "intents",
    "secondary_intent",
    "sub_tags",
    "suggested_tier",
    "priority_level",
    "language",
    "confidence",
    "rationale",
    "red_line",
    "red_line_reasons",
}

SCOPE = "12:34"
OTHER_SCOPE = "56:78"


@pytest.fixture(autouse=True)
def _isolate_env(monkeypatch):
    monkeypatch.delenv(router.CASES_FILE_ENV, raising=False)
    monkeypatch.delenv(router.EXACT_ENABLED_ENV, raising=False)


def _write_cases(path, cases):
    path.write_text(json.dumps({"version": 1, "cases": cases}), encoding="utf-8")
    return path


def _configure(monkeypatch, path, *, exact="true"):
    monkeypatch.setenv(router.CASES_FILE_ENV, str(path))
    if exact is None:
        monkeypatch.delenv(router.EXACT_ENABLED_ENV, raising=False)
    else:
        monkeypatch.setenv(router.EXACT_ENABLED_ENV, exact)


def _case(**overrides):
    base = {
        "id": "case-1",
        "approved": True,
        "scope": SCOPE,
        "text": "Thank you!",
        "intent": "out_of_scope",
    }
    base.update(overrides)
    return base


def test_missing_cases_file_config_disables_router(tmp_path, monkeypatch):
    monkeypatch.setenv(router.EXACT_ENABLED_ENV, "true")

    result, trace = router.route_email("Thank you!", None, None, SCOPE)

    assert result is None
    assert trace["scope"] == SCOPE
    assert trace["recall"] == []
    assert trace["cases"] == {"status": "disabled", "approved_scoped": 0}
    assert trace["decision"] == "llm"


@pytest.mark.parametrize(
    "scope",
    [
        None,
        "",
        "shop-a",
        "0:1",
        "1:0",
        "01:2",
        "1:02",
        " 12:34",
        "12:34 ",
        "12:34:56",
        1234,
        True,
        {},
    ],
)
def test_unauthorized_scope_returns_disabled_trace_without_reading_file(
    monkeypatch, scope
):
    def fail_load():
        raise AssertionError("cases file must not be read")

    monkeypatch.setattr(router, "_load_approved_cases", fail_load)
    monkeypatch.setenv(router.EXACT_ENABLED_ENV, "true")

    result, trace = router.route_email("Thank you!", None, None, scope)

    assert result is None
    assert trace["scope"] is None
    assert trace["cases"] == {"status": "disabled", "approved_scoped": 0}
    assert trace["recall"] == []
    assert trace["decision"] == "llm"
    assert trace["exact"]["matched"] is False


def test_exact_thanks_shortcut_returns_complete_business_fields(tmp_path, monkeypatch):
    path = _write_cases(tmp_path / "cases.json", [_case(id="thanks-1")])
    _configure(monkeypatch, path)

    result, trace = router.route_email("Thank you!", None, None, SCOPE)

    assert result is not None
    assert set(result) == BUSINESS_RESULT_KEYS
    assert result["primary_category"] == "out_of_scope"
    assert result["intents"] == ["other"]
    assert result["secondary_intent"] == "other"
    assert result["sub_tags"] == []
    assert result["suggested_tier"] == "t2"
    assert result["priority_level"] == "p3"
    assert result["language"] == "en"
    assert result["confidence"] == pytest.approx(1.0)
    assert result["rationale"]
    assert result["red_line"] is False
    assert result["red_line_reasons"] == []
    for forbidden in ("model", "classifier_version", "trace"):
        assert forbidden not in result
    assert trace["decision"] == "exact"
    assert trace["exact"]["matched"] is True
    assert trace["exact"]["case_id"] == "thanks-1"
    assert trace["recall"] == [
        {"id": "thanks-1", "score": 1.0, "intent": "out_of_scope"}
    ]


@pytest.mark.parametrize("phrase", ["Thank you!", "Thanks!", "Thank you very much!"])
def test_exact_whitelist_variants(tmp_path, monkeypatch, phrase):
    path = _write_cases(tmp_path / "cases.json", [_case(id="thanks", text=phrase)])
    _configure(monkeypatch, path)

    result, trace = router.route_email(phrase, None, None, SCOPE)

    assert result is not None
    assert result["primary_category"] == "out_of_scope"
    assert trace["decision"] == "exact"


@pytest.mark.parametrize("exact_env", [None, "false", "1", "yes"])
def test_exact_shortcut_requires_exact_env_true(tmp_path, monkeypatch, exact_env):
    path = _write_cases(tmp_path / "cases.json", [_case()])
    _configure(monkeypatch, path, exact=exact_env)

    result, trace = router.route_email("Thank you!", None, None, SCOPE)

    assert result is None
    assert trace["decision"] == "llm"
    assert trace["exact"]["matched"] is False


@pytest.mark.parametrize(
    "subject,reply_context",
    [
        ("Re: thanks", None),
        (None, "previous email context"),
        ("", "previous email context"),
        ("Re: thanks", "previous email context"),
    ],
)
def test_exact_shortcut_requires_no_subject_and_no_reply_context(
    tmp_path, monkeypatch, subject, reply_context
):
    path = _write_cases(tmp_path / "cases.json", [_case()])
    _configure(monkeypatch, path)

    result, trace = router.route_email("Thank you!", subject, reply_context, SCOPE)

    assert result is None
    assert trace["decision"] == "llm"
    assert trace["exact"]["reason"] == "subject_or_context_present"


def test_blank_subject_and_context_count_as_absent(tmp_path, monkeypatch):
    path = _write_cases(tmp_path / "cases.json", [_case()])
    _configure(monkeypatch, path)

    result, _trace = router.route_email("Thank you!", "  ", "\n", SCOPE)

    assert result is not None


def test_exact_shortcut_rejects_non_whitelisted_and_extra_text(tmp_path, monkeypatch):
    text = "Thank you! Please refund my order."
    path = _write_cases(tmp_path / "cases.json", [_case(id="not-narrow", text=text)])
    _configure(monkeypatch, path)

    result, trace = router.route_email(text, None, None, SCOPE)

    assert result is None
    assert trace["exact"]["matched"] is False
    assert trace["exact"]["reason"] == "not_whitelisted"


def test_exact_shortcut_requires_approved_case_in_exact_scope(tmp_path, monkeypatch):
    path = _write_cases(
        tmp_path / "cases.json",
        [
            _case(id="other-shop", scope=OTHER_SCOPE),
            _case(id="unapproved", approved=False),
            _case(id="space-scope", scope="12:34 "),
            _case(id="zero-scope", scope="0:34"),
            _case(id="leading-zero-scope", scope="012:34"),
        ],
    )
    _configure(monkeypatch, path)

    result, trace = router.route_email("Thank you!", None, None, SCOPE)

    assert result is None
    assert trace["recall"] == []
    assert trace["exact"]["matched"] is False
    dumped = json.dumps(trace)
    for forbidden in (
        "other-shop",
        "unapproved",
        "space-scope",
        "zero-scope",
        "leading-zero-scope",
        OTHER_SCOPE,
        "0:34",
        "12:34 ",
    ):
        assert forbidden not in dumped


@pytest.mark.parametrize(
    "raw_case",
    [
        {
            "id": "thanks-1",
            "scope": SCOPE,
            "text": "Thank you!",
            "intent": "out_of_scope",
            "status": "approved",
        },
        {
            "id": "thanks-1",
            "approved": True,
            "scope": SCOPE,
            "text": "Thank you!",
            "intent": "out_of_scope",
            "status": "approved",
        },
        {
            "id": "thanks-1",
            "approved": 1,
            "scope": SCOPE,
            "text": "Thank you!",
            "intent": "out_of_scope",
        },
        {
            "id": "thanks-1",
            "approved": "true",
            "scope": SCOPE,
            "text": "Thank you!",
            "intent": "out_of_scope",
        },
        {
            "case_id": "thanks-1",
            "approved": True,
            "scope": SCOPE,
            "text": "Thank you!",
            "intent": "out_of_scope",
        },
        {
            "id": "thanks-1",
            "approved": True,
            "scope": SCOPE,
            "example": "Thank you!",
            "intent": "out_of_scope",
        },
        {
            "id": "thanks-1",
            "approved": True,
            "scope": SCOPE,
            "text": "Thank you!",
            "primary_category": "out_of_scope",
        },
        {
            "id": "thanks-1",
            "approved": True,
            "scope": SCOPE,
            "text": "Thank you!",
            "intent": "out_of_scope",
            "intents": ["other"],
        },
        {
            "id": "thanks-1",
            "approved": True,
            "scope": SCOPE,
            "text": "Thank you!",
            "intent": "out_of_scope",
            "red_line": True,
        },
        _case(intent="not_an_intent"),
    ],
)
def test_informal_alias_status_and_conflict_fields_are_rejected(
    tmp_path, monkeypatch, raw_case
):
    path = _write_cases(tmp_path / "cases.json", [raw_case])
    _configure(monkeypatch, path)

    result, trace = router.route_email("Thank you!", None, None, SCOPE)

    assert result is None
    assert trace["decision"] == "llm"
    assert trace["exact"]["matched"] is False
    assert trace["recall"] == []
    assert trace["cases"] == {"status": "loaded", "approved_scoped": 0}


@pytest.mark.parametrize(
    "bad_id",
    ["", " ", "../x", "a b", "a/b", "a.b", "x" * 65, "café", 123, True, None],
)
def test_case_id_must_be_safe_short_identifier(tmp_path, monkeypatch, bad_id):
    path = _write_cases(tmp_path / "cases.json", [_case(id=bad_id)])
    _configure(monkeypatch, path)

    result, trace = router.route_email("Thank you!", None, None, SCOPE)

    assert result is None
    assert trace["exact"]["matched"] is False
    assert trace["cases"]["approved_scoped"] == 0


@pytest.mark.parametrize(
    "bad_scope",
    [
        "",
        "shop-a",
        "0:1",
        "1:0",
        "01:2",
        "1:02",
        "-1:2",
        "1.0:2",
        "12:34 ",
        " 12:34",
        "12:34:56",
        1234,
        None,
        True,
    ],
)
def test_case_scope_must_be_positive_integer_pair(tmp_path, monkeypatch, bad_scope):
    path = _write_cases(tmp_path / "cases.json", [_case(id="bad-scope", scope=bad_scope)])
    _configure(monkeypatch, path)

    result, trace = router.route_email("Thank you!", None, None, SCOPE)

    assert result is None
    assert trace["exact"]["matched"] is False
    assert trace["recall"] == []
    assert trace["cases"]["approved_scoped"] == 0


@pytest.mark.parametrize("intent", ["out_of_scope", "logistics", "returns_refund"])
def test_case_intent_accepts_existing_primary_or_secondary_enum(
    tmp_path, monkeypatch, intent
):
    path = _write_cases(
        tmp_path / "cases.json",
        [_case(id="intent-ok", intent=intent, text="hello there")],
    )
    _configure(monkeypatch, path)

    result, trace = router.route_email("hello", None, None, SCOPE)

    assert result is None
    assert trace["cases"] == {"status": "loaded", "approved_scoped": 1}
    assert trace["recall"] == [
        {"id": "intent-ok", "score": 0.5, "intent": intent}
    ]


def test_duplicate_exact_phrase_with_conflicting_intent_falls_back(tmp_path, monkeypatch):
    path = _write_cases(
        tmp_path / "cases.json",
        [
            _case(id="thanks", intent="out_of_scope"),
            _case(id="logistics-thanks", intent="logistics"),
        ],
    )
    _configure(monkeypatch, path)

    result, trace = router.route_email("Thank you!", None, None, SCOPE)

    assert result is None
    assert trace["exact"]["reason"] == "out_of_scope_conflict"


def test_recall_returns_top2_ids_scores_intents_without_raw_text_or_other_scope(tmp_path, monkeypatch):
    path = _write_cases(
        tmp_path / "cases.json",
        [
            _case(id="a1", intent="returns_refund", text="Where is my refund for this order"),
            _case(id="a2", intent="returns_refund", text="I want a refund for my order"),
            _case(id="a3", intent="logistics", text="my parcel is late"),
            _case(id="a4", intent="complaint_experience", text="support was rude"),
            _case(id="other-scope", scope=OTHER_SCOPE, intent="returns_refund", text="Where is my refund for this order"),
            _case(id="unapproved", approved=False, intent="returns_refund", text="Where is my refund for this order"),
            _case(id="space-scope", scope="12:34 ", intent="returns_refund", text="Where is my refund for this order"),
        ],
    )
    _configure(monkeypatch, path)

    result, trace = router.route_email(
        "Where is my refund for my order", None, None, SCOPE
    )

    assert result is None
    recall = trace["recall"]
    assert len(recall) == 2
    assert [item["id"] for item in recall] == ["a1", "a2"]
    assert all(set(item) == {"id", "score", "intent"} for item in recall)
    assert recall[0]["score"] >= recall[1]["score"]
    assert recall[0]["score"] > 0
    assert recall[0]["intent"] == "returns_refund"
    dumped = json.dumps(trace)
    for forbidden in (
        "Where is my refund",
        "I want a refund",
        "support was rude",
        "other-scope",
        "unapproved",
        "space-scope",
        OTHER_SCOPE,
        "12:34 ",
    ):
        assert forbidden not in dumped


@pytest.mark.parametrize(
    "document",
    [
        [_case()],
        {"cases": [_case()]},
        {"version": 2, "cases": [_case()]},
        {"version": True, "cases": [_case()]},
        {"version": "1", "cases": [_case()]},
        {"version": 1, "items": [_case()]},
        {"version": 1, "cases": [_case()], "examples": []},
        {"version": 1, "cases": "not-a-list"},
    ],
)
def test_only_formal_document_contract_is_accepted(tmp_path, monkeypatch, document):
    path = tmp_path / "cases.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    _configure(monkeypatch, path)

    result, trace = router.route_email("Thank you!", None, None, SCOPE)

    assert result is None
    assert trace["cases"]["status"] == "invalid"
    assert trace["cases"]["approved_scoped"] == 0
    assert trace["recall"] == []


def test_oversized_case_file_is_rejected_fail_safe(tmp_path, monkeypatch):
    path = tmp_path / "large.json"
    path.write_bytes(b"{" + b" " * router.MAX_CASES_FILE_BYTES + b"}")
    _configure(monkeypatch, path)

    result, trace = router.route_email("Thank you!", None, None, SCOPE)

    assert result is None
    assert trace["recall"] == []
    assert trace["cases"]["status"] == "too_large"
    assert json.loads(json.dumps(trace)) == trace


def test_missing_malformed_and_non_file_paths_fail_safe(tmp_path, monkeypatch):
    missing = tmp_path / "missing.json"
    _configure(monkeypatch, missing)
    result, trace = router.route_email("Thank you!", None, None, SCOPE)
    assert result is None
    assert trace["cases"]["status"] == "missing"
    assert trace["recall"] == []

    malformed = tmp_path / "bad.json"
    malformed.write_text("{not json", encoding="utf-8")
    _configure(monkeypatch, malformed)
    result, trace = router.route_email("Thank you!", None, None, SCOPE)
    assert result is None
    assert trace["cases"]["status"] == "invalid"
    assert trace["recall"] == []

    bad_schema = tmp_path / "bad_schema.json"
    bad_schema.write_text(
        json.dumps({"version": 1, "cases": "not-a-list"}), encoding="utf-8"
    )
    _configure(monkeypatch, bad_schema)
    result, trace = router.route_email("Thank you!", None, None, SCOPE)
    assert result is None
    assert trace["cases"]["status"] == "invalid"

    directory = tmp_path / "cases-dir"
    directory.mkdir()
    _configure(monkeypatch, directory)
    result, trace = router.route_email("Thank you!", None, None, SCOPE)
    assert result is None
    assert trace["cases"]["status"] == "invalid"


def test_cache_uses_mtime_and_refreshes_after_change(tmp_path, monkeypatch):
    path = tmp_path / "cases.json"
    _write_cases(path, [_case(id="old")])
    _configure(monkeypatch, path)

    result, trace = router.route_email("Thank you!", None, None, SCOPE)
    assert result is not None
    assert trace["exact"]["case_id"] == "old"

    original = path.stat()
    _write_cases(
        path,
        [_case(id="new", text="Thank you! refund", intent="returns_refund")],
    )
    os.utime(path, ns=(original.st_atime_ns, original.st_mtime_ns))
    cached_result, cached_trace = router.route_email("Thank you!", None, None, SCOPE)
    assert cached_result is not None
    assert cached_trace["exact"]["case_id"] == "old"

    os.utime(path, ns=(original.st_atime_ns, original.st_mtime_ns + 1_000_000_000))
    fresh_result, fresh_trace = router.route_email("Thank you!", None, None, SCOPE)
    assert fresh_result is None
    assert fresh_trace["decision"] == "llm"
    assert any(item["id"] == "new" for item in fresh_trace["recall"])


def test_route_email_never_raises_on_bad_inputs(tmp_path, monkeypatch):
    path = _write_cases(tmp_path / "cases.json", [_case()])
    _configure(monkeypatch, path)

    for args in (
        (None, None, None, SCOPE),
        ("Thank you!", 123, None, SCOPE),
        ("Thank you!", None, None, None),
        (123, [], {}, {}),
    ):
        result, trace = router.route_email(*args)
        assert result is None
        json.dumps(trace)
