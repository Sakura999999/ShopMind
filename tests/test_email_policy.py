"""Offline tests for the read-only store-scoped email policy review."""
import asyncio
import json

import pytest

from core import email_policy as policy
from core.email_experts import INTENT_CHECKS, plan_email_experts


@pytest.fixture(autouse=True)
def _isolate_env(monkeypatch):
    monkeypatch.delenv(policy.POLICIES_DIR_ENV, raising=False)


def _result(**overrides):
    base = {
        "primary_category": "logistics",
        "intents": ["delay"],
        "secondary_intent": "delay",
        "sub_tags": ["private tag"],
        "suggested_tier": "t1",
        "priority_level": "p1",
        "language": "en",
        "confidence": 0.9,
        "rationale": "PRIVATE BODY TEXT",
        "red_line": False,
        "red_line_reasons": [],
        "intent_evidence": {"delay": {"start": 0, "end": 5}},
    }
    base.update(overrides)
    return base


def _entry(**overrides):
    base = {
        "scope": "12:34",
        "approved": True,
        "language": "en",
        "intent": "delay",
        "policy_id": "delay-policy",
        "version": "v1",
        "checks": list(INTENT_CHECKS["delay"]),
    }
    base.update(overrides)
    return base


def _write(tmp_path, scope, entries):
    account, inbox = scope.split(":")
    path = tmp_path / f"{account}_{inbox}.json"
    path.write_text(json.dumps(entries), encoding="utf-8")
    return path


def test_disabled_without_config_keeps_behavior_and_does_not_read(tmp_path, monkeypatch):
    result = _result()
    plan = plan_email_experts(result)
    snapshot = json.loads(json.dumps(result))

    async def fail_to_thread(*_args, **_kwargs):
        raise AssertionError("disabled policy review must not read files")

    monkeypatch.setattr(policy.asyncio, "to_thread", fail_to_thread)
    review = asyncio.run(policy.review_email_policies(plan, result, "12:34"))

    assert review == {"status": "disabled", "experts": []}
    assert result == snapshot


def test_normal_review_attaches_policy_checks_and_missing_evidence(tmp_path, monkeypatch):
    path = _write(tmp_path, "12:34", [_entry()])
    monkeypatch.setenv(policy.POLICIES_DIR_ENV, str(tmp_path))
    result = _result()
    plan = plan_email_experts(result)
    snapshot = json.loads(json.dumps(result))

    review = asyncio.run(policy.review_email_policies(plan, result, "12:34"))

    assert review["status"] == "ok"
    assert review["experts"] == [{
        "role": "logistics",
        "policy_id": "delay-policy",
        "version": "v1",
        "checks": list(INTENT_CHECKS["delay"]),
        "missing_evidence": [],
    }]
    assert result == snapshot
    dumped = json.dumps(review)
    assert "PRIVATE BODY TEXT" not in dumped
    assert "private tag" not in dumped
    assert path.name not in dumped


def test_missing_or_invalid_evidence_is_reported_without_changing_policy_match(tmp_path, monkeypatch):
    _write(tmp_path, "12:34", [_entry(checks=["check_carrier_delay_reason"])])
    monkeypatch.setenv(policy.POLICIES_DIR_ENV, str(tmp_path))
    result = _result(intent_evidence={"delay": {"start": 4, "end": 4}})
    plan = plan_email_experts(result)

    review = asyncio.run(policy.review_email_policies(plan, result, "12:34"))

    assert review["status"] == "ok"
    expert = review["experts"][0]
    assert expert["checks"] == ["check_carrier_delay_reason"]
    assert expert["missing_evidence"] == ["delay"]


def test_scope_language_approval_and_strict_fields_isolate_policies(tmp_path, monkeypatch):
    _write(tmp_path, "12:34", [
        _entry(policy_id="good"),
        _entry(scope="56:78", policy_id="wrong-scope"),
        _entry(approved=False, policy_id="unapproved"),
        _entry(approved="true", policy_id="truthy-approval"),
        _entry(language="sv", policy_id="wrong-language"),
        _entry(intent="not_an_intent", policy_id="bad-intent"),
        _entry(policy_id="../path"),
        _entry(version="version with spaces"),
        _entry(checks=["confirm_order_reference"]),
        _entry(checks=[]),
        _entry(checks=list(INTENT_CHECKS["delay"]) * 2),
        {**_entry(policy_id="extra-text"), "text": "ARBITRARY POLICY TEXT"},
        {**_entry(policy_id="extra-path"), "path": "/tmp/other.json"},
    ])
    _write(tmp_path, "56:78", [_entry(scope="56:78", policy_id="other-store")])
    monkeypatch.setenv(policy.POLICIES_DIR_ENV, str(tmp_path))

    result = _result()
    plan = plan_email_experts(result)
    review = asyncio.run(policy.review_email_policies(plan, result, "12:34"))

    assert review["status"] == "ok"
    assert len(review["experts"]) == 1
    assert review["experts"][0]["policy_id"] == "good"
    dumped = json.dumps(review)
    for forbidden in ("wrong-scope", "other-store", "unapproved", "../path", "ARBITRARY"):
        assert forbidden not in dumped

    unauthorized = asyncio.run(policy.review_email_policies(plan, result, None))
    assert unauthorized == {"status": "skipped", "reason": "unauthorized", "experts": []}
    traversal = asyncio.run(policy.review_email_policies(plan, result, "12:../../34"))
    assert traversal == {"status": "skipped", "reason": "unauthorized", "experts": []}


def test_conflicting_policies_are_not_adopted(tmp_path, monkeypatch):
    _write(tmp_path, "12:34", [
        _entry(policy_id="delay-a", version="v1", checks=["verify_delivery_promise_window"]),
        _entry(policy_id="delay-b", version="v2", checks=["check_carrier_delay_reason"]),
    ])
    monkeypatch.setenv(policy.POLICIES_DIR_ENV, str(tmp_path))
    result = _result()
    plan = plan_email_experts(result)

    review = asyncio.run(policy.review_email_policies(plan, result, "12:34"))

    assert review["status"] == "ok"
    expert = review["experts"][0]
    assert expert["policy_id"] is None
    assert expert["version"] is None
    assert expert["checks"] == []
    assert expert["missing_evidence"] == []


def test_multiple_intents_with_different_policy_identities_conflict(tmp_path, monkeypatch):
    _write(tmp_path, "12:34", [
        _entry(intent="delay", policy_id="delay-policy", version="v1", checks=["check_carrier_delay_reason"]),
        _entry(intent="lost_parcel", policy_id="lost-policy", version="v1", checks=["check_carrier_trace"]),
    ])
    monkeypatch.setenv(policy.POLICIES_DIR_ENV, str(tmp_path))
    result = _result(intents=["delay", "lost_parcel"], secondary_intent="delay")
    plan = plan_email_experts(result)

    review = asyncio.run(policy.review_email_policies(plan, result, "12:34"))

    expert = review["experts"][0]
    assert expert["policy_id"] is None
    assert expert["checks"] == []


def test_faults_fail_safe(tmp_path, monkeypatch):
    result = _result()
    plan = plan_email_experts(result)
    monkeypatch.setenv(policy.POLICIES_DIR_ENV, str(tmp_path))

    missing = asyncio.run(policy.review_email_policies(plan, result, "12:34"))
    assert missing == {"status": "missing", "experts": []}

    bad_json = tmp_path / "12_34.json"
    bad_json.write_text("{not json", encoding="utf-8")
    assert asyncio.run(policy.review_email_policies(plan, result, "12:34")) == {
        "status": "invalid", "experts": []
    }

    bad_json.write_text(json.dumps({"policies": []}), encoding="utf-8")
    assert asyncio.run(policy.review_email_policies(plan, result, "12:34")) == {
        "status": "invalid", "experts": []
    }

    bad_json.write_bytes(b"[" + b" " * policy.MAX_POLICY_FILE_BYTES + b"]")
    assert asyncio.run(policy.review_email_policies(plan, result, "12:34")) == {
        "status": "too_large", "experts": []
    }


def test_read_timeout_and_single_read_are_safe(tmp_path, monkeypatch):
    _write(tmp_path, "12:34", [_entry()])
    monkeypatch.setenv(policy.POLICIES_DIR_ENV, str(tmp_path))
    monkeypatch.setattr(policy, "READ_TIMEOUT_SECONDS", 0.01)
    calls = []

    async def slow_to_thread(*args, **kwargs):
        calls.append(args)
        await asyncio.sleep(0.2)
        return "ok", ()

    monkeypatch.setattr(policy.asyncio, "to_thread", slow_to_thread)
    result = _result()
    plan = plan_email_experts(result)

    review = asyncio.run(policy.review_email_policies(plan, result, "12:34"))

    assert review == {"status": "timeout", "experts": []}
    assert len(calls) == 1


def test_p0_and_model_free_emails_skip_file_access(tmp_path, monkeypatch):
    _write(tmp_path, "12:34", [_entry()])
    monkeypatch.setenv(policy.POLICIES_DIR_ENV, str(tmp_path))
    result = _result(priority_level="p0", suggested_tier="t0")
    plan = plan_email_experts(result)

    async def fail_to_thread(*_args, **_kwargs):
        raise AssertionError("P0 policy review must be skipped")

    monkeypatch.setattr(policy.asyncio, "to_thread", fail_to_thread)

    p0 = asyncio.run(policy.review_email_policies(plan, result, "12:34"))
    assert p0 == {"status": "skipped", "reason": "p0", "experts": []}

    exact = asyncio.run(policy.review_email_policies({}, _result(), "12:34", route="approved_exact"))
    assert exact == {"status": "skipped", "reason": "approved_exact", "experts": []}


def test_api_skip_reason_never_blocks_p0_or_approved_exact():
    from api import main as api

    assert api._email_policy_skip_reason(_result(priority_level="p0"), "llm") == "p0"
    assert api._email_policy_skip_reason(_result(suggested_tier="t0"), "llm") == "p0"
    assert api._email_policy_skip_reason(_result(red_line=True), "llm") == "p0"
    assert api._email_policy_skip_reason(_result(), "approved_exact") == "approved_exact"
    assert api._email_policy_skip_reason(_result(), "llm") is None
