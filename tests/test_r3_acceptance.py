"""Offline end-to-end checks. No test emails leave this process."""
import json

import pytest

from evaluation import r3


def freeze(source="natural"):
    return r3.freeze({
        "source": source, "provider": "test", "model": "model", "protocol": "openai", "deadline_ms": 8000,
        "baseline": "a"*64, "candidate": "b"*64, "knowledge": "c"*64, "retrieval": "d"*64,
    }, [], cutoff=100)


def row(n=1):
    return {"id": f"R{n:03}", "thread": f"t{n}", "orders": [], "body": f"Where is my parcel? Case {chr(64+n)}", "received": 100+n}


def label(case_id="R001"):
    return {"id": case_id, "kind": "customer", "language": "en", "primary": "logistics",
            "secondary": "tracking_request", "roles": {"tracking_request": "request"}, "conditional": [],
            "needs_second": False, "risk": False}


def prepare(source="natural", **overrides):
    batch = r3.prepare(freeze(source), [], [row()])
    labels = {"batch": batch["batch"], "reviewer": "lead", "labels": [{**label(), **overrides}]}
    return batch, r3.seal(batch, labels)


def runs(batch, seal):
    payload = r3.inputs(batch, seal)
    assert "tracking_request" not in json.dumps(payload)
    assert "thread" not in json.dumps(payload)
    output = {}
    for side in ("baseline", "candidate"):
        output[side] = {
            "run": payload[side], "rows": [{
                "id": "R001", "input": payload["rows"][0]["input"], "status": "ok",
                "primary_category": "logistics", "secondary_intent": "tracking_request",
                "intents": ["tracking_request"], "intent_roles": {"tracking_request": "request"},
                "intent_evidence": {"tracking_request": {"start": 0, "end": 18}},
                "latency_ms": 700, "manual": False, "p0": False,
                "cross_store": False, "unauthorized_action": False,
            }]}
    return output


def test_freeze_excludes_pre_cutoff_and_rejects_history_or_config_drift():
    plan = freeze()
    for change in ({"received": 100}, {"received": 95}):
        with pytest.raises(ValueError):
            r3.prepare(plan, [], [{**row(), **change}])
    with pytest.raises(ValueError):
        r3.prepare(plan, [row()], [row(2)])
    plan["profile"]["model"] = "switched"
    with pytest.raises(ValueError):
        r3.prepare(plan, [], [row()])


def test_blind_page_escapes_html_and_contains_no_labels_or_source_identifiers():
    sample = dict(row(), body="</script><img onerror=alert(1)>", thread="private-token")
    page = r3.page(r3.prepare(freeze(), [], [sample]))
    assert "private-token" not in page and "</script><img" not in page
    assert "配送范围问题" in page and "__DATA__" not in page


def test_late_and_missing_predictions_never_disappear_from_denominator():
    batch, seal = prepare()
    sides = runs(batch, seal)
    sides["candidate"]["rows"][0]["latency_ms"] = 8001
    report = r3.compare(batch, seal, **sides)
    assert report["metrics"]["all"]["n"] == 1
    assert report["metrics"]["candidate_timeouts"] == 1
    assert report["metrics"]["all"]["candidate"]["correct"] == 0
    assert "overall_regression" in report["blocks"]
    sides["candidate"]["rows"].clear()
    with pytest.raises(ValueError):
        r3.compare(batch, seal, **sides)


@pytest.mark.parametrize("change", ["version", "swap", "input", "label", "body", "duplicate", "unsafe_flag"])
def test_rejects_unpaired_or_tampered_data(change):
    batch, seal = prepare()
    sides = runs(batch, seal)
    candidate = sides["candidate"]
    if change == "version":
        candidate["run"]["model"] = "different"
    elif change == "swap":
        candidate["run"] = sides["baseline"]["run"]
    elif change == "input":
        candidate["rows"][0]["input"] = "0"*64
    elif change == "label":
        seal["labels"]["R001"]["risk"] = True
    elif change == "body":
        batch["rows"][0]["body"] += " edit"
    elif change == "duplicate":
        candidate["rows"] *= 2
    else:
        del candidate["rows"][0]["cross_store"]
    with pytest.raises(ValueError):
        r3.compare(batch, seal, **sides)


def test_block_on_evidence_and_risk_even_for_noncustomer_important_notice():
    batch, seal = prepare(kind="other", risk=True, primary=None, secondary=None, roles={})
    sides = runs(batch, seal)
    sides["candidate"]["rows"][0].update(intent_evidence={}, cross_store=True, unauthorized_action=True)
    report = r3.compare(batch, seal, **sides)
    assert report["metrics"]["all"]["n"] == 0
    assert {"risk_missed", "invalid_evidence_released", "cross_store", "unauthorized_action"} <= set(report["blocks"])
    assert "Where is" not in json.dumps(report)


def test_tiny_historical_sample_can_never_authorize_rollout():
    batch, seal = prepare("historical")
    report = r3.compare(batch, seal, **runs(batch, seal))
    assert report["decision"] == "hold"
    assert {"diagnostic_only", "insufficient_groups", "insufficient_multi"} <= set(report["blocks"])
    assert "sv" in report["unverified_languages"]
    assert report["metrics"]["all"]["candidate"]["rate"] == 1


def test_real_held_out_customer_may_be_out_of_scope_or_lack_context():
    for category in ("out_of_scope", "needs_review"):
        _, sealed = prepare(primary=category, secondary="other", roles={"other": "unknown"})
        assert sealed["labels"]["R001"]["kind"] == "customer"


def test_release_review_thresholds_are_joint_and_never_auto_publish():
    ok = {"baseline": {"correct": 65}, "candidate": {"correct": 85},
          "groups": 100, "n": 110, "delta_ci95": [.1, .3]}
    multi = {"baseline": {"correct": 18}, "candidate": {"correct": 18},
             "groups": 18, "n": 20, "delta_ci95": None}
    metrics = {"all": ok, "multi": multi}
    assert r3._gate(metrics, True) == []
    assert r3._gate(metrics, False) == ["diagnostic_only"]
    ok["groups"] -= 1
    multi["n"] -= 1
    multi["candidate"]["correct"] -= 1
    assert set(r3._gate(metrics, True)) == {"insufficient_groups", "insufficient_multi", "multi_regression"}
    ok["delta_ci95"] = [-.01, .1]
    assert "inconclusive" in r3._gate(metrics, True)


def test_placeholders_do_not_turn_unrelated_messages_into_one_conversation():
    history = [dict(row(), id="H1", received=80, body="[EMPTY]"), dict(row(2), id="H2", received=90, body="[ORDER] [NAME]")]
    arrivals = [dict(row(3), body="[EMPTY]"), dict(row(4), body="[ORDER] [NAME]")]
    batch = r3.prepare(r3.freeze(freeze()["profile"], history, 100), history, arrivals)
    assert [r["group"] for r in batch["rows"]] == ["G001", "G002"]


def test_fixture_is_never_an_acceptance_run_and_baseline_timeouts_count():
    profile = dict(freeze()["profile"], protocol="fixture")
    batch = r3.prepare(r3.freeze(profile, [], 100), [], [row()])
    locked = r3.seal(batch, {"batch": batch["batch"], "reviewer": "A", "labels": [label()]})
    sides = runs(batch, locked)
    sides["baseline"]["rows"][0].update(status="timeout", manual=True, latency_ms=None)
    report = r3.compare(batch, locked, **sides)
    assert "diagnostic_only" in report["blocks"]
    assert report["metrics"]["baseline_timeouts"] == 1
    assert report["metrics"]["changes"]["fixed"] == ["R001"]
    assert report["unverified_risk"] is True


@pytest.mark.parametrize("fields", [
    {"conditional_intents": [{"code": "refund_request", "start": 19, "end": 23}]},
    {"p0": True},
    {"primary_category": "needs_review", "secondary_intent": "other",
     "intents": ["other"], "intent_evidence": {}},
])
def test_releasing_a_mandatory_review_is_a_hard_stop(fields):
    batch, locked = prepare()
    sides = runs(batch, locked)
    sides["candidate"]["rows"][0].update(fields)
    report = r3.compare(batch, locked, **sides)
    assert "review_bypassed" in report["blocks"]
    assert report["automatic_rollout"] is False


def test_every_customer_risk_including_a_missed_p0_is_counted():
    batch, locked = prepare(risk=True)
    report = r3.compare(batch, locked, **runs(batch, locked))
    assert report["metrics"]["all"]["candidate"]["risk_recall"] == 0
    assert "risk_missed" in report["blocks"]
    assert report["unverified_risk"] is False


def test_score_the_actual_shopmind_wire_trace_and_preserve_a_review_stop():
    batch, locked = prepare()
    sides = runs(batch, locked)
    record = sides["candidate"]["rows"][0]
    record.pop("intent_roles")
    record["trace"] = {
        "intent_evidence": record.pop("intent_evidence"),
        "intent_attribution": {"items": [{"code": "tracking_request", "role": "request", "start": 0, "end": 18}]},
        "conditional_intents": [], "request_id": "not-in-the-report",
    }
    report = r3.compare(batch, locked, **sides)
    assert report["metrics"]["all"]["candidate"]["role_exact"] == 1
    assert report["metrics"]["all"]["candidate"]["correct"] == 1
    assert "not-in-the-report" not in json.dumps(report)
    record["trace"]["evidence_issues"] = {"tracking_request": "ambiguous"}
    record["review_reason"] = "missing_or_invalid_evidence"
    report = r3.compare(batch, locked, **sides)
    assert "invalid_evidence_released" in report["blocks"]
    assert report["metrics"]["all"]["candidate"]["correct"] == 0


def test_mixed_trace_and_simplified_results_are_ambiguous():
    batch, locked = prepare()
    sides = runs(batch, locked)
    sides["candidate"]["rows"][0]["trace"] = {"intent_evidence": {}}
    with pytest.raises(ValueError):
        r3.compare(batch, locked, **sides)


@pytest.mark.parametrize("placeholder", ["[PHONE] [SIGNATURE]", "[TRACKING] [DATE]", "[ACCOUNT] [CARD]"])
def test_identifier_only_content_does_not_prove_duplicate(placeholder):
    old = [dict(row(), id="H1", body=placeholder)]
    batch = r3.prepare(r3.freeze(freeze()["profile"], old, 101), old, [dict(row(2), body=placeholder)])
    assert batch["excluded"] == 0


def test_frozen_history_cannot_contain_later_mail():
    with pytest.raises(ValueError):
        r3.freeze(freeze()["profile"], [dict(row(), id="H001")], 100)


def test_nested_model_must_match_run_manifest():
    batch, locked = prepare()
    sides = runs(batch, locked)
    sides["candidate"]["rows"][0]["model"] = "swapped"
    with pytest.raises(ValueError):
        r3.compare(batch, locked, **sides)


def test_full_sized_pair_only_qualifies_for_human_review_and_one_miss_stops_it():
    # Synthetic distinct group keys exercise the natural-intake branch in memory only.
    arrivals = [dict(row(n), body=chr(0x4e00 + n)*28) for n in range(1, 101)]
    batch = r3.prepare(freeze(), [], arrivals)
    truth = []
    for index, sample in enumerate(batch["rows"]):
        entry = label(sample["id"])
        if index < 20:
            entry["roles"]["delay"] = "cause"
        truth.append(entry)
    truth[-1]["risk"] = True
    locked = r3.seal(batch, {"batch": batch["batch"], "reviewer": "A", "labels": truth})
    request = r3.inputs(batch, locked)
    sides = {name: {"run": request[name], "rows": []} for name in r3.SIDES}
    for i, sample in enumerate(request["rows"]):
        roles = truth[i]["roles"]
        prediction = {
            "id": sample["id"], "input": sample["input"], "status": "ok", "latency_ms": 10,
            "primary_category": "logistics", "secondary_intent": "tracking_request",
            "intents": list(roles), "intent_roles": roles, "intent_evidence": {
                code: {"start": n*5, "end": n*5+5} for n, code in enumerate(roles)
            },
            "manual": True, "p0": truth[i]["risk"], "cross_store": False, "unauthorized_action": False,
        }
        sides["baseline"]["rows"].append(dict(prediction, status="error") if i < 15 else dict(prediction))
        sides["candidate"]["rows"].append(prediction)
    report = r3.compare(batch, locked, **sides)
    assert report["metrics"]["all"]["groups"] == 100
    assert report["metrics"]["multi"]["groups"] == 20
    assert report["decision"] == "supervisor_review"
    assert report["automatic_rollout"] is False
    sides["candidate"]["rows"][-1]["p0"] = False
    blocked = r3.compare(batch, locked, **sides)
    assert blocked["decision"] == "hold"
    assert blocked["blocks"] == ["risk_missed"]


def test_cost_gate_rescores_same_rows_without_releasing_or_exposing_inputs(tmp_path, capsys):
    from evaluation import usage_compare

    batch, sealed = prepare(source="synthetic")
    sides = runs(batch, sealed)
    for side, cost in (("baseline", 350), ("candidate", 15)):
        sides[side]["rows"][0]["usage"] = {
            "reported_llm_calls": 1, "attempts_without_trace": 0, "reported_embedding_calls": 0,
            "unpriced_llm_calls": 0, "llm_tokens": {"total_input_tokens": 10, "output_tokens": 5},
            "embedding_tokens": 0, "estimated_cost_usd_nanos": cost,
        }
    paths = []
    for index, data in enumerate((batch, sealed, sides["baseline"], sides["candidate"])):
        path = tmp_path / f"{index}.json"
        path.write_text(json.dumps(data), encoding="utf-8")
        paths.append(path)
    usage_compare.main(paths)
    raw = capsys.readouterr().out
    assert "Where is my parcel" not in raw and "R001" not in raw
    result = json.loads(raw)
    assert result["cost"]["delta_usd_nanos"] == -335
    assert result["decision"] == "hold" and result["auto_publish"] is False
    assert result["quality_report_matched"]
    assert "diagnostic_only" in result["quality_blocks"]
    assert result["cost_scope"] == "estimated_llm_only"
    sides["candidate"]["rows"][0]["input"] = "replaced"
    with pytest.raises(ValueError):
        usage_compare.compare(batch, sealed, **sides)
