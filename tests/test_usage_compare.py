import pytest
from evaluation.usage_compare import _summarize, _trace_usage

BASE = {"reported_llm_calls": 1, "attempts_without_trace": 0, "reported_embedding_calls": 1,
        "unpriced_llm_calls": 0, "llm_tokens": {"total_input_tokens": 10, "output_tokens": 5},
        "embedding_tokens": 3, "estimated_cost_usd_nanos": 100}


def u(**kw):
    return {**BASE, **kw}


def r(i="A", s="ok", inp="摘要", usage="default"):
    usage = u() if usage == "default" else usage
    return {"id": i, "input": inp, "status": s, **({"usage": usage} if usage is not None else {})}
RUN = {"batch": "fixed", "seal": "reviewed"}
REPORT = {"decision": "supervisor_review", "runs": {"baseline": RUN, "candidate": RUN},
          "reviewed": 1, **RUN}


def d(*rows):
    return {"rows": list(rows), "run": RUN}


def test_gates_and_independence():
    c = d(r(usage=u(llm_tokens={"total_input_tokens": 4, "output_tokens": 2}, embedding_tokens=7,
                       estimated_cost_usd_nanos=50)))
    x = _summarize(d(r()), c, REPORT)
    assert (x["recommendation"], x["auto_publish"], x["diagnostic_only"]) == ("supervisor_review", False, True)
    assert x["llm_tokens"]["baseline"] == {"input": 10, "output": 5, "total": 15}
    assert x["llm_tokens"]["delta"] == {"input": -6, "output": -3, "total": -9}
    assert x["embedding_tokens"]["delta"] == 4 and x["cost"]["reduced"] is True
    assert x["coverage"] == {"rows": 1, "complete": 1, "unknown": 0, "baseline_unknown": 0, "candidate_unknown": 0}
    assert _summarize(d(r()), c, {"decision": "hold"})["recommendation"] == "hold"


def test_unknown_and_gaps_block():
    m = _summarize(d(r()), d(r(usage=None)), REPORT)
    assert m["coverage"]["unknown"] == 1 and m["llm_tokens"]["candidate"] is None
    assert m["cost"]["candidate_usd_nanos"] is None and m["recommendation"] == "hold"
    n = u(estimated_cost_usd_nanos=None)
    assert _summarize(d(r(usage=n)), d(r(usage=n)), REPORT)["coverage"]["unknown"] == 1
    g = _summarize(d(r()), d(r(usage=u(unpriced_llm_calls=1, attempts_without_trace=1, estimated_cost_usd_nanos=0))),
                REPORT)
    assert g["coverage"]["complete"] == 1 and g["cost"]["candidate_usd_nanos"] is None
    assert g["cost"]["unpriced_llm_calls"]["candidate"] == 1 and g["cost"]["attempts_without_trace"]["candidate"] == 1
    assert g["recommendation"] == "hold"


def test_errors_block_and_statuses_kept():
    b = d(r("A", "ok"), r("B", "timeout"))
    c = d(r("A", "error", usage=u(estimated_cost_usd_nanos=50)), r("B", "timeout"))
    x = _summarize(b, c, REPORT)
    assert x["status"]["baseline"] == {"ok": 1, "timeout": 1, "error": 0}
    assert x["status"]["candidate"] == {"ok": 0, "timeout": 1, "error": 1}
    assert x["status"]["error_delta"] == 1 and x["recommendation"] == "hold"


def test_rejects_alignment_and_numbers():
    for bad in (d(r(), r()), d(r("A"), r("B"))):
        with pytest.raises(ValueError):
            _summarize(bad, d(r()), {"decision": "hold"})
    with pytest.raises(ValueError):
        _summarize(d(r(inp="one")), d(r(inp="two")), {"decision": "hold"})
    for usage in (u(estimated_cost_usd_nanos=-1), u(reported_llm_calls=True),
                  u(llm_tokens={"total_input_tokens": True, "output_tokens": 0}),
                  u(llm_tokens={"total_input_tokens": 0, "output_tokens": -1})):
        with pytest.raises(ValueError):
            _summarize(d(r(usage=usage)), d(r()), {"decision": "hold"})


def test_attempt_ledger_distinguishes_exact_routes_from_missing_calls():
    trace = {"route": "llm", "llm_calls": [], "embedding_calls": []}
    assert _trace_usage(trace) is None
    assert _trace_usage(dict(trace, route="approved_exact"))["estimated_cost_usd_nanos"] == 0
    trace["llm_calls"] = [{"output_tokens": 2, "total_input_tokens": 13, "estimated_cost_usd_nanos": 6},
                          {"output_tokens": 3, "total_input_tokens": 7}]
    assert _trace_usage(dict(trace, route="approved_exact")) is None
    trace["embedding_calls"] = [{"tokens": 29}]
    usage = _trace_usage(trace)
    assert usage["estimated_cost_usd_nanos"] is None and usage["unpriced_llm_calls"] == 1
    assert usage["embedding_tokens"] == 29
    assert usage["llm_tokens"] == {"total_input_tokens": 20, "output_tokens": 5}


def test_mismatched_batch_or_more_timeouts_cannot_earn_a_cost_recommendation():
    cheaper = u(estimated_cost_usd_nanos=1)
    assert not _summarize(d(r()), d(r(usage=cheaper)), dict(REPORT, seal="changed"))["recommended"]
    assert not _summarize(d(r()), d(r(s="timeout", usage=cheaper)), REPORT)["recommended"]
    assert not _summarize(d(r()), d(r(usage=cheaper)), {"decision": "supervisor_review"})["recommended"]
