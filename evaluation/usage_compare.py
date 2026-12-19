"""Paired, offline cost diagnostics. Never release a model or publish a policy."""

import json
import sys
from pathlib import Path

STATUSES = ("ok", "timeout", "error")
USAGE_FIELDS = ("reported_llm_calls", "attempts_without_trace", "reported_embedding_calls",
                "unpriced_llm_calls", "embedding_tokens", "estimated_cost_usd_nanos")
TOKEN_FIELDS = ("total_input_tokens", "output_tokens")


def _num(value, name):
    if value is not None and (type(value) is not int or value < 0):
        raise ValueError(f"{name} must be a non-negative integer or null")
    return value


def _trace_usage(trace):
    if not isinstance(trace, dict):
        return None
    llm_calls = trace.get("llm_calls")
    embedding_calls = trace.get("embedding_calls")
    if not isinstance(llm_calls, list) or not isinstance(embedding_calls, list):
        return None
    if not all(isinstance(call, dict) for call in llm_calls + embedding_calls):
        return None
    if not llm_calls and trace.get("route") != "approved_exact":
        return None
    if trace.get("route") == "approved_exact" and (llm_calls or embedding_calls):
        return None

    def total(calls, field):
        values = [_num(call.get(field), field) for call in calls]
        return None if None in values else sum(values)

    costs = [_num(call.get("estimated_cost_usd_nanos"), "estimated_cost_usd_nanos") for call in llm_calls]
    unpriced = costs.count(None)
    return {
        "reported_llm_calls": len(llm_calls),
        "reported_embedding_calls": len(embedding_calls),
        "attempts_without_trace": 0,
        "llm_tokens": {
            "total_input_tokens": total(llm_calls, "total_input_tokens"),
            "output_tokens": total(llm_calls, "output_tokens"),
        },
        "embedding_tokens": total(embedding_calls, "tokens"),
        "estimated_cost_usd_nanos": None if unpriced else sum(costs),
        "unpriced_llm_calls": unpriced,
    }


def _rows(doc, label):
    if not isinstance(doc, dict) or not isinstance(doc.get("rows"), list):
        raise ValueError(f"{label} must contain a rows list")
    rows = {}
    for row in doc["rows"]:
        if not isinstance(row, dict):
            raise ValueError("row must be an object")
        rid = row.get("id")
        if not isinstance(rid, str) or not rid or rid in rows:
            raise ValueError(f"duplicate or invalid id in {label}")
        if not isinstance(row.get("input"), str) or not row["input"] or row.get("status") not in STATUSES:
            raise ValueError("invalid input or status")
        usage = row["usage"] if "usage" in row else _trace_usage(row.get("trace"))
        if usage is None:
            parsed, complete = None, False
        elif not isinstance(usage, dict):
            raise ValueError("usage must be an object or null")
        else:
            parsed = {key: _num(usage.get(key), key) for key in USAGE_FIELDS}
            tokens = usage.get("llm_tokens")
            if tokens is not None and not isinstance(tokens, dict):
                raise ValueError("llm_tokens must be an object or null")
            parsed["llm_tokens"] = None if tokens is None else {key: _num(tokens.get(key), key) for key in TOKEN_FIELDS}
            complete = (all(parsed[key] is not None for key in USAGE_FIELDS) and parsed["llm_tokens"] is not None
                        and all(parsed["llm_tokens"][key] is not None for key in TOKEN_FIELDS))
        rows[rid] = {"input": row["input"], "status": row["status"], "usage": parsed, "complete": complete}
    return rows


def _side(rows):
    complete = sum(row["complete"] for row in rows)
    unpriced = sum(row["usage"]["unpriced_llm_calls"] for row in rows if row["usage"] and row["usage"]["unpriced_llm_calls"] is not None)
    no_trace = sum(row["usage"]["attempts_without_trace"] for row in rows if row["usage"] and row["usage"]["attempts_without_trace"] is not None)
    cost = sum(row["usage"]["estimated_cost_usd_nanos"] for row in rows) if rows and complete == len(rows) and not unpriced and not no_trace else None
    status = {name: sum(row["status"] == name for row in rows) for name in STATUSES}
    return {"complete": complete, "unknown": len(rows) - complete, "unpriced": unpriced, "no_trace": no_trace, "cost": cost, "status": status}


def _tokens(pairs):
    done = [(base, cand) for base, cand in pairs if base["complete"] and cand["complete"]]
    if not done:
        return 0, None, None, None, {"baseline": None, "candidate": None, "delta": None}
    base = {"input": sum(row["usage"]["llm_tokens"]["total_input_tokens"] for row, _ in done),
            "output": sum(row["usage"]["llm_tokens"]["output_tokens"] for row, _ in done)}
    cand = {"input": sum(row["usage"]["llm_tokens"]["total_input_tokens"] for _, row in done),
            "output": sum(row["usage"]["llm_tokens"]["output_tokens"] for _, row in done)}
    for item in (base, cand):
        item["total"] = item["input"] + item["output"]
    delta = {key: cand[key] - base[key] for key in ("input", "output", "total")}
    emb_base = sum(row["usage"]["embedding_tokens"] for row, _ in done)
    emb_cand = sum(row["usage"]["embedding_tokens"] for _, row in done)
    return len(done), base, cand, delta, {"baseline": emb_base, "candidate": emb_cand, "delta": emb_cand - emb_base}


def _summarize(baseline, candidate, report):
    if not isinstance(report, dict) or report.get("decision") not in ("hold", "supervisor_review"):
        raise ValueError("report.decision must be hold or supervisor_review")
    base, cand = _rows(baseline, "baseline"), _rows(candidate, "candidate")
    if set(base) != set(cand):
        raise ValueError("row sets differ")
    for rid in base:
        if base[rid]["input"] != cand[rid]["input"]:
            raise ValueError("input mismatch")
    pairs = [(base[rid], cand[rid]) for rid in base]
    bside, cside = _side([b for b, _ in pairs]), _side([c for _, c in pairs])
    complete_pairs, btok, ctok, dtok, emb = _tokens(pairs)
    runs = report.get("runs")
    bound = (
        isinstance(runs, dict)
        and report.get("reviewed") == len(pairs)
        and all(isinstance(run.get("run"), dict) and run["run"] == runs.get(name)
                for name, run in (("baseline", baseline), ("candidate", candidate)))
        and all(report.get(field) and report[field] == run["run"].get(field)
                for field in ("batch", "seal") for run in (baseline, candidate))
    )
    review_ok = bound and report["decision"] == "supervisor_review" and not report.get("blocks")
    coverage_ok = bool(pairs) and complete_pairs == len(pairs)
    cost_available = bside["cost"] is not None and cside["cost"] is not None
    cost_reduced = cost_available and cside["cost"] < bside["cost"]
    errors_ok = all(cside["status"][key] <= bside["status"][key] for key in ("error", "timeout"))
    recommended = review_ok and coverage_ok and cost_reduced and errors_ok
    recommendation = "supervisor_review" if recommended else "hold"
    gates = {"review": review_ok, "coverage": coverage_ok, "cost_reduced": cost_reduced, "errors": errors_ok}
    partial = complete_pairs != len(pairs)
    return {
        "diagnostic_only": True, "auto_publish": False, "decision": recommendation,
        "quality_report_matched": bool(bound),
        "quality_blocks": report.get("blocks", []),
        "cost_scope": "estimated_llm_only",
        "review_decision": report["decision"], "recommendation": recommendation, "recommended": recommended,
        "reasons": [name for name, ok in gates.items() if not ok],
        "coverage": {"rows": len(pairs), "complete": complete_pairs, "unknown": len(pairs) - complete_pairs,
                     "baseline_unknown": bside["unknown"], "candidate_unknown": cside["unknown"]},
        "status": {"baseline": bside["status"], "candidate": cside["status"],
                   "error_delta": cside["status"]["error"] - bside["status"]["error"]},
        "llm_tokens": {"baseline": btok, "candidate": ctok, "delta": dtok, "partial": partial},
        "embedding_tokens": {**emb, "partial": partial},
        "cost": {"baseline_usd_nanos": bside["cost"], "candidate_usd_nanos": cside["cost"],
                 "delta_usd_nanos": None if not cost_available else cside["cost"] - bside["cost"],
                 "reduced": cost_reduced, "available": cost_available,
                 "unpriced_llm_calls": {"baseline": bside["unpriced"], "candidate": cside["unpriced"]},
                 "attempts_without_trace": {"baseline": bside["no_trace"], "candidate": cside["no_trace"]}},
    }


def compare(batch, sealed, baseline, candidate):
    """Score these exact outcomes using the frozen R3 rules before pricing them."""
    from evaluation import r3

    report = r3.compare(batch, sealed, baseline, candidate)
    return _summarize(baseline, candidate, report)


def main(argv=None):
    args = sys.argv[1:] if argv is None else list(argv)
    if len(args) != 4:
        raise SystemExit("usage: python -m evaluation.usage_compare batch.json sealed.json baseline.json candidate.json")
    from evaluation.r3 import read

    docs = [read(Path(path)) for path in args]
    json.dump(compare(*docs), sys.stdout, ensure_ascii=False, sort_keys=True)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
