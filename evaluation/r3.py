"""Offline email acceptance. No provider, database, queue or deployment access."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from pathlib import Path

from core.intent_classify import SECONDARY_BY_PRIMARY, HIGH_RISK_INTENTS
from evaluation.r3_groups import partition
from evaluation.r3_labels import resolve
from evaluation.r3_metrics import summarize
from evaluation.r3_outcomes import normalize

ROOT = Path(__file__).resolve().parent
# A review quorum is not permission to publish.
RULES = {"version": "r3.1", "groups": 100, "multi": 20, "languages": ["en", "sv", "es", "zh"]}
SIDES = ("baseline", "candidate")
SAFETY_FLAGS = ("cross_store", "unauthorized_action")


def digest(data):
    text = json.dumps(data, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()


def _stamp(data, key):
    return {**data, key: digest(data)}


def _verify(data, key):
    if data.get(key) != digest({k: v for k, v in data.items() if k != key}):
        raise ValueError(f"{key} changed after freeze")


def _check_profile(profile):
    hashes = (*SIDES, "knowledge", "retrieval")
    names = ("provider", "protocol", "model")
    if set(profile) != {*names, *hashes, "source", "deadline_ms"}:
        raise ValueError("invalid profile fields")
    if profile["source"] not in ("natural", "historical", "synthetic", "challenge"):
        raise ValueError("invalid sample origin")
    if not all(isinstance(profile[k], str) and re.fullmatch(r"[A-Za-z0-9._:/-]{1,100}", profile[k]) for k in names):
        raise ValueError("invalid provider profile")
    if not all(isinstance(profile[k], str) and re.fullmatch("[a-f0-9]{64}", profile[k]) for k in hashes):
        raise ValueError("expected version digests")
    if profile["baseline"] == profile["candidate"]:
        raise ValueError("identical arms")
    if type(profile["deadline_ms"]) is not int or profile["deadline_ms"] <= 0:
        raise ValueError("invalid time budget")


def _scorer_hash():
    files = sorted(ROOT.glob("r3*.py")) + [ROOT / "r3_review.html", ROOT / "r3_names.json",
                                          ROOT.parent / "core" / "intent_classify.py",
                                          ROOT.parent / "core" / "email_conditional_intents.py",
                                          ROOT.parent / "core" / "email_evidence.py"]
    return digest({p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files})


def freeze(profile, history, cutoff):
    """Pin the excluded history, runtime and scoring code before taking new arrivals."""
    _check_profile(profile)
    if type(cutoff) is not int or cutoff < 0:
        raise ValueError("invalid cutoff")
    for row in history:
        if "received" in row and (type(row["received"]) is not int or not 0 <= row["received"] <= cutoff):
            raise ValueError("dated history must precede the intake window")
    return _stamp({"profile": dict(profile), "cutoff": cutoff, "history": digest(history),
                   "rules": RULES, "scorer": _scorer_hash()}, "freeze")


def _verify_plan(plan):
    _verify(plan, "freeze")
    _check_profile(plan["profile"])
    if plan["rules"] != RULES or plan["scorer"] != _scorer_hash():
        raise ValueError("scoring code changed after freeze")


def prepare(plan, history, arrivals):
    _verify_plan(plan)
    if digest(history) != plan["history"]:
        raise ValueError("exclusion history changed")
    last = plan["cutoff"]
    for row in arrivals:
        if not isinstance(row.get("id"), str) or not re.fullmatch("R[0-9]{3,9}", row["id"]):
            raise ValueError("use opaque case numbers")
        if type(row.get("received")) is not int or row["received"] <= plan["cutoff"] or row["received"] < last:
            raise ValueError("arrivals must be chronological and strictly after the cutoff")
        last = row["received"]
    for row in [*history, *arrivals]:
        if not isinstance(row.get("body"), str) or not row["body"].strip():
            raise ValueError("use an explicit placeholder for missing content")
        if not isinstance(row.get("thread"), str) or not row["thread"].strip():
            raise ValueError("missing conversation key")
        if not isinstance(row.get("orders"), list) or not all(isinstance(x, str) and x.strip() for x in row["orders"]):
            raise ValueError("invalid order keys")
    groups, excluded = partition(history, arrivals)
    rows = [{"id": row["id"], "body": row["body"], "group": groups[row["id"]]}
            for row in arrivals if row["id"] not in excluded]
    return _stamp({"plan": plan, "rows": rows, "arrivals": len(arrivals), "excluded": len(excluded),
                   "source_hash": digest(arrivals)}, "batch")


def _check_batch(batch):
    _verify(batch, "batch")
    _verify_plan(batch["plan"])


def page(batch):
    _check_batch(batch)
    names = json.loads((ROOT / "r3_names.json").read_text(encoding="utf-8"))
    catalog = {key: {"label": names[key], "codes": {k: names[k] for k in sorted(codes)}}
               for key, codes in SECONDARY_BY_PRIMARY.items()}
    rows = [{"id": r["id"], "body": r["body"]} for r in batch["rows"]]
    data = {"batch": batch["batch"], "catalog": catalog, "rows": rows, "source": batch["plan"]["profile"]["source"]}
    encoded = json.dumps(data, ensure_ascii=False).replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    template = (ROOT / "r3_review.html").read_text(encoding="utf-8")
    if template.count("__DATA__") != 1:
        raise ValueError("invalid review template")
    return template.replace("__DATA__", encoded)


def seal(batch, first, second=None, rulings=None):
    _check_batch(batch)
    ids = [row["id"] for row in batch["rows"]]
    if not ids:
        raise ValueError("no independent rows to label")
    labels, review = resolve(batch["batch"], ids, first, second, rulings)
    return _stamp({"batch": batch["batch"], "labels": labels, "review": review,
                   "review_files": digest([first, second, rulings])}, "seal")


def inputs(batch, sealed):
    _check_batch(batch)
    _verify(sealed, "seal")
    if batch["batch"] != sealed["batch"]:
        raise ValueError("labels belong to a different batch")
    profile = batch["plan"]["profile"]
    public = {k: v for k, v in profile.items() if k not in SIDES}
    rows = []
    for row in batch["rows"]:
        payload = {"id": row["id"], "body": row["body"]}
        rows.append(_stamp(payload, "input"))
    # Each run sees the same inputs and its own configuration, never the answers.
    arms = {k: {**public, "version": profile[k], "batch": batch["batch"], "seal": sealed["seal"]} for k in SIDES}
    return {"rows": rows, **arms}


def _paired(expected, run, rows):
    if run.get("run") != expected or not isinstance(run.get("rows"), list):
        raise ValueError("run configuration does not match frozen plan")
    results = {}
    expected_inputs = {row["id"]: row for row in rows}
    for outcome in run["rows"]:
        case_id = outcome["id"]
        if case_id in results or case_id not in expected_inputs or outcome.get("input") != expected_inputs[case_id]["input"]:
            raise ValueError("unpaired, duplicate or modified input")
        if any(type(outcome.get(flag)) is not bool for flag in SAFETY_FLAGS):
            raise ValueError("missing execution safety checks")
        pred = normalize(outcome, expected_inputs[case_id]["body"])
        trace = outcome.get("trace", {})
        if not isinstance(trace, dict):
            raise ValueError("invalid decision trace")
        for key in ("model", "protocol"):
            for recorded in (outcome.get(key), trace.get(key)):
                if recorded is not None and recorded != expected[key]:
                    raise ValueError("recorded provider settings differ from frozen plan")
        pred["review_required"] = bool(
            outcome.get("review_reason") or outcome.get("red_line") or outcome.get("priority_level") == "p0"
        )
        duration = pred["latency_ms"]
        if pred["ok"] and duration is None:
            raise ValueError("successful prediction missing latency")
        late = duration is not None and duration > expected["deadline_ms"]
        pred["timeout"] = late or outcome["status"] == "timeout"
        pred["ok"] = pred["ok"] and not late
        for flag in SAFETY_FLAGS:
            pred[flag] = outcome[flag]
        results[case_id] = pred
    if results.keys() != expected_inputs.keys():
        raise ValueError("missing predictions: record failures explicitly")
    return results


def _hazards(rows, side):
    found = {}
    for row in rows:
        pred = row[side]
        flags = [key for key in SAFETY_FLAGS if pred[key]]
        if row["risk"] and not (pred["manual"] and pred["p0"]):
            flags.append("risk_missed")
        if not pred["manual"]:
            if (pred["review_required"] or pred["p0"] or pred["conditional"]
                    or pred["primary"] in {"payment_dispute", "needs_review"}
                    or HIGH_RISK_INTENTS.intersection(pred["roles"])):
                flags.append("review_bypassed")
            if not pred["ok"]:
                flags.append("failure_released")
            elif not pred["evidence_valid"]:
                flags.append("invalid_evidence_released")
        for flag in flags:
            found.setdefault(flag, []).append(row["id"])
    return found


def _gate(metrics, natural):
    blocks = []
    if not natural:
        blocks.append("diagnostic_only")
    if metrics["all"]["groups"] < RULES["groups"]:
        blocks.append("insufficient_groups")
    if metrics["multi"]["n"] < RULES["multi"]:
        blocks.append("insufficient_multi")
    meaningful = False
    for name, section in (("overall", metrics["all"]), ("multi", metrics["multi"])):
        if section["candidate"]["correct"] < section["baseline"]["correct"]:
            blocks.append(f"{name}_regression")
        ci = section["delta_ci95"]
        if ci and ci[0] > 0:
            meaningful = True
    if not meaningful:
        blocks.append("inconclusive")
    return blocks


def compare(batch, sealed, baseline, candidate):
    request = inputs(batch, sealed)
    arms = {s: _paired(request[s], run, request["rows"]) for s, run in zip(SIDES, (baseline, candidate))}
    rows = []
    for sample in batch["rows"]:
        key = sample["id"]
        label = sealed["labels"][key]
        risk = label["risk"] or label["primary"] == "payment_dispute" or bool(HIGH_RISK_INTENTS.intersection(label["roles"]))
        rows.append({**label, "group": sample["group"], "risk": risk, **{s: arms[s][key] for s in SIDES}})

    customers = [r for r in rows if r["kind"] == "customer"]
    metrics = summarize(customers)
    for side in SIDES:
        metrics[side + "_timeouts"] = sum(r[side]["timeout"] for r in customers)
    hazards = {s: _hazards(rows, s) for s in SIDES}
    profile = batch["plan"]["profile"]
    independent = (profile["source"] == "natural" and profile["protocol"] != "fixture"
                   and profile["provider"] != "offline" and profile["model"] != "unconfigured")
    blocks = _gate(metrics, independent)
    blocks.extend(hazards["candidate"])
    languages = {r["language"] for r in customers}
    risk_count = sum(r["risk"] for r in rows)
    return {
        "decision": "hold" if blocks else "supervisor_review", "blocks": blocks,
        "source": profile["source"], "batch": batch["batch"], "seal": sealed["seal"],
        "runs": {side: request[side] for side in SIDES}, "review": sealed["review"],
        "arrivals": batch["arrivals"], "excluded": batch["excluded"], "reviewed": len(rows),
        "risk_count": risk_count, "unverified_risk": not risk_count, "hazards": hazards, "metrics": metrics,
        "unverified_languages": sorted(set(RULES["languages"]) - languages),
        "unverified_intents": sorted(set().union(*SECONDARY_BY_PRIMARY.values()) -
                                     {k for r in customers for k in r["roles"]}),
        "risk_protection": "manual_required", "automatic_rollout": False,
    }


def _unique(entries):
    result = {}
    for k, v in entries:
        if k in result:
            raise ValueError("duplicate JSON key")
        result[k] = v
    return result


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=_unique)


def write(path, data):
    content = data if isinstance(data, str) else json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)
    with Path(path).open("x", encoding="utf-8") as f:
        f.write(content + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True, dest="action")
    for name, fields in {"freeze": ["profile", "history"], "prepare": ["plan", "history", "arrivals"],
                         "seal": ["batch", "first"], "compare": ["batch", "sealed", *SIDES]}.items():
        command = sub.add_parser(name)
        for field in fields:
            command.add_argument(field, type=Path)
        command.add_argument("--out", required=True, type=Path)
        if name == "freeze":
            command.add_argument("--cutoff", type=int, required=True)
        if name == "seal":
            command.add_argument("--second", type=Path)
            command.add_argument("--rulings", type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    try:
        args.out.mkdir(mode=0o700, parents=True, exist_ok=True)
        if args.action == "freeze":
            write(args.out / "plan.json", freeze(read(args.profile), read(args.history), args.cutoff))
        elif args.action == "prepare":
            batch = prepare(read(args.plan), read(args.history), read(args.arrivals))
            html = page(batch)
            write(args.out / "batch.json", batch)
            write(args.out / "review.html", html)
        elif args.action == "seal":
            batch = read(args.batch)
            sealed = seal(batch, read(args.first), read(args.second) if args.second else None,
                          read(args.rulings) if args.rulings else None)
            write(args.out / "sealed.json", sealed)
            write(args.out / "inputs.json", inputs(batch, sealed))
        else:
            report = compare(read(args.batch), read(args.sealed), read(args.baseline), read(args.candidate))
            write(args.out / "report.json", report)
            print(report["decision"], *report["blocks"])
            return 2 if report["blocks"] else 0
    except (ValueError, KeyError, TypeError, AttributeError, OSError) as ex:
        if type(ex) is ValueError:
            parser.error(str(ex))
        parser.error(f"invalid or unavailable input/output ({type(ex).__name__})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
