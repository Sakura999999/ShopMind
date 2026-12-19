"""Offline synthetic replay for deterministic email expert and reply planning."""
from __future__ import annotations

import argparse
import json
import pathlib
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

from core.email_experts import plan_email_experts
from core.email_reply_plan import select_reply_plan
from core.skill_loader import SkillManager

SKILLS_DIR = pathlib.Path(__file__).resolve().parents[1] / "skills"


@dataclass(frozen=True)
class Scenario:
    id: str
    language: str
    description: str
    result: Dict[str, Any]
    reply_intents: Tuple[str, ...]
    policy_intents: Tuple[str, ...]
    case_intents: Tuple[str, ...]
    order_status: str
    expected_roles: Tuple[str, ...]
    expected_requires_human: bool
    expected_segments: Tuple[str, ...]


def _scenario(
    scenario_id: str,
    language: str,
    description: str,
    *,
    primary: str,
    intents: Sequence[str],
    confidence: float,
    expected_roles: Sequence[str],
    requires_human: bool,
    expected_segments: Sequence[str],
    reply_intents: Optional[Sequence[str]] = None,
    policy_intents: Sequence[str] = (),
    case_intents: Sequence[str] = (),
    order_status: str = "not_available",
    **result_extra: Any,
) -> Scenario:
    intent_list = list(intents)
    return Scenario(
        id=scenario_id,
        language=language,
        description=description,
        result={
            "primary_category": primary,
            "intents": intent_list,
            "secondary_intent": intent_list[0],
            "confidence": confidence,
            **result_extra,
        },
        reply_intents=tuple(intent_list if reply_intents is None else reply_intents),
        policy_intents=tuple(policy_intents),
        case_intents=tuple(case_intents),
        order_status=order_status,
        expected_roles=tuple(expected_roles),
        expected_requires_human=requires_human,
        expected_segments=tuple(expected_segments),
    )


SCENARIOS: Tuple[Scenario, ...] = (
    _scenario(
        "redline-delay-en",
        "en",
        "Red line forces human handling even for a simple delay.",
        primary="logistics",
        intents=["delay"],
        confidence=0.88,
        red_line=True,
        red_line_reasons=["redline:urgent_threat"],
        expected_roles=["logistics", "risk"],
        requires_human=True,
        expected_segments=[],
    ),
    _scenario(
        "payment-chargeback-zh",
        "zh",
        "Chargeback routes to payment and risk experts and requires human review.",
        primary="payment_dispute",
        intents=["chargeback"],
        confidence=0.95,
        expected_roles=["payment", "risk"],
        requires_human=True,
        expected_segments=[],
    ),
    _scenario(
        "low-confidence-es",
        "es",
        "Low classification confidence adds the risk expert and blocks auto reply planning.",
        primary="returns_refund",
        intents=["damaged_item"],
        confidence=0.42,
        expected_roles=["after_sales", "risk"],
        requires_human=True,
        expected_segments=[],
    ),
    _scenario(
        "needs-review-sv",
        "sv",
        "Needs-review classification escalates to human triage without reply planning.",
        primary="needs_review",
        intents=["other"],
        confidence=0.70,
        expected_roles=["risk"],
        requires_human=True,
        expected_segments=[],
    ),
    _scenario(
        "multi-intent-refund-damage-en",
        "en",
        "Multiple intents produce ordered reply segments for one expert role.",
        primary="returns_refund",
        intents=["refund_status", "damaged_item"],
        confidence=0.90,
        expected_roles=["after_sales"],
        requires_human=False,
        expected_segments=["refund", "damage"],
        order_status="matched",
    ),
    _scenario(
        "dedupe-single-segment-zh",
        "zh",
        "Distinct intents mapping to the same segment are deduplicated.",
        primary="returns_refund",
        intents=["quality_defect", "damaged_item", "wrong_item"],
        confidence=0.90,
        expected_roles=["after_sales"],
        requires_human=False,
        expected_segments=["damage"],
        order_status="matched",
    ),
    _scenario(
        "policy-priority-es",
        "es",
        "Policy-selected intent is ordered before an earlier input intent.",
        primary="logistics",
        intents=["delay", "refund_status"],
        confidence=0.90,
        policy_intents=["refund_status"],
        expected_roles=["logistics", "after_sales"],
        requires_human=False,
        expected_segments=["refund", "tracking"],
    ),
    _scenario(
        "case-priority-sv",
        "sv",
        "Case-selected intent is ordered before an earlier input intent.",
        primary="logistics",
        intents=["delay", "size_fit"],
        confidence=0.90,
        case_intents=["size_fit"],
        order_status="no_match",
        expected_roles=["logistics", "after_sales"],
        requires_human=False,
        expected_segments=["exchange", "tracking"],
    ),
    _scenario(
        "policy-case-cap-en",
        "en",
        "Policy then case priority selects at most two distinct segments.",
        primary="returns_refund",
        intents=["refund_status", "size_fit", "delay"],
        confidence=0.90,
        policy_intents=["refund_status"],
        case_intents=["size_fit"],
        expected_roles=["logistics", "after_sales"],
        requires_human=False,
        expected_segments=["refund", "exchange"],
        order_status="matched",
    ),
    _scenario(
        "tracking-single-sv",
        "sv",
        "Tracking request stays on the logistics expert with one tracking segment.",
        primary="logistics",
        intents=["tracking_request"],
        confidence=0.92,
        expected_roles=["logistics"],
        requires_human=False,
        expected_segments=["tracking"],
    ),
    _scenario(
        "exchange-single-es",
        "es",
        "Exchange request stays on after-sales with one exchange segment.",
        primary="returns_refund",
        intents=["exchange"],
        confidence=0.86,
        expected_roles=["after_sales"],
        requires_human=False,
        expected_segments=["exchange"],
        order_status="matched",
    ),
    _scenario(
        "complaint-single-zh",
        "zh",
        "Complaint intent routes to complaint expert with one complaint segment.",
        primary="complaint_experience",
        intents=["service_attitude"],
        confidence=0.90,
        expected_roles=["complaint"],
        requires_human=False,
        expected_segments=["complaint"],
        order_status="matched",
    ),
)


def load_skill_manager(skills_dir: pathlib.Path = SKILLS_DIR) -> SkillManager:
    manager = SkillManager(str(skills_dir))
    manager.load()
    if manager.errors:
        raise RuntimeError("skill_load_failed")
    return manager


def _expected(scenario: Scenario) -> Dict[str, Any]:
    return {
        "roles": list(scenario.expected_roles),
        "requires_human": scenario.expected_requires_human,
        "segments": list(scenario.expected_segments),
    }


def run_scenario(scenario: Scenario, skill_manager: SkillManager) -> Dict[str, Any]:
    plan = plan_email_experts(scenario.result)
    roles = [expert["role"] for expert in plan["experts"]]
    requires_human = plan["requires_human"]
    if requires_human:
        segments: List[str] = []
    else:
        reply_plan = select_reply_plan(
            skill_manager,
            language=scenario.language,
            intents=list(scenario.reply_intents),
            policy_intents=list(scenario.policy_intents),
            case_intents=list(scenario.case_intents),
            order_status=scenario.order_status,
        )
        segments = list(reply_plan["segments"])

    expected = _expected(scenario)
    actual = {
        "roles": roles,
        "requires_human": requires_human,
        "segments": segments,
    }
    return {
        "id": scenario.id,
        "language": scenario.language,
        "expected": expected,
        "actual": actual,
        "passed": expected == actual,
    }


def _error_case(scenario: Scenario, exc: Exception) -> Dict[str, Any]:
    return {
        "id": scenario.id,
        "language": scenario.language,
        "expected": _expected(scenario),
        "actual": {
            "roles": [],
            "requires_human": None,
            "segments": [],
            "error": type(exc).__name__,
        },
        "passed": False,
    }


def replay(
    scenario_id: Optional[str] = None,
    *,
    scenarios: Optional[Sequence[Scenario]] = None,
    skill_manager: Optional[SkillManager] = None,
) -> Dict[str, Any]:
    pool = tuple(SCENARIOS if scenarios is None else scenarios)
    if scenario_id is not None:
        selected = tuple(scenario for scenario in pool if scenario.id == scenario_id)
        if not selected:
            raise ValueError("unknown_scenario")
        if len(selected) > 1:
            raise ValueError("duplicate_scenario_id")
        pool = selected

    manager = load_skill_manager() if skill_manager is None else skill_manager
    cases: List[Dict[str, Any]] = []
    for scenario in pool:
        try:
            cases.append(run_scenario(scenario, manager))
        except Exception as exc:
            cases.append(_error_case(scenario, exc))

    passed = sum(1 for case in cases if case["passed"])
    return {
        "total": len(cases),
        "passed": passed,
        "failed": len(cases) - passed,
        "cases": cases,
    }


def _error_report(message: str) -> Dict[str, Any]:
    return {"total": 0, "passed": 0, "failed": 1, "cases": [], "error": message}


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Replay synthetic email agent scenarios.")
    parser.add_argument("--replay", metavar="ID", help="run only one scenario id")
    args = parser.parse_args(argv)
    try:
        report = replay(args.replay)
    except ValueError as exc:
        print(json.dumps(_error_report(str(exc))))
        return 2
    except Exception as exc:
        print(json.dumps(_error_report(type(exc).__name__)))
        return 2
    print(json.dumps(report))
    return 0 if report["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
