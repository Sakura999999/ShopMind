"""Synthetic coverage for the logistics shipping_coverage secondary intent."""
import json

import pytest

from core import intent_classify as ic
from core.email_intent_examples import SECONDARY_EXAMPLES
from core.email_intent_prompt_v6 import build_v6_prompt
from core.email_intent_prompt_v7 import build_v7_prompt
from core.email_intent_prompt_v8 import build_v8_prompt
from core.email_intent_prompt_v9 import build_v9_prompt

CODE = "shipping_coverage"


def test_shipping_coverage_taxonomy_mapping_and_priority():
    assert CODE in ic.SECONDARY_INTENTS
    assert CODE in ic.SECONDARY_BY_PRIMARY["logistics"]
    assert ic.INTENT_CATEGORIES[CODE] == {"logistics"}
    assert CODE in ic.P1_INTENTS
    assert CODE not in ic.HIGH_RISK_INTENTS
    assert ic.resolve_priority(["logistics"], [CODE], red_line=False) == "p1"
    assert ic.resolve_tier(["logistics"], red_line=False) == "t1"


def test_shipping_coverage_examples_cover_four_languages():
    examples = SECONDARY_EXAMPLES[CODE]
    assert len(examples) == 4
    assert all(isinstance(example, str) and example.strip() for example in examples)


def test_parse_shipping_coverage_with_verbatim_evidence():
    text = "Hi, do you ship to Canada or worldwide?"
    raw = json.dumps({
        "primary_category": "logistics",
        "intents": [CODE],
        "secondary_intent": CODE,
        "intent_quotes": {CODE: "do you ship to Canada or worldwide?"},
        "sub_tags": ["ship to Canada"],
        "language": "en",
        "confidence": 0.9,
        "rationale": "Customer asks about shipping destinations.",
    })
    parsed = ic.parse_classification(raw, text)
    assert parsed["primary_category"] == "logistics"
    assert parsed["intents"] == [CODE]
    assert parsed["secondary_intent"] == CODE
    span = parsed["intent_evidence"][CODE]
    assert text[span["start"]:span["end"]] == "do you ship to Canada or worldwide?"
    assert "review_reason" not in parsed


def test_parse_short_shipping_coverage_question():
    text = "Ship to Japan?"
    raw = json.dumps({
        "primary_category": "logistics",
        "intents": [CODE],
        "secondary_intent": CODE,
        "intent_quotes": {CODE: "Ship to Japan?"},
        "language": "en",
        "confidence": 0.7,
        "rationale": "Short destination question.",
    })
    parsed = ic.parse_classification(raw, text)
    assert parsed["intents"] == [CODE]
    assert parsed["intent_evidence"][CODE] == {"start": 0, "end": len(text)}


def test_shipping_coverage_without_quote_requires_review():
    text = "Can you deliver to Norway?"
    raw = json.dumps({
        "primary_category": "logistics",
        "intents": [CODE],
        "secondary_intent": CODE,
        "language": "en",
        "confidence": 0.8,
        "rationale": "Destination question.",
    })
    parsed = ic.parse_classification(raw, text)
    assert parsed["review_reason"] == "missing_or_invalid_evidence"
    assert CODE not in parsed["intent_evidence"]


@pytest.mark.parametrize("category", ["out_of_scope", "needs_review"])
def test_escape_categories_reject_shipping_coverage(category):
    assert ic._reconcile_intents(category, [CODE]) == ("needs_review", [ic.OTHER_INTENT])


def test_primary_category_must_own_shipping_coverage():
    assert ic._reconcile_intents("returns_refund", [CODE]) == ("needs_review", [ic.OTHER_INTENT])
    assert ic._reconcile_intents("payment_dispute", [CODE]) == ("needs_review", [ic.OTHER_INTENT])
    assert ic._reconcile_intents("logistics", [CODE]) == ("logistics", [CODE])
    assert ic._reconcile_intents("logistics", ["delay", CODE]) == ("logistics", ["delay", CODE])
    assert ic._reconcile_intents("logistics", [CODE, "refund_request"]) == (
        "logistics", [CODE, "refund_request"],
    )


@pytest.mark.parametrize("builder", [build_v6_prompt, build_v7_prompt, build_v8_prompt, build_v9_prompt])
@pytest.mark.parametrize("hints", ["", "delivery_estimate"])
def test_shipping_coverage_is_available_with_or_without_candidate_hints(builder, hints):
    prompt = builder(ic._allowed_secondary_prompt(), "Do you ship to Canada?", None, None, None, None, hints)
    rules, payload = prompt.rsplit("Email data:\n", 1)
    assert "shipping_coverage asks if a destination is served" in rules
    assert "destination coverage = logistics/other" not in rules
    assert "destinations or delivery costs alone are logistics/other" not in rules
    assert json.loads(payload).get("candidate_hints", "") == hints
