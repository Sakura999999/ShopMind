"""Synthetic clause attribution tests; no real customer data."""
import json

from core.email_intent_attribution import attribute_intents, split_clauses
from core.intent_classify import HIGH_RISK_INTENTS, parse_classification


def _parse(text, category, intents, quotes, **fields):
    data = {"primary_category": category, "intents": intents, "intent_quotes": quotes, "confidence": 0.9, **fields}
    return parse_classification(json.dumps(data), text)


def _spans(text, clauses):
    return [text[start:end] for start, end in clauses]


def test_split_clauses_handles_english_punctuation_and_trimming():
    text = "  Hello there.  I need a refund!\n\nIs the price 3.5 dollars? Visit example.com now.  "
    clauses = split_clauses(text)
    assert _spans(text, clauses) == [
        "Hello there.",
        "I need a refund!",
        "Is the price 3.5 dollars?",
        "Visit example.com now.",
    ]
    for start, end in clauses:
        assert text[start:end] == text[start:end].strip()


def test_split_clauses_handles_chinese_punctuation_and_trailing_marks():
    text = "您好！我想退货。这件商品有质量问题，要求退款；另外运费谁承担？"
    assert _spans(text, split_clauses(text)) == [
        "您好！", "我想退货。", "这件商品有质量问题，", "要求退款；", "另外运费谁承担？",
    ]


def test_split_clauses_keeps_decimal_and_word_internal_dots():
    text = "Version 1.2 costs 3.5 EUR at shop.example.com. Really?! Yes..."
    assert _spans(text, split_clauses(text)) == [
        "Version 1.2 costs 3.5 EUR at shop.example.com.",
        "Really?!",
        "Yes...",
    ]
    assert split_clauses("") == []
    assert split_clauses("  \n\t  ") == []


def test_english_multi_intent_roles_preferred_and_risk_override():
    text = "The parcel is two weeks late. Please refund the order. I will file a chargeback."
    result = _parse(
        text, "payment_dispute", ["delay", "refund_request", "chargeback"],
        {
            "delay": "two weeks late",
            "refund_request": "Please refund the order",
            "chargeback": "file a chargeback",
        },
    )
    snapshot = json.loads(json.dumps(result))
    roles = {"delay": "cause", "refund_request": "request", "chargeback": "cause"}
    roles_snapshot = dict(roles)

    output = attribute_intents(text, result, roles)

    assert result == snapshot
    assert roles == roles_snapshot
    assert output["unattributed"] == []
    items = {item["code"]: item for item in output["items"]}
    assert list(items) == ["delay", "refund_request", "chargeback"]
    assert items["delay"]["role"] == "cause"
    assert items["refund_request"]["role"] == "request"
    assert "chargeback" in HIGH_RISK_INTENTS
    assert items["chargeback"]["role"] == "risk"
    assert [items[code]["clause_index"] for code in ("delay", "refund_request", "chargeback")] == [0, 1, 2]
    assert items["chargeback"]["preferred"] is True
    assert items["delay"]["preferred"] is False
    assert items["refund_request"]["preferred"] is False
    for code, item in items.items():
        span = result["intent_evidence"][code]
        assert (item["start"], item["end"]) == (span["start"], span["end"])


def test_chinese_multi_intent_unknown_role_and_other_skipped():
    text = "包裹已经延误十天。我要申请退款。商品还有质量问题，请给我换货！"
    result = _parse(
        text, "returns_refund", ["delay", "refund_request", "quality_defect", "exchange"],
        {
            "delay": "延误十天",
            "refund_request": "申请退款",
            "quality_defect": "质量问题",
            "exchange": "给我换货",
        },
    )

    output = attribute_intents(text, result, {"delay": "cause", "refund_request": "request", "quality_defect": "cause"})

    items = {item["code"]: item for item in output["items"]}
    assert [item["code"] for item in output["items"]] == ["delay", "refund_request", "quality_defect", "exchange"]
    assert items["delay"]["clause_index"] == 0
    assert items["refund_request"]["clause_index"] == 1
    assert items["quality_defect"]["clause_index"] == 2
    assert items["exchange"]["clause_index"] == 3
    assert items["exchange"]["role"] == "unknown"
    assert items["refund_request"]["preferred"] is True
    assert output["unattributed"] == []

    other = {"primary_category": "out_of_scope", "secondary_intent": "other", "intents": ["other"], "intent_evidence": {}}
    assert attribute_intents(text, other, {}) == {"items": [], "unattributed": []}


def test_spanish_multi_intent_and_non_risk_cannot_self_escalate():
    text = "El paquete llega tarde. Quiero un reembolso, y también quiero cambiar el producto."
    result = _parse(
        text, "returns_refund", ["delay", "refund_request", "exchange"],
        {
            "delay": "llega tarde",
            "refund_request": "Quiero un reembolso",
            "exchange": "quiero cambiar el producto",
        },
    )

    output = attribute_intents(
        text, result, {"delay": "cause", "refund_request": "risk", "exchange": "cause"},
    )

    items = {item["code"]: item for item in output["items"]}
    assert items["delay"]["role"] == "cause"
    assert items["refund_request"]["role"] == "unknown"
    assert items["exchange"]["role"] == "cause"
    assert [items[code]["clause_index"] for code in ("delay", "refund_request", "exchange")] == [0, 1, 2]
    assert items["refund_request"]["preferred"] is True


def test_swedish_multi_intent_high_risk_role_is_forced():
    text = "Paketet är försenat. Jag vill ha en återbetalning. Dessutom är varan skadad."
    result = _parse(
        text, "returns_refund", ["delay", "refund_request", "damaged_item"],
        {
            "delay": "försenat",
            "refund_request": "återbetalning",
            "damaged_item": "varan skadad",
        },
    )

    output = attribute_intents(text, result, {"delay": "cause", "refund_request": "request", "damaged_item": "cause"})

    items = {item["code"]: item for item in output["items"]}
    assert [items[code]["clause_index"] for code in ("delay", "refund_request", "damaged_item")] == [0, 1, 2]
    assert items["refund_request"]["role"] == "request"
    assert items["refund_request"]["preferred"] is True
    assert items["damaged_item"]["role"] == "cause"


def test_cross_clause_evidence_has_no_clause_index():
    text = "The parcel is late. Please refund it."
    start = text.index("late")
    end = text.index("refund") + len("refund")
    result = {
        "primary_category": "returns_refund",
        "secondary_intent": "refund_request",
        "intents": ["delay", "refund_request"],
        "intent_evidence": {
            "delay": {"start": text.index("late"), "end": text.index("Please") - 1},
            "refund_request": {"start": text.index("refund"), "end": text.index("it.")},
        },
    }

    output = attribute_intents(text, result, {"delay": "cause", "refund_request": "request"})

    items = {item["code"]: item for item in output["items"]}
    assert items["delay"]["clause_index"] == 0
    assert items["refund_request"]["clause_index"] == 1

    cross = {
        "primary_category": "returns_refund",
        "secondary_intent": "delay",
        "intents": ["delay"],
        "intent_evidence": {"delay": {"start": start, "end": end}},
    }
    cross_output = attribute_intents(text, cross, {"delay": "cause"})
    assert cross_output["unattributed"] == []
    assert cross_output["items"][0]["clause_index"] is None
    assert cross_output["items"][0]["role"] == "cause"


def test_missing_out_of_bounds_bool_and_overlap_are_unattributed():
    text = "Please refund the order. The item is damaged."
    refund_start = text.index("Please")
    refund_end = text.index("The item") - 1
    result = {
        "primary_category": "returns_refund",
        "secondary_intent": "refund_request",
        "intents": [
            "refund_request", "damaged_item", "delay", "exchange", "no_longer_needed",
            "quality_defect", "other", "bogus_code",
        ],
        "intent_evidence": {
            "refund_request": {"start": refund_start, "end": refund_end},
            "damaged_item": {"start": refund_start + 5, "end": len(text)},
            "delay": {"start": True, "end": 5},
            "exchange": {"start": 0, "end": len(text) + 1},
            "quality_defect": {"start": 0, "end": False},
        },
    }
    snapshot = json.loads(json.dumps(result))

    output = attribute_intents(text, result, {"refund_request": "request"})

    assert result == snapshot
    assert [item["code"] for item in output["items"]] == ["refund_request"]
    assert output["items"][0]["preferred"] is True
    assert output["unattributed"] == ["damaged_item", "delay", "exchange", "no_longer_needed", "quality_defect"]
    assert "other" not in output["unattributed"]
    assert "bogus_code" not in output["unattributed"]


def test_invalid_roles_and_malformed_inputs_do_not_echo_text():
    text = "SECRET_CUSTOMER_BODY. Please refund the order."
    result = {
        "primary_category": "returns_refund",
        "secondary_intent": "refund_request",
        "intents": ["refund_request"],
        "intent_evidence": {"refund_request": {"start": text.index("Please"), "end": len(text)}},
    }
    roles = {"refund_request": "SECRET_ROLE_VALUE"}

    output = attribute_intents(text, result, roles)

    assert output["items"][0]["role"] == "unknown"
    dumped = json.dumps(output, ensure_ascii=False)
    assert "SECRET_CUSTOMER_BODY" not in dumped
    assert "SECRET_ROLE_VALUE" not in dumped

    assert attribute_intents(text, result, ["not", "a", "dict"])["items"][0]["role"] == "unknown"
    assert attribute_intents("", result, {})["unattributed"] == ["refund_request"]
    assert attribute_intents("not-a-dict", None, None) == {"items": [], "unattributed": []}


def test_roles_normalization_and_boolean_intent_entries():
    text = "Please refund the order."
    result = {
        "primary_category": "returns_refund",
        "secondary_intent": "other",
        "intents": [123, True, "refund_request"],
        "intent_evidence": {"refund_request": {"start": 0, "end": len(text)}},
    }

    output = attribute_intents(text, result, {"refund_request": "  Request  "})

    assert output["unattributed"] == []
    assert output["items"] == [{
        "code": "refund_request",
        "role": "request",
        "clause_index": 0,
        "start": 0,
        "end": len(text),
        "preferred": False,
    }]
