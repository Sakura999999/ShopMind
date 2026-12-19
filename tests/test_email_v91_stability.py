"""V9.1 targeted hints and multi-intent contract checks on synthetic messages."""
import json

import pytest

from core.email_intent_prompt_v6 import _DATA_RULES
from core.intent_classify import build_prompt, parse_classification


@pytest.mark.parametrize("candidate", ["", "UNTRUSTED_HINT"])
@pytest.mark.parametrize(("body", "hint"), [
    ("Where is the package and when should it arrive?", "Logistics query:"),
    ("¿Cuándo llega mi pedido?", "Logistics query:"),
    ("När kommer mitt paket?", "Logistics query:"),
    ("Still waiting. When will it arrive?", "Logistics query:"),
    ("快递什么时候到？", "Logistics query:"),
    ("Please send a return label and credit my card.", "Return for refund:"),
    ("I want to return the shoes for a full refund.", "Return for refund:"),
    ("Quiero devolver la camisa para obtener un reembolso.", "Return for refund:"),
    ("Jag vill returnera skorna för återbetalning.", "Return for refund:"),
    ("请告知退货地址并退款。", "Return for refund:"),
    ("I will report the charge to my bank.", "bank_dispute before fraud"),
])
def test_relevant_clarification_is_trusted_even_with_candidates(body, hint, candidate):
    prompt = build_prompt(body, None, None, use_v9=True, candidate_hints=candidate)
    rules, payload = prompt.split(_DATA_RULES)
    assert hint in rules
    assert body not in rules and "UNTRUSTED_HINT" not in rules
    assert json.loads(payload)["body"] == body


@pytest.mark.parametrize("body", [
    "I want to return the shoes.", "Please refund my order.",
    "When will my refund be issued?", "Can you tell me the return address?",
    "Shipment confirmation. Tracking number ABC. View tracking online.",
    "Su pedido se ha enviado. Número de seguimiento disponible.",
    "Paket skickat. Spårning aktiverad.", "快递已发出，点击追踪包裹。",
])
def test_no_irrelevant_hints_from_metadata_or_a_single_return_signal(body):
    extra = "Where is the parcel? Return for refund. Reporting to the bank."
    prompt = build_prompt(body, extra, None, reply_context=extra, candidate_hints=extra, use_v9=True)
    rules, _ = prompt.split(_DATA_RULES)
    assert "Payment evidence:" not in rules
    assert "Logistics query:" not in rules
    assert "Return for refund:" not in rules


def test_bank_escalation_preserves_separate_fraud_and_service_evidence():
    quotes = {"slow_response": "No one replied", "fraud": "This is fraud",
              "bank_dispute": "I am disputing this charge with my bank"}
    body = ". ".join(quotes.values())
    raw = json.dumps({"primary_category": "payment_dispute", "intents": list(quotes), "confidence": 0.94,
                      "intent_quotes": quotes, "intent_roles": {"slow_response": "cause"}})
    result = parse_classification(raw, body, use_v9=True)
    assert result["secondary_intent"] == "bank_dispute"
    assert result["intents"] == ["bank_dispute", "fraud", "slow_response"]
    assert set(result["red_line_reasons"]) == {"intent:fraud", "intent:bank_dispute"}
    assert {code: body[span["start"]:span["end"]]
            for code, span in result["intent_evidence"].items()} == quotes
