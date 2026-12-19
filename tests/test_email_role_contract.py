"""Synthetic V9 intent-role contract regressions (not model accuracy claims)."""

import json
import unittest

from core.email_intent_prompt_v6 import _DATA_RULES
from core.intent_classify import build_prompt, parse_classification


def _payload(category, intents, quotes, roles=None):
    data = {
        "primary_category": category,
        "intents": intents,
        "intent_quotes": quotes,
        "language": "en",
        "confidence": 0.9,
    }
    if roles is not None:
        data["intent_roles"] = roles
    return json.dumps(data)


class V9PromptRoleContractTests(unittest.TestCase):
    def test_final_json_example_declares_all_roles_and_separate_evidence(self):
        body = "Please refund my order."
        prompt = build_prompt(body, None, None, use_v9=True, candidate_hints="UNTRUSTED_HINT")
        trusted, payload = prompt.split(_DATA_RULES)

        self.assertNotIn(body, trusted)
        self.assertNotIn("UNTRUSTED_HINT", trusted)
        self.assertEqual(json.loads(payload), {"body": body, "candidate_hints": "UNTRUSTED_HINT"})

        start = trusted.rfind('{"primary_category"')
        self.assertGreaterEqual(start, 0)
        end = trusted.find("\n", start)
        example = json.loads(trusted[start:end if end >= 0 else None])
        self.assertEqual(
            set(example["intent_roles"]["<code>"].split("|")),
            {"request", "cause", "risk", "conditional", "unknown"},
        )
        self.assertEqual(set(example["intent_roles"]), set(example["intents"]))
        self.assertEqual(set(example["intent_quotes"]), set(example["intents"]))
        self.assertEqual(trusted.count('{"primary_category"'), 1)


class V9RoleParsingTests(unittest.TestCase):
    def _parse(self, text, data):
        return parse_classification(json.dumps(data), text, use_v9=True)

    def test_refund_request_and_refund_status_are_distinct_pairs(self):
        cases = [
            (
                "Please refund my order.",
                "returns_refund",
                "refund_request",
                "refund my order",
            ),
            (
                "Has my refund been processed?",
                "returns_refund",
                "refund_status",
                "Has my refund been processed",
            ),
        ]
        for text, category, code, quote in cases:
            with self.subTest(code=code):
                result = self._parse(
                    text,
                    {
                        "primary_category": category,
                        "intents": [code],
                        "intent_roles": {code: "request"},
                        "intent_quotes": {code: quote},
                        "confidence": 0.9,
                    },
                )
                self.assertEqual(result["primary_category"], category)
                self.assertEqual(result["intents"], [code])
                self.assertNotIn("role_issues", result)
                self.assertEqual(result["intent_attribution"]["items"][0]["role"], "request")

    def test_synonymous_refund_expressions_keep_their_own_quotes(self):
        cases = [
            ("Please refund my order.", "refund my order"),
            ("I want my money back.", "I want my money back"),
            ("Could you send my money back?", "send my money back"),
        ]
        for text, quote in cases:
            with self.subTest(text=text):
                result = self._parse(
                    text,
                    {
                        "primary_category": "returns_refund",
                        "intents": ["refund_request"],
                        "intent_roles": {"refund_request": "request"},
                        "intent_quotes": {"refund_request": quote},
                        "confidence": 0.9,
                    },
                )
                self.assertEqual(result["intents"], ["refund_request"])
                span = result["intent_evidence"]["refund_request"]
                self.assertEqual(text[span["start"]:span["end"]], quote)
                self.assertNotIn("role_issues", result)

    def test_missing_role_stays_unknown_without_changing_intents(self):
        text = "Please refund my order."
        result = parse_classification(
            _payload("returns_refund", ["refund_request"], {"refund_request": "refund my order"}),
            text,
            use_v9=True,
        )
        self.assertEqual(result["intents"], ["refund_request"])
        self.assertEqual(result["role_issues"], {"refund_request": "missing"})
        self.assertEqual(result["intent_attribution"]["items"][0]["role"], "unknown")
        self.assertNotIn("review_reason", result)

    def test_non_mapping_roles_mark_active_codes_unknown(self):
        text = "Please refund my order."
        for roles in ([], "request", 7):
            with self.subTest(roles=roles):
                result = self._parse(
                    text,
                    {
                        "primary_category": "returns_refund",
                        "intents": ["refund_request"],
                        "intent_roles": roles,
                        "intent_quotes": {"refund_request": "refund my order"},
                        "confidence": 0.9,
                    },
                )
                self.assertEqual(result["role_issues"], {"refund_request": "malformed"})
                self.assertEqual(result["intent_attribution"]["items"][0]["role"], "unknown")
                self.assertEqual(result["intents"], ["refund_request"])

    def test_invalid_and_explicit_unknown_roles(self):
        text = "Please refund my order."
        invalid = self._parse(
            text,
            {
                "primary_category": "returns_refund",
                "intents": ["refund_request"],
                "intent_roles": {"refund_request": "primary"},
                "intent_quotes": {"refund_request": "refund my order"},
                "confidence": 0.9,
            },
        )
        self.assertEqual(invalid["role_issues"], {"refund_request": "malformed"})
        self.assertEqual(invalid["intent_attribution"]["items"][0]["role"], "unknown")

        explicit = self._parse(
            text,
            {
                "primary_category": "returns_refund",
                "intents": ["refund_request"],
                "intent_roles": {"refund_request": "unknown"},
                "intent_quotes": {"refund_request": "refund my order"},
                "confidence": 0.9,
            },
        )
        self.assertNotIn("role_issues", explicit)
        self.assertEqual(explicit["intent_attribution"]["items"][0]["role"], "unknown")

    def test_pseudo_risk_does_not_escalate(self):
        text = "Please refund my order."
        result = self._parse(
            text,
            {
                "primary_category": "returns_refund",
                "intents": ["refund_request"],
                "intent_roles": {"refund_request": "risk"},
                "intent_quotes": {"refund_request": "refund my order"},
                "confidence": 0.9,
            },
        )
        self.assertEqual(result["role_issues"], {"refund_request": "pseudo_risk"})
        self.assertEqual(result["intent_attribution"]["items"][0]["role"], "unknown")
        self.assertNotIn("red_line_reasons", result)

        genuine = self._parse(
            "I filed a chargeback.",
            {
                "primary_category": "payment_dispute",
                "intents": ["chargeback"],
                "intent_roles": {"chargeback": "risk"},
                "intent_quotes": {"chargeback": "filed a chargeback"},
                "confidence": 0.9,
            },
        )
        self.assertNotIn("role_issues", genuine)
        self.assertEqual(genuine["intent_attribution"]["items"][0]["role"], "risk")
        self.assertIn("intent:chargeback", genuine["red_line_reasons"])

    def test_unsupported_conditional_stays_active_unknown_and_keeps_review(self):
        text = "My parcel is late. Where is it?"
        result = self._parse(
            text,
            {
                "primary_category": "logistics",
                "intents": ["tracking_request", "delay"],
                "intent_roles": {"tracking_request": "request", "delay": "conditional"},
                "intent_quotes": {"tracking_request": "Where is it", "delay": "My parcel is late"},
                "confidence": 0.9,
            },
        )
        self.assertEqual(result["intents"], ["tracking_request", "delay"])
        self.assertEqual(result["role_issues"], {"delay": "unsupported_conditional"})
        roles = {item["code"]: item["role"] for item in result["intent_attribution"]["items"]}
        self.assertEqual(roles, {"tracking_request": "request", "delay": "unknown"})
        self.assertEqual(result["review_reason"], "missing_or_invalid_evidence")
        self.assertEqual(result["evidence_issues"], {"conditional": "malformed"})
        self.assertEqual(result["conditional_intents"], [])

    def test_supported_conditional_only_enters_alternatives(self):
        text = "Where is my parcel? Refund me if it is lost."
        result = self._parse(
            text,
            {
                "primary_category": "logistics",
                "intents": ["tracking_request", "refund_request"],
                "intent_roles": {
                    "tracking_request": "request",
                    "refund_request": "conditional",
                },
                "intent_quotes": {
                    "tracking_request": "Where is my parcel",
                    "refund_request": "Refund me if it is lost",
                },
                "confidence": 0.9,
            },
        )
        self.assertEqual(result["intents"], ["tracking_request"])
        self.assertNotIn("role_issues", result)
        self.assertEqual(
            result["conditional_intents"],
            [{"code": "refund_request", "start": 20, "end": 43}],
        )
        self.assertEqual(result["review_reason"], "conditional_request")

    def test_quote_failure_pair_preserves_review_without_role_issue(self):
        text = "Where is my parcel? Refund me if it is lost."
        valid = self._parse(
            text,
            {
                "primary_category": "logistics",
                "intents": ["tracking_request", "refund_request"],
                "intent_roles": {
                    "tracking_request": "request",
                    "refund_request": "conditional",
                },
                "intent_quotes": {
                    "tracking_request": "Where is my parcel",
                    "refund_request": "Refund me if it is lost",
                },
                "confidence": 0.9,
            },
        )
        broken = self._parse(
            text,
            {
                "primary_category": "logistics",
                "intents": ["tracking_request", "refund_request"],
                "intent_roles": {
                    "tracking_request": "request",
                    "refund_request": "conditional",
                },
                "intent_quotes": {
                    "tracking_request": "Where is my parcel",
                    "refund_request": "not in the body",
                },
                "confidence": 0.9,
            },
        )
        self.assertEqual(valid["review_reason"], "conditional_request")
        self.assertEqual(valid["conditional_intents"], [{"code": "refund_request", "start": 20, "end": 43}])
        self.assertEqual(broken["intents"], ["tracking_request"])
        self.assertEqual(broken["conditional_intents"], [])
        self.assertEqual(broken["review_reason"], "missing_or_invalid_evidence")
        self.assertNotIn("role_issues", broken)

    def test_high_risk_remains_server_risk(self):
        text = "I filed a chargeback."
        result = self._parse(
            text,
            {
                "primary_category": "payment_dispute",
                "intents": ["chargeback"],
                "intent_roles": {"chargeback": "request"},
                "intent_quotes": {"chargeback": "filed a chargeback"},
                "confidence": 0.9,
            },
        )
        self.assertEqual(result["intents"], ["chargeback"])
        self.assertIn("intent:chargeback", result["red_line_reasons"])
        self.assertEqual(result["intent_attribution"]["items"][0]["role"], "risk")
        self.assertNotIn("role_issues", result)

        conditional = self._parse(
            "I will file a chargeback. I want a refund.",
            {
                "primary_category": "payment_dispute",
                "intents": ["chargeback", "refund_request"],
                "intent_roles": {
                    "chargeback": "conditional",
                    "refund_request": "request",
                },
                "intent_quotes": {
                    "chargeback": "file a chargeback",
                    "refund_request": "I want a refund",
                },
                "confidence": 0.9,
            },
        )
        self.assertEqual(conditional["intents"], ["chargeback", "refund_request"])
        self.assertIn("intent:chargeback", conditional["red_line_reasons"])
        roles = {item["code"]: item["role"] for item in conditional["intent_attribution"]["items"]}
        self.assertEqual(roles["chargeback"], "risk")
        self.assertEqual(conditional["role_issues"], {"chargeback": "unsupported_conditional"})
        self.assertEqual(conditional["review_reason"], "missing_or_invalid_evidence")
        self.assertEqual(conditional["conditional_intents"], [])

    def test_non_v9_does_not_emit_role_issues(self):
        text = "Please refund my order."
        raw = _payload("returns_refund", ["refund_request"], {"refund_request": "refund my order"})
        result = parse_classification(raw, text)
        self.assertNotIn("role_issues", result)
        self.assertEqual(result["intents"], ["refund_request"])


if __name__ == "__main__":
    unittest.main()
