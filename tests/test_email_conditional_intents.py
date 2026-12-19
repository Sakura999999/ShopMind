import copy
import json
import unittest

from core.email_conditional_intents import split_conditional_intents
from core.intent_classify import parse_classification


class SplitConditionalIntentsTests(unittest.TestCase):
    def test_splits_supported_candidate_with_exact_span(self):
        text = "Hello. I want a refund. Thanks."
        quote = "I want a refund"

        active, alternatives, invalid = split_conditional_intents(
            ["refund_request", "order_status"],
            {"refund_request": "conditional", "order_status": "primary"},
            {"refund_request": quote},
            text,
        )

        self.assertEqual(active, ["order_status"])
        self.assertEqual(
            alternatives,
            [{"code": "refund_request", "start": 7, "end": 22}],
        )
        self.assertIs(invalid, False)
        self.assertEqual(set(alternatives[0]), {"code", "start", "end"})
        self.assertEqual(
            text[alternatives[0]["start"] : alternatives[0]["end"]],
            quote,
        )

    def test_supports_all_three_splittable_codes(self):
        text = "A: refund now. B: exchange item. C: return instructions please."
        intents = [
            "refund_request",
            "exchange",
            "return_instructions",
            "tracking",
        ]
        roles = {
            "refund_request": "conditional",
            "exchange": "conditional",
            "return_instructions": "conditional",
            "tracking": "primary",
        }
        quotes = {
            "refund_request": "refund now",
            "exchange": "exchange item",
            "return_instructions": "return instructions please",
        }

        active, alternatives, invalid = split_conditional_intents(
            intents, roles, quotes, text
        )

        self.assertEqual(active, ["tracking"])
        self.assertEqual(
            [item["code"] for item in alternatives],
            ["refund_request", "exchange", "return_instructions"],
        )
        self.assertIs(invalid, False)
        for item in alternatives:
            self.assertEqual(set(item), {"code", "start", "end"})
            self.assertEqual(
                text[item["start"] : item["end"]],
                quotes[item["code"]],
            )

    def test_invalid_evidence_still_removes_candidate_and_flags_invalid(self):
        cases = [
            ("missing quote", {}, "I want a refund"),
            ("non-dict quotes", [], "I want a refund"),
            ("non-string quote", {"refund_request": 123}, "I want a refund"),
            ("empty quote", {"refund_request": ""}, "I want a refund"),
            ("blank quote", {"refund_request": "   "}, "I want a refund"),
            (
                "not verbatim",
                {"refund_request": "I want refund"},
                "I want a refund",
            ),
            (
                "repeated quote",
                {"refund_request": "I want a refund"},
                "I want a refund. I want a refund.",
            ),
            (
                "overlapping repeated quote",
                {"refund_request": "aa"},
                "aaa",
            ),
            (
                "too long",
                {"refund_request": "x" * 301},
                "x" * 301,
            ),
        ]

        for label, quotes, text in cases:
            with self.subTest(label=label):
                active, alternatives, invalid = split_conditional_intents(
                    ["refund_request", "order_status"],
                    {"refund_request": "conditional"},
                    quotes,
                    text,
                )
                self.assertEqual(active, ["order_status"])
                self.assertEqual(alternatives, [])
                self.assertIs(invalid, True)

    def test_quote_length_boundary_is_300_characters(self):
        quote_300 = "é" * 300
        text = "start " + quote_300 + " end"

        active, alternatives, invalid = split_conditional_intents(
            ["exchange"],
            {"exchange": "conditional"},
            {"exchange": quote_300},
            text,
        )
        self.assertEqual(active, [])
        self.assertEqual(
            alternatives,
            [{"code": "exchange", "start": 6, "end": 306}],
        )
        self.assertIs(invalid, False)

        quote_301 = "é" * 301
        active, alternatives, invalid = split_conditional_intents(
            ["exchange"],
            {"exchange": "conditional"},
            {"exchange": quote_301},
            quote_301,
        )
        self.assertEqual(active, [])
        self.assertEqual(alternatives, [])
        self.assertIs(invalid, True)

    def test_unsupported_conditional_code_stays_active_and_flags_invalid(self):
        text = "Please refund"
        active, alternatives, invalid = split_conditional_intents(
            ["chargeback", "refund_request", "order_status"],
            {
                "chargeback": "conditional",
                "refund_request": "conditional",
                "order_status": "primary",
            },
            {"refund_request": "refund"},
            text,
        )

        self.assertEqual(active, ["chargeback", "order_status"])
        self.assertEqual(
            alternatives,
            [{"code": "refund_request", "start": 7, "end": 13}],
        )
        self.assertIs(invalid, True)

        active, alternatives, invalid = split_conditional_intents(
            ["chargeback"],
            {"chargeback": "conditional"},
            {},
            "",
        )
        self.assertEqual(active, ["chargeback"])
        self.assertEqual(alternatives, [])
        self.assertIs(invalid, True)

    def test_non_dict_or_non_conditional_roles_do_not_split(self):
        intents = ["refund_request", "order_status"]
        quotes = {"refund_request": "refund"}
        text = "refund"

        for roles in (
            None,
            [],
            "conditional",
            {"refund_request": "primary"},
        ):
            with self.subTest(roles=roles):
                active, alternatives, invalid = split_conditional_intents(
                    intents, roles, quotes, text
                )
                self.assertEqual(active, intents)
                self.assertEqual(alternatives, [])
                self.assertIs(invalid, False)

        active, alternatives, invalid = split_conditional_intents(
            intents, {"order_status": "conditional"}, quotes, text
        )
        self.assertEqual(active, intents)
        self.assertEqual(alternatives, [])
        self.assertIs(invalid, True)

    def test_fields_not_listed_in_intents_are_ignored(self):
        active, alternatives, invalid = split_conditional_intents(
            ["order_status"],
            {
                "exchange": "conditional",
                "refund_request": "conditional",
                "unknown": "conditional",
            },
            {
                "exchange": "x" * 301,
                "refund_request": "",
                "unknown": "not in text",
            },
            "nothing",
        )

        self.assertEqual(active, ["order_status"])
        self.assertEqual(alternatives, [])
        self.assertIs(invalid, False)

    def test_candidate_evidence_must_not_overlap_accepted_candidate(self):
        text = "Please refund and exchange now"
        active, alternatives, invalid = split_conditional_intents(
            ["refund_request", "exchange"],
            {"refund_request": "conditional", "exchange": "conditional"},
            {
                "refund_request": "refund and exchange",
                "exchange": "exchange",
            },
            text,
        )

        self.assertEqual(active, [])
        self.assertEqual(
            alternatives,
            [{"code": "refund_request", "start": 7, "end": 26}],
        )
        self.assertIs(invalid, True)

    def test_duplicate_quote_across_candidates_rejects_later_candidate(self):
        active, alternatives, invalid = split_conditional_intents(
            ["refund_request", "exchange"],
            {"refund_request": "conditional", "exchange": "conditional"},
            {"refund_request": "refund", "exchange": "refund"},
            "refund",
        )

        self.assertEqual(active, [])
        self.assertEqual(
            alternatives,
            [{"code": "refund_request", "start": 0, "end": 6}],
        )
        self.assertIs(invalid, True)

    def test_adjacent_non_overlapping_candidates_are_both_accepted(self):
        active, alternatives, invalid = split_conditional_intents(
            ["refund_request", "exchange"],
            {"refund_request": "conditional", "exchange": "conditional"},
            {"refund_request": "refund", "exchange": "exchange"},
            "refund exchange",
        )

        self.assertEqual(active, [])
        self.assertEqual(
            alternatives,
            [
                {"code": "refund_request", "start": 0, "end": 6},
                {"code": "exchange", "start": 7, "end": 15},
            ],
        )
        self.assertIs(invalid, False)

    def test_invalid_candidate_does_not_reserve_its_span(self):
        active, alternatives, invalid = split_conditional_intents(
            ["refund_request", "exchange"],
            {"refund_request": "conditional", "exchange": "conditional"},
            {"refund_request": "missing", "exchange": "exchange"},
            "exchange",
        )

        self.assertEqual(active, [])
        self.assertEqual(
            alternatives,
            [{"code": "exchange", "start": 0, "end": 8}],
        )
        self.assertIs(invalid, True)

    def test_non_candidate_evidence_overlap_is_not_checked(self):
        active, alternatives, invalid = split_conditional_intents(
            ["order_status", "refund_request"],
            {"order_status": "primary", "refund_request": "conditional"},
            {"order_status": "refund", "refund_request": "refund"},
            "refund",
        )

        self.assertEqual(active, ["order_status"])
        self.assertEqual(
            alternatives,
            [{"code": "refund_request", "start": 0, "end": 6}],
        )
        self.assertIs(invalid, False)

    def test_multilingual_quotes_use_offsets_without_keyword_checks(self):
        text = "请先处理退款，再安排换货。"
        quotes = {
            "refund_request": "请先处理退款",
            "exchange": "再安排换货",
        }

        active, alternatives, invalid = split_conditional_intents(
            ["refund_request", "exchange"],
            {"refund_request": "conditional", "exchange": "conditional"},
            quotes,
            text,
        )

        self.assertEqual(active, [])
        self.assertIs(invalid, False)
        self.assertEqual(len(alternatives), 2)
        for item in alternatives:
            self.assertEqual(
                text[item["start"] : item["end"]],
                quotes[item["code"]],
            )

    def test_function_is_pure_and_does_not_mutate_inputs(self):
        intents = ["refund_request", "order_status"]
        roles = {"refund_request": "conditional", "order_status": "primary"}
        quotes = {"refund_request": "refund"}
        text = "refund"

        original_intents = copy.deepcopy(intents)
        original_roles = copy.deepcopy(roles)
        original_quotes = copy.deepcopy(quotes)

        first = split_conditional_intents(intents, roles, quotes, text)
        second = split_conditional_intents(intents, roles, quotes, text)

        self.assertEqual(first, second)
        self.assertEqual(intents, original_intents)
        self.assertEqual(roles, original_roles)
        self.assertEqual(quotes, original_quotes)
        self.assertIsNot(first[0], intents)

        first[0].append("mutated")
        self.assertEqual(intents, original_intents)

    def test_alternatives_never_contain_quote_text_or_extra_fields(self):
        text = "refund"
        active, alternatives, invalid = split_conditional_intents(
            ["refund_request"],
            {"refund_request": "conditional"},
            {"refund_request": "refund"},
            text,
        )

        self.assertEqual(active, [])
        self.assertIs(invalid, False)
        self.assertEqual(len(alternatives), 1)
        item = alternatives[0]
        self.assertEqual(set(item), {"code", "start", "end"})
        self.assertNotIn("quote", item)
        self.assertNotIn("text", item)
        self.assertNotIn("evidence", item)
        self.assertIsInstance(item["code"], str)
        self.assertIsInstance(item["start"], int)
        self.assertIsInstance(item["end"], int)

    def test_conditional_role_ignores_surrounding_whitespace_and_case(self):
        text = "I want a refund"
        for role in ("conditional", " Conditional ", "CONDITIONAL", "\tCoNdItIoNaL\n"):
            with self.subTest(role=role):
                active, alternatives, invalid = split_conditional_intents(
                    ["refund_request", "order_status"],
                    {" refund_request ": role, "order_status": "primary"},
                    {"refund_request": text},
                    text,
                )
                self.assertEqual(active, ["order_status"])
                self.assertEqual(
                    alternatives,
                    [{"code": "refund_request", "start": 0, "end": len(text)}],
                )
                self.assertIs(invalid, False)


class ParseClassificationConditionalTests(unittest.TestCase):
    def _parse(self, payload, text):
        return parse_classification(json.dumps(payload), text, use_v9=True)

    def test_normal_separation_keeps_active_intent_and_records_alternative(self):
        text = "I want a refund. Where is my order?"
        result = self._parse(
            {
                "primary_category": "logistics",
                "intents": ["tracking_request", "refund_request"],
                "intent_roles": {
                    "tracking_request": "request",
                    "refund_request": "conditional",
                },
                "intent_quotes": {
                    "tracking_request": "Where is my order?",
                    "refund_request": "I want a refund",
                },
                "confidence": 0.9,
            },
            text,
        )

        self.assertEqual(result["primary_category"], "logistics")
        self.assertEqual(result["intents"], ["tracking_request"])
        self.assertEqual(
            result["conditional_intents"],
            [{"code": "refund_request", "start": 0, "end": 15}],
        )
        self.assertEqual(result["review_reason"], "conditional_request")
        span = result["intent_evidence"]["tracking_request"]
        self.assertEqual(
            text[span["start"] : span["end"]], "Where is my order?"
        )

    def test_active_and_alternative_evidence_overlap_is_rejected(self):
        text = "Please refund and exchange now."
        result = self._parse(
            {
                "primary_category": "returns_refund",
                "intents": ["exchange", "refund_request"],
                "intent_roles": {
                    "exchange": "request",
                    "refund_request": "conditional",
                },
                "intent_quotes": {
                    "exchange": "exchange",
                    "refund_request": "refund and exchange",
                },
                "confidence": 0.9,
            },
            text,
        )

        self.assertEqual(result["primary_category"], "returns_refund")
        self.assertEqual(result["intents"], ["exchange"])
        self.assertEqual(result["review_reason"], "missing_or_invalid_evidence")
        self.assertEqual(result["conditional_intents"], [])

    def test_only_alternative_routes_to_manual_review(self):
        text = "I want a refund."
        result = self._parse(
            {
                "primary_category": "returns_refund",
                "intents": ["refund_request"],
                "intent_roles": {"refund_request": "conditional"},
                "intent_quotes": {"refund_request": "I want a refund"},
                "confidence": 0.9,
            },
            text,
        )

        self.assertEqual(result["primary_category"], "needs_review")
        self.assertEqual(result["intents"], ["other"])
        self.assertEqual(result["review_reason"], "conditional_request")
        self.assertEqual(
            result["conditional_intents"],
            [{"code": "refund_request", "start": 0, "end": 15}],
        )

    def test_risk_intent_marked_conditional_is_still_flagged(self):
        text = "I will file a chargeback. I want a refund."
        result = self._parse(
            {
                "primary_category": "payment_dispute",
                "intents": ["chargeback", "refund_request"],
                "intent_roles": {
                    "refund_request": "request",
                    "chargeback": "conditional",
                },
                "intent_quotes": {
                    "refund_request": "I want a refund",
                    "chargeback": "file a chargeback",
                },
                "confidence": 0.9,
            },
            text,
        )

        self.assertEqual(result["primary_category"], "payment_dispute")
        self.assertEqual(result["intents"], ["chargeback", "refund_request"])
        self.assertIn("intent:chargeback", result["red_line_reasons"])
        self.assertEqual(result["review_reason"], "missing_or_invalid_evidence")
        self.assertEqual(result["conditional_intents"], [])


if __name__ == "__main__":
    unittest.main()
