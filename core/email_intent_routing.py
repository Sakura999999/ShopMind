"""Select narrowly scoped clarification hints from semantic email candidates."""

from dataclasses import dataclass
from math import isfinite

ROUTING_VERSION = "email-intent-routing-v1"
SEMANTIC_SOURCE = "siliconflow/BAAI/bge-m3"
SECONDARY_CANDIDATE_LIMIT = 6
_MAX_HINTS = 2

# Initial thresholds for BGE-M3 cosine scores. A pair needs two strong scores
# near each other and near the strongest match for this email.
_MIN_SCORE = 0.60
_MAX_PAIR_GAP = 0.05
_TOP_WINDOW = 0.08


@dataclass(frozen=True)
class RoutingThresholds:
    """Immutable, validated thresholds used by the semantic routing decision."""

    min_score: float = _MIN_SCORE
    max_pair_gap: float = _MAX_PAIR_GAP
    top_window: float = _TOP_WINDOW

    def __post_init__(self) -> None:
        for name in ("min_score", "max_pair_gap", "top_window"):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not isfinite(value)
                or not 0 <= value <= 1
            ):
                raise ValueError(f"{name} must be a finite number between 0 and 1")
        if self.top_window < self.max_pair_gap:
            raise ValueError("top_window must be greater than or equal to max_pair_gap")

    def as_dict(self) -> dict[str, float]:
        return {
            "min_score": self.min_score,
            "max_pair_gap": self.max_pair_gap,
            "top_window": self.top_window,
        }


DEFAULT_THRESHOLDS = RoutingThresholds()

# Each rule has a stable ID, two intent codes, and a source-controlled example.
_CONFUSIONS = {
    "chargeback_vs_dispute": (
        "chargeback", "dispute",
        'chargeback refers to a specific chargeback with the issuer ("I filed a chargeback"). '
        'Use dispute for a charge challenged without more specific details ("I dispute this charge").',
    ),
    "dispute_vs_bank_dispute": (
        "dispute", "bank_dispute",
        'dispute is a customer challenging a charge ("I dispute this charge"). '
        'bank_dispute explicitly involves a bank opening or handling the dispute ("My bank opened a dispute").',
    ),
    "unauthorized_vs_fraud": (
        "unauthorized_transaction", "fraud",
        'unauthorized_transaction is an unapproved charge ("I did not authorize this charge"). '
        'fraud alleges fraud ("Someone used my identity to place a fraudulent order").',
    ),
    "duplicate_vs_unauthorized": (
        "duplicate_charge", "unauthorized_transaction",
        'duplicate_charge is multiple charges for one order ("I paid once but was charged twice for this order"). '
        'unauthorized_transaction is an unapproved charge ("I never approved that charge").',
    ),
    "request_vs_refund_status": (
        "refund_request", "refund_status",
        'refund_request asks to initiate a refund ("Please refund my purchase"). '
        'refund_status asks about a requested or promised refund ("When will my approved refund arrive?").',
    ),
    "status_vs_refund_amount": (
        "refund_status", "refund_amount_dispute",
        'refund_status asks about refund progress ("Has my refund gone through?"). '
        'refund_amount_dispute challenges the amount or deductions ("You refunded only half of what I paid").',
    ),
    "return_instructions_vs_refund_request": (
        "return_instructions", "refund_request",
        'return_instructions asks for return steps, address or label ("Where do I send the return?"). '
        'refund_request asks to receive money back ("I want my money back").',
    ),
    "return_instructions_vs_shipping_fee": (
        "return_instructions", "return_shipping_fee",
        'return_instructions asks for return steps or a label ("How do I print the return label?"). '
        'return_shipping_fee asks who pays postage or requests reimbursement ("Will you reimburse return postage?").',
    ),
    "quality_vs_damage": (
        "quality_defect", "damaged_item",
        'quality_defect is inherent to the item ("The zipper was sewn shut"). '
        'damaged_item comes from external force or transit ("The product was crushed in transit").',
    ),
    "wrong_vs_missing_item": (
        "wrong_item", "missing_item",
        'wrong_item means the product received differs from the order ("I received a blue shirt instead of red"). '
        'missing_item means a product is absent from a delivered parcel ("The parcel arrived without the belt").',
    ),
    "tracking_request_vs_no_update": (
        "tracking_request", "no_tracking_update",
        'tracking_request asks for a number or location ("Please send the tracking number"). '
        'no_tracking_update reports stale tracking ("Tracking has been stuck for a week").',
    ),
    "no_tracking_update_vs_delay": (
        "no_tracking_update", "delay",
        'no_tracking_update reports stale scans ("The tracking page has not changed in a week"). '
        'delay reports a postponement or missed deadline ("The promised delivery date passed").',
    ),
    "estimate_vs_delay": (
        "delivery_estimate", "delay",
        'delivery_estimate asks when the order is expected ("What day should it arrive?"). '
        'delay reports a postponement or missed deadline ("It was due yesterday and is late").',
    ),
    "delivered_vs_lost": (
        "delivered_not_received", "lost_parcel",
        'delivered_not_received requires a delivered scan and no parcel ("Tracking says delivered, but I have no parcel"). '
        'lost_parcel refers to loss in transit ("The carrier confirmed it was lost in transit").',
    ),
    "delivered_vs_missing_item": (
        "delivered_not_received", "missing_item",
        'delivered_not_received means a whole parcel marked delivered is missing ("Marked delivered, nothing arrived"). '
        'missing_item means part of the order is absent ("The box arrived, but the shoes are missing").',
    ),
    "slow_response_vs_unresolved": (
        "slow_response", "unresolved_issue",
        'slow_response concerns reply time ("Support took a week to reply"). '
        'unresolved_issue concerns an issue that persists despite prior contact ("I have emailed three times and the issue remains").',
    ),
    "legal_vs_consumer_protection": (
        "legal_action", "consumer_protection",
        'legal_action refers to legal steps or threats ("I will file a lawsuit"). '
        'consumer_protection refers to reporting to a consumer or regulatory authority ("I will report this to the consumer authority").',
    ),
}


def confusion_guidance(expected: str, predicted: str) -> tuple[str, str] | None:
    """Return the rule ID and fixed clarification for a known confusion pair."""
    pair = {expected, predicted}
    for rule_id, (left, right, guidance) in _CONFUSIONS.items():
        if pair == {left, right}:
            return rule_id, guidance
    return None


def secondary_routing_trace(
    source: str,
    ranked: list[tuple[str, float]],
    *,
    scope_score: float | None = None,
    thresholds: RoutingThresholds | None = None,
) -> dict:
    """Summarize ranked concrete intents and the decision for the prompt."""
    if thresholds is None:
        thresholds = DEFAULT_THRESHOLDS
    elif not isinstance(thresholds, RoutingThresholds):
        raise TypeError("thresholds must be a RoutingThresholds instance")
    ranked = ranked[:SECONDARY_CANDIDATE_LIMIT]
    # Margin describes the top two distinct intent codes, regardless of whether
    # either participates in a selected confusion pair.
    margin = round(ranked[0][1] - ranked[1][1], 4) if len(ranked) >= 2 else None
    rules, reason = _select_rules(source, ranked, scope_score, thresholds=thresholds)
    return {
        "version": ROUTING_VERSION,
        "candidates": [{"intent": intent, "score": round(score, 4)} for intent, score in ranked],
        "margin": margin,
        "scope_score": scope_score,
        "thresholds": thresholds.as_dict(),
        "hints_applied": bool(rules),
        "reason": reason,
        "rules": rules,
    }


def _select_rules(
    source: str,
    ranked: list[tuple[str, float]],
    scope_score: float | None,
    *,
    thresholds: RoutingThresholds | None = None,
) -> tuple[list[str], str]:
    if thresholds is None:
        thresholds = DEFAULT_THRESHOLDS
    elif not isinstance(thresholds, RoutingThresholds):
        raise TypeError("thresholds must be a RoutingThresholds instance")
    if source != SEMANTIC_SOURCE:
        return [], "local_ngram" if source == "local-ngram" else "embedding_unavailable"
    if len(ranked) < 2 or ranked[1][1] < thresholds.min_score:
        return [], "low_signal"
    top_score = ranked[0][1]
    if scope_score is not None and top_score - scope_score <= thresholds.max_pair_gap:
        return [], "scope_conflict"
    if top_score - ranked[1][1] > thresholds.max_pair_gap:
        return [], "clear_margin"

    scores = dict(ranked)
    matches = []
    for rule, (left, right, _) in _CONFUSIONS.items():
        if left not in scores or right not in scores:
            continue
        floor = min(scores[left], scores[right])
        gap = abs(scores[left] - scores[right])
        if (
            floor >= thresholds.min_score
            and top_score - floor <= thresholds.top_window
            and gap <= thresholds.max_pair_gap
        ):
            matches.append((rule, floor, gap))

    matches.sort(key=lambda match: (-match[1], match[2]))
    return [rule for rule, _, _ in matches[:_MAX_HINTS]], "applied" if matches else "no_known_confusion"


def routing_hints(embedding: dict | None) -> str:
    """Render only source-controlled guidance from a semantic routing trace."""
    if not embedding or embedding.get("source") != SEMANTIC_SOURCE:
        return ""
    secondary = embedding.get("secondary")
    if (
        not isinstance(secondary, dict)
        or secondary.get("version") != ROUTING_VERSION
        or secondary.get("hints_applied") is not True
        or secondary.get("reason") != "applied"
    ):
        return ""
    rules = secondary.get("rules")
    if not isinstance(rules, list) or len(rules) > _MAX_HINTS:
        return ""
    if any(not isinstance(rule, str) or rule not in _CONFUSIONS for rule in rules):
        return ""
    return "\n".join(f"- {_CONFUSIONS[rule][2]}" for rule in rules)
