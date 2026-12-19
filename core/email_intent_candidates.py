"""Multilingual examples for advisory email intent retrieval."""
import asyncio
from functools import lru_cache
from math import isfinite
from time import monotonic

from core.email_intent_examples import SECONDARY_EXAMPLES
from core.email_intent_routing import SEMANTIC_SOURCE, RoutingThresholds, secondary_routing_trace
from core.intent_classify import PRIMARY_CATEGORIES, SECONDARY_BY_PRIMARY
from core.intent_embedding import IntentEmbedding
from core.intent_recognizer import IntentRecognizer, _cosine
from core.performance import measure_stage

EXAMPLES = {
    "payment_dispute": (
        "I did not authorize this card payment and will dispute it with my bank.",
        "Jag känner inte igen kortköpet och vill bestrida betalningen.",
        "No autoricé este cargo y voy a reclamarlo a mi banco.",
        "我没有授权这笔扣款，我要向银行申诉。",
    ),
    "returns_refund": (
        "The size is wrong. How do I return the item and get a refund?",
        "Storleken passar inte. Hur returnerar jag varan och får pengarna tillbaka?",
        "La talla no me queda. Quiero devolver el pedido y recibir un reembolso.",
        "尺码不合适，我想退货退款。",
    ),
    "logistics": (
        "When will my parcel arrive? The tracking hasn't changed.",
        "När kommer mitt paket? Spårningen har inte uppdaterats.",
        "¿Cuándo llegará mi paquete? El seguimiento no se actualiza.",
        "快递什么时候到？物流信息一直没更新。",
    ),
    "complaint_experience": (
        "Your support team was rude and took days to answer.",
        "Kundtjänsten var otrevlig och det tog flera dagar att få svar.",
        "El servicio al cliente fue grosero y tardó varios días en contestar.",
        "客服态度不好，等了好几天才回复。",
    ),
    "out_of_scope": (
        "Thank you for the update!",
        "Tack för uppdateringen!",
        "¡Gracias por la información!",
        "谢谢你的回复！",
    ),
}

# Retain an out-of-scope control in the new index. It is used for the
# compatible primary ranking and suppresses advice on possible non-requests.
_SECONDARY_TEMPLATES = {**SECONDARY_EXAMPLES, "out_of_scope": EXAMPLES["out_of_scope"]}
_LEGACY_TIMEOUT = 1.5
# A cold semantic index requires multiple example batches before encoding the query.
_SECONDARY_TIMEOUT = 3.0
_SECONDARY_TIMEOUT_COOLDOWN = 60.0


@lru_cache(maxsize=2)
def _encoder(secondary=False):
    return IntentEmbedding()


async def email_intent_candidates(text, *, secondary=False, thresholds: RoutingThresholds | None = None, shadow_thresholds: RoutingThresholds | None = None):
    with measure_stage("email_embedding"):
        encoder = _encoder(secondary)
        local_embed = IntentRecognizer._local_embedding
        try:
            if secondary:
                async with asyncio.timeout(_SECONDARY_TIMEOUT):
                    groups, query, source = await encoder.vectors(text, _SECONDARY_TEMPLATES, local_embed)
            else:
                groups, query, source = await asyncio.wait_for(
                    encoder.vectors(text, EXAMPLES, local_embed), timeout=_LEGACY_TIMEOUT
                )
        except TimeoutError:
            failure = {"source": "unavailable", "reason": "timeout", "candidates": []}
            if secondary:
                # A cancelled remote batch can already have been billed. Keep
                # subsequent requests from immediately restarting a cold index.
                encoder.retry_at = monotonic() + _SECONDARY_TIMEOUT_COOLDOWN
                encoder.last_error = "timeout"
                failure["secondary"] = secondary_status("timeout")
            return failure

        if secondary:
            return _secondary_candidates(groups, query, source, thresholds=thresholds, shadow_thresholds=shadow_thresholds)
        scores = {category: max(_cosine(query, vector) for vector in vectors) for category, vectors in groups.items()}
        return _primary_trace(source, scores)


def secondary_status(reason: str) -> dict:
    return {**secondary_routing_trace("unavailable", []), "reason": reason}


def _secondary_candidates(groups, query, source, *, thresholds=None, shadow_thresholds=None):
    scores = {code: max(_cosine(query, vector) for vector in vectors) for code, vectors in groups.items()}
    if not all(isfinite(score) for score in scores.values()):
        raise ValueError("invalid_intent_score")
    scope_score = scores.pop("out_of_scope")
    primary_scores = {"out_of_scope": scope_score}
    for category in PRIMARY_CATEGORIES:
        eligible = SECONDARY_BY_PRIMARY[category].intersection(scores)
        if eligible:
            primary_scores[category] = max(scores[intent] for intent in eligible)
    ranked = sorted(scores.items(), key=lambda result: result[1], reverse=True)
    trace = _primary_trace(source, primary_scores)
    trace["secondary"] = secondary_routing_trace(source, ranked, scope_score=scope_score, thresholds=thresholds)
    if shadow_thresholds is not None and source == SEMANTIC_SOURCE:
        # Reuse the unrounded ranking. Only the live decision can supply prompt hints.
        shadow = secondary_routing_trace(source, ranked, scope_score=scope_score, thresholds=shadow_thresholds)
        trace["secondary_shadow"] = {key: shadow[key] for key in ("thresholds", "rules", "reason")}
    return trace


def _primary_trace(source, scores):
    ranked = sorted(scores.items(), key=lambda result: result[1], reverse=True)
    return {
        "source": source,
        "candidates": [{"category": category, "score": round(score, 4)} for category, score in ranked[:2]],
        "margin": round(ranked[0][1] - ranked[1][1], 4),
    }
