"""Multilingual examples for advisory email intent retrieval."""
import asyncio
from functools import lru_cache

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


@lru_cache(maxsize=1)
def _encoder():
    return IntentEmbedding()


async def email_intent_candidates(text):
    with measure_stage("email_embedding"):
        try:
            groups, query, source = await asyncio.wait_for(
                _encoder().vectors(text, EXAMPLES, IntentRecognizer._local_embedding),
                timeout=1.5,
            )
        except TimeoutError:
            return {"source": "unavailable", "reason": "timeout", "candidates": []}

        ranked = sorted(
            ((category, max(_cosine(query, vector) for vector in vectors))
             for category, vectors in groups.items()),
            key=lambda result: result[1],
            reverse=True,
        )
        return {
            "source": source,
            "candidates": [{"category": category, "score": round(score, 4)} for category, score in ranked[:2]],
            "margin": round(ranked[0][1] - ranked[1][1], 4),
        }
