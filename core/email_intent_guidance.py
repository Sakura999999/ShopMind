"""Retrieve at most two static distinctions. A match never asserts an intent."""
import re

from core.performance import record_event


def _pattern(latin: str, chinese: str) -> re.Pattern:
    # Keep e.g. "border" from matching "order". Chinese words need no spaces.
    return re.compile(rf"\b(?:{latin})\b|(?:{chinese})", re.IGNORECASE)


# First match has priority. Neither case data nor matched text enters these hints.
_RULES = {
    "payment_risk": (
        _pattern(
            r"chargebacks?|disput\w*|unauthori[sz]\w*|fraud\w*|charged twice|double charged|duplicate charges?"
            r"|contracargos?|no autorizad\w*|cargo duplicado|obehörig\w*|bedräger\w*|dubbeldebiter\w*|banktvist",
            "拒付|盗刷|欺诈|未授权|重复扣款|银行争议|银行申诉",
        ),
        "Keep actual payment risk alongside other requests. Bank involvement alone does not prove a "
        "chargeback. Distinguish unapproved charges from explicit fraud allegations and duplicate charges.",
    ),
    "response_vs_resolution": (
        _pattern(
            r"repl\w*|respond\w*|responses?|unanswered|ignored|unresolved|not resolved|no answer|heard (?:nothing|back)"
            r"|sin respuesta|no respond\w*|sin resolver|svar\w*|olöst|inte löst",
            "回信|回复|答复|未解决|没解决|反复联系|没人理",
        ),
        "Waiting for an answer, even after reminders, means slow_response. Use unresolved_issue for "
        "failed resolution attempts, not merely unanswered mail.",
    ),
    "returns_exchange": (
        _pattern(
            r"exchang\w*|return\w*|sizes?|sizing|fits?|devol\w*|cambi\w*|tallas?|retur\w*|byt\w*|storlek\w*",
            "退货|换货|退换|尺码|尺寸|不合身",
        ),
        "Exchange steps alone mean exchange. Asking if/how to return means return_instructions. "
        "Keep a separate fit problem as size_fit after the request. A fallback remedy is not an extra request.",
    ),
    "refund_new_vs_old": (
        _pattern(
            r"refund\w*|money back|reimburs\w*|reembols\w*|återbetal\w*|pengarna tillbaka",
            "退款|退钱|退费|返款",
        ),
        "Chasing a refund already requested or promised means refund_status even when asking for payment now. "
        "A new request is refund_request. Disputed deductions mean refund_amount_dispute.",
    ),
    "logistics_anomaly": (
        _pattern(
            r"(?:not|never|n['’]t) (?:received|arrived|shipped)|(?:has|have|did)n['’]t (?:receive\w*|arrive\w*)"
            r"|track\w*|delivered|overdue|delay\w*|no (?:ha )?lleg\w*|seguimiento|retras\w*"
            r"|inte (?:fått|kommit|levererats)|spår\w*|försen\w*",
            "未收到|没收到|没到货|没发货|查不到|签收|追踪|物流|延误|逾期",
        ),
        "Non-arrival alone or broken tracking is logistics/other. Require stale scans for no_tracking_update, "
        "lateness for delay, and a delivery confirmation plus non-receipt for delivered_not_received.",
    ),
    "logistics_query": (
        _pattern(
            r"orders?|track\w*|packages?|parcels?|shipp\w*|ships?|dispatch\w*|deliver\w*|arriv\w*|shipments?"
            r"|countr\w*|worldwide|pedido\w*|env[ií]\w*|entreg\w*|paquete\w*|seguimiento"
            r"|beställning\w*|paket\w*|leveran\w*|frakt\w*|skick\w*|spår\w*",
            "订单|物流|快递|包裹|发货|运费|配送|到货|送达|追踪|发到|发往|寄到|寄往|寄送|目的地|国家|全球",
        ),
        "Order status, progress or location means tracking_request. Add delivery_estimate only for an "
        "explicit arrival-time question. Dispatch time or delivery costs alone are logistics/other.",
    ),
}


def guidance_ids(text: str, *, skip: tuple[str, ...] = ()) -> list[str]:
    matches = []
    for key, (pattern, _) in _RULES.items():
        if key in skip:
            continue
        if pattern.search(text):
            matches.append(key)
            if len(matches) == 2:
                break
    return matches


def local_guidance(text: str, *, skip: tuple[str, ...] = ()) -> str:
    keys = guidance_ids(text, skip=skip)
    for key in keys:
        record_event(f"email_hint_{key}")
    return "\n".join(_RULES[key][1] for key in keys)
