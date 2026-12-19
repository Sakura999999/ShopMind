"""Versioned ecommerce boundaries. Retrieval advises without restricting the taxonomy."""
import re

from core.email_intent_guidance import local_guidance
from core.email_intent_prompt_v6 import build_v6_prompt


_BOUNDARIES = """Decide from the current body even if short. Inspect each clause and product. Never combine other with a specific code.
- For every specific code set intent_roles to request (current action), cause (supporting problem), risk (real escalation), conditional or unknown (unclear). Never infer an action from a cause. Only alternative refund_request, exchange or return_instructions can be conditional, with their own quote, never primary. "Trace it or refund me" keeps tracking_request plus conditional refund_request. Never lower actual risks. Filed bank disputes precede generic fraud.
- Pure notices, pitches and pre-sale pricing or ordering are out_of_scope. Third-party copyright/IP takedown demands about ads or pages without a customer transaction are out_of_scope with ["other"], no quotes or roles, even if threatening litigation or authorities. Screen risk independently. Keep customer legal threats as risk, never conditional. A signature or unresolved reference needs_review.
- Different item or size sent than ordered = wrong_item. Keep a separate fit issue too. Poor performance or workmanship = quality_defect. A wish to return, asking permission, steps or a return address = return_instructions before causes. Exclude refused, hypothetical, completed returns and exchange alone. Add refund_request only if money back or credit is requested.
- Parcel not yet arrived or repeatedly checking an empty mailbox = delay even without a deadline. Exclude ordinary waiting, ETA questions alone, unshipped orders, missing emails and waiting for replies. Marked delivered but absent = delivered_not_received instead. Existing broken tracking link, unusable tracking or stalled scans = no_tracking_update. Asking for location or a tracking number = tracking_request. Keep distinct arrival-time requests."""

_V9_OUTPUT = (
    '{"primary_category":"<category>","intents":["<code>"],'
    '"intent_roles":{"<code>":"request|cause|risk|conditional|unknown"},'
    '"intent_quotes":{"<code>":"<verbatim short quote>"},'
    '"language":"<ISO 639-1 or und>","confidence":0.0,"sub_tags":[],"rationale":""}'
)



_PAYMENT = re.compile(
    r"\b(?:banks?|issuer|payment|paypal|card|credit|disput\w*|scam\w*|fraud\w*|chargeback\w*"
    r"|banco|tarjeta|banken|kortet|bedrägeri)\b|银行|支付|诈骗|银行卡|拒付|盗刷|未授权|重复扣款",
    re.IGNORECASE,
)
_REPLACEMENT = re.compile(
    r"\b(?:replac\w*|reship\w*|send another|reemplaz\w*|reenvi\w*|ersätt\w*|skicka en ny)\b|补发|重发|重新寄",
    re.IGNORECASE,
)
_SHORT_LIMIT = 45
_CANCEL = r"(?:\b(?:cancel\w*|anul\w*|avbok\w*|avbeställ\w*|annull\w*|avbryt\w*)\b|取消|撤单)"
_CONDITION = r"(?:\b(?:if|unless|in case|si|a menos que|om|ifall|såvida)\b|如果|若|除非|否则|的话)"
_CONDITION_MARKER = re.compile(_CONDITION, re.IGNORECASE)
_REFUND = re.compile(r"\b(?:refund\w*|reembols\w*|återbetal\w*)\b|退款", re.IGNORECASE)
_SAME_CLAUSE = r"[^.!?。！？\n]{0,90}"
_CONDITIONAL_CANCEL = re.compile(
    f"{_CANCEL}{_SAME_CLAUSE}{_CONDITION}|{_CONDITION}{_SAME_CLAUSE}{_CANCEL}",
    re.IGNORECASE,
)
_PERFORMANCE_COMPLAINT = re.compile(
    r"\b(?:(?:doesn[’']?t|won[’']?t|not|stopped)\s+work(?:ing)?|defective|faulty|poor quality)\b"
    r"|\b(?:not|isn[’']?t|doesn[’']?t)\b[^.!?\n]{0,65}\b(?:advertis\w*|described|promised)\b"
    r"|\b(?:advertis(?:e|ed)|describ(?:e|ed))\s+(?:it|this|the product)\s+as\b"
    r"|\b(?:no funciona\w*|defectuos[oa]|no es como se anunci\w*|fungerar inte|funkar inte|inte som annonserat)\b"
    r"|无法使用|无法正常|不能用|不起作用|不符合描述|与.{0,6}(?:宣传|描述)不符|货不对板|质量差",
    re.IGNORECASE,
)
_RETURN = re.compile(
    r"\b(?:send(?:ing)? (?:it |them )?back|devolv\w*|devoluci[oó]n\w*|retur\w*"
    r"|skicka(?:r)? tillbaka)\b|退货|退回|寄回|退掉|退还",
    re.IGNORECASE,
)
_RETURN_CREDIT = re.compile(
    r"\b(?:money back|credit|reimburs\w*|pengarna tillbaka)\b|退钱|退费|返款",
    re.IGNORECASE,
)
_SHIPMENT = re.compile(
    r"\b(?:parcel\w*|package\w*|ship\w*|track\w*|deliver\w*|arriv\w*|eta"
    r"|paquete\w*|seguimiento|entreg\w*|lleg\w*|paket\w*|leveran\w*|spår\w*)\b"
    r"|快递|包裹|物流|配送|追踪|到货|送达|运单",
    re.IGNORECASE,
)
_QUERY = re.compile(
    r"\b(?:where|when|eta|how long|d[oó]nde|cu[aá]ndo|var|n[aä]r)\b"
    r"|到哪|在哪|什么时候|何时|多久|查询",
    re.IGNORECASE,
)


_SERVICE_SUBJECT = re.compile(
    r"(?:\b(?:tracking|link|website|checkout|coupon|enlace|seguimiento|spårning\w*|länk)\b|物流|追踪|链接|网址)"
    r"[^.!?。！？,，\n]{0,24}$",
    re.IGNORECASE,
)


def _product_problem(text):
    # A broken tracking link is not a malfunction of the purchased item.
    for match in _PERFORMANCE_COMPLAINT.finditer(text):
        if not _SERVICE_SUBJECT.search(text, max(0, match.start() - 48), match.start()):
            return True
    return False


def _boundary_hints(text):
    """These matches add distinctions, never intent labels or risk decisions."""
    if _PAYMENT.search(text):
        yield (
            "Payment evidence: contacting the bank to report a scam or contest a charge, even as a stated plan, "
            "means bank_dispute before fraud. Check each independently: keep fraud for scam accusations "
            "and slow_response for unanswered messages, each with its own quote. A bank inquiry, payment "
            "method or notifying a provider of a return alone is not a dispute."
        )
    if _SHIPMENT.search(text) and _QUERY.search(text):
        yield (
            "Logistics query: retain both tracking_request (where) and delivery_estimate (when) if asked. "
            "Waiting plus an ETA question alone is delivery_estimate only. Unclear location or an unhelpful "
            "scan is not no_tracking_update. Require separate evidence for each anomaly: overdue or explicit "
            "non-arrival for delay, failed tracking or stalled scans for no_tracking_update."
        )
    if _RETURN.search(text) and (_REFUND.search(text) or _RETURN_CREDIT.search(text)):
        yield (
            "Return for refund: if returning is merely how to get a refund, use refund_request without "
            "return_instructions. Keep both for independent requests, with return_instructions first for "
            "permission, address, steps or label. Preserve separate causes and existing refund status."
        )
    if _REPLACEMENT.search(text):
        yield (
            "Replacement of a missing shipment means reshipment, not exchange. No reshipment code exists. "
            "Keep any offered refund as conditional, with its own exact quote."
        )
    if 0 < len(text.strip()) <= _SHORT_LIMIT:
        yield (
            "Very short body: greetings (even with a name or mobile signature) and praise alone "
            "(including a rating) are out_of_scope. Use needs_review for a signature alone, gibberish or unresolved "
            "references. Keep real requests, contextual replies and risks."
        )
    if _CONDITION_MARKER.search(text) and _REFUND.search(text):
        yield (
            'Separate current action from a possible future remedy. For a request to locate a parcel '
            'with a refund ONLY if it turns out to be lost, use logistics, '
            'intents=["tracking_request","refund_request"], '
            'intent_roles={"tracking_request":"request","refund_request":"conditional"}. '
            'Quote the condition and remedy together. A hypothetical loss is not a lost_parcel report. '
            'When loss is confirmed or the refund is already requested unconditionally, keep the real request active.'
        )
    if _CONDITIONAL_CANCEL.search(text):
        yield (
            "Conditional cancellation has no separate code. Keep the actual request. "
            "Never append other to a specific code or infer a refund from cancellation alone."
        )
    if _product_problem(text):
        yield (
            "When citing a product problem, copy one short contiguous phrase exactly, "
            "including original spelling and punctuation. Never paraphrase or join fragments."
        )


def build_v9_prompt(mapping, text, subject, language, policy_prompt, reply_context, candidate_hints):
    guidance = "" if candidate_hints else local_guidance(text, skip=("logistics_anomaly",))
    trusted = "\n".join(
        part for part in (mapping, _BOUNDARIES, *_boundary_hints(text), guidance) if part
    )
    return build_v6_prompt(trusted, text, subject, language, policy_prompt, reply_context, candidate_hints, output=_V9_OUTPUT)
