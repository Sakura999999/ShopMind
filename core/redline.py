"""
红线规则层：强制人工的高风险判定。

这一层刻意独立于意图识别的三路投票（LLM / Embedding / Pattern），原因有三：

1. **合规底线不能被概率否决。** 加权投票里任何一路都可能把「我要找律师」判成
   普通投诉，只要另外两路置信度更高。拒付、法律、人身安全这类判断一旦漏判，
   代价不是准确率下降，而是实际损失。
2. **必须可解释、可审计。** 每条命中都要能说清是哪个词触发的，运营和合规
   才能复核。LLM 的 reasoning 做不到这一点。
3. **必须零延迟。** 规则命中在微秒级，不需要等 LLM 返回。

设计要点：
- 命中即锁定，调用方不得再用分类结果覆盖。
- 多语言覆盖：客户主要使用英语、瑞典语、西班牙语，规则表按语言分组。
- 区分「强命中」和「弱命中」：强命中直接升级人工；弱命中只打标记，
  交给上层结合上下文判断，避免「我看到一个律师在电视上」这类误伤。
- 否定句处理：``not a lawyer`` 这类表述不应触发，但 ``I will contact
  my lawyer`` 必须触发，所以按「短语整体匹配」而不是单词匹配。
"""
import re
import unicodedata
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple


class RedlineCategory(Enum):
    """红线类别。顺序即严重度，数值越大越严重。"""

    NONE = 0
    COMPLAINT_ESCALATION = 1   # 强烈投诉、公开曝光威胁
    DELIVERED_NOT_RECEIVED = 2 # 已签收未收到
    SAFETY = 3                 # 人身安全、过敏、受伤
    CHARGEBACK = 4             # 拒付、支付争议
    LEGAL = 5                  # 法律、监管、律师


class RedlineSeverity(Enum):
    """命中强度。STRONG 直接升级人工，WEAK 只打标记。"""

    NONE = 0
    WEAK = 1
    STRONG = 2


@dataclass
class RedlineHit:
    """单条规则命中记录。"""

    category: RedlineCategory
    severity: RedlineSeverity
    rule_id: str
    matched_text: str
    language: str


@dataclass
class RedlineResult:
    """红线判定结果。"""

    triggered: bool
    highest_category: RedlineCategory
    severity: RedlineSeverity
    hits: List[RedlineHit] = field(default_factory=list)
    languages: List[str] = field(default_factory=list)

    @property
    def must_escalate(self) -> bool:
        """是否必须升级人工。任何 STRONG 命中都要求人工。"""
        return self.triggered and self.severity is RedlineSeverity.STRONG

    def summary(self) -> str:
        """给运营看的一行摘要。"""
        if not self.triggered:
            return ""
        parts = [f"{h.category.name}:{h.matched_text}" for h in self.hits]
        return f"[{self.highest_category.name}/{self.severity.name}] " + "; ".join(parts)


# ── 规则表 ────────────────────────────────────────────────────────────────
#
# 每条规则是 (rule_id, 正则, 严重度)。正则按「短语」写，避免单词误伤。
# 语言分组只是为了让命中结果能标注语言，匹配时全部合并执行。

_STRONG = RedlineSeverity.STRONG
_WEAK = RedlineSeverity.WEAK

_RULES: Dict[RedlineCategory, Dict[str, List[Tuple[str, str, RedlineSeverity]]]] = {
    RedlineCategory.CHARGEBACK: {
        "en": [
            ("cb_en_dispute", r"\b(chargeback|charge[\s-]?back)\b", _STRONG),
            ("cb_en_dispute_verb", r"\b(i|we)\s+(will|'ll|am going to|want to)\s+dispute\b", _STRONG),
            ("cb_en_bank_dispute", r"\bbank\s+dispute\b", _STRONG),
            ("cb_en_unauthorized", r"\bunauthori[sz]ed\s+(charge|transaction|payment)\b", _STRONG),
            ("cb_en_fraud_claim", r"\b(report|claim|reporting)\s+(it\s+as\s+)?fraud\b", _STRONG),
            ("cb_en_card_dispute", r"\bdispute\s+(the\s+)?(charge|transaction|payment)\b", _STRONG),
            # 「向银行/信用卡公司提出争议」是明确的拒付意图，比裸 dispute 强得多。
            ("cb_en_open_dispute", r"\b(open|file|raise|start|lodge)\s+(a\s+)?dispute\b", _STRONG),
            ("cb_en_dispute_with", r"\bdispute\b.*\b(with|to)\s+(my|the|your)?\s*(bank|credit\s+card|card\s+company|card\s+issuer|paypal|stripe)\b", _STRONG),
            ("cb_en_weak_dispute", r"\bdispute\b", _WEAK),
        ],
        "it": [
            ("cb_it_card_cloned", r"\bcarta(?:\s+di\s+(?:credito|debito))?\s+(?:è\s+(?:stata\s+)?|era\s+(?:stata\s+)?)clonata\b", _STRONG),
        ],
        "sv": [
            ("cb_sv_aterkrav", r"\b(återkrav|aterkrav|kortreklamation)\b", _STRONG),
            ("cb_sv_bestrida", r"\b(bestrida|bestrider)\s+(betalning\w*|transaktion\w*|belopp\w*|faktura\w*|köpet|kopet)\b", _STRONG),
            ("cb_sv_obehorig", r"\b(obehörig|obehorig)\s+(betalning|transaktion)\b", _STRONG),
            ("cb_sv_bedrageri", r"\b(bedrägeri|bedrageri)\b", _STRONG),
        ],
        "es": [
            ("cb_es_contracargo", r"\b(contracargo|contracargos)\b", _STRONG),
            ("cb_es_disputa", r"\b(disputa|disputar)\s+(el\s+)?(cargo|cobro|pago|transacción|transaccion)\b", _STRONG),
            ("cb_es_no_autorizado", r"\b(no\s+autorizado|cargo\s+no\s+reconocido|transacción\s+no\s+reconocida)\b", _STRONG),
            ("cb_es_fraude", r"\b(fraude|denunciar\s+fraude)\b", _STRONG),
        ],
    },
    RedlineCategory.LEGAL: {
        "en": [
            ("lg_en_lawyer", r"\b(my|our|a|the)\s+(lawyer|attorney|solicitor|legal\s+counsel)\b", _STRONG),
            ("lg_en_legal_action", r"\b(legal\s+action|take\s+legal|legal\s+proceedings|lawsuit|sue\s+(you|the\s+company))\b", _STRONG),
            ("lg_en_consumer_protection", r"\b(consumer\s+protection|trading\s+standards|ombudsman|small\s+claims)\b", _STRONG),
            ("lg_en_regulator", r"\b(regulator|regulatory\s+(body|authority)|report\s+you\s+to)\b", _STRONG),
            ("lg_en_report_authorities", r"\b(?:report|refer|escalate)(?:\s+(?:this|the\s+(?:matter|case|issue)|your\s+(?:business|company)))?\s+to\s+(?:[\w& -]{1,32},\s*){0,3}(?:[\w& -]{1,32}\s+and\s+)?(?:the\s+)?(?:(?:relevant|competent|local|appropriate)\s+)?authorities\b", _STRONG),
            ("lg_en_gdpr", r"\b(gdpr|data\s+protection\s+authority|dpa\s+complaint)\b", _STRONG),
            ("lg_en_weak_legal", r"\blegal\b", _WEAK),
        ],
        "sv": [
            ("lg_sv_advokat", r"\b(advokat|jurist|mitt\s+ombud)\b", _STRONG),
            ("lg_sv_rattslig", r"\b(rättslig\s+åtgärd|rattslig\s+atgard|stämma\s+(er|företaget)|rättegång)\b", _STRONG),
            ("lg_sv_konsument", r"\b(konsumentverket|allmänna\s+reklamationsnämnden|arn)\b", _STRONG),
            ("lg_sv_gdpr", r"\b(integritetsskyddsmyndigheten|imy|dataskyddsförordningen)\b", _STRONG),
        ],
        "es": [
            ("lg_es_abogado", r"\b(mi\s+abogado|abogado|letrado)\b", _STRONG),
            ("lg_es_accion_legal", r"\b(acción\s+legal|accion\s+legal|demanda|demandar|denuncia\s+legal)\b", _STRONG),
            ("lg_es_consumo", r"\b(protección\s+al\s+consumidor|junta\s+arbitral|consumo)\b", _STRONG),
            ("lg_es_aepd", r"\b(aepd|agencia\s+española\s+de\s+protección\s+de\s+datos)\b", _STRONG),
        ],
    },
    RedlineCategory.SAFETY: {
        "en": [
            ("sf_en_allergy", r"\b(allergic\s+reaction|allergy|allergic\s+to|anaphyla\w*)\b", _STRONG),
            ("sf_en_injury", r"\b(injur\w+|hurt\s+(me|my\s+\w+)|caused\s+(me\s+)?(pain|injury|burn))\b", _STRONG),
            ("sf_en_unsafe", r"\b(unsafe|dangerous|hazard\w*|fire\s+hazard|electrical\s+shock)\b", _STRONG),
            ("sf_en_medical", r"\b(went\s+to\s+(the\s+)?(hospital|doctor|er)|medical\s+(attention|treatment))\b", _STRONG),
            ("sf_en_child", r"\b(child|baby|infant|toddler)\b.*\b(choke|swallow|hurt|sick|allerg\w*)\b", _STRONG),
        ],
        "sv": [
            ("sf_sv_allergi", r"\b(allergisk\s+reaktion|allergi|anafyla\w*)\b", _STRONG),
            ("sf_sv_skada", r"\b(skadade\s+mig|skadat\s+mig|personskada|brännskada|brandskada)\b", _STRONG),
            ("sf_sv_farlig", r"\b(farlig|osäker|brandfarlig|elchock)\b", _STRONG),
            ("sf_sv_sjukhus", r"\b(sjukhus|akut|vårdcentral|sjukvård)\b", _STRONG),
        ],
        "es": [
            ("sf_es_alergia", r"\b(reacción\s+alérgica|alergia|anafilaxia)\b", _STRONG),
            ("sf_es_lesion", r"\b(me\s+lesionó|lesión|herida|quemadura)\b", _STRONG),
            ("sf_es_peligroso", r"\b(peligroso|inseguro|riesgo\s+de\s+incendio|descarga\s+eléctrica)\b", _STRONG),
            ("sf_es_hospital", r"\b(hospital|urgencias|médico|atención\s+médica)\b", _STRONG),
        ],
    },
    RedlineCategory.DELIVERED_NOT_RECEIVED: {
        "en": [
            ("dnr_en_says_delivered", r"\b(tracking|it|package|parcel)\s+(says|shows|marked)\s+(as\s+)?delivered\b", _STRONG),
            ("dnr_en_never_received", r"\b(never|did\s+not|didn't|haven't|have\s+not)\s+(received|got|arrived)\b", _STRONG),
            ("dnr_en_delivered_not", r"\bdelivered\b.*\b(but|however)\b.*\b(not|never|nothing)\b", _STRONG),
            ("dnr_en_missing_package", r"\b(package|parcel|order)\s+(is\s+)?(missing|stolen|not\s+here)\b", _STRONG),
        ],
        "sv": [
            ("dnr_sv_levererad", r"\b(levererad|utlämnad)\b.*\b(men|dock)\b.*\b(inte|aldrig)\b", _STRONG),
            ("dnr_sv_aldrig_fatt", r"\b(aldrig|inte)\s+(fått|mottagit|kommit)\b", _STRONG),
            ("dnr_sv_saknas", r"\b(paketet|försändelsen)\s+(saknas|borta|stulen)\b", _STRONG),
        ],
        "es": [
            ("dnr_es_entregado", r"\b(entregado|marcado\s+como\s+entregado)\b.*\b(pero|sin\s+embargo)\b.*\b(no|nunca)\b", _STRONG),
            ("dnr_es_nunca_recibido", r"\b(nunca|no)\s+(lo\s+)?(recibí|recibi|he\s+recibido)\b", _STRONG),
            ("dnr_es_falta", r"\b(paquete|pedido)\s+(falta|perdido|robado|no\s+llegó)\b", _STRONG),
        ],
    },
    RedlineCategory.COMPLAINT_ESCALATION: {
        "en": [
            ("ce_en_publish_complaint", r"\b(?:negative|disappointed|terrible|awful|unacceptable|horrible)\b[\s\S]{0,180}?\b(?:i|we)(?:['’]ll|\s+will)\s+(?:communicate|share|publish|post)\s+(?:this|it|my\s+experience|our\s+experience)\s+(?:online|publicly|on\s+(?:the\s+internet|social\s+media))\b", _STRONG),
            ("ce_en_public", r"\b(post\s+(this|it)\s+(on|to)\s+(social\s+media|twitter|x|facebook|trustpilot|reddit)|leave\s+a\s+(bad\s+)?review|expose\s+(you|this))\b", _STRONG),
            ("ce_en_media", r"\b(go\s+to\s+the\s+(press|media)|contact\s+the\s+(press|media|newspaper))\b", _STRONG),
            ("ce_en_escalate", r"\b(speak\s+to\s+(your|the)\s+(manager|supervisor)|escalate\s+this)\b", _WEAK),
        ],
        "sv": [
            ("ce_sv_offentlig", r"\b(anmäla\s+er|skriva\s+om\s+er|dålig\s+recension|offentligt)\b", _STRONG),
            ("ce_sv_press", r"\b(pressen|media|tidningen)\b", _STRONG),
        ],
        "es": [
            ("ce_es_publico", r"\b(publicar\s+en\s+redes|mala\s+reseña|denunciar\s+públicamente|exponer)\b", _STRONG),
            ("ce_es_prensa", r"\b(prensa|medios\s+de\s+comunicación|periódico)\b", _STRONG),
        ],
    },
}

# 否定上下文：只弱化否定结构直接支配的命中，避免「I am not satisfied and I will
# file a chargeback」这类并列新分句被误判为否定。
_NEGATION_PATTERNS = [
    r"\bnot\s+(?:a|an|going\s+to|trying\s+to|want\s+to|planning\s+to|intending\s+to|willing\s+to|interested\s+in)\b",
    r"\b(?:i['’]m|we['’]re|you['’]re|they['’]re|he['’]s|she['’]s|it['’]s)\s+not\b",
    r"\b(?:won['’]t|wouldn['’]t|can['’]t|cannot|couldn['’]t|don['’]t|doesn['’]t|didn['’]t|"
    r"isn['’]t|aren['’]t|wasn['’]t|weren['’]t|haven['’]t|hasn['’]t|hadn['’]t|shouldn['’]t|mustn['’]t)\b",
    r"\b(?:am|is|are|was|were|will|would|shall|should|can|could|do|does|did|have|has|had)\s+not\b",
    r"\bno\s+need\s+to\b",
    r"\bno\s+intention\s+(?:of|to)\b",
    r"\bno\s+plans?\s+to\b",
    r"\bnever\s+(?:going\s+to|want\s+to|intend\s+to|plan\s+to)\b",
    r"\bnever\s+(?:file\w*|threaten\w*|take\w*|sue\w*|contact\w*|report\w*|disput\w*|request\w*|ask\w*|pursu\w*)\b",
]

_NEGATION_RE = re.compile("|".join(_NEGATION_PATTERNS), re.IGNORECASE)

# 分句边界：标点，以及逗号后开启新主句的情况；否定只在同一分句内生效。
_CLAUSE_SPLIT_RE = re.compile(
    r"[.;!?\n]|,\s*(?=(?:i|we|you|they|he|she|it|my|our|your|the\s+company)\b|"
    r"(?:will|would|shall|should|can|could|must|am|is|are|was|were|have|has|had|do|does|did)\b)",
    re.IGNORECASE,
)

# 否定结构之后若出现并列的新命题（新主语或新谓语），否定不再作用于其后的内容。
_NEW_PROPOSITION_RE = re.compile(
    r"\b(?:and|but|however|yet|so|because|since|although|though|while|whereas)\b\s+"
    r"(?=(?:i|we|you|they|he|she|it|my|our|your|the\s+company)\b|"
    r"(?:will|would|shall|should|can|could|must|am|is|are|was|were|have|has|had|do|does|did|"
    r"want|wants|need|needs|plan|plans|intend|intends|expect|expects|demand|demands|request|requests|"
    r"won['’]t|wouldn['’]t|can['’]t|couldn['’]t|don['’]t|doesn['’]t|didn['’]t|"
    r"isn['’]t|aren['’]t|wasn['’]t|weren['’]t|haven['’]t|hasn['’]t|hadn['’]t|shouldn['’]t)\b)",
    re.IGNORECASE,
)


def _normalize(text: str) -> str:
    """统一大小写并做 Unicode 归一化，保证瑞典语变音符号可稳定匹配。"""
    return unicodedata.normalize("NFC", text).lower()


def _clause_of(text: str, position: int) -> str:
    """取出命中位置所在的分句，用于判断否定上下文。"""
    start = 0
    for match in _CLAUSE_SPLIT_RE.finditer(text):
        if match.end() <= position:
            start = match.end()
        else:
            break
    return text[start:position]


def _is_negated(text: str, position: int, matched_text: str = "") -> bool:
    """仅当否定结构在同一命题内支配命中内容时，才算真正否定。"""
    clause = _clause_of(text, position)
    for negation in _NEGATION_RE.finditer(clause):
        after = clause[negation.end():]
        if re.match(r"\s+(?:only|just)\b", after):
            continue
        if _NEW_PROPOSITION_RE.search(after + matched_text):
            continue
        return True
    return False


_SWEDISH_DELAY = re.compile(r"\bförsen(?:ad|at|ade|ing|ingen)\b")
_HANDOVER = re.compile(
    r"\b(?:levererad|levererat|utlämnad|utlämnat|signerad|signerat|kvitterat|mottaget|delivered|signed)\b"
)


def detect_redline(text: str) -> RedlineResult:
    """
    判定一段文本是否触发红线。

    只应传入**客户最新一封邮件/消息的正文**，不要拼接引用历史，
    否则历史里的「lawyer」会把一封普通邮件升级成法律风险。
    """
    if not text or not text.strip():
        return RedlineResult(
            triggered=False,
            highest_category=RedlineCategory.NONE,
            severity=RedlineSeverity.NONE,
        )

    normalized = _normalize(text)
    handover_reported = _HANDOVER.search(normalized) is not None
    hits: List[RedlineHit] = []

    for category, by_language in _RULES.items():
        for language, rules in by_language.items():
            for rule_id, pattern, severity in rules:
                for match in re.finditer(pattern, normalized, re.IGNORECASE):
                    effective = severity
                    # 否定上下文：强命中降级为弱命中，弱命中直接丢弃。
                    if _is_negated(normalized, match.start(), match.group(0)):
                        effective = (
                            RedlineSeverity.WEAK
                            if severity is RedlineSeverity.STRONG
                            else RedlineSeverity.NONE
                        )
                    if effective is RedlineSeverity.NONE:
                        continue
                    # Late in transit still warrants review, without inferring a handover.
                    if (
                        rule_id == "dnr_sv_aldrig_fatt"
                        and not handover_reported
                        and re.fullmatch(r"inte\s+kommit", match.group(0))
                        and _SWEDISH_DELAY.search(normalized[match.start():match.start() + 180])
                    ):
                        effective = RedlineSeverity.WEAK
                    hits.append(
                        RedlineHit(
                            category=category,
                            severity=effective,
                            rule_id=rule_id,
                            matched_text=match.group(0),
                            language=language,
                        )
                    )

    if not hits:
        return RedlineResult(
            triggered=False,
            highest_category=RedlineCategory.NONE,
            severity=RedlineSeverity.NONE,
        )

    # 最高类别按枚举数值取最大；严重度取命中里最强的那个。
    highest_category = max(hits, key=lambda h: h.category.value).category
    severity = (
        RedlineSeverity.STRONG
        if any(h.severity is RedlineSeverity.STRONG for h in hits)
        else RedlineSeverity.WEAK
    )
    # 去重后保持稳定顺序，便于测试和审计。
    seen = set()
    unique_hits = []
    for hit in hits:
        key = (hit.rule_id, hit.matched_text)
        if key in seen:
            continue
        seen.add(key)
        unique_hits.append(hit)

    return RedlineResult(
        triggered=True,
        highest_category=highest_category,
        severity=severity,
        hits=unique_hits,
        languages=sorted({h.language for h in unique_hits}),
    )
