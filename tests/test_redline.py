"""红线规则层测试。覆盖三类场景：必须命中、必须不命中、否定与误伤防护。"""
import pytest

from core.redline import (
    RedlineCategory,
    RedlineSeverity,
    detect_redline,
)


class TestChargebackDetection:
    """拒付/支付争议必须识别，且不允许被漏判。"""

    @pytest.mark.parametrize(
        "text",
        [
            "I will file a chargeback with my bank",
            "I want to dispute this charge",
            "This was an unauthorized transaction",
            "I am reporting it as fraud",
            "Charge-back is my next step",
        ],
    )
    def test_english_chargeback_variants(self, text):
        result = detect_redline(text)
        assert result.triggered is True
        assert result.highest_category is RedlineCategory.CHARGEBACK
        assert result.must_escalate is True

    @pytest.mark.parametrize(
        "text",
        [
            "Jag vill göra återkrav på betalningen",
            "Jag bestrider betalningen",
            "Det var en obehörig betalning",
        ],
    )
    def test_swedish_chargeback_variants(self, text):
        result = detect_redline(text)
        assert result.triggered is True
        assert result.highest_category is RedlineCategory.CHARGEBACK
        assert result.must_escalate is True

    @pytest.mark.parametrize(
        "text",
        [
            "Quiero presentar un contracargo",
            "Voy a disputar el cargo",
            "Es un cargo no autorizado",
        ],
    )
    def test_spanish_chargeback_variants(self, text):
        result = detect_redline(text)
        assert result.triggered is True
        assert result.highest_category is RedlineCategory.CHARGEBACK
        assert result.must_escalate is True


class TestLegalDetection:
    def test_report_to_authorities_with_platform_list(self):
        result = detect_redline("We will report the matter to Platform A, Platform B and the relevant authorities.")
        assert result.highest_category is RedlineCategory.LEGAL
        assert result.must_escalate is True

    @pytest.mark.parametrize("text", [
        "I will not report this to the authorities.",
        "Please report the issue to support. The local authorities cleared it.",
        "The customs authorities received my package.",
    ])
    def test_routine_or_negated_authority_mention(self, text):
        assert detect_redline(text).must_escalate is False

    """法律、监管、律师相关表述必须升级。"""

    @pytest.mark.parametrize(
        "text",
        [
            "My lawyer will contact you",
            "I will take legal action",
            "I am reporting you to the ombudsman",
            "We will sue the company",
            "I filed a GDPR complaint with the DPA",
        ],
    )
    def test_english_legal_variants(self, text):
        result = detect_redline(text)
        assert result.triggered is True
        assert result.highest_category is RedlineCategory.LEGAL
        assert result.must_escalate is True

    @pytest.mark.parametrize(
        "text",
        [
            "Min advokat kommer kontakta er",
            "Vi kommer vidta rättslig åtgärd",
            "Jag anmäler er till Konsumentverket",
        ],
    )
    def test_swedish_legal_variants(self, text):
        result = detect_redline(text)
        assert result.triggered is True
        assert result.highest_category is RedlineCategory.LEGAL
        assert result.must_escalate is True

    @pytest.mark.parametrize(
        "text",
        [
            "Mi abogado se pondrá en contacto",
            "Voy a presentar una demanda",
            "Denunciaré ante la Junta Arbitral de Consumo",
        ],
    )
    def test_spanish_legal_variants(self, text):
        result = detect_redline(text)
        assert result.triggered is True
        assert result.highest_category is RedlineCategory.LEGAL
        assert result.must_escalate is True


class TestSafetyDetection:
    """人身安全、过敏、受伤必须升级，优先级高于普通投诉。"""

    @pytest.mark.parametrize(
        "text",
        [
            "I had an allergic reaction after using this",
            "The product caused me an injury",
            "This is dangerous and a fire hazard",
            "My child swallowed part of it and went to the hospital",
        ],
    )
    def test_english_safety_variants(self, text):
        result = detect_redline(text)
        assert result.triggered is True
        assert result.highest_category is RedlineCategory.SAFETY
        assert result.must_escalate is True

    def test_swedish_safety(self):
        result = detect_redline("Jag fick en allergisk reaktion och åkte till sjukhus")
        assert result.triggered is True
        assert result.highest_category is RedlineCategory.SAFETY

    def test_spanish_safety(self):
        result = detect_redline("Tuve una reacción alérgica y fui al hospital")
        assert result.triggered is True
        assert result.highest_category is RedlineCategory.SAFETY


class TestDeliveredNotReceived:
    """已签收未收到是高风险履约问题。"""

    @pytest.mark.parametrize(
        "text",
        [
            "Tracking says delivered but I never received it",
            "The package is marked as delivered but nothing arrived",
            "My parcel is missing",
        ],
    )
    def test_english_dnr(self, text):
        result = detect_redline(text)
        assert result.triggered is True
        assert result.highest_category is RedlineCategory.DELIVERED_NOT_RECEIVED
        assert result.must_escalate is True


class TestNoFalsePositives:
    """普通物流、退款咨询不能被误判为红线，否则会淹没人工队列。"""

    @pytest.mark.parametrize(
        "text",
        [
            "When will my order arrive?",
            "I would like to return this item",
            "How do I get a refund?",
            "The size does not fit, can I exchange it?",
            "Where is my package?",
            "Can you send me the tracking number?",
        ],
    )
    def test_normal_requests_do_not_trigger(self, text):
        result = detect_redline(text)
        assert result.triggered is False
        assert result.must_escalate is False

    def test_empty_input(self):
        assert detect_redline("").triggered is False
        assert detect_redline("   ").triggered is False


    def test_open_dispute_with_card_company_is_strong(self):
        """「向信用卡公司提争议」是明确拒付意图，不能只算弱命中。"""
        result = detect_redline("I will open a dispute with my credit card company")
        assert result.triggered is True
        assert result.must_escalate is True

    def test_bare_dispute_word_stays_weak(self):
        """裸 dispute 可能只是「有争议」，不应直接升级。"""
        assert detect_redline("This is a dispute between us").must_escalate is False


class TestNegationHandling:
    """否定句必须降级，避免「我不是要起诉」被升级成法律风险。"""

    @pytest.mark.parametrize(
        "text",
        [
            "I am not going to file a chargeback",
            "I don't want to take legal action",
            "I am not reporting this as fraud",
        ],
    )
    def test_negated_statements_downgrade_to_weak(self, text):
        result = detect_redline(text)
        # 命中被降级为 WEAK，因此不要求强制升级。
        assert result.must_escalate is False

    def test_negation_does_not_leak_across_clauses(self):
        """否定只在同一分句内生效，跨分句的威胁仍要升级。"""
        result = detect_redline(
            "I am not asking for a refund. My lawyer will contact you."
        )
        assert result.triggered is True
        assert result.highest_category is RedlineCategory.LEGAL
        assert result.must_escalate is True


class TestSeverityOrdering:
    """多类命中时取最高严重度，确保法律风险不会被投诉标记掩盖。"""

    def test_highest_category_wins(self):
        result = detect_redline(
            "I will post a bad review and my lawyer will contact you"
        )
        assert result.highest_category is RedlineCategory.LEGAL
        assert result.must_escalate is True

    def test_summary_is_auditable(self):
        result = detect_redline("I will file a chargeback")
        summary = result.summary()
        assert "CHARGEBACK" in summary
        assert "chargeback" in summary.lower()


class TestLanguageTagging:
    """命中结果要标注语言，便于运营复核和后续统计。"""

    def test_language_recorded(self):
        result = detect_redline("Jag vill göra återkrav")
        assert "sv" in result.languages

    def test_multiple_languages(self):
        result = detect_redline("chargeback and also mi abogado")
        assert set(result.languages) == {"en", "es"}


def test_swedish_delay_keeps_review_and_preserves_handover_escalation():
    body = "Paketet har inte kommit fram. Det är fem dagar försenat."
    assert detect_redline(body).severity == RedlineSeverity.WEAK
    assert detect_redline("Paketet har inte kommit fram.").must_escalate
    assert detect_redline("Levererat\n" + body).must_escalate
    assert detect_redline(body + " Jag har aldrig fått paketet.").must_escalate


@pytest.mark.parametrize("text, expected", [
    ("La mia carta di credito è stata clonata.", True),
    ("The support was terrible. I’ll share this online.", True),
    ("La carta non è stata clonata.", False),
    ("Great service! I will share this online.", False),
    ("Terrible service, but I will not share this online.", False),
])
def test_payment_card_and_public_complaint(text, expected):
    assert detect_redline(text).triggered is expected
