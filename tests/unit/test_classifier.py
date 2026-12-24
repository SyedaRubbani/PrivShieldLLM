"""Unit tests for MockEmailThreatClassifier."""
import pytest

from src.api.schemas import AttachmentMetaSchema, EmailHeaderSchema, ThreatContextSchema
from src.config import Settings
from src.core.mock_classifier import MockEmailThreatClassifier


@pytest.fixture
def classifier():
    settings = Settings(DEMO_MODE=True)
    return MockEmailThreatClassifier(settings)


@pytest.fixture
def dummy_ctx():
    return ThreatContextSchema(
        ttp_ids=[], ioc_matches=[], campaign="", feed_source="", confidence=0.0
    )


@pytest.mark.asyncio
async def test_clean_email(classifier, dummy_ctx):
    result = await classifier.classify(
        body="Hi Alice, just checking in on the project status. Best, Bob.",
        header=EmailHeaderSchema(
            from_address="bob@company.com",
            received_spf="pass",
            dkim_signature="v=1;",
            dmarc_result="pass",
        ),
        urls=[],
        attachments=[],
        sender_domain="company.com",
        sender_ip="",
        threat_context=dummy_ctx,
    )
    assert result.verdict == "clean"
    assert result.overall_score < 0.45


@pytest.mark.asyncio
async def test_phishing_email(classifier, dummy_ctx):
    result = await classifier.classify(
        body=(
            "URGENT: Your account has been suspended. Click here immediately to "
            "verify your identity and confirm your password before it expires today."
        ),
        header=EmailHeaderSchema(
            from_address="security@paypal-secure-verify.xyz",
            received_spf="fail",
            dkim_signature="",
            dmarc_result="fail",
        ),
        urls=["https://paypal-secure-verify.xyz/login"],
        attachments=[],
        sender_domain="paypal-secure-verify.xyz",
        sender_ip="",
        threat_context=dummy_ctx,
    )
    assert result.verdict in ("suspicious", "malicious")
    assert result.scores.urgency_manipulation > 0.4
    assert result.scores.phishing > 0.3


@pytest.mark.asyncio
async def test_bec_email(classifier, dummy_ctx):
    result = await classifier.classify(
        body="Please process this wire transfer invoice attached urgently.",
        header=EmailHeaderSchema(
            from_address="ceo@legit-company.com",
            reply_to="ceo@gmail.com",   # reply-to mismatch
            received_spf="fail",
            dkim_signature="",
        ),
        urls=[],
        attachments=[],
        sender_domain="legit-company.com",
        sender_ip="",
        threat_context=dummy_ctx,
    )
    assert result.scores.bec > 0.5
    assert "Reply-To / From mismatch" in " ".join(result.explanation)


@pytest.mark.asyncio
async def test_dangerous_attachment(classifier, dummy_ctx):
    result = await classifier.classify(
        body="Please review the attached document.",
        header=EmailHeaderSchema(from_address="sender@example.com"),
        urls=[],
        attachments=[
            AttachmentMetaSchema(filename="invoice.xlsm", mime_type="application/vnd.ms-excel", entropy=7.5)
        ],
        sender_domain="example.com",
        sender_ip="",
        threat_context=dummy_ctx,
    )
    assert result.scores.credential_harvesting > 0.2


@pytest.mark.asyncio
async def test_deterministic_output(classifier, dummy_ctx):
    """Same input must produce same output (for reproducible tests)."""
    kwargs = dict(
        body="Test email",
        header=EmailHeaderSchema(from_address="a@b.com"),
        urls=[],
        attachments=[],
        sender_domain="b.com",
        sender_ip="",
        threat_context=dummy_ctx,
    )
    r1 = await classifier.classify(**kwargs)
    r2 = await classifier.classify(**kwargs)
    assert r1.overall_score == r2.overall_score
    assert r1.verdict == r2.verdict


@pytest.mark.asyncio
async def test_all_scores_in_range(classifier, dummy_ctx):
    result = await classifier.classify(
        body="Some random email content here.",
        header=EmailHeaderSchema(from_address="test@test.com"),
        urls=[],
        attachments=[],
        sender_domain="test.com",
        sender_ip="",
        threat_context=dummy_ctx,
    )
    for score in [
        result.scores.phishing, result.scores.bec,
        result.scores.spoofing, result.scores.urgency_manipulation,
        result.scores.credential_harvesting,
    ]:
        assert 0.0 <= score <= 1.0
