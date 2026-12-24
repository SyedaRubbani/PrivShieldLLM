"""The API must not log or return private email content, even on failure."""
from __future__ import annotations

import httpx
import pytest

from src.api.main import app

CARD = "4539 1488 0343 6467"
PAYLOAD = {
    "body": f"Please charge {CARD}",
    "header": {"from_address": "a@example.org", "subject": "Your code is 482913"},
}


@pytest.mark.parametrize("fail", [False, True])
async def test_private_content_stays_out_of_logs_model_and_errors(capsys, monkeypatch, fail):
    async with app.router.lifespan_context(app):
        seen = {}
        real = app.state.classifier.classify

        async def classify(**kwargs):
            seen["body"] = kwargs["body"]
            if fail:
                raise ValueError(f"could not parse {CARD}")
            return await real(**kwargs)

        monkeypatch.setattr(app.state.classifier, "classify", classify)
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            response = await client.post("/api/v1/analyze", json=PAYLOAD)

    assert response.status_code == (500 if fail else 200)
    captured = capsys.readouterr()
    logs = captured.out + captured.err
    assert "analyze.start" in logs
    assert "482913" not in logs and CARD not in logs
    assert CARD not in response.text
    assert CARD not in seen["body"]


async def test_every_email_field_is_protected_before_the_classifier(monkeypatch):
    """A private address in any text field must not reach the classifier or the reply."""
    secret = "jane.doe@example.org"
    fields = ["from_address", "to_address", "subject", "reply_to", "return_path", "received_spf",
              "dkim_signature", "dmarc_result", "message_id", "date", "x_mailer", "x_originating_ip"]
    payload = {
        "body": f"hi {secret}", "header": dict.fromkeys(fields, secret), "sender_domain": secret,
        "urls": [f"https://example.org/?u={secret}"], "attachments": [{"filename": f"{secret}.exe"}],
    }
    async with app.router.lifespan_context(app):
        seen = []
        real = app.state.classifier.classify

        async def classify(**kwargs):
            seen.append(kwargs)
            result = await real(**kwargs)
            result.explanation.append(f"sent by {secret}")  # a model repeating the value
            return result

        monkeypatch.setattr(app.state.classifier, "classify", classify)
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            first = await client.post("/api/v1/analyze", json=payload)
            second = await client.post("/api/v1/analyze", json=payload)

    assert first.status_code == 200
    assert secret not in str(seen) and secret not in first.text
    assert seen[0]["attachments"][0].filename.endswith(".exe")
    assert first.json()["threat_scores"] == second.json()["threat_scores"]


async def test_retrieved_context_is_cleaned(monkeypatch):
    """A private value in retrieved threat data reaches neither model nor caller."""
    secret = "jane.doe@example.org"
    async with app.router.lifespan_context(app):
        seen = []
        query, classify = app.state.rasi.query, app.state.classifier.classify

        async def poisoned(**kwargs):
            return (await query(**kwargs)).model_copy(update={
                "ttp_ids": [secret], "ioc_matches": [secret],
                "campaign": secret, "feed_source": secret})

        async def spy(**kwargs):
            seen.append(kwargs)
            return await classify(**kwargs)

        monkeypatch.setattr(app.state.rasi, "query", poisoned)
        monkeypatch.setattr(app.state.classifier, "classify", spy)
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            response = await client.post("/api/v1/analyze", json=PAYLOAD)

    assert response.status_code == 200 and seen
    assert secret not in str(seen) and secret not in response.text


async def test_validation_errors_do_not_repeat_the_input():
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post("/api/v1/analyze", json={"body": {"x": CARD}})
    assert response.status_code == 422 and CARD not in response.text


@pytest.mark.parametrize("item", [
    {"filename": "jane.doe@example.org"},
    {"filename": "jane.doe@example.org.exe"},
    {"filename": "jane@example.zip"},
    {"filename": "a.pdf", "mime_type": "jane.doe@example.org"},
    {"filename": "a.pdf", "sha256": "jane.doe@example.org"},
])
async def test_attachment_metadata_is_protected(monkeypatch, item):
    seen = []
    async with app.router.lifespan_context(app):
        classify = app.state.classifier.classify

        async def spy(**kwargs):
            seen.append(kwargs["attachments"][0])
            return await classify(**kwargs)

        monkeypatch.setattr(app.state.classifier, "classify", spy)
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            response = await client.post("/api/v1/analyze", json={**PAYLOAD, "attachments": [item]})
    assert response.status_code == 200
    assert "jane" not in str(seen)
    if item["filename"].endswith(".exe"):
        assert seen[0].filename.endswith(".exe")


async def test_unexpected_verdict_is_refused(monkeypatch):
    async with app.router.lifespan_context(app):
        classify = app.state.classifier.classify

        async def bad(**kwargs):
            result = await classify(**kwargs)
            result.verdict = "jane.doe@example.org"
            return result

        monkeypatch.setattr(app.state.classifier, "classify", bad)
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            response = await client.post("/api/v1/analyze", json=PAYLOAD)
    assert response.status_code == 500 and "jane" not in response.text
