"""Integration tests — spin up the FastAPI app in demo mode."""
import os
import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient

os.environ["DEMO_MODE"] = "true"
from src.api.main import create_app  # noqa: E402


@pytest_asyncio.fixture()
async def client():
    """Create a test client with lifespan running (so app.state is populated)."""
    app = create_app()
    async with app.router.lifespan_context(app):
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as c:
            yield c


PHISHING_PAYLOAD = {
    "body": "URGENT: Your account expires today. Verify your password immediately.",
    "header": {
        "from_address": "security@paypal-verify.xyz",
        "received_spf": "fail",
        "dkim_signature": "",
        "dmarc_result": "fail",
        "reply_to": "",
        "return_path": "",
        "message_id": "",
        "date": "",
        "x_mailer": "",
        "x_originating_ip": "",
        "subject": "Account Action Required",
        "to_address": "victim@company.com",
    },
    "urls": ["https://paypal-verify.xyz/login"],
    "attachments": [],
    "sender_domain": "paypal-verify.xyz",
    "sender_ip": "192.0.2.1",
}

CLEAN_PAYLOAD = {
    "body": "Hi team, please join the standup at 10 AM. Thanks.",
    "header": {
        "from_address": "alice@company.com",
        "received_spf": "pass",
        "dkim_signature": "v=1;a=rsa-sha256;",
        "dmarc_result": "pass",
        "reply_to": "",
        "return_path": "",
        "message_id": "",
        "date": "",
        "x_mailer": "",
        "x_originating_ip": "",
        "subject": "Standup reminder",
        "to_address": "team@company.com",
    },
    "urls": [],
    "attachments": [],
    "sender_domain": "company.com",
    "sender_ip": "",
}


@pytest.mark.asyncio
async def test_health(client):
    resp = await client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["demo_mode"] is True


@pytest.mark.asyncio
async def test_ready(client):
    resp = await client.get("/ready")
    assert resp.status_code == 200


@pytest.mark.asyncio
async def test_analyze_phishing(client):
    resp = await client.post("/api/v1/analyze", json=PHISHING_PAYLOAD)
    assert resp.status_code == 200
    data = resp.json()
    assert data["verdict"] in ("suspicious", "malicious")
    assert data["demo_mode"] is True
    assert 0 <= data["overall_score"] <= 1


@pytest.mark.asyncio
async def test_analyze_clean(client):
    resp = await client.post("/api/v1/analyze", json=CLEAN_PAYLOAD)
    assert resp.status_code == 200
    data = resp.json()
    assert data["verdict"] == "clean"
    assert data["overall_score"] < 0.45


@pytest.mark.asyncio
async def test_analyze_response_schema(client):
    resp = await client.post("/api/v1/analyze", json=PHISHING_PAYLOAD)
    data = resp.json()
    assert "threat_scores" in data
    assert "phishing" in data["threat_scores"]
    assert "latency_ms" in data
    assert data["latency_ms"] > 0


@pytest.mark.asyncio
async def test_intelligence_status(client):
    resp = await client.get("/api/v1/intelligence/status")
    assert resp.status_code == 200
    assert isinstance(resp.json(), list)


@pytest.mark.asyncio
async def test_intelligence_lookup(client):
    resp = await client.get("/api/v1/intelligence/lookup?indicator=phish")
    assert resp.status_code == 200
    data = resp.json()
    assert "found" in data


@pytest.mark.asyncio
async def test_federation_status(client):
    resp = await client.get("/api/v1/federation/status")
    assert resp.status_code == 200
    data = resp.json()
    assert data["privacy_epsilon"] == 5.0
    assert data["secure_aggregation"]["enabled"] is True
    assert data["secure_aggregation"]["protocol"] == "secagg+"


@pytest.mark.asyncio
async def test_metrics_endpoint(client):
    resp = await client.get("/metrics")
    assert resp.status_code == 200
    assert b"privashield" in resp.content


@pytest.mark.asyncio
async def test_missing_body_rejected(client):
    resp = await client.post("/api/v1/analyze", json={"header": {"from_address": "a@b.com"}})
    assert resp.status_code == 422
