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
