"""GDPR-focused privacy/integration tests for the federated-learning path.

PrivaShield's federation clients train locally on each enterprise's own
email corpus — subject lines, bodies, sender/recipient addresses, all
personal data under GDPR Art. 4(1). Only LoRA adapter deltas and aggregate
scalar metrics are meant to leave a client (data minimization, Art. 5(1)(c)),
and SecAgg+ additionally masks each client's own update so the aggregator
never recovers an individual client's contribution — only the round's sum.

These tests use generic sensitive-PII fixtures drawn from PrivaShield's own
domain (email bodies/headers), not an unrelated data category, since that's
the kind of data a real client node here would actually hold locally.
"""
import os
import sys

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient

os.environ["DEMO_MODE"] = "true"
from src.api.main import create_app  # noqa: E402
from src.config import Settings  # noqa: E402
from src.federation.server import FederatedLearningServer  # noqa: E402

# A realistic sensitive local email one enterprise client node would hold —
# it must never appear, verbatim or via a smuggled metrics key, in anything
# that crosses the wire to the aggregator.
SENSITIVE_LOCAL_EMAIL_FIELDS = {
    "body": "Please see the attached medical leave request for J. Alvarez, SSN 078-05-1120.",
    "from_address": "hr@acme-corp.example",
    "to_address": "j.alvarez@acme-corp.example",
    "subject": "Re: Leave of absence — confidential",
}


@pytest_asyncio.fixture()
async def client():
    app = create_app()
    async with app.router.lifespan_context(app):
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as c:
            yield c


@pytest.fixture
def server():
    settings = Settings(
        DEMO_MODE=True,
        fl_min_clients=3,
        fl_secagg_enabled=True,
        fl_secagg_num_shares=3,
        fl_secagg_reconstruction_threshold=2,
    )
    return FederatedLearningServer(settings)


# ── Aggregator never surfaces per-client sensitive content ──────────────


def test_aggregator_ignores_and_never_logs_unexpected_metric_fields(server):
    """A misbehaving/compromised client could stuff PII into its metrics
    dict (e.g. under a made-up key) instead of the two declared scalars.
    The aggregator must only ever read `loss`/`epsilon_used` and must never
    forward arbitrary per-client metric content into the round's result."""
    poisoned_metrics = [
        (
            500,
            {
                "loss": 0.11,
                "epsilon_used": 0.4,
                "leaked_email_snippet": SENSITIVE_LOCAL_EMAIL_FIELDS["body"],
            },
        ),
        (
            500,
            {
                "loss": 0.13,
                "epsilon_used": 0.5,
                "leaked_email_snippet": SENSITIVE_LOCAL_EMAIL_FIELDS["from_address"],
            },
        ),
    ]

    result = server._aggregate_fit_metrics(poisoned_metrics)

    assert set(result.keys()) == {"weighted_loss", "cumulative_epsilon"}
    for field_value in SENSITIVE_LOCAL_EMAIL_FIELDS.values():
        assert field_value not in repr(result)


def test_fit_config_never_carries_client_content(server):
    """The per-round fit config the server broadcasts to clients must only
    contain training hyperparameters — never anything derived from a
    specific client's local data."""
    config = server._fit_config(server_round=1)
    for field_value in SENSITIVE_LOCAL_EMAIL_FIELDS.values():
        assert field_value not in repr(config)
    assert set(config.keys()) == {
        "round",
        "local_epochs",
        "learning_rate",
        "dp_noise_multiplier",
        "dp_max_grad_norm",
        "epsilon_budget_remaining",
    }


# ── Privacy budget is enforced end-to-end via the API ────────────────────


@pytest.mark.asyncio
async def test_federation_status_reports_secagg_config(client):
    resp = await client.get("/api/v1/federation/status")
    assert resp.status_code == 200
    data = resp.json()
    secagg = data["secure_aggregation"]
    assert secagg["enabled"] is True
    assert secagg["num_shares"] > 2
    assert secagg["reconstruction_threshold"] < secagg["num_shares"]
    assert data["privacy_delta"] > 0


def test_privacy_budget_exhaustion_is_flagged_in_fit_config(server):
    # Drain the budget, then confirm the server surfaces exhaustion rather
    # than silently continuing to train past the configured epsilon cap.
    server.state.budget.max_epsilon = 1.0
    server.state.budget.record_round(0.6)
    server.state.budget.record_round(0.6)
    assert server.state.budget.budget_exhausted

    config = server._fit_config(server_round=3)
    assert config["epsilon_budget_remaining"] < 0


# ── End-to-end: the SecAgg+-wired pipeline actually runs under Flower ────


def test_secagg_wired_simulation_completes_a_round(server):
    """Runs one real federation round through Flower's simulation engine
    with the SecAgg+ workflow attached, proving the wiring in
    FederatedLearningServer.start() actually executes end-to-end (not just
    that the objects construct). This exercises Flower's own SecAgg+
    protocol implementation — masking guarantees are Flower's to provide;
    what this test verifies is that PrivaShield's orchestration invokes it
    correctly and the round still completes and updates server state."""
    pytest.importorskip("flwr.simulation")
    server.settings.fl_num_rounds = 1

    server.start()

    assert server.state.round_number == 1
    assert server.state.budget.rounds_completed == 1
