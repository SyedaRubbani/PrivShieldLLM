"""Unit tests for FederatedLearningServer / FederatedClient — privacy budget
accounting and SecAgg+ wiring. Tests that need a real `flwr` construction are
marked with `@requires_flwr` so this file still collects and runs its other
tests cleanly when only the base (non-ML) requirements are installed.
`pytest.importorskip` is deliberately NOT used at module level here — it
aborts the whole module's collection on skip, which would silently drop
every test in this file (including the flwr-free ones) rather than just the
ones that need it.
"""
import importlib.util
import sys

import pytest

_FLWR_AVAILABLE = importlib.util.find_spec("flwr") is not None
requires_flwr = pytest.mark.skipif(not _FLWR_AVAILABLE, reason="flwr not installed")

from src.config import Settings
from src.federation.server import FederatedClient, FederatedLearningServer, PrivacyBudget


# ── PrivacyBudget ────────────────────────────────────────────────────────


def test_privacy_budget_records_rounds():
    budget = PrivacyBudget(max_epsilon=5.0)
    budget.record_round(0.5)
    budget.record_round(0.5)
    assert budget.cumulative_epsilon == 1.0
    assert budget.rounds_completed == 2
    assert not budget.budget_exhausted


def test_privacy_budget_exhaustion():
    budget = PrivacyBudget(max_epsilon=1.0)
    budget.record_round(0.6)
    budget.record_round(0.6)
    assert budget.budget_exhausted


def test_privacy_budget_to_dict():
    budget = PrivacyBudget(max_epsilon=5.0)
    budget.record_round(1.5)
    d = budget.to_dict()
    assert d["cumulative_epsilon"] == 1.5
    assert d["rounds_completed"] == 1
    assert d["budget_remaining"] == 3.5
    assert d["budget_exhausted"] is False


# ── Settings validation ──────────────────────────────────────────────────


def test_secagg_threshold_cannot_equal_or_exceed_num_shares():
    with pytest.raises(ValueError):
        Settings(
            fl_min_clients=4,
            fl_secagg_enabled=True,
            fl_secagg_num_shares=4,
            fl_secagg_reconstruction_threshold=4,
        )


def test_secagg_num_shares_cannot_exceed_min_clients():
    with pytest.raises(ValueError):
        Settings(
            fl_min_clients=3,
            fl_secagg_enabled=True,
            fl_secagg_num_shares=4,
            fl_secagg_reconstruction_threshold=2,
        )


def test_secagg_num_shares_must_exceed_two():
    with pytest.raises(ValueError):
        Settings(
            fl_min_clients=3,
            fl_secagg_enabled=True,
            fl_secagg_num_shares=2,
            fl_secagg_reconstruction_threshold=2,
        )


def test_secagg_disabled_skips_threshold_validation():
    # An otherwise-invalid combination is fine once SecAgg+ is off.
    settings = Settings(
        fl_min_clients=2,
        fl_secagg_enabled=False,
        fl_secagg_num_shares=10,
        fl_secagg_reconstruction_threshold=10,
    )
    assert settings.fl_secagg_enabled is False


def test_secagg_valid_config_accepted():
    settings = Settings(
        fl_min_clients=5,
        fl_secagg_enabled=True,
        fl_secagg_num_shares=5,
        fl_secagg_reconstruction_threshold=3,
    )
    assert settings.fl_secagg_num_shares == 5


# ── FederatedLearningServer wiring ───────────────────────────────────────


@pytest.fixture
def settings():
    return Settings(
        DEMO_MODE=True,
        fl_min_clients=3,
        fl_secagg_enabled=True,
        fl_secagg_num_shares=3,
        fl_secagg_reconstruction_threshold=2,
        fl_secagg_clipping_range=8.0,
        fl_secagg_quantization_range=4_194_304,
    )


@pytest.fixture
def server(settings):
    return FederatedLearningServer(settings)


def test_server_instantiates_without_flwr_installed(settings, monkeypatch):
    """Demo-mode status reporting must not require flwr to be importable."""
    monkeypatch.setitem(sys.modules, "flwr", None)
    server = FederatedLearningServer(settings)
    status = server.status()
    assert status["round"] == 0
    assert status["secure_aggregation"]["enabled"] is True


def test_secagg_kwargs_derived_from_settings(server, settings):
    kwargs = server.secagg_kwargs()
    assert kwargs == {
        "num_shares": settings.fl_secagg_num_shares,
        "reconstruction_threshold": settings.fl_secagg_reconstruction_threshold,
        "clipping_range": settings.fl_secagg_clipping_range,
        "quantization_range": settings.fl_secagg_quantization_range,
        "modulus_range": settings.fl_secagg_modulus_range,
        "timeout": settings.fl_secagg_timeout,
    }


def test_status_reports_secure_aggregation_enabled(server):
    status = server.status()
    assert status["secure_aggregation"]["enabled"] is True
    assert status["secure_aggregation"]["protocol"] == "secagg+"
    assert status["secure_aggregation"]["num_shares"] == 3


def test_status_reports_secure_aggregation_disabled():
    settings = Settings(DEMO_MODE=True, fl_secagg_enabled=False)
    server = FederatedLearningServer(settings)
    status = server.status()
    assert status["secure_aggregation"] == {"enabled": False}


def test_build_server_app_without_flwr_raises(server, monkeypatch):
    monkeypatch.setitem(sys.modules, "flwr", None)
    monkeypatch.setitem(sys.modules, "flwr.server", None)
    with pytest.raises(ImportError):
        server.build_server_app()


def test_build_client_app_without_flwr_raises(settings, monkeypatch):
    monkeypatch.setitem(sys.modules, "flwr", None)
    monkeypatch.setitem(sys.modules, "flwr.client", None)
    client = FederatedClient(settings, client_id="node-A")
    with pytest.raises(RuntimeError):
        client.build_client_app()


# ── Requires a real flwr install (flwr[simulation]==1.9.0, per requirements-ml.txt) ──


@requires_flwr
def test_secagg_disabled_returns_no_mods(settings):
    settings.fl_secagg_enabled = False
    client = FederatedClient(settings, client_id="node-A")
    app = client.build_client_app()
    assert app is not None


@requires_flwr
def test_build_workflow_uses_secaggplus_when_enabled(server):
    from flwr.server.workflow import SecAggPlusWorkflow

    workflow = server._build_workflow()
    assert isinstance(workflow.fit_workflow, SecAggPlusWorkflow)


@requires_flwr
def test_build_workflow_falls_back_to_default_when_disabled():
    settings = Settings(DEMO_MODE=True, fl_secagg_enabled=False)
    server = FederatedLearningServer(settings)
    from flwr.server.workflow import SecAggPlusWorkflow

    workflow = server._build_workflow()
    assert not isinstance(workflow.fit_workflow, SecAggPlusWorkflow)


@requires_flwr
def test_build_server_app_returns_server_app(server):
    from flwr.server import ServerApp

    app = server.build_server_app()
    assert isinstance(app, ServerApp)


@requires_flwr
def test_client_app_includes_secaggplus_mod_when_enabled(settings):
    from flwr.client.mod import secaggplus_mod

    client = FederatedClient(settings, client_id="node-A")
    assert client._secagg_mods() == [secaggplus_mod]


@requires_flwr
def test_client_app_has_no_mods_when_secagg_disabled(settings):
    settings.fl_secagg_enabled = False
    client = FederatedClient(settings, client_id="node-A")
    assert client._secagg_mods() == []
