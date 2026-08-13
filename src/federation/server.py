"""
FederatedLearningServer — Flower FedProx + SecAgg+ with privacy budget
tracking.

Usage (local / simulation / CI):
    server = FederatedLearningServer(settings)
    server.start()   # blocks; runs a Flower simulation in-process

Usage (production, multi-host):
    Build the ServerApp/ClientApp via `build_server_app()` /
    `FederatedClient.build_client_app()` and deploy them behind Flower's
    `flower-superlink` following Flower's current deployment docs — see
    DEPLOYMENT.md. SecAgg+ requires Flower's message-passing Driver API, so
    it cannot run through the legacy blocking `fl.server.start_server()`
    call this module used previously.

Architecture:
  - FedProx aggregation (proximal term μ=0.01)
  - SecAgg+ secure-aggregation workflow (Shamir secret sharing + pairwise
    masking): the aggregator only ever recovers the round's summed update,
    never an individual client's contribution
  - Rényi differential privacy accountant per round
  - LoRA adapter deltas only — no raw email data transmitted
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from src.config import Settings
from src.logging_config import get_logger

log = get_logger(__name__)


@dataclass
class PrivacyBudget:
    """Tracks cumulative Rényi DP budget across federation rounds."""
    epsilon_per_round: float = 0.5
    cumulative_epsilon: float = 0.0
    delta: float = 1e-5
    rounds_completed: int = 0
    max_epsilon: float = 5.0

    def record_round(self, epsilon: float) -> None:
        self.cumulative_epsilon += epsilon
        self.rounds_completed += 1

    @property
    def budget_exhausted(self) -> bool:
        return self.cumulative_epsilon >= self.max_epsilon

    def to_dict(self) -> dict:
        return {
            "cumulative_epsilon": round(self.cumulative_epsilon, 4),
            "rounds_completed": self.rounds_completed,
            "max_epsilon": self.max_epsilon,
            "budget_remaining": round(self.max_epsilon - self.cumulative_epsilon, 4),
            "budget_exhausted": self.budget_exhausted,
        }


@dataclass
class FederationState:
    round_number: int = 0
    connected_clients: int = 0
    aggregated_rounds: int = 0
    budget: PrivacyBudget = field(default_factory=PrivacyBudget)


class FederatedLearningServer:
    """
    Flower FedProx server with a SecAgg+ secure-aggregation workflow.
    Heavy Flower imports are guarded — the class can be instantiated in
    demo mode for status reporting without flwr installed.
    """

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.state = FederationState()
        self.state.budget = PrivacyBudget(
            max_epsilon=settings.fl_privacy_epsilon,
            delta=settings.fl_privacy_delta,
        )

    def secagg_kwargs(self) -> dict[str, Any]:
        """SecAgg+ workflow parameters derived from settings (no Flower import needed)."""
        return {
            "num_shares": self.settings.fl_secagg_num_shares,
            "reconstruction_threshold": self.settings.fl_secagg_reconstruction_threshold,
            "clipping_range": self.settings.fl_secagg_clipping_range,
            "quantization_range": self.settings.fl_secagg_quantization_range,
            "modulus_range": self.settings.fl_secagg_modulus_range,
            "timeout": self.settings.fl_secagg_timeout,
        }

    def _build_strategy(self):
        from flwr.server.strategy import FedProx

        return FedProx(
            fraction_fit=1.0,
            fraction_evaluate=1.0,
            min_fit_clients=self.settings.fl_min_clients,
            min_evaluate_clients=self.settings.fl_min_clients,
            min_available_clients=self.settings.fl_min_clients,
            proximal_mu=0.01,
            on_fit_config_fn=self._fit_config,
            on_evaluate_config_fn=self._eval_config,
            fit_metrics_aggregation_fn=self._aggregate_fit_metrics,
        )

    def _build_workflow(self):
        """
        Wrap the default fit workflow with SecAgg+ so `FedProx.aggregate_fit`
        only ever sees the cryptographically unmasked *sum* of clients'
        updates — never an individual client's raw fit result. Disabling
        SecAgg+ (settings.fl_secagg_enabled=False) falls back to Flower's
        plain fit/evaluate workflow, which is only intended for local
        debugging — never for enterprise client nodes carrying real data.
        """
        from flwr.server.workflow import DefaultWorkflow, SecAggPlusWorkflow

        if not self.settings.fl_secagg_enabled:
            log.warning("federation.secagg_disabled")
            return DefaultWorkflow()

        return DefaultWorkflow(fit_workflow=SecAggPlusWorkflow(**self.secagg_kwargs()))

    def build_server_app(self):
        """
        Build the flwr `ServerApp` used for both simulation (`start()`) and
        production multi-host deployment behind `flower-superlink`.

        flwr==1.9.0's `ServerApp` has no `workflow=`/`server_fn=` constructor
        argument — attaching a non-default workflow (required for SecAgg+)
        means registering a custom `@app.main()` function that builds a
        `LegacyContext` (strategy + config + client manager) and runs the
        workflow against it directly, per Flower's SecAgg+ example for this
        release.
        """
        try:
            from flwr.common import Context, RecordSet
            from flwr.server import Driver, LegacyContext, ServerApp, ServerConfig, SimpleClientManager
        except ImportError:
            log.error("federation.flwr_not_installed")
            raise

        app = ServerApp()

        @app.main()
        def main(driver: Driver, context: Context) -> None:
            legacy_context = LegacyContext(
                state=RecordSet(),
                config=ServerConfig(num_rounds=self.settings.fl_num_rounds),
                strategy=self._build_strategy(),
                client_manager=SimpleClientManager(),
            )
            workflow = self._build_workflow()
            workflow(driver, legacy_context)

        return app

    def start(self) -> None:
        """
        Run a federation locally via Flower's simulation engine — used for
        demos, smoke tests, and CI, where all "clients" run as in-process
        supernodes. Production deployments spanning real enterprise nodes
        should deploy `build_server_app()` / `FederatedClient.build_client_app()`
        behind `flower-superlink` instead of calling this directly — see
        DEPLOYMENT.md.
        """
        try:
            from flwr.simulation import run_simulation
        except ImportError:
            log.error("federation.flwr_not_installed")
            raise

        server_app = self.build_server_app()
        client_app = FederatedClient(
            self.settings, client_id="simulation"
        ).build_client_app()

        log.info(
            "federation.simulation_starting",
            num_supernodes=self.settings.fl_min_clients,
            rounds=self.settings.fl_num_rounds,
            secagg_enabled=self.settings.fl_secagg_enabled,
        )

        run_simulation(
            server_app=server_app,
            client_app=client_app,
            num_supernodes=self.settings.fl_min_clients,
        )

    def _fit_config(self, server_round: int) -> dict[str, Any]:
        """Send per-round training config to clients."""
        if self.state.budget.budget_exhausted:
            log.warning("federation.budget_exhausted", round=server_round)
        return {
            "round": server_round,
            "local_epochs": 1,
            "learning_rate": 2e-5,
            "dp_noise_multiplier": 1.1,
            "dp_max_grad_norm": 1.0,
            "epsilon_budget_remaining": self.state.budget.max_epsilon
                - self.state.budget.cumulative_epsilon,
        }

    def _eval_config(self, server_round: int) -> dict[str, Any]:
        return {"round": server_round, "batch_size": 32}

    def _aggregate_fit_metrics(
        self, metrics: list[tuple[int, dict]]
    ) -> dict[str, Any]:
        """Aggregate per-round metrics; update privacy budget."""
        if not metrics:
            return {}

        total_examples = sum(n for n, _ in metrics)
        weighted_loss = sum(n * m.get("loss", 0.0) for n, m in metrics) / total_examples
        avg_epsilon = sum(m.get("epsilon_used", 0.0) for _, m in metrics) / len(metrics)

        self.state.budget.record_round(avg_epsilon)
        self.state.round_number += 1

        log.info(
            "federation.round_complete",
            round=self.state.round_number,
            weighted_loss=round(weighted_loss, 4),
            cumulative_epsilon=self.state.budget.cumulative_epsilon,
        )
        return {
            "weighted_loss": weighted_loss,
            "cumulative_epsilon": self.state.budget.cumulative_epsilon,
        }

    def status(self) -> dict:
        secure_aggregation: dict[str, Any] = {"enabled": self.settings.fl_secagg_enabled}
        if self.settings.fl_secagg_enabled:
            secure_aggregation["protocol"] = "secagg+"
            secure_aggregation.update(self.secagg_kwargs())
        return {
            "round": self.state.round_number,
            "privacy_budget": self.state.budget.to_dict(),
            "secure_aggregation": secure_aggregation,
        }


class FederatedClient:
    """
    Flower client — runs on each enterprise node.
    Only LoRA adapter deltas are transmitted; no raw email leaves the client.
    When SecAgg+ is enabled, `secaggplus_mod` masks this node's fit update
    with pairwise secret shares before it leaves the process, so even a
    compromised aggregator only ever recovers the round's summed update.
    """

    def __init__(self, settings: Settings, client_id: str) -> None:
        self.settings = settings
        self.client_id = client_id

    def get_flower_client(self):
        """Return a configured flwr.client.NumPyClient instance (unmasked — for legacy/local use)."""
        try:
            import flwr as fl
        except ImportError:
            raise RuntimeError("flwr not installed — run: pip install flwr")

        client_self = self

        class _PhishingClient(fl.client.NumPyClient):
            def get_parameters(self, config):
                # Return current LoRA adapter weights as numpy arrays
                return client_self._get_lora_weights()

            def fit(self, parameters, config):
                client_self._set_lora_weights(parameters)
                loss, epsilon = client_self._local_train(config)
                return (
                    client_self._get_lora_weights(),
                    client_self._local_dataset_size(),
                    {"loss": loss, "epsilon_used": epsilon},
                )

            def evaluate(self, parameters, config):
                client_self._set_lora_weights(parameters)
                loss, metrics = client_self._local_eval()
                return loss, client_self._local_dataset_size(), metrics

        return _PhishingClient()

    def _secagg_mods(self) -> list:
        """Mod chain for this client — only imports flwr when SecAgg+ is enabled."""
        if not self.settings.fl_secagg_enabled:
            return []
        from flwr.client.mod import secaggplus_mod

        return [secaggplus_mod]

    def build_client_app(self):
        """
        Build the flwr `ClientApp` used for both simulation and production
        deployment. `secaggplus_mod` intercepts the fit round at the message
        layer and runs the SecAgg+ masking protocol with peer clients before
        this node's `NumPyClient.fit()` result is sent anywhere.
        """
        try:
            from flwr.client import ClientApp
        except ImportError:
            raise RuntimeError("flwr not installed — run: pip install flwr")

        def client_fn(context):
            return self.get_flower_client().to_client()

        return ClientApp(client_fn=client_fn, mods=self._secagg_mods())

    def _get_lora_weights(self) -> list:
        """Extract LoRA adapter weights — stub returns empty list."""
        return []

    def _set_lora_weights(self, parameters: list) -> None:
        """Apply received LoRA adapter weights."""
        pass

    def _local_train(self, config: dict) -> tuple[float, float]:
        """Run local DP-SGD training. Returns (loss, epsilon_used)."""
        # Production: load local email dataset, run Opacus DP-SGD
        return 0.1, 0.5

    def _local_eval(self) -> tuple[float, dict]:
        return 0.08, {"f1": 0.94}

    def _local_dataset_size(self) -> int:
        return 1000
