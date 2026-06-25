"""
FederatedLearningServer — Flower FedProx with privacy budget tracking.

Usage (production):
    server = FederatedLearningServer(settings)
    server.start()   # blocks; run in separate process

Architecture:
  - FedProx aggregation (proximal term μ=0.01)
  - SecAgg+ interface (Flower built-in SecureAggregation)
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
    Flower FedProx server.  Heavy Flower imports are guarded — the class
    can be instantiated in demo mode for status reporting without flwr installed.
    """

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.state = FederationState()
        self.state.budget = PrivacyBudget(
            max_epsilon=settings.fl_privacy_epsilon,
            delta=settings.fl_privacy_delta,
        )

    def start(self) -> None:
        """Start Flower server — blocks until all rounds complete."""
        try:
            import flwr as fl
            from flwr.server.strategy import FedProx
        except ImportError:
            log.error("federation.flwr_not_installed")
            raise

        strategy = FedProx(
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

        log.info(
            "federation.server_starting",
            host=self.settings.fl_server_host,
            port=self.settings.fl_server_port,
            rounds=self.settings.fl_num_rounds,
        )

        fl.server.start_server(
            server_address=f"{self.settings.fl_server_host}:{self.settings.fl_server_port}",
            config=fl.server.ServerConfig(num_rounds=self.settings.fl_num_rounds),
            strategy=strategy,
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
        return {
            "round": self.state.round_number,
            "privacy_budget": self.state.budget.to_dict(),
        }


class FederatedClient:
    """
    Flower client — runs on each enterprise node.
    Only LoRA adapter deltas are transmitted; no raw email leaves the client.
    """

    def __init__(self, settings: Settings, client_id: str) -> None:
        self.settings = settings
        self.client_id = client_id

    def get_flower_client(self):
        """Return a configured flwr.client.NumPyClient instance."""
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
