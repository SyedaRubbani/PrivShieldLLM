"""
Central configuration — reads environment variables.
Railway injects PORT automatically; all other vars have safe defaults so the
app starts in demo mode with zero configuration.
"""
from __future__ import annotations

import secrets
from functools import lru_cache
from typing import Literal

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── Server ─────────────────────────────────────────────────────────────
    port: int = Field(default=8000, description="HTTP port; Railway overrides via $PORT")
    secret_key: str = Field(default_factory=lambda: secrets.token_hex(32))
    debug: bool = False
    log_level: Literal["debug", "info", "warning", "error"] = "info"
    max_concurrent_requests: int = 100

    # ── Mode ───────────────────────────────────────────────────────────────
    # DEMO_MODE=true  → deterministic mock classifier, no PyTorch/FAISS needed
    # DEMO_MODE=false → full ML stack (requires GPU image + model weights)
    demo_mode: bool = Field(default=True, alias="DEMO_MODE")

    # ── Model ─────────────────────────────────────────────────────────────
    model_name: str = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
    lora_rank: int = 16
    lora_alpha: int = 32
    max_seq_len: int = 512

    # ── Threat feeds ──────────────────────────────────────────────────────
    openphish_api_key: str = ""
    abuseipdb_api_key: str = ""
    misp_url: str = ""
    misp_key: str = ""

    # ── Federation ────────────────────────────────────────────────────────
    fl_server_host: str = "0.0.0.0"
    fl_server_port: int = 8080
    fl_min_clients: int = 3
    fl_num_rounds: int = 10
    fl_privacy_epsilon: float = 5.0
    fl_privacy_delta: float = 1e-5

    # ── Federation: SecAgg+ ───────────────────────────────────────────────
    # SecAgg+ masks each client's update with pairwise secret shares so the
    # aggregator only ever recovers the sum of updates, never an individual
    # client's contribution. num_shares/reconstruction_threshold follow
    # Shamir's secret sharing: at least reconstruction_threshold clients must
    # cooperate to reconstruct a dropped client's mask, and up to
    # (num_shares - reconstruction_threshold) clients may drop out per round
    # without stalling aggregation. Flower requires an integer num_shares > 2
    # (2-party sharing is degenerate) and reconstruction_threshold strictly
    # less than num_shares; num_shares can never exceed fl_min_clients.
    # Defaults (3/2) give one client's worth of dropout tolerance; raise both
    # fl_min_clients and fl_secagg_num_shares together in production (e.g.
    # 7/4) for more.
    fl_secagg_enabled: bool = True
    fl_secagg_num_shares: int = 3
    fl_secagg_reconstruction_threshold: int = 2
    fl_secagg_clipping_range: float = 8.0
    fl_secagg_quantization_range: int = 4_194_304
    # Flower's default modulus_range (2**32) overflows numpy's platform-default
    # int dtype in RandomState.randint on Windows (`long` is 32-bit there,
    # 64-bit on Linux/macOS) — "high is out of bounds for int32". 2**30 keeps
    # every masked value within signed int32 range on every platform while
    # staying a power of 2 well above quantization_range, as Flower requires.
    fl_secagg_modulus_range: int = 1_073_741_824
    fl_secagg_timeout: float = 30.0

    @field_validator("fl_secagg_num_shares")
    @classmethod
    def num_shares_must_be_positive(cls, v: int) -> int:
        if v <= 2:
            raise ValueError(
                "fl_secagg_num_shares must be > 2 (Flower treats an integer "
                "num_shares of 1 or 2 as degenerate secret sharing)"
            )
        return v

    # ── MLflow ────────────────────────────────────────────────────────────
    mlflow_tracking_uri: str = ""
    mlflow_experiment_name: str = "privashield-phishing"

    @field_validator("fl_privacy_epsilon")
    @classmethod
    def epsilon_must_be_positive(cls, v: float) -> float:
        if v <= 0:
            raise ValueError("Privacy epsilon must be > 0")
        return v

    @model_validator(mode="after")
    def secagg_thresholds_must_be_consistent(self) -> "Settings":
        if not self.fl_secagg_enabled:
            return self
        if self.fl_secagg_reconstruction_threshold < 2:
            raise ValueError("fl_secagg_reconstruction_threshold must be >= 2")
        if self.fl_secagg_reconstruction_threshold >= self.fl_secagg_num_shares:
            raise ValueError(
                "fl_secagg_reconstruction_threshold must be strictly less than "
                "fl_secagg_num_shares"
            )
        if self.fl_secagg_num_shares > self.fl_min_clients:
            raise ValueError(
                "fl_secagg_num_shares cannot exceed fl_min_clients — SecAgg+ needs "
                "at least num_shares clients participating each round"
            )
        return self

    @property
    def is_full_ml(self) -> bool:
        """True when heavy ML deps should be loaded."""
        return not self.demo_mode


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
