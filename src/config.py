"""
Central configuration — reads environment variables.
Railway injects PORT automatically; all other vars have safe defaults so the
app starts in demo mode with zero configuration.
"""
from __future__ import annotations

import secrets
from functools import lru_cache
from typing import Literal

from pydantic import Field, field_validator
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
    fl_min_clients: int = 2
    fl_num_rounds: int = 10
    fl_privacy_epsilon: float = 5.0
    fl_privacy_delta: float = 1e-5

    # ── MLflow ────────────────────────────────────────────────────────────
    mlflow_tracking_uri: str = ""
    mlflow_experiment_name: str = "privashield-phishing"

    @field_validator("fl_privacy_epsilon")
    @classmethod
    def epsilon_must_be_positive(cls, v: float) -> float:
        if v <= 0:
            raise ValueError("Privacy epsilon must be > 0")
        return v

    @property
    def is_full_ml(self) -> bool:
        """True when heavy ML deps should be loaded."""
        return not self.demo_mode


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
