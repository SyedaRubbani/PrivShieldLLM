"""Federated learning status endpoint."""
from __future__ import annotations

from fastapi import APIRouter
from pydantic import BaseModel

from src.config import get_settings

router = APIRouter()
settings = get_settings()


class SecureAggregationSchema(BaseModel):
    enabled: bool
    protocol: str = "secagg+"
    num_shares: int
    reconstruction_threshold: int
    clipping_range: float
    quantization_range: int


class FederationStatusResponse(BaseModel):
    mode: str
    server_host: str
    server_port: int
    min_clients: int
    num_rounds: int
    privacy_epsilon: float
    privacy_delta: float
    secure_aggregation: SecureAggregationSchema
    status: str


@router.get("/federation/status", summary="Federated learning configuration")
async def federation_status() -> FederationStatusResponse:
    return FederationStatusResponse(
        mode="demo" if settings.demo_mode else "production",
        server_host=settings.fl_server_host,
        server_port=settings.fl_server_port,
        min_clients=settings.fl_min_clients,
        num_rounds=settings.fl_num_rounds,
        privacy_epsilon=settings.fl_privacy_epsilon,
        privacy_delta=settings.fl_privacy_delta,
        secure_aggregation=SecureAggregationSchema(
            enabled=settings.fl_secagg_enabled,
            num_shares=settings.fl_secagg_num_shares,
            reconstruction_threshold=settings.fl_secagg_reconstruction_threshold,
            clipping_range=settings.fl_secagg_clipping_range,
            quantization_range=settings.fl_secagg_quantization_range,
        ),
        status="configured" if not settings.demo_mode else "demo_stub",
    )
