"""Health and readiness endpoints."""
from __future__ import annotations

import platform
import time

from fastapi import APIRouter, Request
from pydantic import BaseModel

from src.config import get_settings

router = APIRouter()
_start_time = time.time()
settings = get_settings()


class HealthResponse(BaseModel):
    status: str
    version: str
    uptime_seconds: float
    demo_mode: bool
    python: str


class ReadinessResponse(BaseModel):
    ready: bool
    classifier: str
    rasi: str


@router.get("/health", response_model=HealthResponse, summary="Liveness probe")
async def health():
    return HealthResponse(
        status="ok",
        version="1.0.0",
        uptime_seconds=round(time.time() - _start_time, 2),
        demo_mode=settings.demo_mode,
        python=platform.python_version(),
    )


@router.get("/ready", response_model=ReadinessResponse, summary="Readiness probe")
async def ready(request: Request):
    classifier_ok = hasattr(request.app.state, "classifier")
    rasi_ok = hasattr(request.app.state, "rasi")
    return ReadinessResponse(
        ready=classifier_ok and rasi_ok,
        classifier="loaded" if classifier_ok else "not_loaded",
        rasi="loaded" if rasi_ok else "not_loaded",
    )
