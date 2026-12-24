"""
PrivaShield FastAPI application.

Dual-mode startup:
  DEMO_MODE=true  → lightweight mocks, Railway free-tier compatible
  DEMO_MODE=false → full ML stack (TinyLlama + FAISS + Flower)
"""
from __future__ import annotations

import asyncio
import time
from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    Counter,
    Histogram,
    generate_latest,
)

from src.api.routes import analyze, federation, health, intelligence
from src.config import get_settings
from src.logging_config import configure_logging, get_logger

settings = get_settings()
configure_logging(settings.log_level)
log = get_logger(__name__)

# ── Prometheus metrics ────────────────────────────────────────────────────────
REQUEST_COUNT = Counter(
    "privashield_requests_total",
    "Total HTTP requests",
    ["method", "endpoint", "status"],
)
REQUEST_LATENCY = Histogram(
    "privashield_request_latency_seconds",
    "HTTP request latency",
    ["endpoint"],
    buckets=[0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5],
)
CLASSIFICATION_COUNT = Counter(
    "privashield_classifications_total",
    "Email classifications performed",
    ["threat_type", "verdict"],
)


# ── Lifespan ──────────────────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    log.info(
        "privashield.startup",
        demo_mode=settings.demo_mode,
        port=settings.port,
        version=app.version,
    )

    # Lazy-import heavy components only in full-ML mode
    if settings.is_full_ml:
        from src.core.classifier import EmailThreatClassifier
        from src.intelligence.rasi import RASIEngine

        app.state.classifier = await EmailThreatClassifier.create(settings)
        app.state.rasi = await RASIEngine.create(settings)
        log.info("privashield.ml_stack_loaded")
    else:
        from src.core.mock_classifier import MockEmailThreatClassifier
        from src.intelligence.mock_rasi import MockRASIEngine

        app.state.classifier = MockEmailThreatClassifier(settings)
        app.state.rasi = MockRASIEngine(settings)
        log.info("privashield.demo_mode_active")

    yield

    log.info("privashield.shutdown")
    if hasattr(app.state, "classifier"):
        await app.state.classifier.close()


# ── App factory ───────────────────────────────────────────────────────────────
def create_app() -> FastAPI:
    app = FastAPI(
        title="PrivaShield",
        summary="Privacy-preserving phishing & BEC detection",
        version="1.0.0",
        docs_url="/docs",
        redoc_url="/redoc",
        lifespan=lifespan,
    )

    # CORS — tighten origins in production
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )

    # ── Concurrency limiter ────────────────────────────────────────────────
    semaphore = asyncio.Semaphore(settings.max_concurrent_requests)

    @app.middleware("http")
    async def rate_limit_middleware(request: Request, call_next):
        async with semaphore:
            return await call_next(request)

    # ── Latency + count middleware ─────────────────────────────────────────
    @app.middleware("http")
    async def metrics_middleware(request: Request, call_next):
        start = time.perf_counter()
        response: Response = await call_next(request)
        duration = time.perf_counter() - start
        endpoint = request.url.path
        REQUEST_LATENCY.labels(endpoint=endpoint).observe(duration)
        REQUEST_COUNT.labels(
            method=request.method,
            endpoint=endpoint,
            status=str(response.status_code),
        ).inc()
        return response

    # ── Validation errors: say what is wrong without repeating the input ───
    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(request: Request, exc: RequestValidationError):
        detail = [{"type": e["type"], "loc": e["loc"], "msg": e["msg"]} for e in exc.errors()]
        return JSONResponse(status_code=422, content={"detail": detail})

    # ── Global exception handler ───────────────────────────────────────────
    @app.exception_handler(Exception)
    async def global_exception_handler(request: Request, exc: Exception):
        log.error("privashield.unhandled_error", exc_info=exc, path=request.url.path)
        return JSONResponse(
            status_code=500,
            content={"error": "internal_server_error"},
        )

    # ── Prometheus scrape endpoint ─────────────────────────────────────────
    @app.get("/metrics", include_in_schema=False)
    async def metrics():
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    # ── Routers ───────────────────────────────────────────────────────────
    app.include_router(health.router, tags=["health"])
    app.include_router(analyze.router, prefix="/api/v1", tags=["analysis"])
    app.include_router(intelligence.router, prefix="/api/v1", tags=["intelligence"])
    app.include_router(federation.router, prefix="/api/v1", tags=["federation"])

    return app


app = create_app()
