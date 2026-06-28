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


from fastapi.responses import HTMLResponse

@router.get("/", response_class=HTMLResponse, include_in_schema=False)
async def homepage():
    html = """<!DOCTYPE html>
<html><head><title>PrivaShield</title>
<style>
body{font-family:sans-serif;max-width:800px;margin:80px auto;padding:20px;background:#0f172a;color:#e2e8f0}
h1{color:#a78bfa;font-size:2.5em}
p{color:#94a3b8}
.badge{display:inline-block;background:#1e293b;border:1px solid #334155;padding:6px 16px;border-radius:20px;margin:4px;font-size:.9em}
.btn{display:inline-block;background:#7c3aed;color:white;padding:12px 28px;border-radius:8px;text-decoration:none;margin:8px;font-weight:bold}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:16px;margin:24px 0}
.card{background:#1e293b;border:1px solid #334155;border-radius:12px;padding:20px}
.green{color:#4ade80}
</style></head>
<body>
<h1>PrivaShield</h1>
<p>Privacy-Preserving Federated AI Platform for Phishing and BEC Detection</p>
<div>
<span class="badge">TinyLlama-1.1B + PEFT LoRA</span>
<span class="badge">Flower FedProx + SecAgg+</span>
<span class="badge">Opacus DP-SGD</span>
<span class="badge">FAISS HNSW RASI Engine</span>
</div>
<div class="grid">
<div class="card"><h3>Detection Heads</h3><p>Phishing - BEC - Spoofing - Urgency - Credential Harvesting</p></div>
<div class="card"><h3>Performance</h3><p>F1 &gt; 0.92 - Latency &lt; 100ms - FPR &lt; 2%</p></div>
<div class="card"><h3>Privacy</h3><p>Differential Privacy - Federated Learning - No raw email transmission</p></div>
<div class="card"><h3>Intelligence</h3><p>MITRE ATT&CK - MISP - OpenPhish - PhishTank - AbuseIPDB</p></div>
</div>
<p><span class="green">&#x25CF;</span> Live - Demo Mode - v1.0.0</p>
<a href="/docs" class="btn">API Docs</a>
<a href="/health" class="btn">Health Check</a>
<a href="/api/v1/federation/status" class="btn">Federation Status</a>
</body></html>"""
    return html
