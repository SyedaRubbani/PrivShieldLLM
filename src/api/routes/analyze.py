"""
POST /api/v1/analyze  — classify an email for phishing / BEC / spoofing threats.
"""
from __future__ import annotations

import time
import uuid

from fastapi import APIRouter, HTTPException, Request

from src.api.schemas import AnalyzeEmailRequest, AnalyzeEmailResponse
from src.config import get_settings
from src.logging_config import get_logger
from src.privacy import LeakGuard

router = APIRouter()
log = get_logger(__name__)
settings = get_settings()
guard = LeakGuard()


@router.post(
    "/analyze",
    response_model=AnalyzeEmailResponse,
    summary="Analyze an email for threats",
    description=(
        "Submit a parsed email (body, headers, URLs, attachment metadata) and receive "
        "per-head threat scores, a verdict, and retrieved threat-intelligence context."
    ),
)
async def analyze_email(request: Request, payload: AnalyzeEmailRequest) -> AnalyzeEmailResponse:
    req_id = payload.request_id or str(uuid.uuid4())
    start = time.perf_counter()

    log.info("analyze.start", request_id=req_id, subject_chars=len(payload.header.subject))

    classifier = request.app.state.classifier
    rasi = request.app.state.rasi

    # Private values become placeholders before retrieval or the model sees them.
    session = guard.session()
    body = session.protect(payload.body)
    urls = [session.protect(u) for u in payload.urls]

    try:
        # 1. Retrieve threat context
        threat_ctx = await rasi.query(
            body=body,
            urls=urls,
            sender_domain=payload.sender_domain,
        )

        # 2. Classify
        result = await classifier.classify(
            body=body,
            header=payload.header,
            urls=urls,
            attachments=payload.attachments,
            sender_domain=payload.sender_domain,
            sender_ip=payload.sender_ip,
            threat_context=threat_ctx,
        )

    except Exception as exc:
        log.error("analyze.error", request_id=req_id, exc_info=exc)
        raise HTTPException(status_code=500, detail="Classification failed") from exc
    finally:
        session.close()

    latency_ms = (time.perf_counter() - start) * 1000
    log.info(
        "analyze.complete",
        request_id=req_id,
        verdict=result.verdict,
        latency_ms=round(latency_ms, 2),
    )

    return AnalyzeEmailResponse(
        request_id=req_id,
        verdict=result.verdict,
        threat_type=result.dominant_threat,
        threat_scores=result.scores,
        overall_score=result.overall_score,
        confidence=result.confidence,
        latency_ms=round(latency_ms, 2),
        privacy_epsilon_used=result.epsilon_used,
        threat_context=threat_ctx,
        adversarial_flags=result.adversarial_flags,
        explanation=result.explanation,
        demo_mode=settings.demo_mode,
    )
