"""
POST /api/v1/analyze  — classify an email for phishing / BEC / spoofing threats.
"""
from __future__ import annotations

import re
import time
import uuid

from fastapi import APIRouter, HTTPException, Request

from src.api.schemas import AnalyzeEmailRequest, AnalyzeEmailResponse, AttachmentMetaSchema
from src.config import get_settings
from src.logging_config import get_logger
from src.privacy import LeakGuard, Session

router = APIRouter()
log = get_logger(__name__)
settings = get_settings()
guard = LeakGuard()


_VERDICTS = {"clean", "suspicious", "malicious"}
_MIME = re.compile(r"[\w.+-]+/[\w.+-]+")
_SHA256 = re.compile(r"[0-9a-fA-F]{64}")
_EXTENSIONS = set(
    "exe js vbs ps1 hta bat cmd scr msi jar lnk iso doc docx docm xls xlsx xlsm ppt pptx pptm "
    "pdf rtf txt csv html htm eml zip rar 7z gz png jpg jpeg gif".split()
)


def _protect_attachment(session: Session, item: AttachmentMetaSchema) -> AttachmentMetaSchema:
    """Protect the name, keep a known extension, drop malformed type and hash fields."""
    stem, dot, extension = item.filename.rpartition(".")
    if extension.lower() in _EXTENSIONS:
        safe = session.protect(stem)
        if "@" in safe:  # "jane@example.zip" is an address that ends like a file
            safe = session.register(stem, "EMAIL")
        filename = safe + dot + extension
    else:
        filename = session.protect(item.filename)
    return item.model_copy(update={
        "filename": filename,
        "mime_type": item.mime_type if _MIME.fullmatch(item.mime_type) else "",
        "sha256": item.sha256 if _SHA256.fullmatch(item.sha256) else "",
    })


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
    header = payload.header.model_copy(update={
        name: session.protect(value) for name, value in payload.header.model_dump().items()
    })
    attachments = [_protect_attachment(session, a) for a in payload.attachments]
    sender_domain = session.protect(payload.sender_domain)

    try:
        # 1. Retrieve threat context
        threat_ctx = await rasi.query(
            body=body,
            urls=urls,
            sender_domain=sender_domain,
        )

        # Retrieved text is untrusted too: clean it before the model or caller sees it
        threat_ctx = threat_ctx.model_copy(update={
            "ttp_ids": [session.protect(t) for t in threat_ctx.ttp_ids],
            "ioc_matches": [session.protect(i) for i in threat_ctx.ioc_matches],
            "campaign": session.protect(threat_ctx.campaign),
            "feed_source": session.protect(threat_ctx.feed_source),
        })

        # 2. Classify
        result = await classifier.classify(
            body=body,
            header=header,
            urls=urls,
            attachments=attachments,
            sender_domain=sender_domain,
            sender_ip=payload.sender_ip,
            threat_context=threat_ctx,
        )

        if result.verdict not in _VERDICTS:
            raise ValueError("unexpected verdict")

        # 3. Check generated text while the session still knows the values
        explanation = [session.reply(line).text for line in result.explanation]
        threat_type = session.reply(result.dominant_threat).text
        flags = [session.reply(flag).text for flag in result.adversarial_flags]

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
        threat_type=threat_type,
        threat_scores=result.scores,
        overall_score=result.overall_score,
        confidence=result.confidence,
        latency_ms=round(latency_ms, 2),
        privacy_epsilon_used=result.epsilon_used,
        threat_context=threat_ctx,
        adversarial_flags=flags,
        explanation=explanation,
        demo_mode=settings.demo_mode,
    )
