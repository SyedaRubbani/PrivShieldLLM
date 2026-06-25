"""Request / response schemas for the analysis API."""
from __future__ import annotations

from typing import Annotated

from pydantic import BaseModel, EmailStr, Field, HttpUrl


class EmailHeaderSchema(BaseModel):
    from_address: Annotated[str, Field(description="Sender address")]
    to_address: str = ""
    subject: str = ""
    reply_to: str = ""
    return_path: str = ""
    received_spf: str = ""
    dkim_signature: str = ""
    dmarc_result: str = ""
    message_id: str = ""
    date: str = ""
    x_mailer: str = ""
    x_originating_ip: str = ""


class AttachmentMetaSchema(BaseModel):
    filename: str = ""
    mime_type: str = ""
    size_bytes: int = 0
    sha256: str = ""
    entropy: float = 0.0


class AnalyzeEmailRequest(BaseModel):
    body: Annotated[str, Field(min_length=1, max_length=50_000)]
    header: EmailHeaderSchema
    urls: list[str] = Field(default_factory=list, max_length=50)
    attachments: list[AttachmentMetaSchema] = Field(default_factory=list, max_length=20)
    sender_domain: str = ""
    sender_ip: str = ""
    request_id: str = ""


class ThreatScoreSchema(BaseModel):
    phishing: float
    bec: float
    spoofing: float
    urgency_manipulation: float
    credential_harvesting: float


class ThreatContextSchema(BaseModel):
    ttp_ids: list[str]
    ioc_matches: list[str]
    campaign: str
    feed_source: str
    confidence: float


class AnalyzeEmailResponse(BaseModel):
    request_id: str
    verdict: str                 # clean | suspicious | malicious
    threat_type: str             # dominant threat category
    threat_scores: ThreatScoreSchema
    overall_score: float
    confidence: float
    latency_ms: float
    privacy_epsilon_used: float
    threat_context: ThreatContextSchema
    adversarial_flags: list[str]
    explanation: list[str]
    demo_mode: bool
