"""Shared data classes used across the platform."""
from __future__ import annotations

from dataclasses import dataclass, field

from src.api.schemas import ThreatContextSchema, ThreatScoreSchema


@dataclass
class ClassificationResult:
    verdict: str                      # clean | suspicious | malicious
    dominant_threat: str              # phishing | bec | spoofing | urgency | credential_harvesting
    scores: ThreatScoreSchema
    overall_score: float
    confidence: float
    epsilon_used: float
    adversarial_flags: list[str] = field(default_factory=list)
    explanation: list[str] = field(default_factory=list)
