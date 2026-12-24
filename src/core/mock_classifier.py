"""
MockEmailThreatClassifier — runs without PyTorch/transformers.

Uses rule-based heuristics to produce realistic outputs for demos,
CI tests, and Railway free-tier deployments. Every result is
deterministic for the same input so tests are reproducible.
"""
from __future__ import annotations

import hashlib
import math
import re

from src.api.schemas import AttachmentMetaSchema, EmailHeaderSchema, ThreatScoreSchema
from src.config import Settings
from src.core.types import ClassificationResult
from src.defense.layer import AdversarialDefenseLayer
from src.logging_config import get_logger

log = get_logger(__name__)

_URGENCY_TERMS = [
    "immediately", "urgent", "action required", "verify now",
    "account suspended", "limited time", "expires today", "click here",
    "confirm your identity", "unusual activity",
]
_CRED_TERMS = ["password", "username", "login", "sign in", "verify your account"]
_BEC_TERMS = ["wire transfer", "invoice attached", "payment pending", "direct deposit"]
_SUSPICIOUS_TLDS = [".xyz", ".tk", ".ml", ".ga", ".cf", ".gq"]
_DANGEROUS_EXTS = [".exe", ".js", ".vbs", ".ps1", ".hta", ".xlsm", ".docm"]


_NONCE = re.compile(r":[0-9a-f]{0,12}(?:\]\]|$)")


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def _stable_hash(text: str) -> float:
    """Deterministic float in [0, 1) from text hash — adds realistic variance."""
    text = _NONCE.sub("]]", text)  # placeholders differ per session, scores must not
    h = int(hashlib.sha256(text.encode()).hexdigest()[:8], 16)
    return (h % 10000) / 10000.0


class MockEmailThreatClassifier:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.defense = AdversarialDefenseLayer()
        log.info("mock_classifier.initialized")

    async def classify(
        self,
        body: str,
        header: EmailHeaderSchema,
        urls: list[str],
        attachments: list[AttachmentMetaSchema],
        sender_domain: str,
        sender_ip: str,
        threat_context,
    ) -> ClassificationResult:
        clean_body, adv_flags = self.defense.sanitize(body)
        body_lower = clean_body.lower()

        # ── Scoring heuristics ──────────────────────────────────────────
        urgency_hits = sum(1 for t in _URGENCY_TERMS if t in body_lower)
        cred_hits = sum(1 for t in _CRED_TERMS if t in body_lower)
        bec_hits = sum(1 for t in _BEC_TERMS if t in body_lower)

        spf_fail = "pass" not in header.received_spf.lower()
        dkim_missing = not header.dkim_signature
        dmarc_fail = "fail" in header.dmarc_result.lower()
        reply_mismatch = bool(header.reply_to and header.reply_to != header.from_address)

        suspicious_url = any(tld in u for u in urls for tld in _SUSPICIOUS_TLDS)
        has_login_url = any("login" in u or "verify" in u or "secure" in u for u in urls)
        dangerous_att = any(
            a.filename.endswith(ext) for a in attachments for ext in _DANGEROUS_EXTS
        )
        high_entropy = any(a.entropy > 7.0 for a in attachments)

        noise = _stable_hash(_NONCE.sub("]]", body)[:64] + header.from_address) * 0.05

        phishing = _sigmoid(
            urgency_hits * 0.9 + cred_hits * 1.2 + (1.5 if suspicious_url else 0)
            + (1.0 if has_login_url else 0) - 2.0 + noise
        )
        bec = _sigmoid(
            bec_hits * 1.5 + (2.5 if reply_mismatch else 0)
            + (1.0 if spf_fail else 0) - 2.5 + noise
        )
        spoofing = _sigmoid(
            (1.5 if spf_fail else 0) + (1.0 if dkim_missing else 0)
            + (1.5 if dmarc_fail else 0) - 2.0 + noise
        )
        urgency = _sigmoid(urgency_hits * 1.1 - 1.5 + noise)
        credential = _sigmoid(
            cred_hits * 1.0 + (1.5 if has_login_url else 0)
            + (1.0 if dangerous_att else 0) + (0.5 if high_entropy else 0) - 1.5 + noise
        )

        scores_dict = {
            "phishing": round(phishing, 4),
            "bec": round(bec, 4),
            "spoofing": round(spoofing, 4),
            "urgency_manipulation": round(urgency, 4),
            "credential_harvesting": round(credential, 4),
        }

        overall = max(scores_dict.values())
        dominant = max(scores_dict, key=scores_dict.get)
        verdict = (
            "malicious" if overall >= 0.70
            else "suspicious" if overall >= 0.45
            else "clean"
        )

        explanation = self._explain(scores_dict, adv_flags, spf_fail, dkim_missing,
                                    dmarc_fail, reply_mismatch)

        return ClassificationResult(
            verdict=verdict,
            dominant_threat=dominant,
            scores=ThreatScoreSchema(**scores_dict),
            overall_score=round(overall, 4),
            confidence=round(min(overall * 1.1 + 0.05, 1.0), 4),
            epsilon_used=0.0,
            adversarial_flags=adv_flags,
            explanation=explanation,
        )

    def _explain(
        self,
        scores: dict,
        adv_flags: list,
        spf_fail: bool,
        dkim_missing: bool,
        dmarc_fail: bool,
        reply_mismatch: bool,
    ) -> list[str]:
        lines = []
        for k, v in sorted(scores.items(), key=lambda x: -x[1]):
            if v > 0.35:
                lines.append(f"{k.replace('_', ' ').title()}: {v:.1%}")
        if spf_fail:
            lines.append("SPF check failed")
        if dkim_missing:
            lines.append("DKIM signature absent")
        if dmarc_fail:
            lines.append("DMARC policy failed")
        if reply_mismatch:
            lines.append("Reply-To / From mismatch (BEC indicator)")
        if adv_flags:
            lines.append(f"Adversarial: {', '.join(adv_flags)}")
        return lines

    async def close(self) -> None:
        pass
