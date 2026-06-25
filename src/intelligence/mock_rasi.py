"""MockRASIEngine — keyword-based threat intelligence for demo/Railway mode."""
from __future__ import annotations

from datetime import datetime, timezone

from src.api.routes.intelligence import FeedStatusResponse, IoCLookupResponse
from src.api.schemas import ThreatContextSchema
from src.config import Settings
from src.logging_config import get_logger

log = get_logger(__name__)

# Embedded static threat records (representative sample)
_MOCK_RECORDS = [
    {"id": "T1566.001", "text": "phishing spear attachment", "source": "mitre", "type": "ttp"},
    {"id": "T1566.002", "text": "phishing spear link", "source": "mitre", "type": "ttp"},
    {"id": "T1598.003", "text": "spearphishing via service", "source": "mitre", "type": "ttp"},
    {"id": "T1534", "text": "internal spearphishing lateral movement", "source": "mitre", "type": "ttp"},
    {"id": "T1078", "text": "valid accounts credential access", "source": "mitre", "type": "ttp"},
    {"id": "T1059", "text": "command scripting interpreter execution", "source": "mitre", "type": "ttp"},
    {"id": "http://phish-example.xyz/login", "text": "credential harvesting page", "source": "openphish", "type": "url"},
    {"id": "http://paypal-secure-verify.tk", "text": "paypal phish", "source": "openphish", "type": "url"},
    {"id": "192.0.2.1", "text": "known malicious IP", "source": "abuseipdb", "type": "ip"},
    {"id": "198.51.100.5", "text": "spam source IP", "source": "abuseipdb", "type": "ip"},
]


class MockRASIEngine:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        log.info("mock_rasi.initialized", records=len(_MOCK_RECORDS))

    async def query(
        self, body: str, urls: list[str], sender_domain: str
    ) -> ThreatContextSchema:
        combined = f"{body} {' '.join(urls)} {sender_domain}".lower()

        matched_ttps = []
        matched_iocs = []

        for rec in _MOCK_RECORDS:
            keywords = rec["text"].split()
            if any(kw in combined for kw in keywords):
                if rec["type"] == "ttp":
                    matched_ttps.append(rec["id"])
                else:
                    matched_iocs.append(rec["id"])

        sources = list({
            rec["source"] for rec in _MOCK_RECORDS
            if rec["id"] in matched_ttps + matched_iocs
        })

        return ThreatContextSchema(
            ttp_ids=matched_ttps[:3],
            ioc_matches=matched_iocs[:5],
            campaign="demo_campaign" if matched_ttps else "unknown",
            feed_source=", ".join(sources) if sources else "none",
            confidence=0.75 if matched_ttps else 0.0,
        )

    async def lookup(self, indicator: str) -> IoCLookupResponse:
        matches = [r for r in _MOCK_RECORDS if indicator in r["id"]]
        return IoCLookupResponse(
            indicator=indicator,
            found=bool(matches),
            sources=list({m["source"] for m in matches}),
            campaigns=[],
            confidence=0.9 if matches else 0.0,
        )

    async def feed_status(self) -> list[FeedStatusResponse]:
        sources: dict[str, int] = {}
        for r in _MOCK_RECORDS:
            sources[r["source"]] = sources.get(r["source"], 0) + 1
        now = datetime.now(timezone.utc).isoformat()
        return [
            FeedStatusResponse(feed=s, status="demo", record_count=c, last_refreshed=now)
            for s, c in sources.items()
        ]
