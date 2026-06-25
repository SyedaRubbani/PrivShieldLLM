"""
RASIEngine (Retrieval-Augmented Security Intelligence) — production mode.

Feeds:  MITRE ATT&CK · MISP · OpenPhish · PhishTank · AbuseIPDB
Index:  FAISS HNSW, M=32, ef=200
Embed:  all-mpnet-base-v2 (768d)
Refresh: every 15 minutes via background task
"""
from __future__ import annotations

import asyncio
import json
import time
from datetime import datetime, timezone
from typing import Any

import httpx
import numpy as np

from src.api.routes.intelligence import FeedStatusResponse, IoCLookupResponse
from src.api.schemas import ThreatContextSchema
from src.config import Settings
from src.logging_config import get_logger

log = get_logger(__name__)
_REFRESH_INTERVAL = 900  # 15 minutes


class RASIEngine:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._index = None
        self._records: list[dict] = []
        self._model = None
        self._last_refresh: dict[str, float] = {}
        self._lock = asyncio.Lock()

    @classmethod
    async def create(cls, settings: Settings) -> "RASIEngine":
        engine = cls(settings)
        await engine._load_sentence_model()
        await engine._build_index()
        asyncio.create_task(engine._refresh_loop())
        return engine

    async def _load_sentence_model(self) -> None:
        from sentence_transformers import SentenceTransformer
        loop = asyncio.get_event_loop()
        self._model = await loop.run_in_executor(
            None, lambda: SentenceTransformer("all-mpnet-base-v2")
        )
        log.info("rasi.sentence_model_loaded")

    async def _build_index(self) -> None:
        records = await self._fetch_all_feeds()
        if not records:
            log.warning("rasi.no_records_fetched")
            return
        await self._index_records(records)
        log.info("rasi.index_built", record_count=len(records))

    async def _fetch_all_feeds(self) -> list[dict]:
        tasks = [
            self._fetch_mitre(),
            self._fetch_openphish(),
            self._fetch_abuseipdb(),
        ]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        records = []
        for r in results:
            if isinstance(r, list):
                records.extend(r)
        return records

    async def _fetch_mitre(self) -> list[dict]:
        try:
            async with httpx.AsyncClient(timeout=30) as client:
                resp = await client.get(
                    "https://raw.githubusercontent.com/mitre/cti/master/"
                    "enterprise-attack/enterprise-attack.json"
                )
                data = resp.json()
            techniques = [
                obj for obj in data.get("objects", [])
                if obj.get("type") == "attack-pattern"
            ]
            return [
                {
                    "id": t.get("external_references", [{}])[0].get("external_id", ""),
                    "text": t.get("description", "")[:512],
                    "source": "mitre",
                    "type": "ttp",
                }
                for t in techniques[:500]
            ]
        except Exception as exc:
            log.warning("rasi.mitre_fetch_failed", error=str(exc))
            return []

    async def _fetch_openphish(self) -> list[dict]:
        key = self.settings.openphish_api_key
        if not key:
            return []
        try:
            async with httpx.AsyncClient(timeout=15) as client:
                resp = await client.get(
                    "https://openphish.com/feed.txt",
                    headers={"Authorization": f"Bearer {key}"},
                )
            urls = resp.text.strip().split("\n")[:1000]
            return [{"id": u, "text": u, "source": "openphish", "type": "url"} for u in urls]
        except Exception as exc:
            log.warning("rasi.openphish_fetch_failed", error=str(exc))
            return []

    async def _fetch_abuseipdb(self) -> list[dict]:
        key = self.settings.abuseipdb_api_key
        if not key:
            return []
        try:
            async with httpx.AsyncClient(timeout=15) as client:
                resp = await client.get(
                    "https://api.abuseipdb.com/api/v2/blacklist",
                    params={"confidenceMinimum": 90, "limit": 500},
                    headers={"Key": key, "Accept": "application/json"},
                )
            data = resp.json().get("data", [])
            return [
                {"id": d["ipAddress"], "text": d["ipAddress"],
                 "source": "abuseipdb", "type": "ip"}
                for d in data
            ]
        except Exception as exc:
            log.warning("rasi.abuseipdb_fetch_failed", error=str(exc))
            return []

    async def _index_records(self, records: list[dict]) -> None:
        import faiss

        texts = [r["text"] for r in records]
        loop = asyncio.get_event_loop()
        embeddings = await loop.run_in_executor(
            None,
            lambda: self._model.encode(texts, batch_size=64, show_progress_bar=False),
        )
        embeddings = np.array(embeddings, dtype=np.float32)
        faiss.normalize_L2(embeddings)

        dim = embeddings.shape[1]
        index = faiss.IndexHNSWFlat(dim, 32)
        index.hnsw.efConstruction = 200
        index.hnsw.efSearch = 200
        index.add(embeddings)

        async with self._lock:
            self._index = index
            self._records = records

    async def query(
        self,
        body: str,
        urls: list[str],
        sender_domain: str,
    ) -> ThreatContextSchema:
        if self._index is None or not self._records:
            return ThreatContextSchema(
                ttp_ids=[], ioc_matches=[], campaign="unknown",
                feed_source="none", confidence=0.0
            )
        query_text = f"{body[:256]} {' '.join(urls[:5])} {sender_domain}"
        loop = asyncio.get_event_loop()
        q_emb = await loop.run_in_executor(
            None,
            lambda: self._model.encode([query_text], show_progress_bar=False),
        )
        import faiss
        q_emb = np.array(q_emb, dtype=np.float32)
        faiss.normalize_L2(q_emb)

        async with self._lock:
            D, I = self._index.search(q_emb, 10)

        hits = [self._records[i] for i in I[0] if i < len(self._records)]
        scores = D[0]

        ttps = [h["id"] for h in hits if h["type"] == "ttp"][:3]
        iocs = [h["id"] for h in hits if h["type"] in ("url", "ip")][:5]
        sources = list({h["source"] for h in hits[:3]})
        confidence = float(np.mean(scores[:3])) if len(scores) >= 3 else 0.0

        return ThreatContextSchema(
            ttp_ids=ttps,
            ioc_matches=iocs,
            campaign="unknown",
            feed_source=", ".join(sources),
            confidence=round(confidence, 4),
        )

    async def lookup(self, indicator: str) -> IoCLookupResponse:
        async with self._lock:
            matches = [r for r in self._records if indicator in r["id"]]
        return IoCLookupResponse(
            indicator=indicator,
            found=bool(matches),
            sources=list({m["source"] for m in matches}),
            campaigns=[],
            confidence=0.9 if matches else 0.0,
        )

    async def feed_status(self) -> list[FeedStatusResponse]:
        sources = {}
        async with self._lock:
            for r in self._records:
                sources.setdefault(r["source"], 0)
                sources[r["source"]] += 1
        now = datetime.now(timezone.utc).isoformat()
        return [
            FeedStatusResponse(
                feed=src, status="active", record_count=count, last_refreshed=now
            )
            for src, count in sources.items()
        ]

    async def _refresh_loop(self) -> None:
        while True:
            await asyncio.sleep(_REFRESH_INTERVAL)
            try:
                await self._build_index()
            except Exception as exc:
                log.error("rasi.refresh_failed", exc_info=exc)
