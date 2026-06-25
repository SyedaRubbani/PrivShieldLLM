"""Threat intelligence endpoints."""
from __future__ import annotations

from fastapi import APIRouter, Request
from pydantic import BaseModel

router = APIRouter()


class FeedStatusResponse(BaseModel):
    feed: str
    status: str
    record_count: int
    last_refreshed: str


class IoCLookupResponse(BaseModel):
    indicator: str
    found: bool
    sources: list[str]
    campaigns: list[str]
    confidence: float


@router.get("/intelligence/status", summary="Threat feed status")
async def feed_status(request: Request) -> list[FeedStatusResponse]:
    rasi = request.app.state.rasi
    return await rasi.feed_status()


@router.get("/intelligence/lookup", summary="Look up an IoC")
async def ioc_lookup(request: Request, indicator: str) -> IoCLookupResponse:
    rasi = request.app.state.rasi
    return await rasi.lookup(indicator)
