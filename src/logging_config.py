"""Structured logging via structlog."""
from __future__ import annotations

import logging
import sys

import structlog

from src.privacy.guard import scrub


def redact_event(_logger, _method: str, event: dict) -> dict:
    """Last stop before output: no sensitive value reaches the log sink."""
    exc = event.pop("exc_info", None)
    if exc:
        # Exception messages and tracebacks can quote user content; keep the type.
        if exc is True:
            exc = sys.exc_info()[1]
        elif isinstance(exc, tuple):
            exc = exc[1]
        event["exc_type"] = type(exc).__name__
    return {k: scrub(v) for k, v in event.items()}


def configure_logging(level: str = "info") -> None:
    log_level = getattr(logging, level.upper(), logging.INFO)

    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.processors.StackInfoRenderer(),
            redact_event,
            structlog.dev.ConsoleRenderer() if sys.stderr.isatty()
            else structlog.processors.JSONRenderer(),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(log_level),
        context_class=dict,
        logger_factory=structlog.PrintLoggerFactory(),
        cache_logger_on_first_use=True,
    )


def get_logger(name: str) -> structlog.BoundLogger:
    return structlog.get_logger(name)
