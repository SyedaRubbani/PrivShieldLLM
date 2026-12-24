"""Tool calls fail closed, and log keys are cleaned as well as values."""
from __future__ import annotations

import pytest

from src.privacy import LeakGuard
from src.privacy.guard import scrub

POLICY = {("lookup_sender", "address"): {"EMAIL"}}


@pytest.mark.parametrize("tool,args", [
    ("delete_everything", {"x": "hello"}),
    ("lookup_sender", {"note": "hello"}),
    ("lookup_sender", {"address": {"nested": "value"}}),
    ("lookup_sender", {"address": None}),
    ("lookup_sender", {"address": "never.seen@example.net"}),
])
def test_unlisted_or_malformed_calls_are_blocked(tool, args):
    decision, ready = LeakGuard(POLICY).session().tool_call(tool, args)
    assert decision.action == "block" and ready == {}


def test_log_keys_are_scrubbed():
    assert scrub({"a@example.org": 1}) == {"[EMAIL]": 1}


@pytest.mark.parametrize("value", ["ABCPE1234F", "98450 12345"])
def test_indian_identifiers_are_protected(value):
    assert value not in LeakGuard().session().protect(f"ref {value} on file")
