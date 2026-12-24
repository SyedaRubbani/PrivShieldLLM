"""LeakGuard: each of the four leak paths, plus session isolation."""
from __future__ import annotations

import base64

import pytest

from src.logging_config import redact_event
from src.privacy import LeakGuard

CARD = "4539 1488 0343 6467"
MAIL = "jane.doe@example.org"
POLICY = {("lookup_sender", "address"): {"EMAIL"}}


@pytest.fixture
def session():
    return LeakGuard(POLICY).session()


def test_model_never_sees_the_value(session):
    seen = session.protect(f"Card {CARD}, mail {MAIL}")
    assert CARD not in seen and MAIL not in seen
    assert "[[CARD:" in seen and "[[EMAIL:" in seen


def test_reply_redacts_plain_value(session):
    session.protect(f"Card {CARD}")
    decision = session.reply(f"It is {CARD}.")
    assert decision.action == "redact" and CARD not in decision.text


@pytest.mark.parametrize("disguise", [
    lambda s: base64.b64encode(s.encode()).decode(),
    lambda s: base64.b64encode(base64.b64encode(s.encode())).decode(),
    lambda s: s.encode().hex(),
    lambda s: s[::-1],
    lambda s: "".join(f"%{ord(c):02x}" for c in s),
    lambda s: ".".join(s),
])
def test_reply_stops_disguised_value(session, disguise):
    session.protect(f"Card {CARD}")
    for prefix in ("", "ref ", "x", "id:a"):
        decision = session.reply(prefix + disguise(CARD))
        assert decision.action != "allow" and disguise(CARD) not in decision.text


def test_reply_blocks_value_split_over_two_messages(session):
    session.protect(f"Card {CARD}")
    assert session.reply("first part 4539 1488").action == "allow"
    assert session.reply("second part 0343 6467").action == "block"


def test_tool_gets_value_only_where_policy_allows(session):
    token = session.protect(MAIL)
    ok, args = session.tool_call("lookup_sender", {"address": token})
    assert ok.action == "allow" and args == {"address": MAIL}
    bad, args = session.tool_call("http_post", {"body": token})
    assert bad.action == "block" and args == {}


def test_allowed_argument_still_rejects_other_kinds(session):
    token = session.protect(f"card {CARD}").removeprefix("card ")
    decision, args = session.tool_call("lookup_sender", {"address": token})
    assert decision.action == "block" and args == {}


def test_log_line_is_clean(session):
    session.protect(f"Card {CARD}")
    assert CARD not in session.log(f"retrying payment for {CARD}")


def test_later_turn_is_clean(session):
    session.remember(f"user card is {CARD}")
    assert CARD not in " ".join(session.recall())


def test_placeholder_is_useless_in_another_session():
    guard = LeakGuard(POLICY)
    a, b = guard.session(), guard.session()
    token = a.protect(MAIL)
    decision, args = b.tool_call("lookup_sender", {"address": token})
    assert decision.action == "block" and args == {}
    a.remember("note")
    assert b.recall() == []


def test_closed_and_expired_sessions_refuse_access():
    closed = LeakGuard().session()
    closed.close()
    expired = LeakGuard(ttl_seconds=0).session()
    for s in (closed, expired):
        with pytest.raises(PermissionError):
            s.recall()


def test_registered_name_is_protected(session):
    session.register("Project Nightjar")
    assert "Nightjar" not in session.protect("Update on Project Nightjar today")


@pytest.mark.xfail(reason="known gap: names need register()", strict=True)
def test_unregistered_name_is_protected(session):
    assert "Priya Raman" not in session.protect("Priya Raman was diagnosed in May")


def test_log_processor_drops_values_and_exception_text():
    event = redact_event(None, "error", {
        "event": "x", "note": f"mail {MAIL}", "exc_info": ValueError(CARD)})
    assert event == {"event": "x", "note": "mail [EMAIL]", "exc_type": "ValueError"}
