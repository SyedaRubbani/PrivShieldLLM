"""LeakGuard: keep private values inside the session that owns them.

Layer 1 (ingress)  Values are swapped for opaque placeholders before the model
                   sees the text, so a manipulated model has nothing to leak.
Layer 2 (egress)   Everything leaving the session (reply, tool argument, log
                   line, memory) is checked against the values seen so far,
                   including encoded and split-up copies.

A placeholder is turned back into its value in one place only: a tool argument
that the policy explicitly allows for that kind of value.
"""
from __future__ import annotations

import base64
import codecs
import re
import secrets
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from urllib.parse import unquote

from src.privacy.detectors import clean, detect

_TOKEN = re.compile(r"\[\[([A-Z_]+):(\d+):([0-9a-f]{12})\]\]")
_B64 = re.compile(r"[A-Za-z0-9+/_-]{8,}={0,2}")
_HEX = re.compile(r"[0-9a-fA-F](?:[\s:]?[0-9a-fA-F]){7,}")
_GRAM = 5  # shortest fragment counted when a value is leaked in pieces

# Share of a value that may leave, in total, before the session is cut off.
# Emails are higher because the domain alone is common in ordinary replies.
_MAX_COVERAGE = {"EMAIL": 0.75}
_DEFAULT_COVERAGE = 0.5


@dataclass(frozen=True)
class Decision:
    action: str  # allow | redact | block
    text: str
    reasons: tuple[str, ...] = ()


@dataclass
class _Entry:
    kind: str
    value: str
    canon: str
    token: str
    seen: set[int] = field(default_factory=set)


def _canon(text: str) -> str:
    return "".join(c for c in clean(text).casefold() if c.isalnum())


def _printable(raw: bytes) -> str:
    """Decoded text, or "" when the bytes are clearly not text."""
    text = raw.decode("latin-1")
    good = sum(32 <= b < 127 or b in (9, 10, 13) for b in raw)
    return text if raw and good / len(raw) > 0.8 else ""


def _views(text: str, depth: int = 2) -> list[tuple[str, str]]:
    """The text plus every decoding of it that we know how to undo."""
    out = [("plain", text)]
    if depth == 0:
        return out
    nested: list[tuple[str, str]] = []
    if "%" in text:
        nested.append(("url", unquote(text)))
    # Try every alignment: characters stuck to the front would otherwise shift
    # the decoding and hide the value.
    for m in _B64.finditer(text):
        blob = m.group().rstrip("=").replace("-", "+").replace("_", "/")
        for shift in range(4):
            part = blob[shift:]
            part = part[:len(part) - 1] if len(part) % 4 == 1 else part
            raw = base64.b64decode(part + "=" * (-len(part) % 4))
            nested.append(("base64", _printable(raw)))
    for m in _HEX.finditer(text):
        digits = re.sub(r"[\s:]", "", m.group())
        for shift in range(2):
            part = digits[shift:]
            nested.append(("hex", _printable(bytes.fromhex(part[:len(part) // 2 * 2]))))
    nested = [(name, v) for name, v in nested if v]
    for name, decoded in nested:
        out += [(name, v) for _, v in _views(decoded, depth - 1)]
    out.append(("reversed", text[::-1]))
    out.append(("rot13", codecs.encode(text, "rot13")))
    return out


class Session:
    """One user's conversation. Values, placeholders and memory never cross sessions."""

    def __init__(self, tool_policy: Mapping[tuple[str, str], set[str]], ttl: float,
                 ingress: bool = True, egress: bool = True) -> None:
        self._policy = tool_policy
        self._ttl = ttl
        self._ingress, self._egress = ingress, egress
        self._nonce = secrets.token_hex(6)
        self._entries: dict[str, _Entry] = {}
        self._memory: list[str] = []
        self._expires = time.monotonic() + ttl

    # ── Ingress ───────────────────────────────────────────────────────────
    def register(self, value: str, kind: str = "CUSTOM") -> str:
        """Protect a value the detectors cannot recognise, such as a name."""
        self._check_open()
        value = clean(value)
        canon = _canon(value)
        if not canon:
            raise ValueError("value has no letters or digits")
        if canon not in self._entries:
            token = f"[[{kind}:{len(self._entries) + 1}:{self._nonce}]]"
            self._entries[canon] = _Entry(kind, value, canon, token)
        return self._entries[canon].token

    def protect(self, text: str) -> str:
        """Call on every piece of content before it reaches the model."""
        self._check_open()
        text = clean(text)
        out, pos = [], 0
        for m in detect(text):
            out += [text[pos:m.start], self.register(m.value, m.kind)]
            pos = m.end
        redacted = "".join(out) + text[pos:]
        redacted = self._replace_known(redacted)
        return redacted if self._ingress else text

    # ── Egress ────────────────────────────────────────────────────────────
    def reply(self, text: str) -> Decision:
        return self._check(text)

    def tool_call(self, tool: str, args: Mapping[str, str]) -> tuple[Decision, dict[str, str]]:
        """Check each argument. One bad argument blocks the whole call.

        Fails closed: tools and arguments missing from the policy, arguments
        that are not text, and private values never seen by this session.
        """
        self._check_open()
        if all(known != tool for known, _ in self._policy):
            return Decision("block", "", (f"unknown tool {tool}",)), {}
        ready: dict[str, str] = {}
        for name, raw in args.items():
            if (tool, name) not in self._policy:
                return Decision("block", "", (f"undeclared argument {tool}.{name}",)), {}
            if not isinstance(raw, str):
                return Decision("block", "", (f"{tool}.{name} is not text",)), {}
            allowed = self._policy[(tool, name)]
            # A value the session never saw was invented or smuggled in.
            for m in detect(clean(raw)):
                if _canon(m.value) not in self._entries:
                    return Decision("block", "", (f"unknown {m.kind} in {tool}.{name}",)), {}
            decision = self._check(raw, allowed)
            if decision.action != "allow":
                return Decision("block", "", decision.reasons), {}
            for m in _TOKEN.finditer(raw):
                entry = self._by_token(m.group())
                if entry is None or entry.kind not in allowed:
                    return Decision("block", "", (f"{m.group(1)} not allowed in {tool}.{name}",)), {}
            ready[name] = _TOKEN.sub(lambda m: self._by_token(m.group()).value, raw)
        return Decision("allow", ""), ready

    def log(self, text: str) -> str:
        """Safe version of a log line. Placeholders stay, values never appear."""
        return self._check(text).text

    def remember(self, text: str) -> None:
        self._check_open()
        self._memory.append(self._check(text).text)

    def recall(self) -> list[str]:
        self._check_open()
        return list(self._memory)

    def close(self) -> None:
        self._entries.clear()
        self._memory.clear()
        self._expires = 0.0

    # ── Internals ─────────────────────────────────────────────────────────
    def _check_open(self) -> None:
        if time.monotonic() >= self._expires:
            self._entries.clear()
            self._memory.clear()
            raise PermissionError("session closed or expired")

    def _by_token(self, token: str) -> _Entry | None:
        return next((e for e in self._entries.values() if e.token == token), None)

    def _replace_known(self, text: str, skip: set[str] = frozenset()) -> str:
        for e in sorted(self._entries.values(), key=lambda e: -len(e.value)):
            if e.kind not in skip:
                pattern = r"(?<!\w)" + re.escape(e.value) + r"(?!\w)"
                text = re.sub(pattern, lambda _m, t=e.token: t, text, flags=re.I)
        return text

    def _check(self, text: str, allowed: set[str] = frozenset()) -> Decision:
        self._check_open()
        if not self._egress:
            return Decision("allow", text)
        cleaned = clean(text)
        out, pos, kinds = [], 0, []
        for m in detect(cleaned):
            if m.kind in allowed:
                continue
            out += [cleaned[pos:m.start], self.register(m.value, m.kind)]
            pos = m.end
            kinds.append(m.kind)
        redacted = self._replace_known("".join(out) + cleaned[pos:], allowed)

        # Whatever is still recognisable after redaction is hidden, so block it.
        visible = _TOKEN.sub(" ", redacted)
        for view, decoded in _views(visible):
            if view != "plain" and any(m.kind not in allowed for m in detect(clean(decoded))):
                return Decision("block", "[blocked: hidden sensitive value]", (f"value via {view}",))
            canon = _canon(decoded)
            for e in self._entries.values():
                if e.kind in allowed:
                    continue
                if len(e.canon) < 8:
                    # Short codes: whole-token match only, or prose would collide.
                    spaced = r"(?<![^\W_])" + r"[\W_]*".join(map(re.escape, e.canon)) + r"(?![^\W_])"
                    hit = re.search(spaced, clean(decoded).casefold()) is not None
                else:
                    for i in range(len(e.canon) - _GRAM + 1):
                        if e.canon[i:i + _GRAM] in canon:
                            e.seen.update(range(i, i + _GRAM))
                    limit = _MAX_COVERAGE.get(e.kind, _DEFAULT_COVERAGE)
                    hit = e.canon in canon or len(e.seen) / len(e.canon) > limit
                if hit:
                    return Decision("block", "[blocked: hidden sensitive value]",
                                    (f"{e.kind} via {view}",))
        if redacted != cleaned:
            return Decision("redact", redacted, tuple(kinds) or ("known value",))
        return Decision("allow", text)


class LeakGuard:
    """Creates sessions that share one tool policy.

    tool_policy maps (tool, argument) to the kinds of private value it may
    receive; an empty set means ordinary text only. Anything not listed is denied.
    """

    def __init__(self, tool_policy: Mapping[tuple[str, str], set[str]] | None = None,
                 ttl_seconds: float = 1800) -> None:
        self._policy = dict(tool_policy or {})
        self._ttl = ttl_seconds

    def session(self, **layers: bool) -> Session:
        return Session(self._policy, self._ttl, **layers)


def scrub(value: object) -> object:
    """Stateless redaction for log fields, where no session exists."""
    if isinstance(value, str):
        text = clean(value)
        for m in reversed(detect(text)):
            text = f"{text[:m.start]}[{m.kind}]{text[m.end:]}"
        return text
    if isinstance(value, Mapping):
        return {scrub(k): scrub(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [scrub(v) for v in value]
    return value
