"""Find sensitive values in text. Standard library only.

Checksums (Luhn, mod-97) are used where a format has one, so order numbers and
similar digit runs are not mistaken for cards or bank accounts.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass


@dataclass(frozen=True)
class Match:
    kind: str
    start: int
    end: int
    value: str


def clean(text: str) -> str:
    """NFKC-normalise and drop invisible format characters (zero-width, bidi)."""
    text = unicodedata.normalize("NFKC", text)
    return "".join(c for c in text if unicodedata.category(c) != "Cf")


def _luhn(value: str) -> bool:
    digits = [int(c) for c in value if c.isdigit()]
    if not 13 <= len(digits) <= 19 or len(set(digits)) == 1:
        return False
    total = 0
    for i, d in enumerate(reversed(digits)):
        if i % 2:
            d = d * 2 - 9 if d > 4 else d * 2
        total += d
    return total % 10 == 0


def _iban(value: str) -> bool:
    s = re.sub(r"\s", "", value).upper()
    if not 15 <= len(s) <= 34:
        return False
    return int("".join(str(int(c, 36)) for c in s[4:] + s[:4])) % 97 == 1


def _phone(value: str) -> bool:
    return 9 <= sum(c.isdigit() for c in value) <= 15


def _secretish(value: str) -> bool:
    # "password is required" is prose; "password is Tr0ub4dor" is a secret.
    return len(value) >= 4 and any(not c.isalpha() for c in value)


def _random_looking(value: str) -> bool:
    return any(c.isdigit() for c in value) and any(c.isalpha() for c in value)


def _strong_password(value: str) -> bool:
    return (_random_looking(value) and any(c in "!#$%^&*?~" for c in value)
            and "://" not in value and "=" not in value)


_LABEL = (
    r"(?:pass(?:word|wd|code|phrase)|pwd|secret|api[ _-]?key|access[ _-]?key|"
    r"(?:auth|access|bearer|refresh)[ _-]?token|otp|pin|"
    r"(?:verification|security|one[- ]time|login)[ _-]?code)"
)

# (kind, pattern, group holding the value, validator). Earlier entries win.
_RULES = [
    ("PRIVATE_KEY", re.compile(
        r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----", re.S), 0, None),
    ("JWT", re.compile(r"\beyJ[\w-]{8,}\.[\w-]{8,}\.[\w-]{8,}"), 0, None),
    ("API_KEY", re.compile(
        r"\b(?:AKIA[0-9A-Z]{16}|gh[pousr]_[A-Za-z0-9]{36,}|github_pat_\w{22,}|"
        r"sk-[A-Za-z0-9_-]{20,}|xox[abprs]-[A-Za-z0-9-]{10,}|AIza[\w-]{35})"), 0, None),
    ("SECRET", re.compile(
        r"[?&#](?:[\w-]*(?:token|key|sig|signature|password|session|sid|code|auth))=([^&\s#\"'<>]{6,})",
        re.I), 1, None),
    # Long random segment anywhere in a link: reset, invite and share URLs.
    ("SECRET", re.compile(r"(?<=[/=])(?<!//)([A-Za-z0-9_-]{20,})(?=[/?&#\s\"'<>]|$)"), 1, _random_looking),
    # One-time codes where the wording comes after, or a verb comes before.
    ("SECRET", re.compile(
        r"(?<![\w])(?:[A-Z]-)?(\d{4,8})(?= is (?:your|the)\b[^.\n]{0,40}\bcode\b)", re.I), 1, None),
    ("SECRET", re.compile(
        r"\b(?:(?:use|enter|type|with)(?: the| this)?(?: code)?|code)[ \t]+(\d{4,8})\b"
        r"(?=[^.\n]{0,40}\b(?:log|sign|verify|confirm|finish)\w*)", re.I), 1, None),
    ("SECRET", re.compile(
        r"\b" + _LABEL + r"\b(?:[ \t]+(?:for|to)[ \t]+[^\n:=]{1,40}?)?"
        r"[ \t]*(?:is|was|:|=|->)[ \t]*[\"'`]?([^\s\"'`<>]{4,})", re.I), 1, _secretish),
    ("EMAIL", re.compile(r"[\w.+%-]+@[\w-]+(?:\.[\w-]+)+"), 0, None),
    ("IBAN", re.compile(r"\b[A-Z]{2}\d{2}(?: ?[A-Z0-9]{2,4}){3,8}\b"), 0, _iban),
    ("CARD", re.compile(r"(?<![\w-])\d(?:[ -]?\d){12,18}(?![\w-])"), 0, _luhn),
    ("SSN", re.compile(r"(?<![\w-])(?!000|666|9)\d{3}-(?!00)\d{2}-(?!0000)\d{4}(?![\w-])"), 0, None),
    # Unlabelled but shaped like a generated password.
    ("SECRET", re.compile(r"(?<!\S)([^\s\"'`<>]{8,64})(?!\S)"), 1, _strong_password),
    ("TAX_ID", re.compile(r"\b[A-Z]{3}[ABCFGHLJPT][A-Z]\d{4}[A-Z]\b"), 0, None),  # India PAN
    ("PHONE", re.compile(r"(?<![\w+-])[6-9]\d{4}[ -]\d{5}(?![\w-])"), 0, None),  # India mobile
    ("PHONE", re.compile(
        r"(?<![\w+-])(?:\+\d{1,3}[ .-]?(?:\(?\d{1,5}\)?[ .-]?){2,5}\d{2,4}|"
        r"\(\d{3}\) ?\d{3}[ .-]\d{4})(?![\w-])"), 0, _phone),
]


def detect(text: str) -> list[Match]:
    """Return non-overlapping matches in reading order. Pass text through clean() first."""
    found: list[Match] = []
    for kind, pattern, group, valid in _RULES:
        for m in pattern.finditer(text):
            start, end = m.span(group)
            value = m.group(group)
            if kind == "SECRET":
                trimmed = value.rstrip(".,;)")
                end -= len(value) - len(trimmed)
                value = trimmed
            if valid and not valid(value):
                continue
            if any(start < f.end and f.start < end for f in found):
                continue
            found.append(Match(kind, start, end, value))
    return sorted(found, key=lambda f: f.start)
