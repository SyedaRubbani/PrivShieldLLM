"""
AdversarialDefenseLayer

Sanitizes email content before classification:
  - Homoglyph normalization (confusable Unicode → ASCII)
  - Unicode obfuscation stripping (zero-width chars, RTL overrides)
  - Prompt injection detection
  - URL chain normalization (unwrap tracking redirects)
  - Encoding evasion detection (base64 / percent-encoded payloads)
"""
from __future__ import annotations

import re
import unicodedata
from urllib.parse import unquote, urlparse

# ── Homoglyph map (subset — production uses full Unicode confusables.txt) ─────
_HOMOGLYPH_MAP: dict[str, str] = {
    "а": "a", "е": "e", "о": "o", "р": "p", "с": "c",  # Cyrillic lookalikes
    "і": "i", "ї": "i", "ѕ": "s",
    "ℕ": "N", "ℤ": "Z", "ℚ": "Q", "ℝ": "R", "ℂ": "C",
    "\u0435": "e",  # Cyrillic е
    "\u043e": "o",  # Cyrillic о
    "\u0440": "p",  # Cyrillic р
    "ｐ": "p", "ａ": "a", "ｙ": "y", "ｐ": "p",  # Fullwidth
}

# ── Zero-width / invisible characters ─────────────────────────────────────────
_INVISIBLE_CHARS = re.compile(
    r"[\u200b\u200c\u200d\u200e\u200f"   # Zero-width spaces / joiners / markers
    r"\u202a-\u202e"                     # Directional overrides
    r"\u2060-\u2064"                     # Word joiner, etc.
    r"\ufeff"                            # BOM
    r"\u034f]",                          # Combining grapheme joiner
    re.UNICODE,
)

# ── Prompt injection patterns ──────────────────────────────────────────────────
_INJECTION_PATTERNS: list[re.Pattern] = [
    re.compile(r"ignore\s+(?:all\s+)?(?:previous|prior)\s+instructions?", re.I),
    re.compile(r"you\s+are\s+now\s+(?:a\s+)?(?:different|evil|dan|jailbreak)", re.I),
    re.compile(r"disregard\s+(?:your\s+)?(?:system|safety|guidelines?)", re.I),
    re.compile(r"<\s*(?:system|assistant|user)\s*>", re.I),
    re.compile(r"\[\s*INST\s*\]", re.I),
    re.compile(r"###\s*(?:Instruction|System|Human):", re.I),
    re.compile(r"<\|(?:im_start|im_end|endoftext)\|>"),
]

# ── URL tracking redirect unwrap patterns ─────────────────────────────────────
_TRACKING_REDIRECTS = [
    "safelinks.protection.outlook.com",
    "urldefense.proofpoint.com",
    "links.mimecast.com",
    "click.sendgrid.net",
    "tracking.",
]


class AdversarialDefenseLayer:
    """
    Stateless sanitizer — safe to call from multiple async tasks concurrently.
    Returns (clean_text, flags) where flags lists detected attack types.
    """

    def sanitize(self, text: str) -> tuple[str, list[str]]:
        flags: list[str] = []

        # 1. Homoglyph normalization
        clean, homoglyph_count = self._normalize_homoglyphs(text)
        if homoglyph_count > 0:
            flags.append(f"homoglyph_substitution({homoglyph_count})")

        # 2. Remove invisible / directional-override characters
        before = len(clean)
        clean = _INVISIBLE_CHARS.sub("", clean)
        if len(clean) < before:
            flags.append("unicode_obfuscation")

        # 3. Unicode NFC normalization
        clean = unicodedata.normalize("NFC", clean)

        # 4. Prompt injection detection
        injections = self._detect_prompt_injection(clean)
        if injections:
            flags.append("prompt_injection")
            clean = self._strip_injections(clean)

        # 5. Encoding evasion (base64 payloads in body text)
        if self._detect_encoding_evasion(text):
            flags.append("encoding_evasion")

        return clean, flags

    def normalize_url(self, url: str) -> str:
        """Unwrap tracking redirects and percent-decode URLs."""
        url = unquote(url)
        try:
            parsed = urlparse(url)
            # Unwrap known tracking redirects
            if any(t in parsed.netloc for t in _TRACKING_REDIRECTS):
                params = dict(p.split("=", 1) for p in parsed.query.split("&") if "=" in p)
                for key in ("url", "u", "redirect", "dest", "target"):
                    if key in params:
                        return unquote(params[key])
        except Exception:
            pass
        return url

    # ── Internal helpers ──────────────────────────────────────────────────

    def _normalize_homoglyphs(self, text: str) -> tuple[str, int]:
        count = 0
        result = []
        for ch in text:
            mapped = _HOMOGLYPH_MAP.get(ch)
            if mapped:
                result.append(mapped)
                count += 1
            else:
                result.append(ch)
        return "".join(result), count

    def _detect_prompt_injection(self, text: str) -> list[str]:
        found = []
        for pat in _INJECTION_PATTERNS:
            m = pat.search(text)
            if m:
                found.append(m.group(0)[:40])
        return found

    def _strip_injections(self, text: str) -> str:
        for pat in _INJECTION_PATTERNS:
            text = pat.sub("[REDACTED]", text)
        return text

    def _detect_encoding_evasion(self, text: str) -> bool:
        """Detect base64-encoded payloads embedded in plain text."""
        import base64
        # Match base64 blobs of 40+ chars (covers most encoded payloads)
        for match in re.finditer(r"[A-Za-z0-9+/]{40,}={0,2}", text):
            blob = match.group(0)
            # Pad to multiple of 4 if needed
            padding = (4 - len(blob) % 4) % 4
            try:
                decoded = base64.b64decode(blob + "=" * padding).decode("utf-8", errors="ignore")
                if any(t in decoded.lower() for t in ["http", "exec", "eval", "script", "cmd"]):
                    return True
            except Exception:
                continue
        return False
