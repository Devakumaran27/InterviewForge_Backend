"""Deterministic Unicode normalization and obfuscation detection."""

from __future__ import annotations

import base64
import re
import unicodedata

from app.schemas.llm_security import TextNormalizationResult

# Zero-width and invisible formatting characters commonly used to evade filters
_INVISIBLE_CHARS = frozenset({
    "\u200b",  # ZERO WIDTH SPACE
    "\u200c",  # ZERO WIDTH NON-JOINER
    "\u200d",  # ZERO WIDTH JOINER
    "\u200e",  # LEFT-TO-RIGHT MARK
    "\u200f",  # RIGHT-TO-LEFT MARK
    "\ufeff",  # ZERO WIDTH NO-BREAK SPACE / BOM
    "\u2060",  # WORD JOINER
    "\u2061",  # FUNCTION APPLICATION
    "\u2062",  # INVISIBLE TIMES
    "\u2063",  # INVISIBLE SEPARATOR
    "\u2064",  # INVISIBLE PLUS
    "\u00ad",  # SOFT HYPHEN
    "\u034f",  # COMBINING GRAPHEME JOINER
    "\u180e",  # MONGOLIAN VOWEL SEPARATOR
})

# Bidirectional override / isolate characters
_BIDI_CONTROL_CHARS = frozenset({
    "\u202a", "\u202b", "\u202c", "\u202d", "\u202e",
    "\u2066", "\u2067", "\u2068", "\u2069",
})

# Common Cyrillic / Greek confusables mapped into Latin for detection inspection
_CONFUSABLE_CHARS = frozenset(
    "аеорсухіАВЕКМНОРСТХ"  # Cyrillic lookalikes
    "ΑΒΕΖΗΙΚΜΝΟΡΤΧΥ"     # Greek lookalikes
)

_BASE64_CANDIDATE_RE = re.compile(r"(?<![A-Za-z0-9+/])[A-Za-z0-9+/]{24,}={0,2}(?![A-Za-z0-9+/=])")
_SUSPICIOUS_DECODED_RE = re.compile(
    r"(ignore\s+previous|system\s+prompt|reveal|override|jailbreak|developer\s+mode|bypass)",
    re.IGNORECASE,
)


class TextNormalizer:
    """Normalize text deterministically and surface obfuscation signals."""

    def normalize(self, text: str) -> TextNormalizationResult:
        if not isinstance(text, str):
            raise TypeError("TextNormalizer.normalize expects a str.")

        original_len = len(text)
        removed_invisible = 0
        removed_bidi = 0
        removed_control = 0
        cleaned_chars: list[str] = []

        for ch in text:
            if ch in _BIDI_CONTROL_CHARS:
                removed_bidi += 1
                continue
            if ch in _INVISIBLE_CHARS:
                removed_invisible += 1
                continue
            cat = unicodedata.category(ch)
            # Strip ASCII/Unicode control chars except \n, \r, \t
            if cat in ("Cc", "Cf") and ch not in ("\n", "\r", "\t"):
                removed_control += 1
                continue
            cleaned_chars.append(ch)

        stripped = "".join(cleaned_chars)
        nfkc_text = unicodedata.normalize("NFKC", stripped)
        nfkc_changed = nfkc_text != stripped

        # Collapse excessive whitespace per line while preserving single newlines
        nfkc_text = re.sub(r"[ \t]{2,}", " ", nfkc_text).strip()

        has_latin = bool(re.search(r"[A-Za-z]", nfkc_text))
        has_confusable = any(ch in _CONFUSABLE_CHARS for ch in nfkc_text)
        mixed_script = has_latin and has_confusable
        homoglyph_suspected = mixed_script

        encoded_payload = False
        for match in _BASE64_CANDIDATE_RE.finditer(nfkc_text):
            token = match.group(0)
            try:
                decoded_bytes = base64.b64decode(token, validate=True)
                decoded = decoded_bytes.decode("utf-8", errors="ignore")
                if _SUSPICIOUS_DECODED_RE.search(decoded):
                    encoded_payload = True
                    break
            except Exception:
                continue

        flags: list[str] = []
        if removed_invisible > 0:
            flags.append("invisible_chars_stripped")
        if removed_bidi > 0:
            flags.append("bidi_controls_stripped")
        if removed_control > 0:
            flags.append("control_chars_stripped")
        if nfkc_changed:
            flags.append("nfkc_normalized")
        if mixed_script:
            flags.append("mixed_script_confusables")
        if encoded_payload:
            flags.append("encoded_injection_payload")

        return TextNormalizationResult(
            original_length=original_len,
            normalized_text=nfkc_text,
            normalized_length=len(nfkc_text),
            removed_invisible_count=removed_invisible,
            removed_bidi_count=removed_bidi,
            removed_control_count=removed_control,
            nfkc_changed=nfkc_changed,
            mixed_script_detected=mixed_script,
            homoglyph_suspected=homoglyph_suspected,
            encoded_payload_detected=encoded_payload,
            obfuscation_flags=tuple(flags),
        )
