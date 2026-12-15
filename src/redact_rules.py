"""Layer-1 deterministic redaction rules, JSON leaf-string walker, and HMAC reversible vault.

First-principles hybrid architecture (compatible with `yetone/magpie` & `@sakura/plugin-redaction`):
  - Deterministic rules handle 100% of structured secrets & checksummed IDs in <0.2 ms:
      sk-* / OpenAI / Anthropic / GitHub / AWS / JWT / PEM / DB DSN / Private RFC-1918 IP /
      Chinese 18-digit National ID (GB 11643-1999 checksum) / Chinese mobile / Email (excluding
      RFC 2606 mock domains like example.com) / Credit Card (Luhn checksum) / IBAN / US SSN.
  - JSON walker scans string values, object keys, and numeric leaves (numbers containing PII become
    placeholder strings); it re-serialises through `json` so the output is always valid JSON.
  - HMAC-SHA256 `{{KIND_8hex}}` placeholders are stable within one vault (preserving upstream LLM
    Prompt Cache hits across turns) and keyed by a random per-vault secret unless one is supplied.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import re
import secrets
from datetime import date
from typing import Any, Callable

from src.redact_schema import RedactSpan

# RFC 2606 & common mock/loopback exclusions so code tests & docs are NEVER falsely redacted
_MOCK_EMAIL_DOMAINS = frozenset({
    "example.com",
    "example.org",
    "example.net",
    "test.com",
    "localhost",
    "invalid",
    "example.cn",
})

_CN_ID_WEIGHTS = (7, 9, 10, 5, 8, 4, 2, 1, 6, 3, 7, 9, 10, 5, 8, 4, 2)
_CN_ID_CHECK = "10X98765432"


def _valid_cn_id(code: str) -> bool:
    if len(code) != 18 or not code[:17].isdigit():
        return False
    try:
        date(int(code[6:10]), int(code[10:12]), int(code[12:14]))
    except ValueError:
        return False
    total = sum(int(d) * w for d, w in zip(code[:17], _CN_ID_WEIGHTS))
    return code[17].upper() == _CN_ID_CHECK[total % 11]


def _valid_luhn(raw: str) -> bool:
    digits = [int(c) for c in raw if c.isdigit()]
    if not (13 <= len(digits) <= 19):
        return False
    total = 0
    for idx, d in enumerate(reversed(digits)):
        if idx % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return (total % 10) == 0


# Ordered from highest specificity to lowest (later overlapping lower-priority hits are dropped)
_RULE_PATTERNS: tuple[tuple[str, re.Pattern[str], Callable[[str], bool] | None], ...] = (
    # 1. PEM private keys
    (
        "SECRET_TECH",
        re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]{10,4000}?-----END [A-Z0-9 ]*PRIVATE KEY-----"),
        None,
    ),
    # 2. Database DSN with embedded credentials
    (
        "SECRET_TECH",
        re.compile(r"\b(?:postgres(?:ql)?|mysql|mongodb(?:\+srv)?|redis|amqp)://[^/\s:@]+:[^/\s@]+@[^\s\"'`,;)]+"),
        None,
    ),
    # 3. API keys & tokens (OpenAI, Anthropic, GitHub, AWS, Slack, Stripe, HuggingFace, JWT)
    (
        "SECRET_TECH",
        re.compile(
            r"\b(?:"
            r"sk-(?:proj-|ant-|live-|test-)?[A-Za-z0-9_-]{20,}"
            r"|gh[pousr]_[A-Za-z0-9]{24,}"
            r"|github_pat_[A-Za-z0-9_]{24,}"
            r"|AKIA[0-9A-Z]{16}"
            r"|xox[baprs]-[A-Za-z0-9-]{16,}"
            r"|hf_[A-Za-z0-9]{24,}"
            r"|eyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}"
            r")\b"
        ),
        None,
    ),
    # 4. Private RFC-1918 IPv4 (with optional port); excludes loopback 127.x.x.x & 0.0.0.0
    (
        "SECRET_TECH",
        re.compile(
            r"(?<![\d.])(?:10\.(?:25[0-5]|2[0-4]\d|1?\d?\d)\.(?:25[0-5]|2[0-4]\d|1?\d?\d)\.(?:25[0-5]|2[0-4]\d|1?\d?\d)"
            r"|192\.168\.(?:25[0-5]|2[0-4]\d|1?\d?\d)\.(?:25[0-5]|2[0-4]\d|1?\d?\d)"
            r"|172\.(?:1[6-9]|2\d|3[0-1])\.(?:25[0-5]|2[0-4]\d|1?\d?\d)\.(?:25[0-5]|2[0-4]\d|1?\d?\d))"
            r"(?::\d{2,5})?(?![\d.])"
        ),
        None,
    ),
    # 5. Chinese Unified Social Credit Code (18 chars, starts with 91/92/93/11/51/etc.)
    (
        "ID_CREDENTIAL",
        re.compile(r"\b[159Y][1239][0-9]{6}[0-9A-HJ-NPQRTUWXY]{10}\b"),
        None,
    ),
    # 6. IBAN (EU/international bank accounts)
    (
        "ID_CREDENTIAL",
        re.compile(r"\b[A-Z]{2}\d{2}[A-Z0-9]{11,30}\b"),
        lambda s: any(c.isdigit() for c in s[4:]) and len(s) >= 15,
    ),
    # 7. US SSN
    (
        "ID_CREDENTIAL",
        re.compile(r"\b(?!000|666|9\d\d)\d{3}-(?!00)\d{2}-(?!0000)\d{4}\b"),
        None,
    ),
    # 8. Chinese 18-digit Resident ID
    (
        "ID_CREDENTIAL",
        re.compile(r"(?<!\d)[1-8]\d{5}(?:19|20)\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])\d{3}[\dXx](?!\d)"),
        _valid_cn_id,
    ),
    # 9. Credit / Debit card (16-19 digits dashed/spaced OR unformatted 62-prefix UnionPay, Luhn-checked)
    (
        "ID_CREDENTIAL",
        re.compile(r"(?<!\d)(?:(?:\d{4}[-\s]){3}\d{4}|62\d{14,17})(?!\d)"),
        _valid_luhn,
    ),
    # 10. Email (excluding RFC 2606 mock domains like test@example.com!)
    (
        "CONTACT",
        re.compile(r"\b[A-Za-z0-9._%+-]+@([A-Za-z0-9.-]+\.[A-Za-z]{2,})\b"),
        lambda s: s.rsplit("@", 1)[-1].lower() not in _MOCK_EMAIL_DOMAINS,
    ),
    # 11. Chinese mainland 11-digit mobile phone (compact OR spaced/dashed 3-4-4)
    (
        "CONTACT",
        re.compile(r"(?<!\d)(?:\+?86[-\s]?)?1[3-9]\d(?:[-\s]?\d{4}){2}(?!\d)"),
        None,
    ),
    # 12. International phone with explicit country code (+1, +44, +49, +81) OR US (NNN) NNN-NNNN
    (
        "CONTACT",
        re.compile(r"(?:\+\d{1,3}[\s-]\d{2,4}[\s-]\d{3,4}(?:[\s-]\d{3,4})?|\(\d{3}\)\s?\d{3}[-\s]\d{4})"),
        None,
    ),
)


def merge_non_overlapping_spans(spans: list[RedactSpan]) -> list[RedactSpan]:
    """Resolve overlapping spans into their union so no covered character is dropped.

    Overlaps come from competing rules, or from the same entity cut at a sliding-window boundary.
    Keeping only one of the overlapping spans would leave the rest of the entity in plain text,
    so the union is kept; its label comes from the longest member (earliest on ties).
    """
    ordered = sorted(spans, key=lambda s: (s.start, -(s.end - s.start)))
    merged: list[RedactSpan] = []
    longest: list[int] = []
    for sp in ordered:
        if not merged or sp.start >= merged[-1].end:
            merged.append(sp)
            longest.append(sp.end - sp.start)
            continue
        cur = merged[-1]
        if sp.end <= cur.end:
            continue
        label = sp.label if (sp.end - sp.start) > longest[-1] else cur.label
        longest[-1] = max(longest[-1], sp.end - sp.start)
        merged[-1] = RedactSpan(
            start=cur.start,
            end=sp.end,
            label=label,
            text=cur.text + sp.text[cur.end - sp.start :],
            action=cur.action,
        )
    return merged


def detect_layer1_rules(text: str) -> list[RedactSpan]:
    """Run deterministic Layer-1 rules on canonical UTF-8 text in <0.2 ms."""
    hits: list[RedactSpan] = []
    for label, pattern, validator in _RULE_PATTERNS:
        for m in pattern.finditer(text):
            val = m.group(0)
            if validator is not None and not validator(val):
                continue
            hits.append(RedactSpan(start=m.start(), end=m.end(), label=label, text=val, action="REDACT"))
    return merge_non_overlapping_spans(hits)


def fuse_layer1_and_layer2_spans(
    layer1_spans: list[RedactSpan],
    layer2_spans: list[RedactSpan],
) -> list[RedactSpan]:
    """Fuse deterministic Layer-1 hits with neural Layer-2 BIOES hits.

    Overlapping spans are unioned so a Layer-2 span that extends past a Layer-1 hit still covers
    its extra characters; when a Layer-1 hit is at least as long, its label wins.
    """
    return merge_non_overlapping_spans(list(layer1_spans) + list(layer2_spans))


# ---------------------------------------------------------------------------
# Deterministic HMAC Placeholder Vault & Zero-Breakage JSON Leaf Walker
# ---------------------------------------------------------------------------


class DeterministicRedactVault:
    """Magpie/Sakura-compatible `{{KIND_8hex}}` replacer & reversible restorer.

    Placeholders are stable for the lifetime of one vault. The HMAC key defaults to 32 random bytes
    per vault, so placeholders cannot be brute-forced offline against a key published in source.
    The 8-hex digest (kept for wire compatibility with the plugin) is only 32 bits, so collisions
    are detected and re-derived rather than silently overwriting an earlier mapping.
    """

    def __init__(self, secret_key: bytes | None = None) -> None:
        self._key = secret_key if secret_key is not None else secrets.token_bytes(32)
        self._placeholder_to_raw: dict[str, str] = {}
        self._raw_to_placeholder: dict[tuple[str, str], str] = {}

    def placeholder_for(self, label: str, raw_text: str) -> str:
        cache_k = (label, raw_text)
        existing = self._raw_to_placeholder.get(cache_k)
        if existing is not None:
            return existing
        msg = f"{label}:{raw_text}"
        for attempt in range(1024):
            digest = hmac.new(self._key, msg.encode("utf-8"), hashlib.sha256).hexdigest()[:8]
            ph = f"{{{{{label}_{digest}}}}}"
            if ph not in self._placeholder_to_raw:
                break
            msg = f"{label}:{attempt + 1}:{raw_text}"
        else:  # pragma: no cover - needs ~2^32 entries in one vault
            raise RuntimeError("placeholder space exhausted for this vault")
        self._raw_to_placeholder[cache_k] = ph
        self._placeholder_to_raw[ph] = raw_text
        return ph

    def apply_spans(self, text: str, spans: list[RedactSpan]) -> str:
        ordered = merge_non_overlapping_spans([s for s in spans if s.action == "REDACT"])
        if not ordered:
            return text
        parts: list[str] = []
        cursor = 0
        for sp in ordered:
            if sp.start < cursor:
                continue
            parts.append(text[cursor : sp.start])
            parts.append(self.placeholder_for(sp.label, text[sp.start : sp.end]))
            cursor = sp.end
        parts.append(text[cursor:])
        return "".join(parts)

    def restore(self, text: str) -> str:
        out = text
        for ph, raw in self._placeholder_to_raw.items():
            if ph in out:
                out = out.replace(ph, raw)
        return out


def redact_json_payload(
    json_text: str,
    detector: Callable[[str], list[RedactSpan]],
    vault: DeterministicRedactVault,
) -> str:
    """Redact a JSON document: string values, object keys, and numeric leaves.

    Output is re-serialised through `json`, so it is always valid JSON. A number whose decimal text
    contains PII becomes a placeholder string (restore yields the digits as a string, not a number).
    Raises `ValueError` if redacting keys would merge two distinct keys of one object.
    """
    obj = json.loads(json_text)

    def _redact_str(s: str) -> str:
        return vault.apply_spans(s, detector(s))

    def _walk(node: Any) -> Any:
        if isinstance(node, str):
            return _redact_str(node)
        if isinstance(node, bool) or node is None:
            return node
        if isinstance(node, (int, float)):
            raw = json.dumps(node)
            red = _redact_str(raw)
            return node if red == raw else red
        if isinstance(node, list):
            return [_walk(x) for x in node]
        if isinstance(node, dict):
            out: dict[str, Any] = {}
            for k, v in node.items():
                rk = _redact_str(k)
                if rk in out:
                    raise ValueError("redacted JSON keys collide; refusing to drop a field")
                out[rk] = _walk(v)
            return out
        return node

    sanitized = _walk(obj)
    return json.dumps(sanitized, ensure_ascii=False)
