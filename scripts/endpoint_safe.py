"""Redact or reject OpenAI-compatible endpoint URLs before logs/receipts (#14362)."""
from __future__ import annotations

from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

_SENSITIVE_QUERY_KEYS = frozenset(
    {"api_key", "apikey", "token", "access_token", "key", "password", "secret", "auth"}
)


def _segment_has_sensitive_credentials(segment: str) -> bool:
    if not segment:
        return False
    for key, _ in parse_qsl(segment.lstrip("#"), keep_blank_values=True):
        if key.strip().lower() in _SENSITIVE_QUERY_KEYS:
            return True
    return False


def endpoint_has_embedded_credentials(url: str) -> bool:
    """True when userinfo, query, or fragment would leak credentials into stdout/receipts."""
    p = urlparse(url)
    if p.username or p.password:
        return True
    if _segment_has_sensitive_credentials(p.query):
        return True
    if _segment_has_sensitive_credentials(p.fragment):
        return True
    return False


def sanitize_endpoint_url(url: str) -> str:
    """Drop userinfo and sensitive query keys; safe for receipts and print()."""
    p = urlparse(url)
    host = p.hostname or ""
    if p.port:
        host = f"{host}:{p.port}"
    safe_pairs = [
        (k, v) for k, v in parse_qsl(p.query, keep_blank_values=True)
        if k.strip().lower() not in _SENSITIVE_QUERY_KEYS
    ]
    query = urlencode(safe_pairs)
    # shortcut: never log URL fragments; credential fragments are rejected in main()
    return urlunparse((p.scheme, host, p.path, p.params, query, ""))


def visible_chat_answer(choice: dict) -> tuple[str, str]:
    """Score only the user-visible assistant `content` field, never reasoning traces."""
    msg = choice.get("message") or {}
    text = msg.get("content")
    if not isinstance(text, str):  # bool/None/number are protocol abuse, not prose
        text = ""
    return text, str(choice.get("finish_reason") or "")
