"""Redact or reject OpenAI-compatible endpoint URLs before logs/receipts (#14362)."""
from __future__ import annotations

from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

_SENSITIVE_QUERY_KEYS = frozenset(
    {"api_key", "apikey", "token", "access_token", "key", "password", "secret", "auth"}
)


def endpoint_has_embedded_credentials(url: str) -> bool:
    """True when userinfo or sensitive query params would leak into stdout/receipts."""
    p = urlparse(url)
    if p.username or p.password:
        return True
    for key, _ in parse_qsl(p.query, keep_blank_values=True):
        if key.lower() in _SENSITIVE_QUERY_KEYS:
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
        if k.lower() not in _SENSITIVE_QUERY_KEYS
    ]
    query = urlencode(safe_pairs)
    return urlunparse((p.scheme, host, p.path, p.params, query, p.fragment))


def visible_chat_answer(choice: dict) -> tuple[str, str]:
    """Score only the user-visible assistant `content` field, never reasoning traces."""
    msg = choice.get("message") or {}
    text = msg.get("content")
    if not isinstance(text, str):
        text = ""
    return text, str(choice.get("finish_reason") or "")
