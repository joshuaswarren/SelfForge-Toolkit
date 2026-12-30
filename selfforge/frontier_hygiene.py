"""Shared Frontier SFT screening for writer inputs, tasks and trajectories."""
import re
import unicodedata

from scripts import gen8_dataset_hygiene as hygiene
from scripts.gen8_code_similarity import documents

HINT_MARKER = "[FRONTIER_SFT_TEACHER_HINT]"
_RESERVED = ("v5hld", "aplhld", "aplknw", "v5cfm", "oacfm", "privateconfirm")


def words(value: str) -> list[str]:
    normalized = unicodedata.normalize("NFKC", value).casefold()
    visible = "".join(c for c in normalized if unicodedata.category(c) != "Cf")
    return re.findall(r"[^\W_]+", visible)


def strings(value):
    if isinstance(value, dict):
        yield from value.keys()
        for child in value.values():
            yield from strings(child)
    elif isinstance(value, list):
        for child in value:
            yield from strings(child)
    elif isinstance(value, str):
        # One field per document, so a phrase cannot be assembled across two documents.
        yield from documents(value)


def contaminated(record):
    for field in strings(record):
        compact = "".join(words(field))
        if any(marker in compact for marker in _RESERVED):
            return True
    return bool(hygiene.contamination_hits(record, hygiene.heldout_benches()))
