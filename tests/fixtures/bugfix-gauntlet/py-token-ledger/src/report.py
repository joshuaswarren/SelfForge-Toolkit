"""Human-readable ledger summaries."""


def summarize(live: int, debited: int, span: float) -> str:
    total = live + debited
    pct = (100.0 * debited / total) if total else 0.0
    return f"{live} live / {debited} debited in {span:g}s window ({pct:.1f}% used)"


def ledger_lines(history: list[tuple[float, int]]) -> list[str]:
    return [f"  t={ts:g} -> {n} token(s)" for ts, n in history]
