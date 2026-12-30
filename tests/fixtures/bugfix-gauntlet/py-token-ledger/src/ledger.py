"""Token ledger: grants tokens, debits only tokens still inside the window."""

from window import SlidingWindow


class TokenLedger:
    def __init__(self, span: float):
        self.window = SlidingWindow(span)

    def grant(self, ts: float, n: int = 1) -> None:
        for _ in range(n):
            self.window.add(ts)

    def live(self, now: float) -> int:
        return self.window.count(now)

    def debit(self, now: float, n: int = 1) -> int:
        """Debit up to ``n`` live tokens; returns how many were debited."""
        live = self.window.times(now)
        take = min(n, len(live))
        remaining = live[take:]
        self.window._times = remaining
        return take
