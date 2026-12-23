"""Sliding time-window counter for the token ledger."""


class SlidingWindow:
    """Keeps timestamps and counts those inside the last ``span`` seconds.

    An entry whose timestamp is exactly ``now - span`` has expired: the
    live set is timestamps strictly greater than ``now - span``.
    """

    def __init__(self, span: float):
        if span <= 0:
            raise ValueError("span must be positive")
        self.span = span
        self._times: list[float] = []

    def add(self, ts: float) -> None:
        self._times.append(ts)

    def _prune(self, now: float) -> None:
        cutoff = now - self.span
        self._times = [t for t in self._times if t >= cutoff]

    def count(self, now: float) -> int:
        self._prune(now)
        return len(self._times)

    def times(self, now: float) -> list[float]:
        self._prune(now)
        return list(self._times)
