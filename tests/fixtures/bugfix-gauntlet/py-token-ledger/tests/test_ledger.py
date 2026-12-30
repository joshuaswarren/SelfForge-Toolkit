import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from ledger import TokenLedger  # noqa: E402
from report import summarize  # noqa: E402
from window import SlidingWindow  # noqa: E402


class WindowTests(unittest.TestCase):
    def test_counts_recent(self):
        w = SlidingWindow(1.0)
        w.add(0.0)
        w.add(0.5)
        self.assertEqual(w.count(0.9), 2)

    def test_window_boundary_expires(self):
        w = SlidingWindow(1.0)
        w.add(0.0)   # exactly at now - span when now = 1.0 -> expired
        w.add(0.5)
        self.assertEqual(w.count(1.0), 1)

    def test_everything_expires(self):
        w = SlidingWindow(1.0)
        w.add(0.0)
        w.add(0.5)
        self.assertEqual(w.count(2.5), 0)


class LedgerTests(unittest.TestCase):
    def test_ledger_debits_only_live(self):
        ledger = TokenLedger(1.0)
        ledger.grant(0.0)
        ledger.grant(0.5)
        # At t=1.0 the t=0 token expired: only 1 live, so a 2-token
        # debit takes 1.
        self.assertEqual(ledger.debit(1.0, 2), 1)
        self.assertEqual(ledger.live(1.0), 0)

    def test_summarize(self):
        self.assertIn("1 live / 2 debited", summarize(1, 2, 1.0))


if __name__ == "__main__":
    unittest.main()
