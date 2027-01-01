"""The committed G45 smoke receipt must regenerate byte-for-byte.

`data/receipts/g45_math_eval_smoke.json` is a harness smoke receipt, not a
capability measurement: it is produced on a machine with no Lean toolchain,
so the one statically-clean rollout stays ungraded and the verdict is
INCONCLUSIVE. If this test starts failing because a real toolchain appeared,
that is a *good* reason to regenerate the receipt deliberately -- not to
weaken the assertion.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import math_eval  # noqa: E402

SUITE = ROOT / "tests" / "fixtures" / "math_suite"
RECEIPT = ROOT / "data" / "receipts" / "g45_math_eval_smoke.json"


def _argv(out: Path) -> list[str]:
    return ["--suite", str(SUITE / "suite.json"), "--split", "heldout",
            "--responses", str(SUITE / "responses.jsonl"),
            "--k", "1", "--samples", "1", "--min-score", "0.5",
            "--out", str(out)]


def test_committed_smoke_receipt_regenerates_byte_for_byte(tmp_path):
    out = tmp_path / "eval.json"
    rc = math_eval.main(_argv(out))
    assert rc == math_eval.INCONCLUSIVE
    assert out.read_bytes() == RECEIPT.read_bytes()


def test_smoke_receipt_claims_nothing_and_leaks_no_paths():
    text = RECEIPT.read_text()
    receipt = json.loads(text)
    assert receipt["schema"] == "selfforge-math-eval/1"
    assert receipt["verdict"] == "INCONCLUSIVE"
    assert (receipt["n_verified"], receipt["n_failed"],
            receipt["n_unknown"]) == (0, 1, 1)
    assert receipt["mean_pass_at_k_lower"] == 0.0
    assert receipt["mean_pass_at_k_upper"] == 0.5
    assert len(receipt["not_established"]) >= 3
    assert str(ROOT) not in text and "/tmp" not in text


def test_smoke_suite_is_digest_pinned_and_leak_free():
    suite = json.loads((SUITE / "suite.json").read_text())
    assert suite["schema"] == "selfforge-math-suite/1"
    assert math_eval.check_suite(suite, SUITE, split="heldout") == []
    digests = [t["challenge_sha256"] for t in suite["tasks"]]
    assert len(set(digests)) == len(digests) == 2
    # a challenge edited after the manifest was pinned must be refused
    tampered = json.loads(json.dumps(suite))
    tampered["tasks"][0]["challenge_sha256"] = "0" * 64
    refusals = math_eval.check_suite(tampered, SUITE, split="heldout")
    assert any("sha256 mismatch" in r for r in refusals)
