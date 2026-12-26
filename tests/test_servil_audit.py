"""Offline controls and planted faults for the Servil audit harness."""

from copy import deepcopy
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from servil_audit import (  # noqa: E402
    AuditError,
    MAX_CHUNK_BYTES,
    RecoveryAction,
    main,
    partition_diff,
    recovery_action,
    validate_ledger,
)


def _header(path):
    return f"diff --git a/{path} b/{path}\n--- a/{path}\n+++ b/{path}\n".encode()


def _hunk(line, old=b"old", new=b"new"):
    return f"@@ -{line} +{line} @@\n".encode() + b"-" + old + b"\n+" + new + b"\n"


def test_partition_keeps_exact_hunks_and_repeats_header_deterministically():
    header = _header("review.txt")
    hunks = [_hunk(i, new=b"@@ not a header") for i in (2, 4, 6)]
    diff = header + b"".join(hunks)
    cap = len(header + hunks[0] + hunks[1])
    expected = [header + hunks[0] + hunks[1], header + hunks[2]]
    assert partition_diff(diff, cap) == partition_diff(diff, cap) == expected
    assert len(expected[0]) == cap
    assert partition_diff(b"") == []


def test_partition_counts_raw_bytes_at_120_kib_including_header():
    header = _header("naïve.txt")
    base = header + _hunk(1, new=b"")
    remaining = MAX_CHUNK_BYTES - len(base)
    payload = "雪".encode() * (remaining // 3) + b"x" * (remaining % 3)
    patch = header + _hunk(1, new=payload)
    assert len(patch) == MAX_CHUNK_BYTES
    assert partition_diff(patch) == [patch]
    with pytest.raises(AuditError, match=r"indivisible.*122881.*122880"):
        partition_diff(header + _hunk(1, new=payload + b"y"))


def test_partition_preserves_metadata_binary_blocks_and_missing_newline_marker():
    mode = b"diff --git a/a b/a\nold mode 100644\nnew mode 100755\n"
    binary = b"diff --git a/b b/b\nindex ad..bc 100644\nGIT binary patch\nliteral 1\nIcmZPo000310RR91\n\n"
    added = _header("c") + b"@@ -0,0 +1 @@\n+diff --git not a file header\r\n\\ No newline at end of file\n"
    cap = max(map(len, (mode, binary, added)))
    assert partition_diff(mode + binary + added, cap) == [mode, binary, added]
    assert partition_diff(mode + binary + added) == [mode + binary + added]


@pytest.mark.parametrize("cap", [True, 0, -1, 1.5, MAX_CHUNK_BYTES + 1])
def test_partition_refuses_invalid_byte_budgets(cap):
    with pytest.raises(AuditError, match="max_bytes"):
        partition_diff(b"", cap)


@pytest.mark.parametrize(("patch", "error"), [
    (_header("a") + b"@@ -1 +1 @@\n-old\n", "incomplete hunk"),
    (_header("a") + _hunk(1) + b"+extra\n", "exceeds its declared"),
    (_header("a") + b"@@ bogus @@\n+new\n", "invalid unified hunk header"),
    (_header("a"), "file markers but no hunks"),
    (b"diff --cc a\n@@@ -1 -1 +1 @@@\n", "unsupported file header"),
])
def test_partition_rejects_planted_malformed_patch(patch, error):
    with pytest.raises(AuditError, match=error):
        partition_diff(patch)


EXPECTED = ["F-1", "F-2", "F-3"]
LEDGER = {"findings": [
    {"id": "F-3", "status": "ACCEPTED-LIMIT", "evidence_refs": ["issue:storage/17"]},
    {"id": "F-1", "status": "FIXED", "evidence_refs": ["receipt:tests.json#F-1"]},
    {"id": "F-2", "status": "REFUTED-AT-SOURCE", "evidence_refs": ["source:src/core.py:42"]},
]}


def test_ledger_accepts_exact_coverage_and_explicitly_empty_audit():
    validate_ledger(LEDGER, EXPECTED)
    validate_ledger({"findings": []}, [])


@pytest.mark.parametrize(("field", "value", "error"), [
    ("status", "fixed", "invalid disposition status"),
    ("status", "PENDING", "invalid disposition status"),
    ("status", ["FIXED"], "invalid disposition status"),
    ("evidence_refs", [], "evidence_refs"),
    ("evidence_refs", "source:core.py:42", "evidence_refs"),
    ("evidence_refs", [" "], "evidence_refs"),
    ("evidence_refs", ["source:core.py:42\n"], "evidence_refs"),
    ("evidence_refs", ["source:x", "source:x"], "duplicate evidence reference"),
    ("evidence_refs", [None], "evidence_refs"),
    ("evidence", ["source:core.py:42"], "exactly id, status and evidence_refs"),
    ("id", "F-3", "duplicate disposition"),
    ("id", "F-0", "unexpected finding ID"),
    ("id", True, "nonblank identifier"),
])
def test_ledger_rejects_planted_bad_disposition(field, value, error):
    ledger = deepcopy(LEDGER)
    ledger["findings"][1][field] = value
    with pytest.raises(AuditError, match=error):
        validate_ledger(ledger, EXPECTED)


def test_ledger_rejects_dropped_row_and_missing_evidence_key():
    ledger = deepcopy(LEDGER)
    ledger["findings"].pop()
    with pytest.raises(AuditError, match="missing dispositions for F-2"):
        validate_ledger(ledger, EXPECTED)
    del ledger["findings"][0]["evidence_refs"]
    with pytest.raises(AuditError, match="exactly id, status and evidence_refs"):
        validate_ledger(ledger, EXPECTED)
    with pytest.raises(AuditError, match="duplicate ID in expected findings"):
        validate_ledger(LEDGER, EXPECTED + ["F-1"])
    with pytest.raises(AuditError, match="expected finding IDs"):
        validate_ledger({"findings": []}, None)


@pytest.mark.parametrize(("history", "action"), [
    ([], RecoveryAction.REVIEW),
    (["stop"], RecoveryAction.COMPLETE),
    (["length"], RecoveryAction.RETRY_COMPACT),
    (["length", "stop"], RecoveryAction.COMPLETE),
    (["length", "length"], RecoveryAction.RETRY_SPLIT),
    (["length", "length", "stop"], RecoveryAction.COMPLETE),
    (["length", "length", "length"], RecoveryAction.EXHAUSTED),
    ([None], RecoveryAction.FAILED),
    (["length", "content_filter"], RecoveryAction.FAILED),
    (["length", "length", "tool_calls"], RecoveryAction.FAILED),
])
def test_recovery_transition_and_planted_provider_failures(history, action):
    assert recovery_action(history) is action


@pytest.mark.parametrize(("history", "error"), [
    (["stop", "length"], "after terminal"),
    (["content_filter", "stop"], "after terminal"),
    (["length", "length", "length", "stop"], "at most three"),
    ("stop", "at most three"),
])
def test_recovery_cannot_ignore_terminal_or_retry_budget(history, error):
    with pytest.raises(AuditError, match=error):
        recovery_action(history)


def test_partition_cli_emits_ordered_files_and_no_output_for_oversized_hunk(tmp_path, capsys):
    source = tmp_path / "incoming.diff"
    output = tmp_path / "chunks"
    header = _header("review.txt")
    parts = [_hunk(1), _hunk(3)]
    source.write_bytes(header + b"".join(parts))
    cap = len(header + parts[0])
    args = ["partition", str(source), str(output), "--max-bytes"]
    assert main(args + [str(cap - 1)]) == 2
    captured = capsys.readouterr()
    assert "indivisible" in captured.err and not captured.out
    assert not output.exists()
    assert main(args + [str(cap)]) == 0
    manifest = json.loads(capsys.readouterr().out)["chunks"]
    assert len(manifest) == 2
    for index, entry in enumerate(manifest):
        assert entry == {"file": f"chunk-{index + 1:06}.diff", "bytes": cap}
        assert (output / entry["file"]).read_bytes() == header + parts[index]
    assert main(args + [str(cap)]) == 2  # not allowed to mix with stale output


def test_ledger_cli_fails_closed_on_duplicate_json_keys(tmp_path, capsys):
    ledger = tmp_path / "ledger.json"
    expected = tmp_path / "ids.json"
    expected.write_text(json.dumps(EXPECTED))
    ledger.write_text(json.dumps(LEDGER))
    args = ["validate-ledger", str(ledger), str(expected)]
    assert main(args) == 0
    assert json.loads(capsys.readouterr().out) == {"valid": True, "findings": 3}
    ledger.write_text(json.dumps(LEDGER).replace('"status": "FIXED"', '"status": "PENDING", "status": "FIXED"'))
    assert main(args) == 2
    captured = capsys.readouterr()
    assert "duplicate JSON key 'status'" in captured.err and not captured.out


def test_recovery_cli_distinguishes_retry_from_exhaustion(capsys):
    assert main(["recovery", "length", "length"]) == 0
    assert json.loads(capsys.readouterr().out) == {"action": "retry-split"}
    assert main(["recovery", "length", "length", "length"]) == 2
    assert json.loads(capsys.readouterr().out) == {"action": "exhausted"}

@pytest.mark.parametrize("field", ["id", "evidence_refs"])
def test_ledger_refuses_empty_string_identifiers(field):
    # _ref("") was True because "".isprintable() holds and any() over an empty
    # string is False: an empty finding id or evidence ref slipped the
    # nonblank rule the schema promises.
    entry = {"id": "F-1", "status": "FIXED", "evidence_refs": ["receipt:tests.json#F-1"]}
    if field == "id":
        entry["id"] = ""
    else:
        entry["evidence_refs"] = [""]
    with pytest.raises(AuditError):
        validate_ledger({"findings": [entry]}, ["F-1"])
