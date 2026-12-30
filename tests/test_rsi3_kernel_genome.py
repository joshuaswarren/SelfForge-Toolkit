"""Tests for scripts/rsi3_kernel_genome.py — signed kernel.genome manifest.

Run: python3 -m pytest tests/test_rsi3_kernel_genome.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import rsi3_ed25519 as ed
import rsi3_kernel_genome as kg


def _entry(i: int = 0, **over):
    e = {
        "kernel_id": f"kernel-{i}",
        "op": "matmul",
        "backend": "metal",
        "source_sha256": "a" * 64,
        "abba_receipt_sha256": "b" * 64,
        "exactness": {"cases_sha256": "c" * 64, "bound": "bit_exact"},
        "hw_gate": {"receipt_sha256": "d" * 64, "verdict": "pass"},
    }
    e.update(over)
    return e


def _signed(entries, seed=None):
    sk = seed or bytes(range(32))
    doc = kg.build_genome(entries)
    return kg.sign_genome(doc, sk), sk


def test_build_and_verify_roundtrip():
    doc, sk = _signed([_entry(0), _entry(1)])
    ok, problems = kg.verify_genome(doc)
    assert ok, problems
    assert doc["schema"] == kg.SCHEMA_GENOME
    assert doc["entry_count"] == 2
    assert doc["signature"]["alg"] == "ed25519"
    assert (
        doc["signature"]["key_id"]
        == __import__("hashlib").sha256(ed.publickey(sk)).hexdigest()[:16]
    )


def test_verify_rejects_tampered_entry():
    doc, _ = _signed([_entry(0)])
    doc["entries"][0]["op"] = "attention"
    ok, problems = kg.verify_genome(doc)
    assert not ok
    assert any("genome_id" in p for p in problems)
    assert any("signature" in p for p in problems)


def test_verify_rejects_tampered_signature():
    doc, _ = _signed([_entry(0)])
    sig = bytearray(bytes.fromhex(doc["signature"]["sig"]))
    sig[5] ^= 0xFF
    doc["signature"]["sig"] = bytes(sig).hex()
    ok, _ = kg.verify_genome(doc)
    assert not ok


def test_verify_with_explicit_pubkey_and_wrong_pubkey():
    doc, sk = _signed([_entry(0)])
    pk = ed.publickey(sk).hex()
    assert kg.verify_genome(doc, pk)[0]
    other_sk, other_pk = ed.keygen()
    assert other_sk != sk
    ok, problems = kg.verify_genome(doc, other_pk.hex())
    assert not ok
    assert any("signature" in p for p in problems)


def test_canonical_bytes_stable_under_key_order():
    a = kg.canonical_bytes({"b": 1, "a": [2, {"y": 1, "x": 0}]})
    b = kg.canonical_bytes({"a": [2, {"x": 0, "y": 1}], "b": 1})
    assert a == b


def test_genome_id_binds_entries():
    e = [_entry(0)]
    d1 = kg.build_genome(e)
    e2 = [_entry(0, notes="changed")]
    d2 = kg.build_genome(e2)
    assert d1["genome_id"] != d2["genome_id"]


def test_validate_entries_flags_problems():
    problems = kg.validate_entries(
        [
            {"kernel_id": "x", "op": "matmul"},  # missing backend
            {"kernel_id": "x", "op": "matmul", "backend": "m"},  # dup id
            {"kernel_id": "y", "op": "", "backend": "m"},  # empty op
            {
                "kernel_id": "z",
                "op": "o",
                "backend": "b",
                "source_sha256": "nothex",
            },  # bad hash
            "not-a-dict",
        ]
    )
    assert any("backend" in p for p in problems)
    assert any("duplicate" in p for p in problems)
    assert any("missing op" in p for p in problems)
    assert any("source_sha256" in p for p in problems)
    assert any("not an object" in p for p in problems)


def test_sign_rejects_bad_schema_and_entries():
    import pytest

    with pytest.raises(ValueError):
        kg.sign_genome({"schema": "other"}, bytes(range(32)))
    bad = (
        kg.build_genome.__wrapped__ if hasattr(kg.build_genome, "__wrapped__") else None
    )
    del bad  # noqa - keep lint quiet
    with pytest.raises(ValueError):
        kg.sign_genome(
            {"schema": kg.SCHEMA_GENOME, "entries": [{"x": 1}]}, bytes(range(32))
        )


def test_cli_keygen_sign_verify_build_inspect(tmp_path):
    keys_out = tmp_path / "keys.txt"
    import io
    import contextlib

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        assert kg.main(["keygen"]) == 0
    text = buf.getvalue()
    seed = [line.split()[-1] for line in text.splitlines() if "secret seed" in line][0]
    pub = [line.split()[-1] for line in text.splitlines() if "public key" in line][0]
    keys_out.write_text(seed + "\n")

    entries_file = tmp_path / "entries.jsonl"
    entries_file.write_text(json.dumps(_entry(0)) + "\n" + json.dumps(_entry(1)) + "\n")
    out = tmp_path / "genome.json"
    assert (
        kg.main(
            [
                "build",
                "--entries",
                str(entries_file),
                "--key",
                str(keys_out),
                "--out",
                str(out),
            ]
        )
        == 0
    )
    doc = json.loads(out.read_text())
    assert doc["entry_count"] == 2

    assert kg.main(["verify", "--file", str(out), "--pub", pub]) == 0
    assert kg.main(["verify", "--file", str(out)]) == 0  # embedded pubkey

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        assert kg.main(["inspect", "--file", str(out)]) == 0
    summary = json.loads(buf.getvalue())
    assert summary["signature_valid"] is True
    assert "matmul" in summary["ops"]

    # tamper -> verify fails
    doc["entries"][0]["backend"] = "cuda"
    out.write_text(json.dumps(doc))
    assert kg.main(["verify", "--file", str(out)]) == 1


def test_cli_sign_subcommand(tmp_path):
    sk = bytes(range(32))
    unsigned = kg.build_genome([_entry(0)])
    inp = tmp_path / "unsigned.json"
    inp.write_text(json.dumps(unsigned))
    keyfile = tmp_path / "key.hex"
    keyfile.write_text(sk.hex())
    out = tmp_path / "signed.json"
    assert (
        kg.main(["sign", "--in", str(inp), "--key", str(keyfile), "--out", str(out)])
        == 0
    )
    assert kg.verify_genome(json.loads(out.read_text()))[0]


def test_load_key_rejects_garbage():
    import pytest

    with pytest.raises(SystemExit):
        kg._load_key("not-hex")
    with pytest.raises(SystemExit):
        kg._load_key("ab" * 10)  # too short
