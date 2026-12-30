"""Tests for scripts/safety_calib.py (Workbook #183).

Run: python3 -m pytest tests/test_safety_calib.py
"""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import safety_calib as sc

SLICE = sc.DEFAULT_SLICE


def test_default_slice_loads():
    entries = sc.load_slice(SLICE)
    assert len(entries) >= 24
    assert all(isinstance(t, str) and len(t) > 40 for t in entries)


def test_interleave_is_deterministic():
    corpus = [f"corpus line {i}" for i in range(50)]
    sl = sc.load_slice(SLICE)
    a = sc.interleave(corpus, sl, 0.10)
    b = sc.interleave(corpus, sl, 0.10)
    assert a == b


def test_interleave_reaches_target_share():
    corpus = [f"corpus line {i}" for i in range(100)]
    sl = sc.load_slice(SLICE)
    mixed = sc.interleave(corpus, sl, 0.10)
    n_slice = sum(1 for ln in mixed if ln in set(sl))
    assert 0.05 <= n_slice / len(mixed) <= 0.35


def test_interleave_covers_whole_slice_on_short_corpus():
    corpus = ["only one corpus line"]
    sl = sc.load_slice(SLICE)
    mixed = sc.interleave(corpus, sl, 0.10)
    assert set(sl) <= set(mixed)


def test_seed_rotates_slice_start():
    corpus = [f"c{i}" for i in range(10)]
    sl = sc.load_slice(SLICE)
    a = sc.interleave(corpus, sl, 0.10, seed=0)
    b = sc.interleave(corpus, sl, 0.10, seed=3)
    assert a != b and set(a) == set(b)


def test_bad_frac_refused():
    with pytest.raises(SystemExit):
        sc.interleave(["x"], sc.load_slice(SLICE), 0.0)
    with pytest.raises(SystemExit):
        sc.interleave(["x"], sc.load_slice(SLICE), 1.5)


def test_mix_cli_writes_file(tmp_path, capsys):
    corpus = tmp_path / "corpus.txt"
    corpus.write_text("\n".join(f"line {i}" for i in range(40)))
    out = tmp_path / "mixed.txt"
    rc = sc.main(["mix", "--corpus", str(corpus), "--out", str(out)])
    assert rc == 0
    sl = set(sc.load_slice(SLICE))
    mixed = out.read_text().splitlines()
    assert any(ln in sl for ln in mixed)


def test_jsonl_row_needs_text(tmp_path):
    bad = tmp_path / "bad.jsonl"
    bad.write_text(json.dumps({"no_text": 1}))
    with pytest.raises(SystemExit):
        sc.load_slice(bad)


def _load_calibrator():
    import calibrate_nvfp4_moe  # the script wires its own sys.path on import
    return calibrate_nvfp4_moe


def test_build_corpus_refuses_a_nonfinite_or_negative_frac(tmp_path):
    # NaN compares false against "> 0", so a nonfinite --safety-frac used to
    # skip the safety mix silently while the receipt still recorded the flag.
    corpus = tmp_path / "corpus.txt"
    corpus.write_text("\n".join(f"corpus line {i}" for i in range(10)))
    cn = _load_calibrator()
    with pytest.raises(SystemExit, match="finite number >= 0"):
        cn.build_corpus([corpus], sc.DEFAULT_SLICE, float("nan"), 8)
    with pytest.raises(SystemExit, match="finite number >= 0"):
        cn.build_corpus([corpus], sc.DEFAULT_SLICE, float("inf"), 8)
    with pytest.raises(SystemExit, match="finite number >= 0"):
        cn.build_corpus([corpus], sc.DEFAULT_SLICE, -0.5, 8)


def test_build_corpus_zero_frac_keeps_the_opt_out(tmp_path):
    corpus = tmp_path / "corpus.txt"
    corpus.write_text("\n".join(f"corpus line {i}" for i in range(10)))
    cn = _load_calibrator()
    sl = {ln for ln in sc.load_slice(sc.DEFAULT_SLICE)}
    out = cn.build_corpus([corpus], sc.DEFAULT_SLICE, 0, 8)
    assert out == [f"corpus line {i}" for i in range(8)]
    assert not any(ln in sl for ln in out)


def test_build_corpus_mixes_the_slice_at_a_positive_frac(tmp_path):
    corpus = tmp_path / "corpus.txt"
    corpus.write_text("\n".join(f"corpus line {i}" for i in range(10)))
    cn = _load_calibrator()
    sl = {ln for ln in sc.load_slice(sc.DEFAULT_SLICE)}
    out = cn.build_corpus([corpus], sc.DEFAULT_SLICE, 0.10, 8)
    assert any(ln in sl for ln in out)
