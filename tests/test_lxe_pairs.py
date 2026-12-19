"""Tests for scripts/build_lxe_pairs.py and the lxe techniques pairs corpus."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
import build_lxe_pairs as lxe

ROOT = Path(__file__).parent.parent
PAIRS = ROOT / "data" / "lxe_inference_techniques_pairs.jsonl"


def _have_lxe_src() -> bool:
    return (lxe.DEFAULT_SRC / "techniques").is_dir()


def test_pairs_file_valid():
    pairs = [json.loads(ln) for ln in PAIRS.read_text().splitlines() if ln.strip()]
    assert len(pairs) >= 400
    ids = {p["id"] for p in pairs}
    assert len(ids) == len(pairs)
    for p in pairs:
        assert p["schema"] == lxe.PAIR_SCHEMA
        for k in ("id", "topic", "prompt", "response", "tags", "sources"):
            assert p.get(k), f"{p['id']}: missing {k}"
        assert p["sources"][0].startswith("lxe/inference-optimization:techniques/")
        assert len(p["response"]) >= lxe.MIN_RESPONSE_CHARS
        assert len(p["response"]) <= lxe.RESPONSE_CAP + 8


def test_pairs_cover_categories():
    pairs = [json.loads(ln) for ln in PAIRS.read_text().splitlines() if ln.strip()]
    topics = {p["topic"] for p in pairs}
    for expected in ("attention-kernels", "gemm-gemv", "kv-cache",
                     "quant-weights", "speculative", "methodology"):
        assert expected in topics, f"no pairs under {expected}"


def test_pairs_feed_prepare_corpus_shape():
    pairs = [json.loads(ln) for ln in PAIRS.read_text().splitlines() if ln.strip()]
    for p in pairs[:50]:
        assert isinstance(p["prompt"], str) and isinstance(p["response"], str)


def test_builder_deterministic(tmp_path):
    if not _have_lxe_src():
        import pytest
        pytest.skip("lxe/inference-optimization checkout not present")
    pairs_a, _ = lxe.load_pairs(lxe.DEFAULT_SRC)
    pairs_b, _ = lxe.load_pairs(lxe.DEFAULT_SRC)
    assert [p["id"] for p in pairs_a] == [p["id"] for p in pairs_b]
    a = tmp_path / "a.jsonl"
    b = tmp_path / "b.jsonl"
    for f, rows in ((a, pairs_a), (b, pairs_b)):
        with f.open("w") as fh:
            for p in rows:
                fh.write(json.dumps(p, ensure_ascii=False) + "\n")
    assert lxe.sha256_file(a) == lxe.sha256_file(b)


def test_committed_file_matches_builder():
    if not _have_lxe_src():
        import pytest
        pytest.skip("lxe/inference-optimization checkout not present")
    pairs, skipped = lxe.load_pairs(lxe.DEFAULT_SRC)
    assert skipped == []
    committed = [json.loads(ln) for ln in PAIRS.read_text().splitlines() if ln.strip()]
    assert committed == pairs, (
        "data/lxe_inference_techniques_pairs.jsonl is stale — "
        "re-run scripts/build_lxe_pairs.py")
