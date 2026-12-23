"""Tests for scripts/build_lxe_pairs.py and the lxe techniques pairs corpus."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
import build_lxe_pairs as lxe

ROOT = Path(__file__).parent.parent
PAIRS = ROOT / "data" / "lxe_inference_techniques_pairs.jsonl"

# Self-contained snapshot of the techniques/ layout (synthetic entries covering
# every builder branch) plus the pairs it must produce. Nothing outside the repo
# is read, so these tests run identically in a fresh CI checkout.
FIXTURE = ROOT / "tests" / "fixtures" / "lxe_techniques"
EXPECTED = FIXTURE / "expected_pairs.jsonl"
EXPECTED_SHA256 = "cc635046da2521aa167bad1d78c8f56360c366a9310e8bd5f9b4b81d63ed92a8"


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


def test_committed_pairs_sha_pinned():
    # One-character edits of a shipped response fail here with no network.
    # The full regeneration gate is the lxe-corpus job in ci.yml, which
    # rebuilds from lxe/inference-optimization@lxe.UPSTREAM_REV and runs
    # the same byte comparison.
    assert lxe.sha256_file(PAIRS) == lxe.COMMITTED_SHA256


def test_committed_pairs_sorted_and_unique():
    # Hermetic part of the old live-checkout staleness gate. Whether the committed
    # file still matches upstream is `python3 scripts/build_lxe_pairs.py --check`.
    ids = [json.loads(ln)["id"] for ln in PAIRS.read_text().splitlines() if ln.strip()]
    assert ids == sorted(ids, key=lambda i: tuple(i.split("/", 1)))
    assert len(ids) == len(set(ids))


def test_fixture_snapshot_is_pinned():
    # Changing the fixture or its expected output must be a deliberate edit of
    # EXPECTED_SHA256 in the same commit.
    assert lxe.sha256_file(EXPECTED) == EXPECTED_SHA256


def test_builder_deterministic(tmp_path):
    pairs_a, skipped_a = lxe.load_pairs(FIXTURE)
    pairs_b, skipped_b = lxe.load_pairs(FIXTURE)
    assert [p["id"] for p in pairs_a] == [p["id"] for p in pairs_b]
    assert skipped_a == skipped_b
    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    a.write_text(lxe.render(pairs_a), encoding="utf-8")
    b.write_text(lxe.render(pairs_b), encoding="utf-8")
    assert lxe.sha256_file(a) == lxe.sha256_file(b) == EXPECTED_SHA256


def test_builder_regenerates_pinned_pairs():
    pairs, skipped = lxe.load_pairs(FIXTURE)
    assert lxe.render(pairs) == EXPECTED.read_text(encoding="utf-8")
    assert [p["id"] for p in pairs] == [
        "attention-kernels/tiled-attention", "gemm-gemv/models-only",
        "gemm-gemv/no-hardware", "kv-cache/summary-only"]
    # README.md is ignored; the two unusable entries are reported, not dropped silently.
    assert len(skipped) == 2
    assert any(s.startswith("methodology/missing-summary.md: missing ['summary']")
               for s in skipped)
    assert any(s.startswith("methodology/bad-frontmatter.md:")
               and s.endswith("no frontmatter block") for s in skipped)


def test_builder_extraction_branches():
    by_id = {p["id"]: p for p in lxe.load_pairs(FIXTURE)[0]}
    full = by_id["attention-kernels/tiled-attention"]
    assert full["tags"] == ["attention-kernels", "prefill-batching", "bottleneck:memory"]
    assert full["sources"][1] == "https://example.invalid/tiled-attention"
    assert full["response"].endswith(" …")  # clipped at a paragraph boundary
    assert len(full["response"]) <= lxe.RESPONSE_CAP + 8
    assert "Caveats" not in full["response"]  # only the declared sections are drawn
    assert "On Example-7B," in by_id["gemm-gemv/models-only"]["prompt"]  # models fallback
    assert "Fused bias epilogue" in by_id["gemm-gemv/no-hardware"]["prompt"]


def test_check_mode_flags_drift(tmp_path, capsys, monkeypatch):
    out = tmp_path / "pairs.jsonl"
    out.write_text(EXPECTED.read_text(encoding="utf-8"), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["build_lxe_pairs.py", "--src", str(FIXTURE),
                                      "--out", str(out), "--check"])
    # the fixture deliberately holds two unusable entries, so --check exits 1 on
    # them even when the file is current; assert on the report line.
    lxe.main()
    assert "up to date" in capsys.readouterr().out
    out.write_text(out.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    assert lxe.main() == 1
    assert "STALE" in capsys.readouterr().out
    assert out.read_text(encoding="utf-8").endswith("\n\n")  # --check never writes
