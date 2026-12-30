"""Tests for scripts/checkpoint_contamination_audit.py — loss-drop + n-gram audit.

Run: python3 -m pytest tests/test_checkpoint_contamination_audit.py
"""
from __future__ import annotations

import json
import random
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import checkpoint_contamination_audit as cca  # noqa: E402

STEPS = (100, 200, 300)
TEXT = " ".join(f"word{i}" for i in range(40))


def _setup(special: dict[str, list[float]], base=(4.0, 3.0, 2.7), peers: int = 6):
    """`peers` documents on the category trajectory, plus the special ones."""
    curves = {f"peer{i}": [x * (1 + i / 100) for x in base] for i in range(peers)} | special
    losses = {d: dict(zip(STEPS, c, strict=True)) for d, c in curves.items()}
    texts = {d: " ".join(f"{d}-{i}" for i in range(40)) for d in curves}
    return losses, dict.fromkeys(curves, "code"), texts


def _verdict(special, train=(), doc="x", text=None, **kw):
    losses, cats, texts = _setup(special)
    if text is not None:
        texts[doc] = text
    return cca.audit(losses, cats, texts, train, **kw)["documents"][doc]


def test_shared_early_training_drop_is_not_contamination():
    # Every document falls 25% then 10%. A raw 5% rule would flag all of them.
    losses, cats, texts = _setup({})
    report = cca.audit(losses, cats, texts, [])
    assert report["counts"]["clean"] == 6
    assert all(abs(d["max_drop"]) < 1e-12 for d in report["documents"].values())


def test_drop_beyond_the_category_is_flagged_on_the_right_interval():
    got = _verdict({"x": [4.0, 3.0, 2.7 * 0.9]})
    assert got["verdict"] == "loss_only"
    assert [(i["from"], i["to"]) for i in got["flagged_intervals"]] == [(200, 300)]
    assert got["max_drop"] == pytest.approx(0.10)


def test_flat_loss_while_the_category_rises_counts_as_a_drop():
    losses, cats, texts = _setup({"x": [3.0, 3.0, 3.0]}, base=(3.0, 3.0, 3.3))
    got = cca.audit(losses, cats, texts, [])["documents"]["x"]
    assert got["verdict"] == "loss_only"
    assert got["max_drop"] == pytest.approx(1 - 3.0 / 3.3)


@pytest.mark.parametrize("factor,verdict", [(0.95, "loss_only"), (0.9501, "clean"), (1.2, "clean")])
def test_threshold_includes_exactly_five_percent(factor, verdict):
    assert _verdict({"x": [4.0, 3.0, 2.7 * factor]})["verdict"] == verdict


def test_drop_that_recovers_later_is_still_flagged():
    # Comparing only the first and last checkpoint would miss this one.
    got = _verdict({"x": [4.0, 3.0 * 0.85, 2.7]})
    assert got["verdict"] == "loss_only"
    assert [(i["from"], i["to"]) for i in got["flagged_intervals"]] == [(100, 200)]


def test_slow_drift_is_not_reported_as_a_consecutive_drop():
    got = _verdict({"x": [4.0, 3.0 * 0.96, 2.7 * 0.96 * 0.96]})
    assert got["verdict"] == "clean"
    assert got["max_drop"] == pytest.approx(0.04)


def test_each_category_has_its_own_baseline():
    losses, cats, texts = _setup({})
    for i in range(6):
        losses[f"news{i}"] = dict(zip(STEPS, (4.0, 3.9, 3.8), strict=True))
        cats[f"news{i}"] = "news"
        texts[f"news{i}"] = f"news item {i}"
    assert cca.audit(losses, cats, texts, [])["counts"]["clean"] == 12


def test_overlap_alone_excludes_and_names_its_source():
    got = _verdict({"x": [4.0, 3.0, 2.7]}, text=TEXT,
                   train=[("a#row1", "nothing here"), ("b#row2", f"prefix {TEXT.upper()}  suffix")])
    assert got["verdict"] == "overlap_only"
    assert got["overlap"] == 1.0 and got["best_source"] == "b#row2"


def test_both_signals_together():
    got = _verdict({"x": [4.0, 3.0, 2.0]}, text=TEXT, train=[("a", TEXT)])
    assert got["verdict"] == "loss_and_overlap"


def test_partial_overlap_is_a_share_of_the_eval_document():
    # 40 words hold 28 distinct 13-grams; the first 20 words hold 8 of them.
    half = " ".join(TEXT.split()[:20])
    kw = {"text": TEXT, "train": [("a", half)]}
    got = _verdict({"x": [4.0, 3.0, 2.7]}, **kw)
    assert got["overlap"] == pytest.approx(8 / 28)
    assert got["verdict"] == "overlap_only"
    assert _verdict({"x": [4.0, 3.0, 2.7]}, min_overlap=0.5, **kw)["verdict"] == "clean"


def test_overlap_adds_up_across_rows_without_double_counting():
    words = TEXT.split()
    a, b = " ".join(words[:20]), " ".join(words[20:])
    got = _verdict({"x": [4.0, 3.0, 2.7]}, text=TEXT, train=[("a", a), ("a-again", a), ("b", b)])
    assert got["overlap"] == pytest.approx(16 / 28)
    assert got["best_source"] == "a"


def test_document_shorter_than_n_words_is_matched_whole_on_word_boundaries():
    curve = {"x": [4.0, 3.0, 2.7]}
    hit = _verdict(curve, text="Return the cat", train=[("a", "please return  the CAT now")])
    miss = _verdict(curve, text="Return the cat", train=[("a", "return the catalog")])
    assert (hit["verdict"], hit["overlap"]) == ("overlap_only", 1.0)
    assert (miss["verdict"], miss["overlap"]) == ("clean", 0.0)


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 6, 13])
def test_overlap_equals_a_full_ngram_comparison(n):
    rng = random.Random(n)

    def text(low, high):
        return " ".join(rng.choice("abcde") for _ in range(rng.randint(low, high)))

    for _ in range(200):
        docs = {f"d{i}": text(n, 40) for i in range(3)}
        copied = rng.choice(list(docs.values())).split()[rng.randint(0, 5):]
        train = [("t0", text(0, 60)), ("t1", text(0, 60)), ("leak", f"{text(0, 20)} {' '.join(copied)} {text(0, 20)}")]
        rows = {source: cca.pc.word_ngrams(t, n) for source, t in train}
        got = cca.overlaps(docs, train, n)
        for doc, body in docs.items():
            grams = cca.pc.word_ngrams(body, n)
            shared = {source: len(grams & seen) for source, seen in rows.items()}
            assert got[doc]["overlap"] == len(grams & frozenset().union(*rows.values())) / len(grams)
            assert got[doc]["best_source"] == (max(shared, key=shared.get) if any(shared.values()) else None)


def test_norm_text_collapses_every_kind_of_whitespace():
    for space in filter(str.isspace, map(chr, range(sys.maxunicode + 1))):
        assert cca.pc.norm_text(f"{space}The{space} {space}CAT{space}") == "the cat"


def test_small_category_is_unscreened_never_clean():
    losses, cats, texts = _setup({"x": [4.0, 3.0, 0.5], "y": [4.0, 3.0, 2.7]})
    cats["x"] = cats["y"] = "rare"
    texts["y"] = TEXT
    docs = cca.audit(losses, cats, texts, [("a", TEXT)])["documents"]
    assert docs["x"]["verdict"] == "unscreened" and docs["x"]["max_drop"] is None
    assert docs["y"]["verdict"] == "overlap_only"  # the text signal still works


def _row(doc="d", category="c", checkpoint=1, loss=2.0):
    return {"doc_id": doc, "category": category, "checkpoint": checkpoint, "loss": loss}


@pytest.mark.parametrize("rows,match", [
    ([], "two or more checkpoints"),
    ([_row()], "two or more checkpoints"),
    ([_row(), _row()], "two losses"),
    ([_row(), _row(checkpoint=2, category="other")], "two categories"),
    ([_row(), _row(checkpoint=2), _row(doc="e")], r"no loss for checkpoints \[2\]"),
    ([_row(loss=float("nan"))], "finite"),
    ([_row(loss=0.0)], "finite and > 0"),
    ([_row(loss=True)], "finite"),
    ([_row(loss=10 ** 400)], "finite and > 0"),
    ([_row(checkpoint="10")], "integer step"),
    ([_row(doc="")], "doc_id"),
])
def test_bad_loss_rows_are_refused(rows, match):
    with pytest.raises(ValueError, match=match):
        cca.load_losses(rows)


@pytest.mark.parametrize("kw,match", [
    ({"min_drop": 0.0}, "min_drop"), ({"min_drop": 5.0}, "min_drop"), ({"min_overlap": 0.0}, "min_overlap"),
    ({"min_category": 2}, "min_category"), ({"n_gram": 0}, "n-gram"),
])
def test_bad_settings_are_refused(kw, match):
    losses, cats, texts = _setup({})
    with pytest.raises(ValueError, match=match):
        cca.audit(losses, cats, texts, [], **kw)


def test_document_missing_its_text_or_losses_is_refused():
    losses, cats, texts = _setup({})
    del texts["peer0"]
    with pytest.raises(ValueError, match="peer0"):
        cca.audit(losses, cats, texts, [])


def _write(path: Path, rows: list[dict]) -> str:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return str(path)


def _cli(tmp_path: Path, special: dict[str, list[float]], train: list[dict]) -> tuple[int, Path]:
    losses, cats, texts = _setup(special)
    texts |= {d: TEXT for d in special}
    out = tmp_path / "out"
    # Rows are written newest checkpoint first: file order must not matter.
    rows = [_row(d, cats[d], s, v) for d, c in losses.items() for s, v in sorted(c.items(), reverse=True)]
    rc = cca.main(["--losses", _write(tmp_path / "l.jsonl", rows),
                   "--eval-docs", _write(tmp_path / "e.jsonl", [{"doc_id": d, "text": t} for d, t in texts.items()]),
                   "--train", _write(tmp_path / "t.jsonl", train), "--out-dir", str(out)])
    return rc, out


def test_cli_reports_and_lists_only_clean_documents(tmp_path):
    chat = {"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": TEXT}]}
    rc, out = _cli(tmp_path, {"x": [4.0, 3.0, 2.0]}, [{"text": "unrelated"}, chat])
    assert rc == 1
    report = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert report["documents"]["x"]["verdict"] == "loss_and_overlap"
    assert report["documents"]["x"]["best_source"].endswith("t.jsonl#row2")
    assert report["checkpoints"] == [100, 200, 300]
    assert len(report["inputs_sha256"]) == 3
    assert (out / "clean_doc_ids.txt").read_text(encoding="utf-8").split() == [f"peer{i}" for i in range(6)]


def test_cli_exits_0_only_when_everything_is_clean(tmp_path):
    assert _cli(tmp_path, {}, [{"text": "unrelated"}])[0] == 0


def test_audit_does_not_load_torch():
    code = "import sys, checkpoint_contamination_audit; sys.exit('torch' in sys.modules)"
    subprocess.run([sys.executable, "-c", code], cwd=Path(cca.__file__).parent, check=True)


def test_cli_bad_input_exits_2(tmp_path):
    with pytest.raises(SystemExit) as e:
        cca.main(["--losses", _write(tmp_path / "l.jsonl", [_row()]),
                  "--eval-docs", _write(tmp_path / "e.jsonl", []),
                  "--train", _write(tmp_path / "t.jsonl", []), "--out-dir", str(tmp_path / "out")])
    assert e.value.code == 2
    assert not (tmp_path / "out").exists()


def test_extreme_loss_change_is_refused_by_name_not_crashed():
    # both rows pass load_losses (finite, > 0), but the interval ratio leaves
    # the float range: log would crash on the underflow and silently go inf on
    # the overflow
    losses = {d: dict(zip(STEPS, c, strict=True)) for d, c in
              ({"a": (1e300, 5e-324, 1.0), "b": (1.0, 1e308, 1.0)} |
               {f"p{i}": (4.0, 3.0, 2.7) for i in range(5)}).items()}
    cats = dict.fromkeys(losses, "code")
    with pytest.raises(ValueError, match="overflows the float range"):
        cca.loss_drops(losses, cats)


def test_cross_interval_exp_overflow_clamps_to_a_finite_drop():
    # doc "up" rises 1e308x while the peers fall as far as a finite ratio
    # allows: the exp of the change gap overflows, the verdict must stay
    # "not flagged" and the report must stay JSON-serializable
    losses = {"up": dict(zip(STEPS, (1.0, 1e308, 1e308), strict=True))}
    losses |= {f"p{i}": dict(zip(STEPS, (1e8, 1e-300, 1e-300), strict=True)) for i in range(5)}
    cats = dict.fromkeys(losses, "code")
    texts = {d: " ".join(f"{d}-{i}" for i in range(40)) for d in losses}
    report = cca.audit(losses, cats, texts, [])
    assert report["documents"]["up"]["verdict"] == "clean"
    json.dumps(report)  # no Infinity literals in the receipt
    import math
    assert all(math.isfinite(i["drop"]) and math.isfinite(d["max_drop"])
               for d in report["documents"].values() for i in d["flagged_intervals"]
               if d["max_drop"] is not None)


def test_falling_document_still_flagged_after_the_guards():
    losses, cats, texts = _setup({"x": (4.0, 1.0, 0.9)})
    report = cca.audit(losses, cats, texts, [])
    assert report["documents"]["x"]["verdict"] == "loss_only"
