"""Tests for the Workbook #204 corpus-hygiene upgrade to
scripts/prepare_corpus.py: deterministic exact dedup, MinHash-LSH
near-dedup (>=0.85 Jaccard), the 13-gram held-out-eval decontamination
firewall, and token-budget logging. All fixtures synthetic, stdlib only.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
import prepare_corpus as pc


def _row(answer, tag="row"):
    return {"messages": [{"role": "user", "content": f"solve {tag}"},
                         {"role": "assistant", "content": answer}]}


def _write_corpus(tmp_path, rows):
    src = tmp_path / "corpus"
    src.mkdir(exist_ok=True)
    (src / "rows.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows))
    return src


def _run(tmp_path, rows, *extra, name="out"):
    src = _write_corpus(tmp_path, rows)
    out = tmp_path / name
    sys.argv = ["prepare_corpus.py", "--corpus", str(src), "--out", str(out),
                "--valid-frac", "0.1", "--seed", "1", *extra]
    assert pc.main() == 0
    return out, json.loads((out / "report.json").read_text())


def _emitted(out):
    rows = []
    for p in (out / "train.jsonl", out / "mlx" / "valid.jsonl"):
        rows += [json.loads(line) for line in p.read_text().splitlines()
                 if line.strip()]
    return rows


def _words_doc(prefix, n):
    return " ".join(f"{prefix}w{i}" for i in range(n))


# --- exact dedup -----------------------------------------------------------

def test_exact_dedup_drops_repeats(tmp_path):
    a = _row("x = 1 + 1", "a")
    a_ws = {"messages": [{"role": "user", "content": "solve   a"},
                         {"role": "assistant", "content": "X = 1 + 1"}]}
    b = _row("y = 2 * 3", "b")
    out, rep = _run(tmp_path, [a, a_ws, b] * 2, "--dedup", "exact")
    # a_ws is a whitespace+case variant of a; each copy of b repeats too.
    assert rep["dedup"]["mode"] == "exact"
    assert rep["dedup"]["exact_duplicates"] == 4
    assert rep["train_rows"] + rep["valid_rows"] == 2


def test_dedup_off_by_default_preserves_everything(tmp_path):
    rows = [_row("same answer")] * 4
    _, rep = _run(tmp_path, rows)
    assert rep["dedup"]["mode"] == "none"
    assert rep["dedup"]["exact_duplicates"] == 0
    assert rep["train_rows"] + rep["valid_rows"] == 4


# --- MinHash-LSH near-dedup -------------------------------------------------

def test_word_ngrams_keeps_short_documents_and_deduplicates_windows():
    assert pc.word_ngrams("", 5) == frozenset()
    assert pc.word_ngrams("one\t two\n", 5) == frozenset({("one", "two")})
    assert pc.word_ngrams("a b a b", 2) == frozenset({("a", "b"), ("b", "a")})
    assert pc.word_ngrams("a b", 0) == frozenset({()})


def test_minhash_signature_is_deterministic():
    shingles = pc.word_ngrams(_words_doc("a", 20), 5)
    assert pc.minhash_sig(shingles) == pc.minhash_sig(shingles)
    assert len(pc.minhash_sig(shingles)) == 128
    assert pc.minhash_sig(frozenset()) == []


def test_near_dedup_merges_above_threshold(tmp_path):
    # Doc B = doc A with 3 consecutive words replaced. Shingle math (n=5):
    # 7 of A's 96 shingles change -> J = 89/103 ~= 0.864 >= 0.85.
    a_words = [f"a{i}" for i in range(100)]
    b_words = a_words[:50] + ["x0", "x1", "x2"] + a_words[53:]
    rows = [_row(" ".join(a_words)), _row(" ".join(b_words)),
            _row(_words_doc("c", 100))]
    _, rep = _run(tmp_path, rows, "--dedup", "near")
    assert rep["dedup"]["near_duplicates"] == 1
    assert rep["dedup"]["near_pairs_verified"] == 1
    assert rep["train_rows"] + rep["valid_rows"] == 2


def test_near_dedup_keeps_below_threshold(tmp_path):
    # 10 consecutive words replaced -> 14 shingles differ -> J = 82/110
    # ~= 0.745 < 0.85: same family, but not a near-duplicate.
    a_words = [f"a{i}" for i in range(100)]
    b_words = a_words[:50] + [f"x{i}" for i in range(10)] + a_words[60:]
    rows = [_row(" ".join(a_words)), _row(" ".join(b_words))]
    _, rep = _run(tmp_path, rows, "--dedup", "near")
    assert rep["dedup"]["near_duplicates"] == 0
    assert rep["train_rows"] + rep["valid_rows"] == 2


def test_near_dedup_transitive_cluster_keeps_earliest(tmp_path):
    # Supersets A < B < C chain pairwise above the threshold; union-find
    # clusters all three and keeps only the earliest index.
    sa = frozenset({(f"a{i}",) for i in range(20)})
    sb = sa | frozenset({("b0",)})
    sc = sb | frozenset({("c0",)})
    drop, verified = pc.near_dup_drop([sa, sb, sc], 0.85)
    assert verified >= 2 and drop == {1, 2}


def test_near_dedup_repeated_bands_count_each_passing_pair_once():
    sets = [
        frozenset(range(10)),
        frozenset(range(7)),
        frozenset(),
        frozenset(range(8)),
        frozenset(range(10, 18)),
    ]
    sigs = [[0] * pc._MH_PERMS] * len(sets)
    assert pc.near_dup_drop(sets, 0.8, sigs=sigs) == ({1, 3}, 2)
    assert pc.near_dup_drop(sets, 0.81, sigs=sigs) == ({3}, 1)
    assert pc.near_dup_drop(sets, 0.0, sigs=sigs) == ({1, 3}, 3)


def test_near_dedup_empty_documents_do_not_crash(tmp_path):
    rows = [_row(""), _row("   "), _row("real content here")]
    _, rep = _run(tmp_path, rows, "--dedup", "near")
    assert rep["train_rows"] + rep["valid_rows"] >= 1


# --- 13-gram decontamination firewall --------------------------------------

_EVAL_SENTENCE = ("the quick brown fox jumps over the lazy dog and keeps "
                  "running through the forest")


def test_heldout_13gram_firewall_drops_contaminated(tmp_path):
    ev = tmp_path / "heldout"
    ev.mkdir()
    (ev / "eval.jsonl").write_text(json.dumps(
        {"eval_id": "e1", "prompt": _EVAL_SENTENCE,
         "expect": "anything"}) + "\n")
    leak = _row("the answer embeds " + _EVAL_SENTENCE + " verbatim")
    # Only the first 12 eval words appear -> no full 13-gram -> kept.
    edge = _row("the quick brown fox jumps over the lazy dog and keeps "
                "different words entirely")
    _, rep = _run(tmp_path, [leak, edge, _row("clean")],
                  "--eval-corpus", str(ev))
    assert rep["decontamination"]["contaminated_rows"] == 1
    assert rep["decontamination"]["eval_grams"] > 0
    assert rep["decontamination"]["eval_grams_sha256"]
    assert rep["train_rows"] + rep["valid_rows"] == 2


def test_decontamination_accepts_txt_eval_files(tmp_path):
    (tmp_path / "heldout.txt").write_text(_EVAL_SENTENCE)
    rows = [_row(_EVAL_SENTENCE), _row("unrelated text")]
    _, rep = _run(tmp_path, rows, "--eval-corpus", str(tmp_path / "heldout.txt"))
    assert rep["decontamination"]["contaminated_rows"] == 1
    assert rep["train_rows"] + rep["valid_rows"] == 1


def test_no_eval_corpus_leaves_firewall_off(tmp_path):
    _, rep = _run(tmp_path, [_row(_EVAL_SENTENCE)])
    assert rep["decontamination"]["eval_corpus"] is None
    assert rep["decontamination"]["eval_grams"] == 0
    assert rep["decontamination"]["contaminated_rows"] == 0


# --- token-budget logging ---------------------------------------------------

def test_budget_block_reports_size_and_ratio(tmp_path):
    rows = [_row("one two three"), _row("four five")]
    _, rep = _run(tmp_path, rows, "--active-params", "1000")
    emitted = _emitted(tmp_path / "out")
    chars = sum(len(pc.doc_text(r["messages"])) for r in emitted)
    assert rep["budget"]["dataset_chars"] == chars
    assert rep["budget"]["est_tokens"] == chars // 4
    assert rep["budget"]["active_params"] == 1000
    assert rep["budget"]["tokens_per_active_param"] == round(chars // 4 / 1000, 4)


def test_budget_without_params_logs_nulls(tmp_path):
    _, rep = _run(tmp_path, [_row("x")])
    assert rep["budget"]["active_params"] is None
    assert rep["budget"]["tokens_per_active_param"] is None
    assert rep["budget"]["est_tokens"] >= 0


# --- determinism ------------------------------------------------------------

def test_valid_frac_at_or_above_one_is_refused(tmp_path):
    # 1.5 used to write an empty train.jsonl and exit 0; nan crashed int().
    src = _write_corpus(tmp_path, [_row("a"), _row("b")])
    for frac in ("1.0", "1.5", "-0.5", "nan"):
        sys.argv = ["prepare_corpus.py", "--corpus", str(src),
                    "--out", str(tmp_path / "out_bad"),
                    "--valid-frac", frac]
        try:
            pc.main()
        except SystemExit as e:
            assert e.code == 2, (frac, e.code)
        else:
            raise AssertionError(f"--valid-frac {frac} was not refused")


def test_valid_slice_never_empties_train(tmp_path):
    # A one-record corpus used to put its only row in valid and emit an
    # empty train.jsonl.
    src = _write_corpus(tmp_path, [_row("only")])
    sys.argv = ["prepare_corpus.py", "--corpus", str(src),
                "--out", str(tmp_path / "out_one"), "--valid-frac", "0.5"]
    assert pc.main() == 0
    train = (tmp_path / "out_one" / "train.jsonl").read_text().splitlines()
    valid = (tmp_path / "out_one" / "mlx" / "valid.jsonl"
             ).read_text().splitlines()
    assert len(train) == 1 and len(valid) == 0


def test_full_pipeline_is_deterministic(tmp_path):
    rows = [_row(f"answer {i}") for i in range(6)] + [_row("answer 0")]
    ev = tmp_path / "heldout"
    ev.mkdir()
    (ev / "eval.jsonl").write_text(json.dumps(
        {"prompt": _EVAL_SENTENCE}) + "\n")
    rows.append(_row("prefix " + _EVAL_SENTENCE))
    args = ("--dedup", "near", "--eval-corpus", str(ev),
            "--active-params", "5000")
    out1, rep1 = _run(tmp_path, rows, *args, name="out1")
    out2, rep2 = _run(tmp_path, rows, *args, name="out2")
    assert rep1["files"] == rep2["files"]
    for rel in rep1["files"]:
        assert (out1 / rel).read_bytes() == (out2 / rel).read_bytes()
    assert rep1["dedup"]["exact_duplicates"] == 1
    assert rep1["decontamination"]["contaminated_rows"] == 1
