"""Tests for scripts/ttsp.py: Stage-0 test-time self-pretraining data, objective and pre-RL gate."""
import json
import math
import random
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
import gen5_recipe as gr  # noqa: E402
import ttsp  # noqa: E402
from ttsp import Doc, TtspConfig, TtspError  # noqa: E402

CFG = TtspConfig(heldout_frac=0.3, seed=7)


def mk(i, text=None, **kw):
    return Doc(doc_id=f"d{i:03d}", text=text or f"agent note {i}: " + "word " * (5 + i % 7), **kw)


# ------------------------------------------------------------------ corpus

def test_raw_environment_text_is_refused_not_filtered():
    for kind in ("raw_document", "raw_observation"):
        with pytest.raises(TtspError, match="raw environment text"):
            ttsp.build_corpus([mk(1), mk(2, kind=kind)], CFG)


def test_bad_inputs_are_fatal():
    with pytest.raises(TtspError, match="unknown kind"):
        ttsp.build_corpus([mk(1, kind="chat")], CFG)
    with pytest.raises(TtspError, match="empty"):
        ttsp.build_corpus([mk(1, text="  \n")], CFG)
    with pytest.raises(TtspError, match="duplicate doc_id"):
        ttsp.build_corpus([mk(1), mk(1, text="other")], CFG)
    with pytest.raises(TtspError, match="no documents"):
        ttsp.build_corpus([], CFG)


def test_config_is_pinned_to_the_paper_ranges():
    for bad in (TtspConfig(beta=0.0), TtspConfig(beta=0.5),
                TtspConfig(replay_token_frac=0.05), TtspConfig(replay_token_frac=0.5),
                TtspConfig(heldout_frac=0.0), TtspConfig(heldout_frac=0.5)):
        with pytest.raises(TtspError):
            bad.validate()
    TtspConfig().validate()


def _forest(n_roots=60, kids=3):
    """Each root source has `kids` rewrites, each rewritten once more (a lineage chain)."""
    docs = []
    for r in range(n_roots):
        src = f"receipt-{r}"
        for k in range(kids):
            a = Doc(f"r{r:03d}-a{k}", f"note {r} view {k} " + "alpha " * (k + 2), parents=(src,))
            b = Doc(f"r{r:03d}-b{k}", f"second-order {r} view {k} " + "beta " * (k + 2),
                    parents=(a.doc_id,))
            docs += [a, b]
    return docs


def test_split_keeps_every_lineage_on_one_side():
    docs = _forest()
    train, held, man = ttsp.build_corpus(docs, CFG)
    assert man["split_disjoint"] is True
    assert train and held
    side = {d.doc_id: "t" for d in train} | {d.doc_id: "h" for d in held}
    for r in range(60):
        sides = {side[i] for i in side if i.startswith(f"r{r:03d}-")}
        assert len(sides) == 1, f"lineage {r} straddles the split"
    assert 0.1 < len(held) / len(docs) < 0.55   # ~heldout_frac of groups, binomial slack


def test_rewrite_of_a_shared_source_cannot_leak_across_the_split():
    # Without lineage grouping a coin flip per doc would put siblings on both sides.
    docs = [Doc(f"s{i}", f"sibling {i} " + "x" * i, parents=("one-source",)) for i in range(40)]
    train, held, _ = ttsp.build_corpus(docs, CFG)
    assert not (train and held), "siblings of one source must all land on one side"


def test_split_is_order_independent_and_stable_when_docs_are_added():
    docs = _forest(40)
    t1, h1, _ = ttsp.build_corpus(docs, CFG)
    shuffled = docs[:]
    random.Random(3).shuffle(shuffled)
    t2, h2, _ = ttsp.build_corpus(shuffled, CFG)
    assert [d.doc_id for d in h1] == [d.doc_id for d in h2]
    extra = docs + [Doc("zzz-new", "an entirely new note about something else")]
    _, h3, _ = ttsp.build_corpus(extra, CFG)
    assert {d.doc_id for d in h1} <= {d.doc_id for d in h3}
    assert {d.doc_id for d in h3} - {d.doc_id for d in h1} <= {"zzz-new"}


def test_exact_duplicates_are_dropped_and_share_a_side():
    base = "identical   body\nacross two ids"
    docs = [Doc("a", base), Doc("b", "identical body across two ids")] + [mk(i) for i in range(30)]
    train, held, man = ttsp.build_corpus(docs, CFG)
    ids = {d.doc_id for d in train + held}
    assert ("a" in ids) != ("b" in ids)          # exactly one survivor (whitespace-normalised)
    assert man["n_duplicates_dropped"] == 1
    assert man["split_disjoint"] is True


def test_docs_naming_a_held_out_task_are_dropped_and_counted():
    docs = [mk(1), Doc("leak", "worked solution for task harbor-0042 follows"), mk(2)]
    train, held, man = ttsp.build_corpus(docs, CFG, held_out_task_ids=["harbor-0042", "x-9"])
    assert "leak" not in {d.doc_id for d in train + held}
    assert man["n_task_leak_dropped"] == 1 and man["task_leaks"] == [["leak", "harbor-0042"]]
    assert man["n_task_ids_audited"] == 2
    assert ttsp.audit_isolation(train + held, ["harbor-0042"]) == []


def test_dropped_leak_does_not_change_the_split_of_its_lineage():
    sib = [Doc(f"s{i}", f"sibling {i} body", parents=("src",)) for i in range(5)]
    leak = Doc("leak", "mentions harbor-0042", parents=("src",))
    _, _, m1 = ttsp.build_corpus(sib, CFG)
    t2, h2, m2 = ttsp.build_corpus(sib + [leak], CFG, held_out_task_ids=["harbor-0042"])
    assert (len(t2) == 5) == (m1["n_train"] == 5)    # survivors keep the same side


def test_manifest_counts_tokens_and_records_method():
    train, held, man = ttsp.build_corpus([mk(i) for i in range(40)], CFG)
    assert man["train_tokens"] == sum(ttsp.approx_tokens(d.text) for d in train)
    assert man["token_count_method"] == "chars/4"
    assert man["heldout_doc_set_hash"] == ttsp.doc_set_hash(held)


def test_loaders_roundtrip(tmp_path):
    (tmp_path / "sub").mkdir()
    (tmp_path / "a.md").write_text("alpha")
    (tmp_path / "sub" / "b.txt").write_text("beta")
    (tmp_path / "skip.bin").write_text("no")
    assert [d.doc_id for d in ttsp.docs_from_dir(tmp_path)] == ["a.md", "sub/b.txt"]
    j = tmp_path / "d.jsonl"
    j.write_text(json.dumps({"doc_id": "x", "text": "hi", "parents": ["p"], "tag": 1}) + "\n")
    d = ttsp.docs_from_jsonl(j)[0]
    assert d.parents == ("p",) and d.meta == {"tag": 1} and d.kind == "agent_written"
    j.write_text('{"doc_id": "x"}\n')
    with pytest.raises(TtspError, match="bad document row"):
        ttsp.docs_from_jsonl(j)


# --------------------------------------------------------------- objective

def _batch(b, t, v=11, seed=0, mask=None):
    g = torch.Generator().manual_seed(seed)
    logits = torch.randn(b, t, v, generator=g, requires_grad=True)
    ids = torch.randint(0, v, (b, t), generator=g)
    return logits, ids, mask


def _manual_nll(logits, ids, mask):
    lp = torch.log_softmax(logits[:, :-1].double(), -1)
    nll = -lp.gather(-1, ids[:, 1:, None])[..., 0]
    m = torch.ones_like(nll, dtype=torch.bool) if mask is None else (mask[:, 1:] & mask[:, :-1]).bool()
    return nll[m]


def test_loss_is_docs_token_mean_plus_beta_replay_token_mean():
    doc, rep = _batch(3, 9, seed=1), _batch(2, 7, seed=2)
    loss, m = ttsp.ttsp_loss(doc, rep, beta=0.1)
    want = _manual_nll(*doc).mean() + 0.1 * _manual_nll(*rep).mean()
    assert float(loss) == pytest.approx(float(want), rel=1e-5)
    assert m["n_doc_tokens"] == 3 * 8 and m["n_replay_tokens"] == 2 * 6
    assert m["effective_replay_weight"] == pytest.approx(0.1 * 12 / (24 + 12))


def test_token_mean_not_sequence_mean():
    # A long and a short doc in one batch: weighting is per token.
    logits = torch.randn(2, 10, 5)
    ids = torch.randint(0, 5, (2, 10))
    mask = torch.ones(2, 10, dtype=torch.long)
    mask[1, 3:] = 0                                    # second doc has 2 targets, first has 9
    loss, m = ttsp.ttsp_loss((logits, ids, mask), None, beta=0.0)
    allnll = _manual_nll(logits, ids, mask)
    assert m["n_doc_tokens"] == 11 and float(loss) == pytest.approx(float(allnll.mean()), rel=1e-5)


def test_padding_is_masked_and_cannot_move_the_loss_or_gradient():
    logits, ids, _ = _batch(2, 8, seed=4)
    mask = torch.ones(2, 8, dtype=torch.long)
    mask[:, 5:] = 0
    a, _ = ttsp.ttsp_loss((logits, ids, mask), None, beta=0.0)
    poisoned = logits.detach().clone()
    poisoned[:, 5:] = 1e4
    ids2 = ids.clone()
    ids2[:, 5:] = (ids2[:, 5:] + 1) % 11
    b, _ = ttsp.ttsp_loss((poisoned.requires_grad_(), ids2, mask), None, beta=0.0)
    assert float(a) == pytest.approx(float(b), rel=1e-6)
    a.backward()
    assert logits.grad[:, 4:].abs().sum() == 0      # positions >= 4 predict masked targets
    assert logits.grad[:, :4].abs().sum() > 0


def test_replay_is_required_when_beta_positive_and_gradient_flows_to_both():
    doc = _batch(1, 6, seed=5)
    with pytest.raises(TtspError, match="no replay batch"):
        ttsp.ttsp_loss(doc, None, beta=0.1)
    loss, m = ttsp.ttsp_loss(doc, None, beta=0.0)
    assert m["replay"] is None and m["effective_replay_weight"] == 0.0
    d, r = _batch(1, 6, seed=5), _batch(1, 6, seed=6)
    loss, _ = ttsp.ttsp_loss(d, r, beta=0.2)
    loss.backward()
    assert d[0].grad.abs().sum() > 0 and r[0].grad.abs().sum() > 0


def test_replay_weight_is_beta_not_more():
    d, r = _batch(1, 6, seed=5), _batch(1, 6, seed=6)
    l0, _ = ttsp.ttsp_loss(d, r, beta=0.0 + 1e-12)
    l1, m = ttsp.ttsp_loss(d, r, beta=0.1)
    assert float(l1 - l0) == pytest.approx(0.1 * m["replay"], rel=1e-4)


def test_empty_or_misshaped_inputs_fail_closed():
    logits, ids, _ = _batch(1, 4)
    with pytest.raises(TtspError, match="no unmasked"):
        ttsp.ttsp_loss((logits, ids, torch.zeros(1, 4, dtype=torch.long)), None, beta=0.0)
    with pytest.raises(TtspError, match="no unmasked"):
        ttsp.ttsp_loss((logits, ids, None), (logits, ids, torch.zeros(1, 4, dtype=torch.long)),
                       beta=0.1)
    with pytest.raises(TtspError):
        ttsp.ttsp_loss((logits, ids[:, :3], None), None, beta=0.0)


def test_mix_batches_hit_the_requested_replay_fraction():
    docs = [Doc(f"d{i}", "w " * 100) for i in range(300)]
    replay = [Doc(f"r{i}", "t " * 40) for i in range(7)]       # fewer than needed: must cycle
    cfg = TtspConfig(replay_token_frac=0.2)
    batches = ttsp.mix_batches(docs, replay, batch_tokens=2000, config=cfg)
    assert sorted(i for b in batches for i in b["docs"]) == sorted(d.doc_id for d in docs)
    total_r = sum(b["replay_tokens"] for b in batches)
    total_d = sum(b["doc_tokens"] for b in batches)
    assert total_r / (total_r + total_d) == pytest.approx(0.2, abs=0.03)
    assert all(b["replay"] for b in batches)
    again = ttsp.mix_batches(docs, replay, batch_tokens=2000, config=cfg)
    assert again == batches
    with pytest.raises(TtspError):
        ttsp.mix_batches(docs, [], batch_tokens=2000, config=cfg)


# -------------------------------------------------------------- perplexity

def _ppl(docs, per_token, model_id="m", method="t"):
    return ttsp.heldout_perplexity(docs, lambda text: [per_token] * len(text.split()),
                                   model_id=model_id, tokens_method=method)


def test_perplexity_is_token_weighted():
    short, long_ = Doc("a", "x " * 2), Doc("b", "x " * 98)
    nlls = {short.text: [3.0, 3.0], long_.text: [1.0] * 98}
    r = ttsp.heldout_perplexity([short, long_], lambda t: nlls[t], model_id="m")
    want = math.exp((6.0 + 98.0) / 100)
    assert r["ppl"] == pytest.approx(want)
    assert r["ppl"] != pytest.approx((math.exp(3.0) + math.exp(1.0)) / 2)   # not the mean of ppls
    assert r["n_tokens"] == 100 and r["bits_per_token"] == pytest.approx(1.04 / math.log(2))


def test_bad_nll_fails_the_receipt_instead_of_being_averaged_away():
    docs = [Doc("a", "x y"), Doc("b", "x y"), Doc("c", "x y")]
    for bad in ([float("nan"), 1.0], [float("inf"), 1.0], [-0.5, 1.0], []):
        r = ttsp.heldout_perplexity(docs, lambda t, bad=bad: bad, model_id="m")
        assert r["ok"] is False and r["ppl"] is None and len(r["errors"]) == 3
    # one bad doc among good ones still fails the whole receipt
    r = ttsp.heldout_perplexity(
        docs, lambda t: [1.0, 1.0], model_id="m")
    assert r["ok"] is True
    seq = iter([[1.0], [float("nan")], [1.0]])
    r = ttsp.heldout_perplexity(docs, lambda t: next(seq), model_id="m")
    assert r["ok"] is False and r["ppl"] is None and "b:" in r["errors"][0]
    with pytest.raises(TtspError):
        ttsp.heldout_perplexity([], lambda t: [1.0], model_id="m")


def test_doc_set_hash_depends_on_ids_and_text_not_order():
    a, b = Doc("a", "one"), Doc("b", "two")
    assert ttsp.doc_set_hash([a, b]) == ttsp.doc_set_hash([b, a])
    assert ttsp.doc_set_hash([a, b]) != ttsp.doc_set_hash([a, Doc("b", "two!")])
    assert ttsp.doc_set_hash([a, b]) != ttsp.doc_set_hash([a, Doc("c", "two")])


class _CharTok:
    bos_token_id = 0

    def __call__(self, text, add_special_tokens=False):
        assert add_special_tokens is False
        return {"input_ids": [1 + (ord(c) % 15) for c in text]}


def _tiny_llama():
    transformers = pytest.importorskip("transformers")
    cfg = transformers.LlamaConfig(vocab_size=16, hidden_size=16, intermediate_size=32,
                                   num_hidden_layers=2, num_attention_heads=2,
                                   num_key_value_heads=2, max_position_embeddings=128)
    torch.manual_seed(0)
    try:
        return transformers.LlamaForCausalLM(cfg).eval()
    except ImportError as e:  # transformers 5.x needs torch>=2.6
        pytest.skip(f"transformers cannot build torch models here: {e!s:.60}")


def test_hf_scorer_matches_a_manual_full_context_nll_and_windows_long_docs():
    model, tok = _tiny_llama(), _CharTok()
    text = "technical note about kernels"
    ids = torch.tensor([[0] + tok(text)["input_ids"]])
    with torch.no_grad():
        logits = model(input_ids=ids)["logits"]
    want = _manual_nll(logits, ids, None)
    got = ttsp.hf_nll_fn(model, tok, max_len=128)(text)
    assert len(got) == len(text) and torch.allclose(torch.tensor(got, dtype=torch.double),
                                                    want, atol=1e-4)
    # windowed: 29 ids (bos + 28 chars) in windows of 10 -> each window scores len-1 tokens
    win = ttsp.hf_nll_fn(model, tok, max_len=10)(text)
    assert len(win) == (10 - 1) + (10 - 1) + (9 - 1)
    with pytest.raises(TtspError):
        ttsp.hf_nll_fn(model, tok, max_len=1)


# -------------------------------------------------------------------- gate

HELD = [Doc(f"h{i}", "tok " * 40) for i in range(20)]            # 20 docs x 40 tokens = 800


def _good(**over):
    base = _ppl(HELD, math.log(5.0))
    tuned = _ppl(HELD, math.log(2.0))
    rbase = _ppl([Doc(f"t{i}", "call " * 30) for i in range(5)], math.log(3.0))
    rtuned = _ppl([Doc(f"t{i}", "call " * 30) for i in range(5)], math.log(3.1))
    man = {"schema": ttsp.CORPUS_SCHEMA, "split_disjoint": True, "n_task_leak_dropped": 2,
           "n_task_ids_audited": 9, "train_tokens": 12_000_000, "token_count_method": "chars/4",
           "beta": 0.1, "replay_token_frac": 0.15,
           "heldout_doc_set_hash": ttsp.doc_set_hash(HELD)}
    kw = dict(base_replay=rbase, tuned_replay=rtuned, min_heldout_docs=16, min_heldout_tokens=500)
    man.update(over.pop("man", {}))
    kw.update(over.pop("kw", {}))
    return over.pop("base", base), over.pop("tuned", tuned), man, kw


def _failed(g):
    return {x["check"] for x in g["checks"] if not x["ok"]}


def test_gate_passes_only_when_every_check_holds():
    b, t, m, kw = _good()
    g = ttsp.ttsp_gate(b, t, m, **kw)
    assert g["verdict"] == "PASS" and _failed(g) == set()
    assert g["rel_ppl_reduction"] == pytest.approx(1 - 2 / 5)
    assert ttsp.check_gate_receipt(g) == (True, "ok")


@pytest.mark.parametrize("label,mut,expect", [
    ("no improvement", dict(tuned=_ppl(HELD, math.log(5.0))), "ppl_improved"),
    ("worse", dict(tuned=_ppl(HELD, math.log(6.0))), "ppl_improved"),
    ("below margin", dict(tuned=_ppl(HELD, math.log(4.9))), "ppl_improved"),
    ("different docs", dict(tuned=_ppl(HELD[:-1] + [Doc("h19", "other " * 40)], math.log(2.0))),
     "same_heldout_set"),
    ("subset scored", dict(tuned=_ppl(HELD[:18], math.log(2.0))), "same_heldout_set"),
    ("manifest mismatch", dict(man={"heldout_doc_set_hash": "0" * 64}), "heldout_matches_manifest"),
    ("tokenizer differs", dict(tuned=_ppl(HELD, math.log(2.0), method="other")),
     "tokenizer_comparable"),
    ("too few train tokens", dict(man={"train_tokens": 3_000_000}), "enough_document_tokens"),
    ("not disjoint", dict(man={"split_disjoint": False}), "split_disjoint"),
    ("task audit empty", dict(man={"n_task_ids_audited": 0}), "task_isolation_audited"),
    ("beta high", dict(man={"beta": 0.4}), "beta_in_range"),
    ("beta missing", dict(man={"beta": None}), "beta_in_range"),
    ("replay frac low", dict(man={"replay_token_frac": 0.02}), "replay_frac_in_range"),
    ("replay regressed", dict(kw={"tuned_replay": _ppl(
        [Doc(f"t{i}", "call " * 30) for i in range(5)], math.log(3.6))}), "replay_format_preserved"),
    ("replay set differs", dict(kw={"tuned_replay": _ppl(
        [Doc(f"u{i}", "call " * 30) for i in range(5)], math.log(3.0))}), "replay_heldout_same_set"),
    ("replay evidence missing", dict(kw={"base_replay": None, "tuned_replay": None}),
     "base_replay_receipt_valid"),
    ("small held-out set", dict(kw={"min_heldout_docs": 50}), "heldout_big_enough"),
])
def test_gate_fails_each_condition_independently(label, mut, expect):
    b, t, m, kw = _good(**mut)
    g = ttsp.ttsp_gate(b, t, m, **kw)
    assert g["verdict"] == "FAIL", label
    assert expect in _failed(g), (label, _failed(g))
    assert ttsp.check_gate_receipt(g)[0] is False


def test_failed_scoring_receipt_fails_the_gate():
    bad = ttsp.heldout_perplexity(HELD, lambda t: [float("nan")], model_id="m")
    b, t, m, kw = _good(base=bad)
    g = ttsp.ttsp_gate(b, t, m, **kw)
    assert g["verdict"] == "FAIL" and "base_receipt_valid" in _failed(g)
    g = ttsp.ttsp_gate(None, t, m, **kw)
    assert g["verdict"] == "FAIL"


def test_replay_guard_can_be_waived_explicitly_and_only_then():
    b, t, m, kw = _good(kw={"base_replay": None, "tuned_replay": None})
    assert ttsp.ttsp_gate(b, t, m, **kw)["verdict"] == "FAIL"
    kw["require_replay_guard"] = False
    g = ttsp.ttsp_gate(b, t, m, **kw)
    assert g["verdict"] == "PASS" and g["thresholds"]["require_replay_guard"] is False


def test_paper_minimum_is_the_default_train_token_floor():
    b, t, m, kw = _good(man={"train_tokens": 9_999_999})
    g = ttsp.ttsp_gate(b, t, m, **kw)
    assert ttsp.PAPER_MIN_TRAIN_TOKENS == 10_000_000 and "enough_document_tokens" in _failed(g)


def test_check_gate_receipt_rejects_tampering():
    b, t, m, kw = _good(tuned=_ppl(HELD, math.log(5.0)))
    g = ttsp.ttsp_gate(b, t, m, **kw)
    g["verdict"] = "PASS"                     # claims PASS but a check failed
    assert ttsp.check_gate_receipt(g)[0] is False
    for junk in (None, {}, {"schema": ttsp.GATE_SCHEMA}, {"schema": ttsp.GATE_SCHEMA,
                                                          "verdict": "PASS", "checks": []}):
        assert ttsp.check_gate_receipt(junk)[0] is False


def test_rank_checkpoints_orders_passing_gates_and_demands_one_heldout_set():
    b, _, m, kw = _good()
    gates = {f"ckpt-{p}": ttsp.ttsp_gate(b, _ppl(HELD, math.log(p)), m, **kw)
             for p in (2.5, 1.8, 4.9)}            # 4.9 is below the improvement margin -> FAIL
    assert [k for k, _ in ttsp.rank_checkpoints(gates)] == ["ckpt-1.8", "ckpt-2.5"]
    other = dict(gates["ckpt-1.8"], heldout_doc_set_hash="f" * 64)
    with pytest.raises(TtspError, match="one held-out set"):
        ttsp.rank_checkpoints({"a": gates["ckpt-2.5"], "b": other})
    with pytest.raises(TtspError):
        ttsp.rank_checkpoints({})


# ------------------------------------------------------- recipe integration

def _rl(**cfg):
    tasks = gr.fineenvs.load_tasks(
        "FineEnvs/SmolDataEnvs-harbor-train",
        Path(__file__).parent / "fixtures" / "fineenvs" / "SmolDataEnvs-harbor-test")
    task = next(t for t in tasks if t["split"] != "heldout")
    logits = torch.randn(6, 24)
    rollouts = [gr.PolicyRollout(harness="h", response=f"r{i}", logits=logits,
                                 train_logits=logits.clone(), labels=torch.randint(0, 24, (6,)))
                for i in range(2)]
    return gr.rl_step(task, rollouts, gr.RecipeConfig(opd_weight=0.0, **cfg))


def test_rl_step_refuses_without_a_passing_ttsp_gate_when_required():
    b, t, m, kw = _good()
    good = ttsp.ttsp_gate(b, t, m, **kw)
    bad = ttsp.ttsp_gate(b, _ppl(HELD, math.log(5.0)), m, **kw)

    r = _rl(require_ttsp_gate=True)                              # no receipt at all
    assert r["ok"] is False and "TTSP pre-RL gate" in r["error"] and "invariant_kernel" not in r
    r = _rl(require_ttsp_gate=True, ttsp_gate=bad)
    assert r["ok"] is False and "ppl_improved" in r["error"]
    r = _rl(require_ttsp_gate=True, ttsp_gate=good)
    assert r["ok"] is True and r["ttsp_gate"]["ok"] is True
    assert r["ttsp_gate"]["tuned_ppl"] == pytest.approx(2.0)


def test_rl_step_default_is_unchanged_and_a_failed_gate_is_only_recorded_when_not_required():
    r = _rl()
    assert r["ok"] is True and "ttsp_gate" not in r
    b, t, m, kw = _good()
    bad = ttsp.ttsp_gate(b, _ppl(HELD, math.log(5.0)), m, **kw)
    r = _rl(ttsp_gate=bad)
    assert r["ok"] is True and r["ttsp_gate"]["ok"] is False


# --------------------------------------------------------------------- CLI

def test_cli_build_then_gate_roundtrip(tmp_path, capsys):
    docs = tmp_path / "docs.jsonl"
    docs.write_text("".join(json.dumps(
        {"doc_id": f"n{i}", "text": f"note {i} " + "gamma " * 30,
         "parents": [f"src{i // 3}"]}) + "\n" for i in range(90)))
    tids = tmp_path / "tids.txt"
    tids.write_text("harbor-0001\nharbor-0002\n")
    out = tmp_path / "out"
    assert ttsp.main(["build", "--docs", str(docs), "--out", str(out), "--held-out-task-ids",
                      str(tids), "--heldout-frac", "0.3"]) == 0
    man = json.loads((out / "manifest.json").read_text())
    held = ttsp.docs_from_jsonl(out / "heldout.jsonl")
    assert man["n_heldout"] == len(held) > 0 and man["split_disjoint"] is True
    assert ttsp.doc_set_hash(held) == man["heldout_doc_set_hash"]

    base = _ppl(held, math.log(5.0))
    tuned = _ppl(held, math.log(2.0))
    for name, r in (("base", base), ("tuned", tuned)):
        (tmp_path / f"{name}.json").write_text(json.dumps(r))
    args = ["gate", "--base", str(tmp_path / "base.json"), "--tuned", str(tmp_path / "tuned.json"),
            "--manifest", str(out / "manifest.json"), "--no-replay-guard",
            "--out", str(tmp_path / "gate.json")]
    # the demo corpus is far below the paper's 10M-token floor and the held-out size floors
    assert ttsp.main(args) == 1
    g = json.loads((tmp_path / "gate.json").read_text())
    assert _failed(g) == {"enough_document_tokens", "heldout_big_enough"}
    # lowering exactly those floors flips it to PASS; every other check is real
    assert ttsp.main(args + ["--min-train-tokens", "100", "--min-heldout-docs", "5",
                             "--min-heldout-tokens", "100"]) == 0
    assert json.loads((tmp_path / "gate.json").read_text())["verdict"] == "PASS"


def test_cli_build_refuses_raw_documents(tmp_path, capsys):
    docs = tmp_path / "d.jsonl"
    docs.write_text(json.dumps({"doc_id": "a", "text": "x", "kind": "raw_document"}) + "\n")
    assert ttsp.main(["build", "--docs", str(docs), "--out", str(tmp_path / "o")]) == 2
    assert "raw environment text" in capsys.readouterr().err


def test_cli_check_gate_exits_zero_only_for_a_consistent_pass(tmp_path, capsys):
    b, t, m, kw = _good()
    good = ttsp.ttsp_gate(b, t, m, **kw)
    bad = ttsp.ttsp_gate(b, _ppl(HELD, math.log(5.0)), m, **kw)
    tampered = dict(bad, verdict="PASS")
    for name, g, rc in (("good", good, 0), ("bad", bad, 1), ("tampered", tampered, 1)):
        p = tmp_path / f"{name}.json"
        p.write_text(json.dumps(g))
        assert ttsp.main(["check-gate", str(p)]) == rc, name
    assert "held-out ppl 5.0000 -> 2.0000" in capsys.readouterr().out
    (tmp_path / "junk.json").write_text("not json")
    assert ttsp.main(["check-gate", str(tmp_path / "junk.json")]) == 1
    assert ttsp.main(["check-gate", str(tmp_path / "absent.json")]) == 1
