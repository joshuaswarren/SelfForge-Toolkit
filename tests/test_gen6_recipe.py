"""Tests for scripts/gen6_recipe.py: the Gen-6 Stage-1 SFT + Stage-2 RL recipe.

The recipe must (a) refuse the exact failure modes of Gen-5 run 5 -- a
0%-replay corpus, banned-op delegation in assistant code, an unseen
memorization signature, a mid-run canary regression -- and (b) wire the
merged Gen-6 pieces (NF-CoT supervised warmup, LaDi-RL N x M uncoupled
credit, CrossDLM drafter distillation) into receipt-carrying steps on
CPU tensors.
"""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
import gen6_recipe as g6  # noqa: E402
import nfcot  # noqa: E402


CLEAN = "```python\ndef forward(x):\n    return x * 2\n```"
BANNED = "```python\ndef forward(a, b):\n    return torch.matmul(a, b)\n```"


def _rows(n_clean=7, n_replay=3, banned=0):
    rows = ([{"messages": [{"role": "assistant", "content": CLEAN}],
              "replay": True}] * n_replay
            + [{"messages": [{"role": "assistant", "content": CLEAN}]}] * n_clean
            + [{"messages": [{"role": "assistant", "content": BANNED}]}] * banned)
    return rows


def _canaries(n=50, score=1.0):
    return {f"c{i}": score for i in range(n)}


def _cfg(**kw):
    base = {"corpus_receipt": {"ok": True}, "canary_receipt": {"ok": True}}
    base.update(kw)
    return g6.Gen6Config(**base)


def _latents(n=4, m=4, k=4, l_len=6, t=8, v=24, answers=None, seed=0):
    g = torch.Generator().manual_seed(seed)
    lats = []
    for n_i in range(n):
        texts = []
        for m_i in range(m):
            logits = torch.randn(t, v, generator=g)
            texts.append(g6.TextRollout(
                response=answers(n_i, m_i) if answers else "x",
                logp_new=torch.randn(l_len, generator=g),
                logp_old=torch.randn(l_len, generator=g),
                logits=logits,
                labels=torch.randint(0, v, (t,), generator=g),
                train_logits=logits.clone()))
        lats.append(g6.LatentRollout(
            logp_new=torch.randn(k, generator=g),
            logp_old=torch.randn(k, generator=g), texts=texts))
    return lats


TASK = {"task_id": "opt/demo", "verifier": {"kind": "harbor", "answer": "42"}}


# ---------------- Stage-1: corpus gate ----------------

def test_corpus_gate_passes_at_floor():
    rec = g6.corpus_gate(_rows())
    assert rec["ok"] and rec["replay_frac"] == pytest.approx(0.3)


def test_corpus_gate_refuses_zero_replay():
    rec = g6.corpus_gate(_rows(n_replay=0))
    assert not rec["ok"] and "replay" in rec["reason"]


def test_corpus_gate_refuses_just_below_floor():
    # 2 replay of 10 = 0.2 < 0.30
    rec = g6.corpus_gate(_rows(n_clean=8, n_replay=2))
    assert not rec["ok"]


def test_corpus_gate_refuses_banned_delegation():
    rec = g6.corpus_gate(_rows(banned=1))
    assert not rec["ok"] and rec["banned_rows"] == 1


def test_corpus_gate_refuses_empty():
    assert not g6.corpus_gate([])["ok"]


def test_corpus_gate_counts_nested_meta_replay_marker():
    rows = _rows(n_replay=0)
    rows[0] = {"messages": [{"role": "assistant", "content": CLEAN}],
               "meta": {"replay": True}}
    # still only 1 replay row of 10 -> under floor
    rec = g6.corpus_gate(rows, min_replay_frac=0.05)
    assert rec["ok"]


# ---------------- Stage-1: canary gate + early stop ----------------

def test_canary_gate_passes_equal_scores():
    c = _canaries()
    g = g6.canary_gate(dict(c), c)
    assert g["ok"] and g["n"] == 50


def test_canary_gate_refuses_regression():
    cand = _canaries()
    cand["c7"] = 0.0
    g = g6.canary_gate(cand, _canaries())
    assert not g["ok"] and g["regressed"] == ["c7"]


def test_canary_gate_refuses_missing_and_short():
    cand = _canaries()
    del cand["c3"]
    g = g6.canary_gate(cand, _canaries())
    assert not g["ok"] and "c3" in g["missing"]


def test_canary_gate_refuses_short_baseline():
    g = g6.canary_gate(_canaries(), _canaries(n=49))
    assert not g["ok"]


def test_early_stop_fires_on_acc_saturation():
    hist = [{"mean_token_accuracy": x} for x in (0.96, 0.97, 0.98)]
    dec = g6.early_stop_decision(hist, _cfg())
    assert dec["stop"] and any("accuracy" in r for r in dec["reasons"])
    assert dec["last_token_acc"] == 0.98


def test_early_stop_quiet_on_healthy_history():
    hist = [{"mean_token_accuracy": x} for x in (0.7, 0.8, 0.9)]
    dec = g6.early_stop_decision(hist, _cfg())
    assert not dec["stop"]


def test_early_stop_fires_on_mid_run_canary_regression():
    cand = _canaries()
    cand["c0"] = 0.0
    dec = g6.early_stop_decision([], _cfg(), canary_results=cand,
                               canary_baseline=_canaries())
    assert dec["stop"] and dec["canary"]["regressed"] == ["c0"]


def test_early_stop_without_canary_is_not_a_fail():
    dec = g6.early_stop_decision([], _cfg())
    assert dec["canary"] is None and not dec["stop"]


# ---------------- Stage-1: sft_step ----------------

def _flow_head():
    torch.manual_seed(0)
    return nfcot.MetaFlow(dim=8, cond_dim=6, blocks=2, hidden=16), \
        nfcot.NFHead(hidden_dim=10, dim=8)


def test_sft_step_refuses_without_corpus_receipt():
    flow, head = _flow_head()
    rec = g6.sft_step(flow, head, {"token_logp": torch.randn(2, 5)},
                      g6.Gen6Config())
    assert not rec["ok"] and "corpus" in rec["error"]


def test_sft_step_lm_only_leg():
    flow, head = _flow_head()
    cfg = _cfg()
    rec = g6.sft_step(flow, head, {"token_logp": torch.randn(2, 5)}, cfg)
    assert rec["ok"] and rec["legs"] == ["lm"]


def test_sft_step_nfcot_leg_matches_direct_loss():
    flow, head = _flow_head()
    torch.manual_seed(1)
    e, ctx, h = torch.randn(2, 4, 8), torch.randn(2, 4, 6), \
        torch.randn(2, 4, 10)
    lp = torch.randn(2, 5)
    cfg = _cfg(target_noise=0.0)  # no jitter draw -> exact comparison
    rec = g6.sft_step(flow, head,
                      {"e": e, "ctx": ctx, "h": h, "token_logp": lp}, cfg)
    direct = nfcot.supervised_loss(flow, head, e, ctx, h, lp,
                                   target_noise=0.0)
    assert rec["ok"] and rec["legs"] == ["nfcot", "lm"]
    assert rec["losses"]["total"] == pytest.approx(float(direct))


def test_sft_step_refuses_e_without_ctx_h():
    flow, head = _flow_head()
    rec = g6.sft_step(flow, head,
                      {"e": torch.randn(2, 4, 8),
                       "token_logp": torch.randn(2, 5)}, _cfg())
    assert not rec["ok"]


# ---------------- Stage-2: rl_step gates ----------------

def test_rl_step_refuses_heldout_task():
    held = dict(TASK, task_id="opt/held")
    cfg = _cfg(held_out_ids=frozenset({"opt/held"}))
    with pytest.raises(ValueError):
        g6.rl_step(held, _latents(), cfg)


def test_rl_step_refuses_heldout_split():
    held = dict(TASK, split="heldout")
    with pytest.raises(ValueError):
        g6.rl_step(held, _latents(), _cfg())


def test_rl_step_refuses_ragged_m():
    lats = _latents()
    lats[0].texts = lats[0].texts[:3]
    with pytest.raises(ValueError):
        g6.rl_step(TASK, lats, _cfg())


def test_rl_step_refuses_missing_corpus_receipt():
    cfg = g6.Gen6Config(canary_receipt={"ok": True})
    rec = g6.rl_step(TASK, _latents(), cfg)
    assert not rec["ok"] and "corpus" in rec["error"]


def test_rl_step_refuses_missing_canary_receipt():
    cfg = g6.Gen6Config(corpus_receipt={"ok": True})
    rec = g6.rl_step(TASK, _latents(), cfg)
    assert not rec["ok"] and "canary" in rec["error"]


def test_rl_step_refuses_failed_ttsp_gate():
    cfg = _cfg(require_ttsp_gate=True, ttsp_gate={"schema": "nope"})
    rec = g6.rl_step(TASK, _latents(), cfg)
    assert not rec["ok"] and "TTSP" in rec["error"]


def test_rl_step_passes_with_ttsp_gate():
    gate = {"schema": "ttsp-gate/1", "verdict": "PASS",
            "checks": [{"check": "heldout-ppl", "ok": True}]}
    cfg = _cfg(require_ttsp_gate=True, ttsp_gate=gate)
    rec = g6.rl_step(TASK, _latents(), cfg)
    assert rec["ok"]


def test_rl_step_fails_invariant_without_train_logits():
    lats = _latents()
    for lat in lats:
        for t in lat.texts:
            t.train_logits = None
    rec = g6.rl_step(TASK, lats, _cfg())
    assert not rec["ok"] and not rec["invariant_kernel"]["bitwise"]


def test_rl_step_fails_invariant_on_nan_trainer_logit():
    """A NaN gap used to fold to 0.0 under max(); the gate must fail the step."""
    lats = _latents()
    t = lats[0].texts[0]
    t.train_logits = t.train_logits.clone()
    t.train_logits[0, 0] = float("nan")
    rec = g6.rl_step(TASK, lats, _cfg())
    assert not rec["ok"] and not rec["invariant_kernel"]["bitwise"]
    assert "non-finite" in rec["error"]
    assert rec["invariant_kernel"]["rollout_probs_diff_max"] == float("inf")


# ---------------- Stage-2: LaDi-RL credit ----------------

def test_rl_step_advantages_match_direct_ladi():
    # latent 0 all-correct, 1/3 all-wrong, 2 mixed -> latent advantage nonzero,
    # text advantage nonzero only inside latent 2.
    answers = lambda n_i, m_i: "42" if (n_i == 0 or (n_i == 2 and m_i < 2)) else "no"  # noqa: E731
    rec = g6.rl_step(TASK, _latents(answers=answers), _cfg())
    r = torch.tensor(rec["rewards"], dtype=torch.float32)
    a_lat, a_txt, flat_lat, flat_txt = nfcot.ladi_advantages(r)
    assert rec["advantages"]["latent"] == pytest.approx(a_lat.tolist())
    assert not flat_lat.item()
    assert flat_txt[0].item() and not flat_txt[2].item()


def test_rl_step_joint_loss_matches_direct():
    answers = lambda n_i, m_i: "42" if m_i <= n_i else "no"  # noqa: E731
    lats = _latents(answers=answers)
    rec = g6.rl_step(TASK, lats, _cfg())
    r = torch.tensor(rec["rewards"], dtype=torch.float32)
    a_lat, a_txt, _, _ = nfcot.ladi_advantages(r)
    lat_loss = nfcot.ladi_latent_loss(
        torch.stack([lat.logp_new for lat in lats]),
        torch.stack([lat.logp_old for lat in lats]), a_lat)
    txt_loss = nfcot.ladi_text_loss(
        torch.stack([torch.stack([t.logp_new for t in lat.texts]) for lat in lats]),
        torch.stack([torch.stack([t.logp_old for t in lat.texts]) for lat in lats]),
        a_txt)
    total = nfcot.ladi_joint_loss(lat_loss, txt_loss)
    assert rec["ok"]
    assert rec["losses"]["total"] == pytest.approx(float(total))
    assert rec["loss"] is not None


def test_rl_step_flags_zero_variance_latent_group():
    rec = g6.rl_step(TASK, _latents(answers=lambda n, m: "42"), _cfg())
    assert rec["advantages"]["zero_variance_latent"]
    assert all(a == 0.0 for a in rec["advantages"]["latent"])


def test_rl_step_carries_repulsive_anneal_schedule():
    rec = g6.rl_step(TASK, _latents(), _cfg())
    sched = rec["rollout_guidance"]["anneal"]
    assert len(sched) == 4 and sched[0] > sched[-1]


# ---------------- CrossDLM drafter leg ----------------

class _ToyTeacher(torch.nn.Module):
    def __init__(self, v=24, d=8):
        super().__init__()
        self.emb = torch.nn.Embedding(v, d)
        self.proj = torch.nn.Linear(d, v)

    def get_input_embeddings(self):
        return self.emb

    def forward(self, inputs_embeds=None, input_ids=None):
        x = inputs_embeds if inputs_embeds is not None else self.emb(input_ids)
        return self.proj(x)


def test_drafter_step_runs_crossdlm_and_reports_stats():
    import crossdlm
    teacher = _ToyTeacher().eval()
    state = crossdlm.BlockState(
        prefix_ids=torch.randint(0, 24, (3,)),
        visible_tokens=torch.zeros(4, dtype=torch.long),
        visible_mask=torch.zeros(4, dtype=torch.bool))
    rec = g6.drafter_step([state], [torch.randn(4, 24)], teacher, _cfg(),
                          torch.Generator().manual_seed(0))
    assert rec["ok"] and rec["loss"] is not None
    assert {"mean_ess", "target_entropy", "n_masked"} <= set(rec["stats"])


def test_drafter_step_refuses_ragged_inputs():
    import crossdlm
    teacher = _ToyTeacher().eval()
    state = crossdlm.BlockState(
        prefix_ids=torch.randint(0, 24, (3,)),
        visible_tokens=torch.zeros(4, dtype=torch.long),
        visible_mask=torch.zeros(4, dtype=torch.bool))
    with pytest.raises(ValueError):
        g6.drafter_step([state], [torch.randn(4, 24), torch.randn(4, 24)],
                        teacher, _cfg())


# ---------------- CLI ----------------

def test_corpus_gate_cli(tmp_path):
    import json
    p = tmp_path / "c.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in _rows()))
    assert g6.main(["--corpus-gate", str(p)]) == 0


def test_corpus_gate_cli_refuses_bad_corpus(tmp_path):
    import json
    p = tmp_path / "c.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in _rows(n_replay=0)))
    assert g6.main(["--corpus-gate", str(p)]) == 44
