"""Tests for scripts/gen6_rl_dryrun.py: the Gen-6 Stage-2 RL smoke.

The dry-run must drive the full Stage-2 chain -- staged rl_prompts records ->
LaDi-RL rollout groups -> rl_step behind gate receipts -> invariant-kernel
prefill==decode parity -> ArtRL zero-variance routing -> launch guard -- on
CPU tensors with no GPU and no live graders. These tests pin the loader
schema gates, the stub grader contract, the parity engine's bitwise
determinism, and the end-to-end verdict.
"""
import json
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
import gen6_rl_dryrun as dr


def _rec(task_id, family="multiharness", split="train", zv=False,
         verifier=None):
    return {
        "schema": "gen5-task/1",
        "task_id": task_id,
        "family": family,
        "split": split,
        "difficulty": "medium",
        "validated": True,
        "source": "fixture",
        "prompt": [{"role": "user", "content": f"task {task_id}"}],
        "verifier": verifier or {"kind": "harbor",
                                 "reward_kinds": ["test_execution"]},
        "rollouts": {"n": 4, "zero_variance": zv},
    }


def _write_prompts(tmp_path, recs):
    p = tmp_path / "rl_prompts.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in recs) + "\n")
    return p


# ---------------- record loading ----------------

def test_loads_staged_prompt_records(tmp_path):
    p = _write_prompts(tmp_path, [_rec(f"t/{i}") for i in range(5)])
    tasks, dropped = dr.load_prompts(p, None)
    assert len(tasks) == 5
    assert all(t["verifier"]["kind"] == "harbor" for t in tasks)
    assert dropped == {"malformed": 0, "heldout": 0, "no_verifier": 0}


def test_loader_gates_malformed_heldout_and_non_harbor(tmp_path):
    recs = [_rec("ok/1"),
            _rec("held/1", split="heldout"),
            _rec("bad/1", verifier={"kind": "regex"}),
            {"task_id": "incomplete/1"},
            ]
    p = _write_prompts(tmp_path, recs)
    tasks, dropped = dr.load_prompts(p, None)
    assert [t["task_id"] for t in tasks] == ["ok/1"]
    assert dropped == {"malformed": 1, "heldout": 1, "no_verifier": 1}


def test_limit_samples_per_family_and_folds_zero_variance(tmp_path):
    recs = ([_rec(f"mh/{i}", "multiharness") for i in range(10)]
            + [_rec(f"eq/{i}", "equivalence_tests") for i in range(10)]
            + [_rec(f"pr/{i}", "pr_runtime") for i in range(10)]
            + [_rec(f"zv/{i}", "multiharness", zv=True)
               for i in range(10)])
    p = _write_prompts(tmp_path, recs)
    tasks, _ = dr.load_prompts(p, 24)
    fams = {t["family"] for t in tasks}
    assert fams == {"multiharness", "equivalence_tests", "pr_runtime"}
    # the 8-cap zv fold guarantees flat groups for the ArtRL leg
    assert sum(1 for t in tasks if t["rollouts"]["zero_variance"]) == 8
    assert len(tasks) == 24


def test_head_slice_would_miss_late_families(tmp_path):
    # task_id ordering puts pr_runtime last; a naive head slice never sees it
    recs = ([_rec(f"mh/{i:03d}", "multiharness") for i in range(50)]
            + [_rec(f"pr/{i:03d}", "pr_runtime") for i in range(5)])
    p = _write_prompts(tmp_path, recs)
    tasks, _ = dr.load_prompts(p, 20)
    assert "pr_runtime" in {t["family"] for t in tasks}


# ---------------- stub grader ----------------

def test_stub_verify_is_deterministic_and_bounded():
    t = _rec("t/1")
    r1 = dr.stub_verify(t, "resp")
    assert dr.stub_verify(t, "resp") == r1
    assert 0.0 <= r1 <= 1.0
    assert dr.stub_verify(t, "resp") != dr.stub_verify(t, "other")


# ---------------- rollout group ----------------

def test_latent_group_shapes_and_bitwise_audit():
    gen = torch.Generator().manual_seed(0)
    group = dr.make_latent_group(_rec("t/1"), gen)
    assert len(group) == dr.N_LAT
    assert all(len(l.texts) == dr.M_TXT for l in group)
    tr = group[0].texts[0]
    assert tr.logits.shape == (dr.T_SEQ, dr.V_VOC)
    assert tr.logp_new.shape == (dr.L_TOK,)
    assert torch.equal(tr.logits, tr.train_logits)


def test_latent_group_non_bitwise_variant_differs():
    gen = torch.Generator().manual_seed(0)
    group = dr.make_latent_group(_rec("t/1"), gen, bitwise=False)
    tr = group[0].texts[0]
    assert not torch.equal(tr.logits, tr.train_logits)


# ---------------- parity engine ----------------

def test_toy_engine_prefill_decode_bitwise():
    import invariant_parity as ip
    eng = dr.toy_engine()
    rec = ip.verify_prefill_decode(eng, [1, 2, 3, 4], [5, 6, 7, 8])
    assert rec["bitwise"] is True


def test_toy_engine_batch_invariance_bitwise():
    import invariant_parity as ip
    eng = dr.toy_engine()
    rec = ip.verify_batch_invariance(
        eng, [([1, 2, 3, 4], [5, 6, 7, 8]), ([9], [10, 11])])
    assert rec["bitwise"] is True


def test_parity_engine_catches_real_drift():
    import invariant_parity as ip
    eng = dr.toy_engine()
    # a decode path that perturbs its logits must fail the bitwise compare
    bad = ip.StepEngine(
        eng._prefill,
        lambda tok, st: (eng._decode(tok, st)[0] + 1e-5,
                         eng._decode(tok, st)[1]))
    rec = ip.verify_prefill_decode(bad, [1, 2, 3, 4], [5, 6, 7, 8])
    assert rec["bitwise"] is False


# ---------------- end-to-end ----------------

def test_main_passes_on_valid_staged_corpus(tmp_path):
    recs = ([_rec(f"mh/{i}", "multiharness") for i in range(4)]
            + [_rec(f"eq/{i}", "equivalence_tests") for i in range(4)]
            + [_rec(f"zv/{i}", "multiharness", zv=True)
               for i in range(8)])
    p = _write_prompts(tmp_path, recs)
    assert dr.main(["--prompts", str(p)]) == 0


def test_main_fails_on_empty_prompts(tmp_path):
    p = tmp_path / "rl_prompts.jsonl"
    p.write_text("")
    assert dr.main(["--prompts", str(p)]) == 1


def test_main_fails_when_every_record_is_gated(tmp_path):
    recs = [_rec("h/1", split="heldout"), _rec("b/1",
            verifier={"kind": "regex"})]
    p = _write_prompts(tmp_path, recs)
    assert dr.main(["--prompts", str(p)]) == 1


def test_main_rejects_non_pass_corpus_receipt(tmp_path):
    p = _write_prompts(tmp_path, [_rec("t/1")])
    rep = tmp_path / "report.json"
    rep.write_text(json.dumps({"ok": False, "guard": {"ok": False}}))
    assert dr.main(["--prompts", str(p), "--corpus-report", str(rep)]) == 1


def test_main_accepts_real_corpus_report(tmp_path):
    p = _write_prompts(tmp_path, [_rec("t/1"), _rec("t/2")])
    rep = tmp_path / "report.json"
    rep.write_text(json.dumps(
        {"ok": True,
         "guard": {"ok": True, "replay_frac": 0.45, "banned_frac": 0.0}}))
    assert dr.main(["--prompts", str(p), "--corpus-report", str(rep)]) == 0
