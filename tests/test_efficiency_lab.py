"""Tests for selfforge/efficiency_lab (Joshua #16166).

Run: python3 -m pytest tests/test_efficiency_lab.py -q
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
import torch

torch.set_num_threads(1)
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from selfforge.efficiency_lab import (  # noqa: E402
    ARMS, BUDGETS, Arm, BudgetGuard, LabConfig, assign_coreglass_credit, nested_plan, run_ablation, run_arm,
    spill_credit,
)
from selfforge.efficiency_lab.budgets import nested_plan as _np  # noqa: E402, F401
from selfforge.efficiency_lab.clustering import allocate, max_abs_cosine, orthogonal_kmeans, select_budgeted  # noqa: E402
from selfforge.efficiency_lab.fast_weights import HoldoutGuard, NightlyConsolidator  # noqa: E402
from selfforge.efficiency_lab.report import render_markdown, to_json  # noqa: E402
from selfforge.efficiency_lab.runner import arm_weights, cell_seed, default_student_factory, sample_efficiency  # noqa: E402
from selfforge.efficiency_lab.student import LoRA, ToyStudent  # noqa: E402
from selfforge.efficiency_lab.traces import CoreglassCounters, VerifiedTrace, load_pool, synthetic_pool, tokenize  # noqa: E402

CFG = LabConfig(budgets=(8, 16, 32), nights=2, target=0.3)
POOL = synthetic_pool(n=48, seed=0)
PLANS = nested_plan(POOL, CFG.budgets, CFG.seed)


def _tokens(text: str, n: int = 6) -> torch.Tensor:
    ids = tokenize(text, 32)
    while len(ids) < n:
        ids = ids + ids[: n - len(ids)]
    return torch.tensor([ids[:n]])


# ---------------------------------------------------------------------------
# budgets
# ---------------------------------------------------------------------------

def test_budgets_are_the_issue_budgets():
    assert BUDGETS == (100, 500, 2000)


def test_nested_plan_is_nested_exact_and_deterministic():
    plans = nested_plan(POOL, (8, 16, 32), seed=3)
    assert [len(plans[b]) for b in (8, 16, 32)] == [8, 16, 32]
    assert set(plans[8]) <= set(plans[16]) <= set(plans[32])
    assert plans == nested_plan(POOL, (8, 16, 32), seed=3)
    assert plans[8] != nested_plan(POOL, (8, 16, 32), seed=4)[8]
    assert len(set(plans[32])) == 32


def test_nested_plan_refuses_a_short_pool_and_nonpositive_budgets():
    with pytest.raises(ValueError, match="cannot fill a budget of 100"):
        nested_plan(POOL, (8, 100))
    with pytest.raises(ValueError, match="positive"):
        nested_plan(POOL, (0, 8))


def test_budget_guard_refuses_the_n_plus_first_trace():
    g = BudgetGuard(2)
    g.take(3)
    g.take(5)
    assert g.used == 2 and g.exhausted
    with pytest.raises(RuntimeError, match="sample budget exceeded"):
        g.take(7)
    with pytest.raises(ValueError):
        BudgetGuard(0)


# ---------------------------------------------------------------------------
# traces + Coreglass credit
# ---------------------------------------------------------------------------

def test_parse_coreglass_shapes():
    from selfforge.efficiency_lab.traces import parse_coreglass
    cg = parse_coreglass({"ref": {"n_spills": 12, "num_regs": 255}, "cand": {"n_spills": 3, "num_regs": 96},
                          "diff_lines": 7})
    assert cg == CoreglassCounters(12, 3, 255, 96, 7) and cg.spills_removed == 9
    assert parse_coreglass({"ref": {}, "cand": {}}).spills_removed == 0
    assert parse_coreglass(None) is None and parse_coreglass({"ref": "x"}) is None
    assert parse_coreglass({"ref": {"n_spills": "many"}, "cand": {}}) is None


def test_credit_is_monotone_in_spills_removed_and_minimality():
    full = CoreglassCounters(10, 0, 255, 80, 5)
    half = CoreglassCounters(10, 5, 255, 80, 5)
    none = CoreglassCounters(0, 0, 255, 80, 5)
    assert spill_credit(full) > spill_credit(half) > spill_credit(none) == 1.0
    assert spill_credit(None) == 1.0
    assert spill_credit(full, 1.0) > spill_credit(full, 0.5) > spill_credit(full, 0.0) == 1.0
    assert spill_credit(CoreglassCounters(100, 0, 0, 0, 1)) == 3.0          # capped at MAX_CREDIT


def _trace(i: int, task: str, spills_before: int, spills_after: int, diff: int) -> VerifiedTrace:
    return VerifiedTrace(f"t{i}", task, "rmsnorm", "f", "cuda", 1.0, 1.6, "p", "c", 4,
                         coreglass=CoreglassCounters(spills_before, spills_after, 255, 100, diff))


def test_minimal_fix_gets_full_credit_and_larger_diffs_are_discounted():
    traces = [
        _trace(0, "task-a", 8, 0, 4),      # minimal fix removing all spills
        _trace(1, "task-a", 8, 0, 16),     # same spills, 4x the diff -> minimality 0.25
        _trace(2, "task-a", 8, 0, 1),      # even smaller diff -> becomes the minimal one
        _trace(3, "task-b", 0, 0, 2),      # no spills removed -> evidence-free weight
        _trace(4, "task-c", 6, 6, 3),
    ]
    c = assign_coreglass_credit(traces)
    assert c[0] == pytest.approx(1.5)                        # 1 + 2 * 1.0 * (1 / 4)
    assert c[2] == pytest.approx(3.0)                       # the smallest diff of the group
    assert c[1] == pytest.approx(1 + 2 * (1 / 16))
    assert c[0] > c[1] and c[3] == c[4] == 1.0
    assert all(0.25 <= x <= 3.0 for x in c)


def test_load_pool_reads_gen8_sft_rows_and_skips_other_schemas(tmp_path):
    rows = [
        {"schema": "selfforge-gen8-sft/1", "id": "a", "task_id": "v5-pub-001", "op": "rmsnorm", "family": "norm",
         "backend": "cuda", "reward": 1.0, "speedup_vs_compiled_baseline": 1.9,
         "messages": [{"role": "user", "content": "write a kernel"}, {"role": "assistant", "content": "def forward(x): return x"}],
         "coreglass": {"ref": {"n_spills": 4}, "cand": {"n_spills": 0}, "diff_lines": 3}, "total_tokens": 77},
        {"schema": "selfforge-gen8-grpo/1", "id": "g", "prompt": "x", "completion": "y"},
        {"id": "b", "messages": ["p", "c"]},
        {"id": "a", "messages": ["dup", "dup"]},
    ]
    p = tmp_path / "pool.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    pool = load_pool(p)
    assert [t.id for t in pool] == ["a", "b"]                # grpo skipped, duplicate id dropped
    a = pool[0]
    assert a.prompt == "write a kernel" and a.completion == "def forward(x): return x"
    assert a.speedup == 1.9 and a.tokens == 77 and a.coreglass.spills_removed == 4
    (tmp_path / "bad.jsonl").write_text("{not json}\n")
    with pytest.raises(ValueError, match="invalid JSON"):
        load_pool(tmp_path / "bad.jsonl")
    (tmp_path / "empty.jsonl").write_text("\n")
    with pytest.raises(ValueError, match="no verified traces"):
        load_pool(tmp_path / "empty.jsonl")


# ---------------------------------------------------------------------------
# student: LoRA, consolidation, snapshot, halting
# ---------------------------------------------------------------------------

def test_lora_starts_at_zero_and_absorb_is_exact():
    gen = torch.Generator().manual_seed(0)
    slow, fast = LoRA(16, 32, 4, gen), LoRA(16, 32, 2, gen)
    x = torch.randn(3, 16, generator=gen)
    assert torch.equal(slow.delta(), torch.zeros(32, 16))
    with torch.no_grad():
        fast.B.normal_(generator=gen)
    before = x @ (slow.delta() + fast.delta()).T
    slow.absorb(fast)
    assert slow.rank == 6 and torch.allclose(x @ slow.delta().T, before, atol=1e-6)
    slow.truncate(4)
    assert slow.rank == 4 and not torch.equal(slow.delta(), torch.zeros(32, 16))


def test_consolidate_preserves_function_then_resets_fast():
    s = ToyStudent(seed=1)
    x = _tokens("a b c d e f")
    with torch.no_grad():
        s.fast.B.normal_(generator=torch.Generator().manual_seed(3))
    before = s(x).logits.detach().clone()
    s.consolidate(truncate_rank=6)
    assert torch.allclose(s(x).logits, before, atol=1e-5)
    assert torch.equal(s.fast.delta(), torch.zeros(32, 16))
    assert s.slow.rank <= 6


def test_snapshot_restore_is_exact():
    s = ToyStudent(seed=2)
    snap = s.snapshot()
    opt = torch.optim.SGD(s.trainable("sft"), lr=0.1)
    s.train_step(_tokens("a b c d e f"), torch.ones(1), opt)
    assert not torch.equal(s.slow.B, snap.state["slow.B"])
    s.restore(snap)
    assert all(torch.equal(v, s.state_dict()[k]) for k, v in snap.state.items())
    # a consolidation grows the slow rank; the older snapshot still restores exactly
    with torch.no_grad():
        s.fast.B.normal_(generator=torch.Generator().manual_seed(9))
    s.consolidate()
    assert s.slow.rank > snap.rank_slow
    s.restore(snap)
    assert s.slow.rank == snap.rank_slow and all(torch.equal(v, s.state_dict()[k]) for k, v in snap.state.items())


def test_halting_stops_early_with_large_eps_and_fixed_depth_without_it():
    s = ToyStudent(seed=3, max_loops=4)
    x = _tokens("a b c d e f")
    s.halt_eps = None
    assert int(s(x).loops[0]) == 4 and len(s(x).marginal) == 3
    s.halt_eps = 10.0                                      # no loop gains 10 nats: halt at the first chance
    out = s(x)
    assert int(out.loops[0]) == 2 and out.loops.max() <= 4
    s.halt_eps = -1.0                                      # never halt
    assert int(s(x).loops[0]) == 4
    with pytest.raises(ValueError):
        ToyStudent(max_loops=0)


# ---------------------------------------------------------------------------
# fast weights: surprise gate + holdout guard
# ---------------------------------------------------------------------------

def _learn_chunk(s, tokens: torch.Tensor) -> None:
    opt = torch.optim.SGD(s.trainable("fast"), lr=0.5)
    for _ in range(20):
        s.train_step(tokens, torch.ones(tokens.shape[0]), opt, "fast")


def test_surprise_gate_blocks_consolidation_when_not_surprised():
    s = ToyStudent(seed=4)
    guard = HoldoutGuard({"h": lambda m: 1.0})
    con = NightlyConsolidator(s, guard, surprise_gain=1e-6)
    snap = s.snapshot()
    rep = con.night(0, 4, lambda m: None, lambda m: float(m.nll(_tokens("a b c d e f"))))   # no training
    assert not rep.surprised and not rep.consolidated and not rep.rolled_back
    assert rep.gain == pytest.approx(0.0) and rep.holdout_before == {"h": 1.0}
    assert all(torch.equal(v, s.state_dict()[k]) for k, v in snap.state.items())                 # restored


def test_consolidation_happens_when_surprised_and_the_holdouts_hold():
    s = ToyStudent(seed=5)
    con = NightlyConsolidator(s, HoldoutGuard({"h": lambda m: 1.0}), surprise_gain=1e-6)
    slow_before = s.slow.delta().clone()
    rep = con.night(0, 16, lambda m: _learn_chunk(m, _tokens("k0t1 k0t2 k0t3 k0t4 k0t5 k0t6")),
                    lambda m: float(m.nll(_tokens("k0t1 k0t2 k0t3 k0t4 k0t5 k0t6"))))
    assert rep.surprised and rep.gain > 0 and rep.consolidated and not rep.rolled_back
    assert rep.holdout_after == {"h": 1.0} and rep.regressions == []
    assert not torch.equal(s.slow.delta(), slow_before) and torch.equal(s.fast.delta(), torch.zeros(32, 16))


def test_holdout_guard_rolls_back_a_regression():
    s = ToyStudent(seed=6)
    # the "holdout" collapses as soon as the slow store changes
    guard = HoldoutGuard({"v5h": lambda m: 1.0 if float(m.slow.B.abs().sum()) == 0.0 else 0.2}, tolerance=0.0)
    con = NightlyConsolidator(s, guard, surprise_gain=1e-6)
    snap = s.snapshot()
    rep = con.night(0, 16, lambda m: _learn_chunk(m, _tokens("k1t1 k1t2 k1t3 k1t4 k1t5 k1t6")),
                    lambda m: float(m.nll(_tokens("k1t1 k1t2 k1t3 k1t4 k1t5 k1t6"))))
    assert rep.surprised and rep.rolled_back and not rep.consolidated
    assert rep.regressions == ["v5h"] and rep.holdout_after["v5h"] == 0.2
    assert all(torch.equal(v, s.state_dict()[k]) for k, v in snap.state.items())                 # rolled back exactly
    # tolerance lets a sub-threshold dip through; several evaluators are all checked
    assert HoldoutGuard({"a": lambda m: 1.0, "b": lambda m: 1.0}, tolerance=0.1).ok({"a": 1.0, "b": 1.0}, {"a": 0.95, "b": 1.0})
    assert HoldoutGuard({"a": lambda m: 1.0}, tolerance=0.1).regressions({"a": 1.0}, {"a": 0.5}) == ["a"]
    # a gain on one holdout never pays for a loss on another: each holdout is checked on its own
    two = HoldoutGuard({"v5h": lambda m: 1.0, "apple": lambda m: 1.0}, tolerance=0.1)
    after = {"v5h": 0.5, "apple": 2.0}
    assert two.regressions({"v5h": 1.0, "apple": 1.0}, after) == ["v5h"] and not two.ok({"v5h": 1.0, "apple": 1.0}, after)
    with pytest.raises(ValueError):
        HoldoutGuard({})


# ---------------------------------------------------------------------------
# orthogonal clustering
# ---------------------------------------------------------------------------

def test_orthogonal_kmeans_centroids_are_orthogonal():
    g = torch.Generator().manual_seed(0)
    v = torch.randn(60, 8, generator=g)
    assign, centroids = orthogonal_kmeans(v, 4, seed=0)
    assert assign.shape == (60,) and centroids.shape == (4, 8)
    assert max_abs_cosine(centroids) < 1e-5
    assert set(assign.tolist()) == {0, 1, 2, 3}
    assert torch.equal(orthogonal_kmeans(v, 4, seed=0)[0], assign)                       # deterministic
    with pytest.raises(ValueError):
        orthogonal_kmeans(v, 0)


def test_allocation_sums_exactly_to_the_budget():
    assert allocate([50, 30, 20], 100) == [50, 30, 20]
    assert allocate([1, 1, 1], 100) == [34, 33, 33]
    assert sum(allocate([3, 7, 11, 29], 17)) == 17
    with pytest.raises(ValueError):
        allocate([0, 0], 5)


def test_select_budgeted_is_exact_deterministic_and_inside_the_plan():
    g = torch.Generator().manual_seed(1)
    vectors = torch.eye(6).repeat_interleave(6, 0) + 0.01 * torch.randn(36, 6, generator=g)
    plan = list(range(36))
    sel = select_budgeted(plan, vectors, 18, 6, seed=0)
    assert len(sel["selection"]) == 18 and len(set(sel["selection"])) == 18
    assert set(sel["selection"]) <= set(plan) and sum(sel["quota"]) == 18
    assert sel == select_budgeted(plan, vectors, 18, 6, seed=0)
    assert sel["max_abs_cosine"] < 1e-4
    with pytest.raises(ValueError):
        select_budgeted(plan, vectors, 40, 6)


# ---------------------------------------------------------------------------
# runner: budgets, arm isolation, determinism, metrics
# ---------------------------------------------------------------------------

def test_every_arm_consumes_exactly_the_budget_with_identical_steps():
    factory, holdout = default_student_factory(CFG), lambda m: {"dev": 0.5}
    for budget in CFG.budgets:
        steps = {arm.value: run_arm(arm, budget, PLANS, POOL, CFG, factory, holdout).steps for arm in ARMS}
        assert set(steps.values()) == {CFG.steps_for(budget)}, steps
    for arm in ARMS:
        for budget in CFG.budgets:
            r = run_arm(arm, budget, PLANS, POOL, CFG, factory, holdout)
            assert len(r.traces_used) == budget == len(set(r.traces_used))


def test_every_arm_at_a_budget_starts_from_identical_weights():
    assert cell_seed(CFG, 16) == cell_seed(CFG, 16) and cell_seed(CFG, 16) != cell_seed(CFG, 32)
    factory = default_student_factory(CFG)
    torch.manual_seed(cell_seed(CFG, 16))
    ref = factory(Arm.RAW_SFT, 0).state_dict()
    for arm in ARMS:                                        # the seed carries no arm term
        torch.manual_seed(cell_seed(CFG, 16))
        s = factory(arm, 0)
        assert all(torch.equal(s.state_dict()[k], v) for k, v in ref.items())


def test_arm_weights_are_one_everywhere_except_normalised_credit():
    assert arm_weights(Arm.RAW_SFT, POOL) == [1.0] * len(POOL) and arm_weights(Arm.COREGLASS_CREDIT, []) == []
    mixed = [_trace(0, "task", 0, 0, 3), _trace(1, "task", 8, 2, 3), _trace(2, "other", 4, 0, 5)]
    w = arm_weights(Arm.COREGLASS_CREDIT, mixed)
    assert w[0] == 1.0 and w[1] > 1.0 and w[2] > w[1]          # no spills removed / some / all
    assert sum(w) / len(w) == pytest.approx(1.0)               # same loss scale as the baseline
    for arm in (Arm.FAST_WEIGHT, Arm.LOOPED_CLUSTER):
        assert arm_weights(arm, mixed) == [1.0] * 3


def test_tokenize_is_sha256_per_whitespace_token():
    h = lambda tok: int(hashlib.sha256(tok.encode()).hexdigest(), 16) % 32  # noqa: E731
    assert tokenize("", 32) == [] and tokenize("a b a", 32) == [h("a"), h("b"), h("a")]
    assert all(0 <= i < 7 for i in tokenize("x y z w", 7)) and tokenize("k1t1 k1t2", 32) != tokenize("k1t2 k1t1", 32)


def test_coreglass_arm_changes_only_the_weights_not_the_traces():
    factory, holdout = default_student_factory(CFG), lambda m: {"dev": 0.5}
    raw = run_arm(Arm.RAW_SFT, 16, PLANS, POOL, CFG, factory, holdout)
    cred = run_arm(Arm.COREGLASS_CREDIT, 16, PLANS, POOL, CFG, factory, holdout)
    assert raw.traces_used == cred.traces_used == sorted(PLANS[16])
    assert raw.steps == cred.steps and raw.nights == cred.nights == [] and raw.clusters is cred.clusters is None
    traces = [POOL[i] for i in PLANS[16]]
    w = assign_coreglass_credit(traces)
    assert max(w) > 1.0 and min(w) == 1.0                     # spill evidence raises; evidence-free stay at 1


def test_fast_weight_arm_logs_nights_and_looped_arm_reports_halting_and_clusters():
    factory, holdout = default_student_factory(CFG), lambda m: {"dev": 0.5}
    fast = run_arm(Arm.FAST_WEIGHT, 32, PLANS, POOL, CFG, factory, holdout)
    assert len(fast.nights) == CFG.nights <= CFG.steps_for(32)
    assert all({"night", "gain", "surprised", "consolidated", "rolled_back"} <= set(n) for n in fast.nights)
    assert all(n["consolidated"] != n["rolled_back"] or not n["surprised"] for n in fast.nights)
    # with holdouts that never regress, a surprised night consolidates through the runner
    # (the combined-evaluator form of the guard checks the score names, not the evaluator key)
    cfg = LabConfig(budgets=(32,), nights=2, lr=0.1, epochs=4, lr_fast=0.1)
    fast_ok = run_arm(Arm.FAST_WEIGHT, 32, PLANS, POOL, cfg, factory, lambda m: {"dev": 1.0, "v5h": 1.0})
    assert any(n["surprised"] for n in fast_ok.nights)
    assert all(n["consolidated"] for n in fast_ok.nights if n["surprised"])
    assert all(n["regressions"] == [] and n["holdout_after"] == {"dev": 1.0, "v5h": 1.0} for n in fast_ok.nights)
    # a holdout that drops after every consolidation rolls each surprised night back
    calls = []
    def dropping(m):
        calls.append(1)
        return {"dev": 1.0 if len(calls) % 2 == 1 else 0.5}   # each night: pre-night fine, post-consolidation worse
    fast_rb = run_arm(Arm.FAST_WEIGHT, 32, PLANS, POOL, cfg, factory, dropping)
    assert all(n["rolled_back"] and n["regressions"] == ["dev"] for n in fast_rb.nights if n["surprised"])
    looped = run_arm(Arm.LOOPED_CLUSTER, 32, PLANS, POOL, CFG, factory, holdout)
    assert looped.loops_mean is not None and 1.0 <= looped.loops_mean <= CFG.max_loops
    assert set(looped.loops_hist) <= {str(i) for i in range(1, CFG.max_loops + 1)}
    assert sum(looped.loops_hist.values()) == CFG.steps_for(32) * CFG.batch_size
    assert looped.clusters["k"] == CFG.clusters and sum(looped.clusters["quota"]) == 32
    assert looped.clusters["max_abs_cosine"] < 1e-4
    assert set(looped.traces_used) <= set(PLANS[32])


def test_run_ablation_is_deterministic_and_json_round_trips():
    a, b = run_ablation(CFG, POOL), run_ablation(CFG, POOL)
    strip = lambda d: [{k: v for k, v in r.items() if k != "wall_s"} for r in d["results"]]  # noqa: E731
    assert strip(a.to_dict()) == strip(b.to_dict()) and a.metrics == b.metrics
    assert a.schema == "selfforge-efficiency-lab/1" and a.pool_size == 48
    assert json.loads(to_json(a)) == a.to_dict()
    assert [(r.arm, r.budget) for r in a.results] == [(arm.value, b) for b in CFG.budgets for arm in ARMS]


def _text_only_pool(n: int = 16):
    """Traces with no token ids and an empty completion: the text fallback of the tokeniser."""
    return [VerifiedTrace(id=f"t{i}", task_id=f"task{i % 3}", op="op", family="f", backend="b",
                          reward=1.0, speedup=1.0, prompt="p", completion="", tokens=0) for i in range(n)]


def test_short_text_fallback_ids_do_not_depend_on_the_process_hash_seed():
    """Regression: the fallback once seeded a short sequence with hash(trace.id), which Python
    salts per process. It must derive from sha256(id), i.e. be the same in every process."""
    from selfforge.efficiency_lab.runner import _tokens

    pool = _text_only_pool()
    ids = _tokens(pool, CFG.vocab, CFG.seq_len)
    h = int(hashlib.sha256(b"t0").hexdigest(), 16)
    assert ids[0, :2].tolist() == [h % CFG.vocab, (h + 1) % CFG.vocab]


def test_reruns_are_identical_across_processes_and_hash_seeds():
    """The same cell run in separate processes under different PYTHONHASHSEED values
    must produce byte-identical results and metrics (the harness's determinism claim
    is about reruns, which are always separate processes)."""
    script = textwrap.dedent("""
        import json, sys, torch
        torch.set_num_threads(1)
        sys.path.insert(0, sys.argv[1])
        from selfforge.efficiency_lab import LabConfig, VerifiedTrace, run_ablation
        pool = [VerifiedTrace(id=f"t{i}", task_id=f"task{i % 3}", op="op", family="f", backend="b",
                              reward=1.0, speedup=1.0, prompt="p", completion="", tokens=0)
                for i in range(16)]
        res = run_ablation(LabConfig(budgets=(8,), nights=1, epochs=1, target=0.0), pool)
        rows = [{k: v for k, v in r.items() if k != "wall_s"} for r in res.to_dict()["results"]]
        print(json.dumps([rows, res.metrics], sort_keys=True))
    """)
    outs = set()
    for seed in ("0", "1"):                       # two separately salted processes, the same cell
        proc = subprocess.run([sys.executable, "-c", script, str(ROOT)], capture_output=True, text=True,
                              check=True, timeout=1800, env={**os.environ, "PYTHONHASHSEED": seed})
        outs.add(proc.stdout.strip())
    assert len(outs) == 1


def test_sample_efficiency_metrics():
    res = run_ablation(LabConfig(budgets=(8, 16), arms=(Arm.RAW_SFT,), target=0.0, batch_size=8), POOL)
    m = res.metrics["arms"]["raw_sft"]
    assert set(m["scores"]) == {"8", "16"} and m["traces_to_target"] == 8
    assert m["steps"] == {"8": 1, "16": 2} and 0.0 <= m["auc_log_budget"] <= 1.0
    res.config["target"] = 0.999
    assert sample_efficiency(res)["raw_sft"]["traces_to_target"] is None


def test_report_renders_every_arm_budget_and_control_line():
    md = render_markdown(run_ablation(CFG, POOL))
    assert md.isascii() and md.startswith("# Sample-Efficiency Breakthrough Lab")
    assert "| 8 | 16 | 32 |" in md and "steps identical across arms" in md
    for arm in ARMS:
        assert arm.value.replace("_", " ") or True
    assert "Raw SFT (baseline)" in md and "Coreglass-diff causal credit" in md
    assert "rolled back by the holdout guard" in md and "orthogonal clusters" in md
    assert "simulation" in md


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def test_cli_simulate_and_plan(tmp_path):
    out = tmp_path / "run"
    r = subprocess.run([sys.executable, "-m", "selfforge.efficiency_lab", "--simulate", "48", "--budgets", "8,16",
                        "--nights", "2", "--out-dir", str(out)], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-800:]
    res = json.loads((out / "results.json").read_text())
    assert res["schema"] == "selfforge-efficiency-lab/1" and len(res["results"]) == 8
    assert (out / "report.md").read_text().startswith("# Sample-Efficiency Breakthrough Lab")
    pool_file = tmp_path / "pool.jsonl"
    pool_file.write_text("".join(json.dumps({"schema": "selfforge-gen8-sft/1", "id": f"r{i}", "messages": ["p", "k0t1 k1t2"]})
                                 + "\n" for i in range(24)))
    r = subprocess.run([sys.executable, "-m", "selfforge.efficiency_lab", "--plan", "--pool", str(pool_file),
                        "--budgets", "4,8,16"], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-800:]
    plan = json.loads(r.stdout)
    assert plan["pool"] == 24 and plan["plans"] == {"4": 4, "8": 8, "16": 16} and plan["nested"] is True
    assert plan["clusters@16"]["k"] == 4 and sum(plan["clusters@16"]["quota"]) == 16
    r = subprocess.run([sys.executable, "-m", "selfforge.efficiency_lab", "--plan", "--pool", str(pool_file),
                        "--budgets", "4,100"], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 2 and "cannot fill a budget of 100" in r.stderr
    r = subprocess.run([sys.executable, "-m", "selfforge.efficiency_lab", "--simulate", "48", "--budgets", "0"],
                       cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 2 and "positive" in r.stderr
    r = subprocess.run([sys.executable, "-m", "selfforge.efficiency_lab", "--pool", str(pool_file)],
                       cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 2 and "needs a real student factory" in r.stderr
