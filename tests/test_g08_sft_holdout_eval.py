"""Tests for scripts/g08_sft_holdout_eval.py — corpora, students, pools, receipt.

Run: python3 -m pytest tests/test_g08_sft_holdout_eval.py -q
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import g08_sft_holdout_eval as ev  # noqa: E402


# --- fixtures ---------------------------------------------------------------

def make_row(trajectory_id: str, diff: str, parity_ok: bool, *, max_abs_err: float = 0.0,
             verdict: str = "keep", dead_end: str | None = None,
             before: float = 1.0, after: float = 0.9, rounds: int = 3) -> dict:
    return {
        "schema": "selfforge-rd-trajectory/1",
        "trajectory_id": trajectory_id,
        "loop": "rsi3",
        "hardware_id": "test-host-1",
        "commit_sha": "a" * 40,
        "hypothesis": {"text": "test hypothesis", "fingerprint": "0123456789abcdef"},
        "coreglass_profile": {"report_sha256": "ab" * 32,
                              "counters": {"gpu_total_memory_gib": 15.5}},
        "patch": {"diff": diff, "sha256": "cd" * 32},
        "bit_parity": {"ok": parity_ok, "base_digest": None, "patch_digest": None,
                       "max_abs_err": max_abs_err},
        "matched_abba": {"before_median": before, "after_median": after,
                         "higher_is_better": False, "rounds": rounds, "unit": "ms"},
        "decision": {"verdict": verdict, "min_speedup": 1.02, "dead_end": dead_end},
    }


BASE = "def forward(x):\n    return x * 2.0\n"
DIFF_SIMPLE = "--- a/k.py\n+++ b/k.py\n@@ -1 +1,2 @@\n-x = 1\n+y = 2\n"
DIFF_AXIS = ("--- a/k.py\n+++ b/k.py\n@@ -1 +1,2 @@\n-a = 1\n+torch.sum(x, dim=1)\n")
DIFF_MASK = ("--- a/k.py\n+++ b/k.py\n@@ -1 +1,2 @@\n-x = 1\n"
             "+load(ptr + offs, mask=m, other=0.0)\n")
DIFF_BARE = "--- a/k.py\n+++ b/k.py\n@@ -1 +1,2 @@\n-x = 1\n+load(ptr + offs)\n"


def bench_like_task(task_id: str, bench_impl: str):
    """Minimal stand-in exposing what build_pool and the receipts need."""
    class T:
        pass

    t = T()
    t.task_id = task_id
    t.family = "probe_family"
    t.tolerance = 1e-5
    t.bench_impl = bench_impl
    return t


# --- diff parsing -----------------------------------------------------------

def test_diff_sides_parses_content_lines_that_start_with_markers():
    diff = (
        "--- a/k.py\n+++ b/k.py\n"
        "@@ -1 +1,2 @@\n"
        "-g = q.reshape(q.shape[0], -1, 64)\n"
        "+import torch\n"
        "+-g = q.reshape(q.shape[0], -1, 64)\n"
    )
    add, rem = ev.diff_sides(diff)
    assert rem == ["g = q.reshape(q.shape[0], -1, 64)"]
    assert add == ["import torch", "-g = q.reshape(q.shape[0], -1, 64)"]


def test_diff_sides_refuses_lines_outside_hunk_accounting():
    with pytest.raises(ValueError):
        ev.diff_sides("not a diff at all")


# --- corpora rendering ------------------------------------------------------

def test_render_row_arms_carry_the_same_source_and_differ_only_in_supervision():
    diff = "--- a/k.py\n+++ b/k.py\n@@ -1 +1,25 @@\n-old = 1\n+new = 2\n+mask = offs < n\n"
    row = make_row("rsi3:t1", diff, parity_ok=True, verdict="keep")
    traj = ev.render_row(row, "trajectory")
    static = ev.render_row(row, "static_pair")
    assert traj["source_row"] == static["source_row"] == "rsi3:t1"
    assert traj["schema"] == static["schema"] == ev.SCHEMA_CORPUS
    # static pair: bare code pair, no measurements anywhere
    assert static["messages"][0]["content"] == "old = 1"
    assert static["messages"][1]["content"] == "new = 2\nmask = offs < n"
    assert "parity" not in json.dumps(static)
    # trajectory: the measured verdict rides with the patch
    assert "bit_parity ok=True" in traj["messages"][1]["content"]
    assert "decision=keep" in traj["messages"][1]["content"]


def test_render_corpus_is_deterministic(tmp_path):
    rows = [make_row("rsi3:t1", DIFF_SIMPLE, True),
            make_row("rsi3:t2", DIFF_SIMPLE, False, verdict="revert", dead_end="no_gain",
                     after=1.1)]
    a = ev.render_corpus(rows, "static_pair")
    b = ev.render_corpus(rows, "static_pair")
    assert a == b
    assert a.decode().count(ev.SCHEMA_CORPUS) == 2


# --- feature extractor ------------------------------------------------------

def test_delta_features_flags_structural_edits():
    add = ["    out = torch.cat(blocks, dim=1)"]
    rem = ["    out = torch.cat(blocks, dim=0)"]
    f = ev.delta_features(add, rem)
    assert f["axisish_d"] == 0  # 'dim' present on both sides, net zero
    assert f["axisish_add"] == 1 and f["axisish_rem"] == 1
    assert f["cmp_d"] == 0

    add2 = ["    if i < n:"]
    rem2 = ["    if i <= n:"]
    f2 = ev.delta_features(add2, rem2)
    assert f2["cmp_d"] == 0
    assert f2["cmp_add"] == 1 and f2["cmp_rem"] == 1


def test_delta_features_hash_buckets_are_stable():
    f1 = ev.delta_features(["alpha_beta = 1.5"], [])
    f2 = ev.delta_features(["alpha_beta = 1.5"], [])
    assert f1 == f2
    shared = [k for k in f1 if k.startswith("A")]
    assert shared, "added tokens must land in hashed buckets"


def test_bag_delta_exposes_the_edit():
    add, rem = ev.bag_delta("y = a * scale", "y = a * 1.0")
    joined_add = " ".join(add)
    joined_rem = " ".join(rem)
    assert "scale" in joined_rem and "1.0" in joined_add or "NUM:1" in joined_add


# --- students ---------------------------------------------------------------

def test_trajectory_student_training_is_deterministic():
    rows = [make_row(f"rsi3:t{i}", DIFF_SIMPLE, i % 2 == 0) for i in range(12)]
    labels = [1.0 if r["bit_parity"]["ok"] else 0.0 for r in rows]
    feats = [ev._feat_of_row(r) for r in rows]
    m1 = ev.train_trajectory_student(feats, labels)
    m2 = ev.train_trajectory_student(feats, labels)
    assert json.dumps(m1, sort_keys=True) == json.dumps(m2, sort_keys=True)


def test_trajectory_student_learns_in_domain_signal():
    # parity-ok rows add masking; parity-fail rows add an unmasked load
    rows = []
    for i in range(30):
        rows.append(make_row(f"ok{i}", DIFF_MASK, True) if i % 2 == 0
                    else make_row(f"bad{i}", DIFF_BARE, False))
    labels = [1.0 if r["bit_parity"]["ok"] else 0.0 for r in rows]
    feats = [ev._feat_of_row(r) for r in rows]
    model = ev.train_trajectory_student(feats, labels)
    score = ev.load_trajectory_student(model)
    ok = score(ev.delta_features(["load(ptr + offs, mask=m, other=0.0)"], ["x = 1"]))
    bad = score(ev.delta_features(["load(ptr + offs)"], ["x = 1"]))
    assert ok > bad


def test_shuffled_labels_collapse_the_student():
    rows = []
    for i in range(60):
        rows.append(make_row(f"r{i}", DIFF_MASK, True) if i % 2 == 0
                    else make_row(f"r{i}", DIFF_BARE, False))
    labels = [1.0 if r["bit_parity"]["ok"] else 0.0 for r in rows]
    import random
    shuffled = labels[:]
    random.Random(0).shuffle(shuffled)
    real = ev.train_trajectory_student([ev._feat_of_row(r) for r in rows], labels)
    perm = ev.train_trajectory_student([ev._feat_of_row(r) for r in rows], shuffled)
    s_real = ev.load_trajectory_student(real)
    s_perm = ev.load_trajectory_student(perm)
    masked = ev.delta_features(["load(ptr + offs, mask=m, other=0.0)"], ["x = 1"])
    bare = ev.delta_features(["load(ptr + offs)"], ["x = 1"])
    assert s_real(masked) > s_real(bare)
    assert s_perm(masked) - s_perm(bare) < s_real(masked) - s_real(bare)


def test_static_pair_lm_scores_plausible_patch_tokens_higher():
    rows = [make_row(f"lm{i}", DIFF_AXIS, True) for i in range(10)]
    lm = ev.train_lm(rows)
    score = ev.load_static_pair_student(lm)
    seen = score(["torch.sum(x, dim=1)"])
    unseen_rare = score(["zzz_qq_unheard_token"])
    assert seen > unseen_rare


# --- candidate pools --------------------------------------------------------

def test_pool_cosmetic_ops_compile_and_change_only_comments_or_noops():
    pool = ev.build_pool(BASE)
    names = [c["name"] for c in pool]
    assert "cosmetic:comment_after_def" in names
    assert "cosmetic:noop_after_def" in names
    for c in pool:
        compile(c["src"], "cand", "exec")  # every candidate must be valid Python
    comment = next(c for c in pool if c["name"] == "cosmetic:comment_after_def")
    import ast
    stripped = "\n".join(line for line in comment["src"].splitlines() if "# sf-eval" not in line)
    assert ast.dump(ast.parse(stripped)) == ast.dump(ast.parse(BASE))


def test_pool_semantic_ops_apply_and_are_deterministic():
    rich = ("def forward(x, scale):\n"
            "    out = []\n"
            "    for i in range(x.shape[0]):\n"
            "        out.append(torch.sum(x[i] * scale, dim=0) - x[i, 0] + 1.0)\n"
            "    return torch.stack(out)\n")
    pool = ev.build_pool(rich)
    again = ev.build_pool(rich)
    assert pool == again
    kinds = [c["name"].split(":")[0] for c in pool]
    assert kinds.count("cosmetic") >= 2
    assert kinds.count("semantic") >= 2


def test_pool_never_contains_the_untouched_baseline():
    for c in ev.build_pool(BASE):
        assert c["src"] != BASE


# --- selection --------------------------------------------------------------

def test_selection_takes_the_argmax_and_breaks_ties_by_pool_order():
    base = "def forward(x):\n    return x\n"
    cands = [{"name": "a", "src": base + "# one\n"},
             {"name": "b", "src": base + "# two\n"}]
    picks = ev._select(cands, base, {"arm1": lambda f, a=None: 0.0})
    assert picks["arm1"]["picked"] == "a"  # exact tie keeps pool order
    picks = ev._select(cands, base, {"arm1": lambda f, a=None: 1.0})
    assert picks["arm1"]["picked"] == "a"

# --- robustness probes and receipt verification -----------------------------

def test_robustness_probes_are_deterministic_and_report_every_variant():
    rows = []
    for i in range(24):
        ok = i % 2 == 0
        diff = DIFF_MASK if ok else DIFF_BARE
        rows.append(make_row(f"rsi3:rsi3-train-001-s0-t{i}-x", diff, ok))
    base = "def forward(x):\n    return torch.stack([x])\n"
    pools = {"t1": ev.build_pool(base)}
    graded = {"t1": {c["name"]: {"verdict": "pass" if c["name"].startswith("cosmetic") else "fail",
                                 "reason": ""} for c in pools["t1"]}}
    ev.POOL_BASES.clear()
    ev.POOL_BASES.update({"t1": base})
    saved = ev.STATIC_SCORER
    ev.STATIC_SCORER = lambda add_lines: -1.0  # constant: cosmetic-first tie order
    try:
        a = ev.robustness_probes(rows, pools, graded)
        b = ev.robustness_probes(rows, pools, graded)
    finally:
        ev.STATIC_SCORER = saved
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
    assert set(a["pointwise_variants"]) == {name for name, _ in ev.PROBE_VARIANTS}
    assert a["pairwise_within_task"]["tasks_with_both_verdicts"] >= 1


def test_report_renders_rates_and_gate_state():
    receipt = {
        "schema": ev.SCHEMA_RECEIPT,
        "goal": "G08",
        "artifact": {"path": "x", "sha256": "ab" * 32, "rows": 500, "schema": "selfforge-rd-trajectory/1"},
        "corpora": {arm: {"rows": 500, "sha256": "cd" * 32} for arm in ev.CORPUS_ARMS},
        "models": {arm: {"kind": "k", "sha256": "ef" * 32, "hyperparameters": {}}
                   for arm in ("trajectory", "static_pair", "shuffled")},
        "eval": {"benchmark": "OptBench-v5h.0", "split": "held_out_expansion",
                 "pool_version": "p", "pool_ops": {}, "grading": {"verifier": "v"}},
        "results": {
            "trajectory": {"solve_rate": 0.5, "solved": 21, "tasks": 42},
            "static_pair": {"solve_rate": 0.4, "solved": 17, "tasks": 42},
            "shuffled": {"solve_rate": 0.1, "solved": 4, "tasks": 42},
            "gain_pp": 10.0, "gain_rel_pct": 25.0,
            "bootstrap_ci_pp": [2.0, 18.0],
            "paired": {"trajectory_only_wins": 6, "static_only_wins": 2},
            "chance_rate": 0.58,
        },
        "per_task": [],
        "robustness": {"pointwise_variants": {"epochs=100": {"solve_rate": 0.5, "gain_pp": 10.0}},
                       "pairwise_within_task": {"tasks_with_both_verdicts": 8, "pairs": 77}},
    }
    md = ev.report_from(receipt)
    assert "gain: +10.00 pp" in md
    assert "MET**" in md
    receipt["results"]["gain_pp"] = 3.0
    md = ev.report_from(receipt)
    assert "NOT MET**" in md


def test_verify_recomputes_and_rejects_tampering(tmp_path, monkeypatch):
    rows = []
    for i in range(12):
        rows.append(make_row(f"rsi3:rsi3-train-{i:03d}-s0-t1-x", DIFF_MASK if i % 2 == 0 else DIFF_BARE,
                             i % 2 == 0))
    rows = [json.loads(json.dumps(r)) for r in rows]
    artifact = tmp_path / "trajectories.jsonl"
    artifact.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
    base = "def forward(x):\n    return torch.stack([x])\n"
    pools = {"t1": ev.build_pool(base)}
    ev.POOL_BASES.clear()
    ev.POOL_BASES.update({"t1": base})
    saved_static, saved_load = ev.STATIC_SCORER, ev.rd.load
    ev.STATIC_SCORER = lambda add_lines: -1.0
    ev.rd.load = lambda path: rows  # small fixture instead of the 500-row artifact
    monkeypatch.setattr(ev, "REQUIRED_ROWS", len(rows))
    try:
        receipt = ev.evaluate(artifact, tmp_path / "receipt.json", grading=False)
        receipt["artifact"]["sha256"] = ev.sha256_file(artifact)
        # grade the fixture pools by rule (cosmetic passes, semantic fails) so the
        # committed per-task rows carry verdicts the arithmetic can consume
        for entry in receipt["per_task"]:
            entry["pool_passing"] = sum(1 for c in pools["t1"] if c["name"].startswith("cosmetic"))
            for arm in ("trajectory", "static_pair", "shuffled"):
                entry[arm] = {**entry["picks"][arm],
                              "verdict": "pass" if entry["picks"][arm]["picked"].startswith("cosmetic") else "fail",
                              "reason": ""}
        receipt["results"] = ev._results_from_per_task(receipt["per_task"])
        # robustness probes are graded-verdict functions; the stdlib verify
        # must skip them, the torch path recomputes them
        receipt["robustness"] = {"pointwise_variants": {"epochs=100": {"solve_rate": 0.5, "gain_pp": 1.0}},
                                 "pairwise_within_task": {"tasks_with_both_verdicts": 1, "pairs": 2}}
        receipt_path = tmp_path / "receipt.json"
        receipt_path.write_text(json.dumps(receipt, indent=1, sort_keys=True) + "\n")
        # 1: the receipt reproduces (no-regrade path)
        assert ev.verify(receipt_path, regrade=False) == 0
        # 2: tampering with a recorded number is caught
        tampered = json.loads(receipt_path.read_text())
        tampered["results"]["gain_pp"] = 99.0
        receipt_path.write_text(json.dumps(tampered, indent=1, sort_keys=True) + "\n")
        assert ev.verify(receipt_path, regrade=False) == 1
        # 3: the goal gate reports a shortfall
        receipt2 = json.loads(json.dumps(receipt))
        receipt2["results"]["gain_pp"] = 3.0
        receipt_path.write_text(json.dumps(receipt2, indent=1, sort_keys=True) + "\n")
        assert ev.verify(receipt_path, regrade=False, require_gain=True) == 1
    finally:
        ev.STATIC_SCORER = saved_static
        ev.rd.load = saved_load


def test_train_reproduces_committed_checksums(tmp_path):
    """The committed students are byte-reproducible: retrain from the
    committed trajectory artifact and compare against data/receipts/
    g08_sft_models/SHA256SUMS. Guards the cross-version determinism regime
    (math.fsum reductions + quantized SGD loop): any float-behaviour drift
    - e.g. a python release changing sum() - fails here before CI does."""
    rows = ev.rd.load(ev.ARTIFACT_DEFAULT)
    assert len(rows) == ev.REQUIRED_ROWS
    labels = [1.0 if row["bit_parity"]["ok"] else 0.0 for row in rows]
    traj = ev.train_trajectory_student([ev._feat_of_row(row) for row in rows], labels)
    shuffled = labels[:]
    random.Random(0).shuffle(shuffled)
    shuf = ev.train_trajectory_student([ev._feat_of_row(row) for row in rows], shuffled)
    lm = ev.train_lm(rows)
    sums = {}
    for line in (ev.ROOT / "data/receipts/g08_sft_models/SHA256SUMS").read_text().splitlines():
        digest, name = line.split()
        sums[name] = digest
    assert ev.sha256_bytes(ev.json_bytes(traj)) == sums["trajectory.json"]
    assert ev.sha256_bytes(ev.json_bytes(shuf)) == sums["shuffled.json"]
    assert ev.sha256_bytes(ev.json_bytes(lm)) == sums["static_pair.json"]
