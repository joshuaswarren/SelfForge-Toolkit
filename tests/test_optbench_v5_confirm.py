"""OptBench-v5 holdout confirmation runner (Joshua #15615, #15805).

Zero-GPU coverage of the pairing, the three-gate decision, the battery
loaders, and the leg drivers behind injected fakes — the real endpoints
and verify_v5_pair stay untested here on purpose (they need torch + HTTP).
"""
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).absolute().parents[1] / "scripts"))
import optbench_v5 as v5  # noqa: E402
import optbench_v5_confirm as oc  # noqa: E402
import token_accounting as ta  # noqa: E402


def rows(pairs, key="task_id"):
    """rows like the legs emit: {key, solved/pass, ...}."""
    return [{key: k, "solved": v, "pass": v} for k, v in pairs]


# ---------------------------------------------------------------------------
# paired_rows / _pass_map
# ---------------------------------------------------------------------------

def test_paired_rows_counts_discordants():
    cand = rows([("t1", True), ("t2", True), ("t3", False)])
    base = rows([("t1", True), ("t2", False), ("t3", True)])
    n, b, c, unpaired = oc.paired_rows(cand, base, "task_id")
    assert (n, b, c, unpaired) == (3, 1, 1, 0)


def test_paired_rows_counts_unpaired_instead_of_dropping():
    cand = rows([("t1", True), ("t2", True)])
    base = rows([("t1", True), ("t9", False)])
    n, b, c, unpaired = oc.paired_rows(cand, base, "task_id")
    assert (n, b, c, unpaired) == (1, 0, 0, 2)


def test_pass_map_reads_solved_then_pass_and_skips_keyless():
    mapped = oc._pass_map(
        [{"task_id": "a", "solved": True, "pass": False},   # solved wins
         {"task_id": "b", "pass": True},                    # pass fallback
         {"solved": True}], "task_id")                      # no key -> skipped
    assert mapped == {"a": True, "b": True}


# ---------------------------------------------------------------------------
# confirm_decision — the three gates
# ---------------------------------------------------------------------------

def test_decision_promotes_on_floor_plus_significance():
    # 110 paired, cand wins every baseline failure: 99+ floor, 11 discordants all cand's
    cand = rows([(f"t{i}", True) for i in range(110)])
    base = rows([(f"t{i}", i < 99) for i in range(110)])
    d = oc.confirm_decision(cand, base, "task_id", expect_n=110, min_pass=99)
    assert (d["cand_pass"], d["base_pass"], d["b_cand_only"], d["c_base_only"]) == (110, 99, 11, 0)
    assert d["ok"] and d["coverage_ok"] and d["floor_ok"] and d["significant"]
    assert d["reasons"] == []


def test_decision_fails_below_pass_floor():
    cand = rows([(f"t{i}", i < 90) for i in range(110)])
    base = rows([(f"t{i}", False) for i in range(110)])
    d = oc.confirm_decision(cand, base, "task_id", expect_n=110, min_pass=99)
    assert not d["ok"] and not d["floor_ok"]
    assert any("< floor 99" in r for r in d["reasons"])


def test_decision_fails_on_coverage_gap():
    cand = rows([(f"t{i}", True) for i in range(110)])
    base = rows([(f"t{i}", True) for i in range(105)] +
                [(f"x{i}", False) for i in range(5)])
    d = oc.confirm_decision(cand, base, "task_id", expect_n=110, min_pass=99)
    assert not d["ok"] and not d["coverage_ok"]
    assert d["n_paired"] == 105 and d["unpaired"] == 10


def test_decision_fails_on_significant_regression():
    """Batch-64 repro: floor met but significantly LOSING to baseline
    (b=0 cand-only, c=11 base-only) must never promote."""
    cand = rows([(f"t{i}", i < 99) for i in range(110)])
    base = rows([(f"t{i}", True) for i in range(110)])
    d = oc.confirm_decision(cand, base, "task_id", expect_n=110, min_pass=99)
    assert (d["b_cand_only"], d["c_base_only"]) == (0, 11)
    assert d["significant"]  # the loss IS statistically significant
    assert not d["ok"] and not d["direction_ok"]
    assert any("direction" in r for r in d["reasons"])


def test_decision_fails_without_significance():
    # identical outcomes -> zero discordants -> p == 1.0, a tie never promotes
    cand = rows([(f"t{i}", True) for i in range(110)])
    base = rows([(f"t{i}", True) for i in range(110)])
    d = oc.confirm_decision(cand, base, "task_id", expect_n=110, min_pass=99)
    assert not d["ok"] and d["coverage_ok"] and d["floor_ok"] and not d["significant"]
    assert d["mcnemar_p"] == 1.0


def test_decision_expect_n_mismatch_fails_coverage():
    cand = rows([(f"t{i}", True) for i in range(108)])
    base = rows([(f"t{i}", False) for i in range(108)])
    d = oc.confirm_decision(cand, base, "task_id", expect_n=110, min_pass=99)
    assert not d["ok"] and not d["coverage_ok"]
    assert any("!= expected 110" in r for r in d["reasons"])


def test_decision_expect_n_zero_unpins_the_count():
    cand = rows([(f"t{i}", True) for i in range(40)])
    base = rows([(f"t{i}", False) for i in range(40)])
    d = oc.confirm_decision(cand, base, "task_id", expect_n=0, min_pass=30)
    assert d["ok"]


def test_mcnemar_exact_values_match_binomial():
    # t1..t9 cand-only (b=9), t0 base-only (c=1), t10 shared pass:
    # p = 2 * (C(10,0)+C(10,1)) / 1024 = 22/1024
    cand = rows([("t0", False)] + [(f"t{i}", True) for i in range(1, 11)])
    base = rows([("t0", True)] + [(f"t{i}", False) for i in range(1, 10)]
                + [("t10", True)])
    d = oc.confirm_decision(cand, base, "task_id", min_pass=0)
    assert (d["b_cand_only"], d["c_base_only"]) == (9, 1)
    assert d["mcnemar_p"] == pytest.approx(22 / 1024)


# ---------------------------------------------------------------------------
# battery + task-source loaders
# ---------------------------------------------------------------------------

def test_load_general_battery_validates_rows(tmp_path):
    good = tmp_path / "b.jsonl"
    good.write_text('{"eval_id": "e1", "prompt": "p", "expect": "x"}\n'
                    '\n{"eval_id": "e2", "prompt": "p2", "expect": "y"}\n')
    evals = oc.load_general_battery(good)
    assert [e["eval_id"] for e in evals] == ["e1", "e2"]

    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"eval_id": "e1", "prompt": "p"}\n')
    with pytest.raises(ValueError, match="expect"):
        oc.load_general_battery(bad)

    empty = tmp_path / "e.jsonl"
    empty.write_text("\n")
    with pytest.raises(ValueError, match="no rows"):
        oc.load_general_battery(empty)


def test_load_confirm_tasks_public_tail_is_disjoint_from_train():
    args = SimpleNamespace(private_manifest="", expected_sha256="",
                           min_private_tasks=15, source="public", holdout_n=110)
    tasks, meta = oc.load_confirm_tasks(args)
    assert len(tasks) == 110 and meta["source"] == "public_tail_dry_run"
    assert "not held out" in meta["warning"]
    ids = {t.task_id for t in tasks}
    assert len(ids) == 110 and all(i.startswith("v5-pub-") for i in ids)


def _private_manifest(tmp_path, n=15):
    """Smallest valid private manifest: one task per distinct (family, shapes),
    spanning all 5 tiers — families repeat across variants like the real one."""
    families = sorted(v5.FAMILY_SPECS)
    # need all five tiers: pick one family per tier first, then round-robin
    by_tier = {}
    for f in families:
        by_tier.setdefault(v5.FAMILY_SPECS[f]["tier"], []).append(f)
    fams = [by_tier[t][0] for t in sorted(v5.TIERS)]
    fams += [families[i % len(families)] for i in range(n - len(fams))]
    tasks = []
    for i, fam in enumerate(fams):
        meta = v5.FAMILY_SPECS[fam]
        shapes = [[4 + i, meta["inputs"][0][-1] if meta["inputs"][0] else 8]
                  + [8] * (len(meta["inputs"][0]) - 2)
                  if len(meta["inputs"][0]) > 1 else [4 + i]]
        # shapes must match input arity exactly
        shapes = [[4 + i] * len(s) for s in meta["inputs"]]
        tasks.append({"task_id": f"v5-cfm-{i:03d}", "family": fam,
                      "regime": "confirm_heldout", "shapes": shapes})
    return {"schema": "optbench-v5-private-confirm/1",
            "version": "OptBench-v5.0-confirm", "tasks": tasks}


def test_load_confirm_tasks_private_manifest_and_sha_pin(tmp_path):
    manifest = _private_manifest(tmp_path)
    path = tmp_path / "confirm.json"
    path.write_text(json.dumps(manifest))
    args = SimpleNamespace(private_manifest=str(path), expected_sha256="",
                           min_private_tasks=15, source=None, holdout_n=110)
    tasks, meta = oc.load_confirm_tasks(args)
    assert meta["source"] == "private_confirm" and len(tasks) == 15
    assert {t.tier for t in tasks} == set(v5.TIERS)
    assert all(t.task_id.startswith("v5-cfm-") for t in tasks)

    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    args.expected_sha256 = sha
    tasks2, _ = oc.load_confirm_tasks(args)
    assert len(tasks2) == 15
    args.expected_sha256 = "0" * 64
    with pytest.raises(ValueError, match="SHA mismatch"):
        oc.load_confirm_tasks(args)


# ---------------------------------------------------------------------------
# leg drivers behind injected fakes (no HTTP, no torch)
# ---------------------------------------------------------------------------

def _fake_gen(cand: bool):
    def gen_fn(prompt):
        ans = "good" if cand else "bad"
        return ans, ta.TokenSample(10, 5, 0, 15, estimated=False), 0.01
    return gen_fn


def _fake_judge(good_words=("good",)):
    def judge_fn(prompt, expect, answer):
        return any(w in answer for w in good_words)
    return judge_fn


def test_general_leg_pairs_and_writes(tmp_path):
    evals = [{"eval_id": f"e{i}", "prompt": "p", "expect": "x"} for i in range(6)]
    out = tmp_path / "cand-general.jsonl"
    rows_out = oc.run_general_leg(
        evals, "http://unused", "cand", "http://unused", "judge", out,
        gen_fn=_fake_gen(True), judge_fn=_fake_judge())
    assert all(r["pass"] for r in rows_out)
    on_disk = [json.loads(ln) for ln in out.read_text().splitlines()]
    assert [r["eval_id"] for r in on_disk] == [f"e{i}" for i in range(6)]

    base_out = tmp_path / "base-general.jsonl"
    base_rows = oc.run_general_leg(
        evals, "http://unused", "base", "http://unused", "judge", base_out,
        gen_fn=_fake_gen(False), judge_fn=_fake_judge())
    assert not any(r["pass"] for r in base_rows)
    d = oc.confirm_decision(rows_out, base_rows, "eval_id", min_pass=5)
    assert d["ok"] and d["b_cand_only"] == 6


def test_general_leg_generation_error_counts_as_fail(tmp_path):
    def boom(prompt):
        raise RuntimeError("endpoint down")
    evals = [{"eval_id": "e0", "prompt": "p", "expect": "x"}]
    rows_out = oc.run_general_leg(
        evals, "http://unused", "cand", "http://unused", "judge",
        tmp_path / "o.jsonl", gen_fn=boom, judge_fn=_fake_judge())
    assert rows_out[0]["pass"] is False
    assert "generation error" in rows_out[0]["answer"]


def test_optbench_leg_runs_fake_chat_and_verify(tmp_path):
    tasks = v5.load_tasks_v5()[:4]

    def chat_fn(messages, toks):
        return "def forward(*a):\n    return a[0]", \
            ta.TokenSample(10, 5, 0, 15, estimated=False), 0.01

    def verify_fn(src, task):
        return {"verdict": "pass", "reason": "fake parity",
                "speedup": None, "max_abs_err": 0.0}

    out = tmp_path / "cand-optbench.jsonl"
    rows_out = oc.run_optbench_leg(
        tasks, "http://unused", "cand", out,
        device="cpu", timing_iters=0, turns=1, max_tokens=100,
        chat_fn=chat_fn, verify_fn=verify_fn)
    assert [r["task_id"] for r in rows_out] == [t.task_id for t in tasks]
    assert all(r["solved"] for r in rows_out)
    assert len(out.read_text().splitlines()) == 4


# ---------------------------------------------------------------------------
def test_confirm_keeps_distinct_receipts_for_same_served_model(tmp_path, monkeypatch):
    monkeypatch.setattr(oc, "load_confirm_tasks", lambda args: ([], {"source": "test"}))

    def fake_leg(tasks, endpoint, model, path, **kwargs):
        result = rows((f"t{i}", endpoint.endswith("candidate")) for i in range(8))
        path.write_text("\n".join(map(json.dumps, result)) + "\n")
        return result

    monkeypatch.setattr(oc, "run_optbench_leg", fake_leg)
    assert oc.main(["--candidate-endpoint", "http://test/candidate", "--candidate-model", "same",
                    "--baseline-endpoint", "http://test/baseline", "--baseline-model", "same",
                    "--source", "public", "--out-dir", str(tmp_path),
                    "--expect-n", "8", "--min-pass", "1"]) == 0
    candidate = (tmp_path / "cand-optbench.jsonl").read_text().splitlines()
    baseline = (tmp_path / "base-optbench.jsonl").read_text().splitlines()
    assert all(json.loads(line)["solved"] for line in candidate)
    assert not any(json.loads(line)["solved"] for line in baseline)
    assert not (tmp_path / "same-optbench.jsonl").exists()


def test_apple_confirmation_uses_distinct_roles_for_same_model(tmp_path, monkeypatch):
    seen = []

    def fake_apple(endpoint, model, path, **kwargs):
        seen.append(path.name)
        result = rows((f"t{i}", endpoint.endswith("candidate")) for i in range(8))
        path.write_text("\n".join(map(json.dumps, result)) + "\n")
        return {"rows": result, "summary": {"floor": {"ok": True}, "tasks": {}, "knowledge": {}}}

    monkeypatch.setitem(sys.modules, "optbench_apple_heldout",
                        SimpleNamespace(run_apple_leg=fake_apple, N_TASKS=4, N_KNOWLEDGE=4))
    result = oc.run_apple_confirm_leg("http://e/candidate", "same", "http://e/baseline", "same", tmp_path)
    assert result["decision"]["ok"]
    assert seen == ["cand-optbench-apple-heldout.jsonl", "base-optbench-apple-heldout.jsonl"]


def test_confirm_refuses_an_existing_report_before_running_legs(tmp_path, monkeypatch, capsys):
    report = tmp_path / "confirm-report.json"
    report.write_text("previous report\n")
    monkeypatch.setattr(oc, "load_confirm_tasks", lambda *_: pytest.fail("old report should be protected first"))
    with pytest.raises(SystemExit) as err:
        oc.main(["--candidate-endpoint", "http://test/candidate", "--candidate-model", "cand",
                 "--baseline-endpoint", "http://test/baseline", "--baseline-model", "base",
                 "--source", "public", "--out-dir", str(tmp_path)])
    assert err.value.code == 2
    assert "fresh --out-dir" in capsys.readouterr().err
    assert report.read_text() == "previous report\n"


# report
# ---------------------------------------------------------------------------

def test_report_aggregates_legs_and_marks_promotion():
    legs = {
        "optbench_v5": {"decision": {"ok": True, "coverage_ok": True,
                                     "floor_ok": True, "significant": True,
                                     "n_paired": 110, "unpaired": 0,
                                     "expect_n": 110, "cand_pass": 104,
                                     "base_pass": 91, "b_cand_only": 18,
                                     "c_base_only": 5, "mcnemar_p": 0.01,
                                     "alpha": 0.05, "min_pass": 99,
                                     "reasons": []},
                        "meta": {"source": "private_confirm"}},
        "general": {"decision": {"ok": False, "coverage_ok": True,
                                 "floor_ok": False, "significant": False,
                                 "n_paired": 110, "unpaired": 0,
                                 "expect_n": 110, "cand_pass": 90,
                                 "base_pass": 92, "b_cand_only": 4,
                                 "c_base_only": 6, "mcnemar_p": 0.75,
                                 "alpha": 0.05, "min_pass": 99,
                                 "reasons": ["candidate passed 90/110 < floor 99"]},
                    "meta": {"battery": "b.jsonl"}},
    }
    report = oc.build_report(legs, candidate_model="ties_80_20_d35",
                             baseline_model="gen6", meta={"device": "cpu"})
    assert report["schema"] == "optbench-v5-confirm/1"
    assert report["promoted"] is False  # one leg fails -> no promotion
    md = oc.report_markdown(report)
    assert "ties_80_20_d35" in md and "Promoted: NO" in md
    assert "candidate passed 90/110" in md
    assert "110" in md and "0.01" in md
