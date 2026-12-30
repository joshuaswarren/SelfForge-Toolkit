"""Tests for scripts/math_eval.py: the frozen-suite Lean eval harness.

The harness must (a) refuse a broken frozen suite -- collecting *all*
refusals, including digest mismatches and train/heldout leaks -- before
any generation, (b) reuse gen5_verify.audit_isolation for training-input
isolation, (c) classify every rollout exactly once as verified / failed
(including `no-submission`, visible as its own verdict) / unknown
(inconclusive receipts, grader errors, generation failures -- never a
silent zero), (d) compute unbiased pass@k with a lower bound that counts
unknowns as failures and an upper bound that counts them as verified,
and (e) emit a byte-deterministic selfforge-math-eval/1 receipt with an
honest PASS/FAIL/INCONCLUSIVE verdict.
"""
import hashlib
import json
import math
import sys
import urllib.request
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
import gen5_verify  # noqa: E402
import lean_proof_gate  # noqa: E402
import math_eval as me  # noqa: E402

CHALLENGE = "import Mathlib\n\ntheorem add_comm_four : 4 + 5 = 5 + 4 := by ring\n"
CHALLENGE_SHA = hashlib.sha256(CHALLENGE.encode("utf-8")).hexdigest()
INSTRUCTION = ("Prove the statement. Reply with exactly one ```lean fenced "
               "block and nothing else.\n")
SUITE_NAME = "selfforge-math-suite"


def _task(tid, split="heldout", **over):
    t = {"task_id": tid, "split": split,
         "challenge": f"challenges/{tid.replace('/', '_')}.lean",
         "instruction": f"instructions/{tid.replace('/', '_')}.md"}
    t.update(over)
    return t


def make_suite(tmp_path, tasks, *, schema=me.SUITE_SCHEMA,
               suite_name=SUITE_NAME):
    root = tmp_path / "suite"
    root.mkdir(parents=True, exist_ok=True)
    for t in tasks:
        if isinstance(t.get("challenge"), str):
            (root / t["challenge"]).parent.mkdir(parents=True, exist_ok=True)
            # Distinct challenge text per task unless the caller pins an
            # explicit digest (leak tests): a real frozen suite never has
            # two tasks with byte-identical challenges.
            content = (CHALLENGE if "challenge_sha256" in t
                       else f"{CHALLENGE}-- {t['task_id']}\n")
            (root / t["challenge"]).write_text(content, encoding="utf-8")
            t.setdefault("challenge_sha256",
                         hashlib.sha256(content.encode("utf-8")).hexdigest())
        if isinstance(t.get("instruction"), str):
            (root / t["instruction"]).parent.mkdir(parents=True,
                                                   exist_ok=True)
            (root / t["instruction"]).write_text(INSTRUCTION, encoding="utf-8")
    manifest = {"suite": suite_name, "tasks": tasks}
    if schema is not None:
        manifest["schema"] = schema
    path = root / "suite.json"
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8")
    return path


def _suite(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _t(tid, split="heldout"):
    return {"task_id": tid, "split": split, "challenge_text": CHALLENGE,
            "instruction_text": INSTRUCTION, "challenge_sha256": CHALLENGE_SHA}


def _receipt(verdict="kernel-pass", reward=1.0, **over):
    r = {"schema": lean_proof_gate.SCHEMA, "stage": "kernel",
         "ok": reward == 1.0, "reward": reward, "verdict": verdict,
         "reasons": []}
    r.update(over)
    return r


def _inconclusive():
    return {"schema": lean_proof_gate.SCHEMA, "stage": "kernel", "ok": False,
            "inconclusive": True, "verdict": "inconclusive",
            "reasons": ["missing lake toolchain"]}


def _write_responses(path, rows):
    Path(path).write_text(
        "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


# --------------------------------------- review fixes: containment + types --

def test_check_suite_refuses_a_symlinked_challenge_that_escapes_the_root(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "evil.lean").write_text(CHALLENGE, encoding="utf-8")
    p = make_suite(tmp_path, [_task("held/1")])
    root = p.parent
    (root / "challenges" / "held_1.lean").unlink()
    (root / "challenges" / "held_1.lean").symlink_to(outside / "evil.lean")
    suite = _suite(p)
    suite["tasks"][0]["challenge_sha256"] = hashlib.sha256(
        CHALLENGE.encode("utf-8")).hexdigest()
    refusals = me.check_suite(suite, root)
    assert any("resolves outside the suite directory" in r for r in refusals), refusals
    with pytest.raises(ValueError):
        me.load_tasks(suite, root, split="heldout")


def test_check_suite_refuses_a_symlinked_instruction_that_escapes(tmp_path):
    outside = tmp_path / "outside.md"
    outside.write_text(INSTRUCTION, encoding="utf-8")
    p = make_suite(tmp_path, [_task("held/1")])
    root = p.parent
    (root / "instructions" / "held_1.md").unlink()
    (root / "instructions" / "held_1.md").symlink_to(outside)
    refusals = me.check_suite(_suite(p), root)
    assert any("resolves outside the suite directory" in r for r in refusals), refusals


def test_non_string_rollout_is_an_unknown_not_a_crash():
    tasks = [_t("h/1")]
    rep = me.evaluate(tasks, lambda task, i: None,
                      lambda c, r: _receipt(), samples=1, k=1,
                      split="heldout")
    row = rep["tasks"][0]["samples"][0]
    assert row["class"] == "unknown"
    assert row["verdict"] == "generation-error"
    assert "not str" in row["error"]
    assert rep["n_unknown"] == 1 and rep["n_failed"] == 0


# ------------------------------------------------- suite manifest checks --

def test_check_suite_clean_manifest(tmp_path):
    tasks = [_task("train/1", "train"), _task("held/1"),
             _task("held/2", **{"challenge": "challenges/held2.lean"})]
    p = make_suite(tmp_path, tasks)
    suite = _suite(p)
    assert me.check_suite(suite, p.parent) == []
    assert me.check_suite(suite, p.parent, split="heldout") == []
    assert me.check_suite(suite, p.parent, split="train") == []


@pytest.mark.parametrize("schema", [None, "selfforge-math-suite/2"])
def test_check_suite_refuses_wrong_or_missing_schema(tmp_path, schema):
    p = make_suite(tmp_path, [_task("held/1")], schema=schema)
    refusals = me.check_suite(_suite(p), p.parent)
    assert any("schema" in r for r in refusals)


def test_check_suite_refuses_empty_or_missing_tasks(tmp_path):
    p = make_suite(tmp_path, [])
    assert any("tasks" in r for r in
               me.check_suite(_suite(p), p.parent))
    suite = _suite(p)
    del suite["tasks"]
    assert any("tasks" in r for r in me.check_suite(suite, p.parent))


def test_check_suite_refuses_duplicate_task_id(tmp_path):
    p = make_suite(tmp_path, [_task("held/1"), _task("held/1")])
    refusals = me.check_suite(_suite(p), p.parent)
    assert any("duplicate task_id 'held/1'" in r for r in refusals)


def test_check_suite_refuses_unknown_split(tmp_path):
    p = make_suite(tmp_path, [_task("held/1", split="valid")])
    refusals = me.check_suite(_suite(p), p.parent)
    assert any("unknown split" in r and "'valid'" in r for r in refusals)


@pytest.mark.parametrize("how", ["missing-field", "blank-file",
                                 "missing-file"])
def test_check_suite_refuses_missing_or_blank_instruction(tmp_path, how):
    p = make_suite(tmp_path, [_task("held/1")])
    suite = _suite(p)
    if how == "missing-field":
        suite["tasks"][0].pop("instruction")
    else:
        ipath = p.parent / suite["tasks"][0]["instruction"]
        if how == "blank-file":
            ipath.write_text("   \n\t\n", encoding="utf-8")
        else:
            ipath.unlink()
    refusals = me.check_suite(suite, p.parent)
    assert any("instruction" in r for r in refusals)


def test_check_suite_refuses_missing_challenge_file(tmp_path):
    p = make_suite(tmp_path, [_task("held/1")])
    (p.parent / _suite(p)["tasks"][0]["challenge"]).unlink()
    refusals = me.check_suite(_suite(p), p.parent)
    assert any("challenge file not found" in r for r in refusals)


def test_check_suite_refuses_challenge_digest_mismatch(tmp_path):
    # The frozen-split integrity check: the manifest pins the challenge
    # bytes; one edited byte on disk must refuse the run.
    p = make_suite(tmp_path, [_task("held/1")])
    cpath = p.parent / _suite(p)["tasks"][0]["challenge"]
    cpath.write_text(CHALLENGE + "-- tampered\n", encoding="utf-8")
    refusals = me.check_suite(_suite(p), p.parent)
    assert any("sha256 mismatch" in r for r in refusals)


def test_check_suite_refuses_cross_split_leaks(tmp_path):
    tasks = [_task("dup/1", "train"), _task("dup/1"),
             _task("d/1", "train",
                   challenge="challenges/d1.lean",
                   challenge_sha256=CHALLENGE_SHA),
             _task("e/2", challenge="challenges/e2.lean",
                   challenge_sha256=CHALLENGE_SHA)]
    p = make_suite(tmp_path, tasks)
    refusals = me.check_suite(_suite(p), p.parent)
    assert any("task_id 'dup/1'" in r and "leak" in r for r in refusals)
    assert any("challenge digest" in r and "leak" in r for r in refusals)


def test_check_suite_collects_all_refusals_not_just_the_first(tmp_path):
    tasks = [_task("d/1", split="valid", instruction=None),
             _task("d/1")]
    p = make_suite(tmp_path, tasks, schema="bogus/9")
    refusals = me.check_suite(_suite(p), p.parent)
    joined = "\n".join(refusals)
    assert len(refusals) >= 4
    assert "schema must be" in joined
    assert "unknown split" in joined
    assert "instruction is missing or blank" in joined
    assert "duplicate task_id 'd/1'" in joined


def test_check_suite_requires_heldout_tasks_for_heldout_split(tmp_path):
    p = make_suite(tmp_path, [_task("train/1", "train")])
    suite = _suite(p)
    assert me.check_suite(suite, p.parent) == []
    assert me.check_suite(suite, p.parent, split="train") == []
    refusals = me.check_suite(suite, p.parent, split="heldout")
    assert any("zero heldout tasks" in r for r in refusals)


def test_load_suite_returns_manifest(tmp_path):
    p = make_suite(tmp_path, [_task("held/1")])
    assert me.load_suite(p) == _suite(p)


# ------------------------------------------------------- isolation audit --

def test_audit_train_inputs_reuses_gen5_verify_audit_isolation(monkeypatch):
    seen = {}

    def spy(train_ids, rl_prompt_ids, traj_task_ids, heldout_ids):
        seen["args"] = (list(train_ids), list(rl_prompt_ids),
                        list(traj_task_ids), sorted(heldout_ids))
        return ["sentinel-violation"]

    monkeypatch.setattr(gen5_verify, "audit_isolation", spy)
    suite = {"tasks": [{"task_id": "h/1", "split": "heldout"},
                       {"task_id": "t/1", "split": "train"}]}
    out = me.audit_train_inputs(suite, train_task_ids=["t/1"],
                                rl_prompt_ids=["t/2"],
                                traj_task_ids=["t/3"])
    assert out == ["sentinel-violation"]
    assert seen["args"] == (["t/1"], ["t/2"], ["t/3"], ["h/1"])


def test_audit_train_inputs_flags_and_clears(tmp_path):
    p = make_suite(tmp_path, [_task("h/1"), _task("t/1", "train")])
    suite = _suite(p)
    assert me.audit_train_inputs(suite, train_task_ids=["t/1"],
                                 rl_prompt_ids=["t/2"],
                                 traj_task_ids=["t/3"]) == []
    violations = me.audit_train_inputs(suite, train_task_ids=["x"],
                                       rl_prompt_ids=["h/1"],
                                       traj_task_ids=["h/1"])
    assert len(violations) == 2
    assert any("rl_prompts" in v and "'h/1'" in v for v in violations)
    assert any("trajectories" in v and "'h/1'" in v for v in violations)


# ---------------------------------------------------------------- pass@k --

@pytest.mark.parametrize("n,c,k,expected", [
    (4, 1, 2, 0.5),
    (4, 2, 2, 5 / 6),
    (4, 0, 4, 0.0),
    (4, 4, 4, 1.0),
    (2, 1, 2, 1.0),
    (1, 0, 1, 0.0),
    (1, 1, 1, 1.0),
    (10, 3, 5, 1 - math.comb(7, 5) / math.comb(10, 5)),
])
def test_pass_at_k_hand_computed(n, c, k, expected):
    assert me.pass_at_k(n, c, k) == pytest.approx(expected)


def test_pass_at_k_refuses_k_greater_than_n():
    with pytest.raises(ValueError, match="k"):
        me.pass_at_k(2, 1, 3)


# ---------------------------------------------------- rollout classification

def test_evaluate_classifies_verified_and_failed_once_each():
    grades = {"resp-h/1": _receipt("kernel-pass", 1.0),
              "resp-h/2": _receipt("build-failed", 0.0,
                                   reasons=["lake build failed"])}
    rep = me.evaluate([_t("h/1"), _t("h/2")],
                      lambda t, i: f"resp-{t['task_id']}",
                      lambda c, r: grades[r],
                      samples=1, k=1, split="heldout")
    assert rep["n_tasks"] == 2 and rep["n_rollouts"] == 2
    assert rep["n_verified"] == 1 and rep["n_failed"] == 1
    assert rep["n_unknown"] == 0 and rep["unknown_rate"] == 0.0
    rows = {r["task_id"]: r for r in rep["tasks"]}
    v = rows["h/1"]["samples"][0]
    f = rows["h/2"]["samples"][0]
    assert v["class"] == "verified" and v["reward"] == 1.0
    assert v["verdict"] == "kernel-pass"
    assert v["response_sha256"] == hashlib.sha256(b"resp-h/1").hexdigest()
    assert v["seed"] == me.sample_seed("h/1", 0)
    assert f["class"] == "failed" and f["reward"] == 0.0
    assert f["reasons"] == ["lake build failed"]
    # each rollout classified exactly once
    assert (rep["n_verified"] + rep["n_failed"] + rep["n_unknown"]
            == rep["n_rollouts"])


def test_evaluate_no_submission_is_failed_with_its_own_verdict():
    grades = {"refusal text": _receipt("no-submission", 0.0, stage="extract",
                                       reasons=["no fenced Lean block"])}
    rep = me.evaluate([_t("h/1")], lambda t, i: "refusal text",
                      lambda c, r: grades[r],
                      samples=2, k=1, split="heldout")
    row = rep["tasks"][0]["samples"][0]
    assert row["class"] == "failed"
    assert row["verdict"] == "no-submission"
    assert rep["n_failed"] == 2 and rep["n_verified"] == 0


def test_evaluate_inconclusive_receipt_is_unknown():
    rep = me.evaluate([_t("h/1")], lambda t, i: "proof",
                      lambda c, r: _inconclusive(),
                      samples=2, k=1, split="heldout")
    row = rep["tasks"][0]["samples"][0]
    assert row["class"] == "unknown" and row["verdict"] == "inconclusive"
    assert row["reward"] is None
    assert rep["n_unknown"] == 2 and rep["unknown_rate"] == 1.0


@pytest.mark.parametrize("exc", [
    lean_proof_gate.LeanUnavailable("no Lean toolchain on PATH"),
    RuntimeError("judge crashed"),
])
def test_evaluate_grade_exception_is_unknown_with_error(exc):
    def grade(challenge_text, response):
        raise exc

    rep = me.evaluate([_t("h/1")], lambda t, i: "proof", grade,
                      samples=1, k=1, split="heldout")
    row = rep["tasks"][0]["samples"][0]
    assert row["class"] == "unknown" and row["verdict"] == "grade-error"
    assert str(exc) in row["error"]
    assert rep["n_unknown"] == 1


def test_evaluate_generation_exception_is_unknown_not_a_silent_zero():
    def gen(task, i):
        if i == 1:
            raise RuntimeError("endpoint down")
        return "proof"

    calls = []

    def grade(challenge_text, response):
        calls.append(response)
        return _receipt()

    rep = me.evaluate([_t("h/1")], gen, grade,
                      samples=2, k=1, split="heldout")
    assert rep["n_verified"] == 1 and rep["n_unknown"] == 1
    bad = rep["tasks"][0]["samples"][1]
    assert bad["class"] == "unknown"
    assert bad["verdict"] == "generation-error"
    assert "endpoint down" in bad["error"]
    assert "response_sha256" not in bad
    assert calls == ["proof"]  # grader never saw the failed rollout


def test_evaluate_refuses_k_greater_than_samples():
    with pytest.raises(ValueError, match="k"):
        me.evaluate([_t("h/1")], lambda t, i: "x",
                    lambda c, r: _receipt(), samples=2, k=3,
                    split="heldout")


def test_evaluate_pass_at_k_bounds_count_unknowns_both_ways():
    # Hand-computed: samples=4, k=2, one verified + one unknown + two
    # failed -> lower counts the unknown as a failure (0.5), the upper
    # counts it as verified (5/6).
    receipts = [_receipt("kernel-pass", 1.0), _inconclusive(),
                _receipt("build-failed", 0.0), _receipt("static-refused",
                                                        0.0)]
    rep = me.evaluate([_t("h/1")], lambda t, i: str(i),
                      lambda c, r: receipts[int(r)],
                      samples=4, k=2, split="heldout")
    task = rep["tasks"][0]
    assert task["pass_at_k_lower"] == pytest.approx(0.5)
    assert task["pass_at_k_upper"] == pytest.approx(5 / 6)
    assert rep["mean_pass_at_k_lower"] == pytest.approx(0.5)
    assert rep["mean_pass_at_k_upper"] == pytest.approx(5 / 6)
    assert rep["unknown_rate"] == pytest.approx(0.25)


# --------------------------------------------------------- verdict logic --

def test_verdict_boundaries():
    def report(lower, upper, n_unknown):
        return {"n_unknown": n_unknown, "mean_pass_at_k_lower": lower,
                "mean_pass_at_k_upper": upper, "tasks": []}

    # boundary: mean_lower == min_score passes when there are no unknowns
    assert me.verdict_for(report(0.5, 0.75, 0), 0.5) == "PASS"
    # unknowns veto PASS even when both bounds clear the bar
    assert me.verdict_for(report(0.5, 0.75, 1), 0.5) == "INCONCLUSIVE"
    # even the optimistic bound misses -> FAIL, unknowns or not
    assert me.verdict_for(report(0.1, 0.4, 0), 0.5) == "FAIL"
    assert me.verdict_for(report(0.1, 0.4, 2), 0.5) == "FAIL"
    # unknowns and the upper bound clears -> INCONCLUSIVE
    assert me.verdict_for(report(0.2, 0.6, 1), 0.5) == "INCONCLUSIVE"


# ------------------------------------------------- receipt shape + CLI --

def test_receipt_keys_and_not_established(tmp_path):
    rep = me.evaluate([_t("h/1")], lambda t, i: "proof",
                      lambda c, r: _receipt(), samples=1, k=1,
                      split="heldout", model="m", temperature=0.2)
    receipt = me.build_receipt(rep, suite=SUITE_NAME,
                               manifest_sha256="ab" * 32, min_score=0.5)
    for key in ("schema", "suite", "suite_manifest_sha256", "split", "model",
                "temperature", "samples", "k", "min_score", "n_tasks",
                "n_rollouts", "n_verified", "n_failed", "n_unknown",
                "unknown_rate", "mean_pass_at_k_lower",
                "mean_pass_at_k_upper", "tasks", "verdict",
                "not_established"):
        assert key in receipt, key
    assert receipt["schema"] == me.SCHEMA
    assert receipt["verdict"] == "PASS"
    ne = " ".join(receipt["not_established"])
    assert "autoresearch" in ne
    assert "prize-winning" in ne
    assert "refusal behaviour" in ne
    parsed = json.loads(me.dump_receipt(receipt))
    assert parsed["tasks"][0]["task_id"] == "h/1"
    assert "NaN" not in me.dump_receipt(receipt)


def test_receipt_is_byte_identical_across_runs(tmp_path):
    tasks1 = [_task("h/1"), _task("h/2")]
    tasks2 = [_task("h/1"), _task("h/2")]
    p1 = make_suite(tmp_path / "run1", tasks1)
    p2 = make_suite(tmp_path / "run2", tasks2)
    _write_responses(tmp_path / "run1" / "responses.jsonl",
                     [{"task_id": "h/1", "response": "good-proof"},
                      {"task_id": "h/2", "response": "bad-proof"}])
    _write_responses(tmp_path / "run2" / "responses.jsonl",
                     [{"task_id": "h/1", "response": "good-proof"},
                      {"task_id": "h/2", "response": "bad-proof"}])

    def fake_grade(challenge_text, response):
        if response == "good-proof":
            return _receipt("kernel-pass", 1.0)
        return _receipt("build-failed", 0.0, reasons=["lake build failed"])

    out1 = tmp_path / "run1" / "eval.json"
    out2 = tmp_path / "run2" / "eval.json"
    common = ["--split", "heldout", "--k", "1", "--samples", "1",
              "--min-score", "0.4"]
    rc1 = me.main(["--suite", str(p1), "--responses",
                   str(tmp_path / "run1" / "responses.jsonl"),
                   "--out", str(out1), *common], grade_fn=fake_grade)
    rc2 = me.main(["--suite", str(p2), "--responses",
                   str(tmp_path / "run2" / "responses.jsonl"),
                   "--out", str(out2), *common], grade_fn=fake_grade)
    assert rc1 == 0 and rc2 == 0
    b1, b2 = out1.read_bytes(), out2.read_bytes()
    assert b1 == b2
    assert b"tmp" not in b1 and b"run1" not in b1  # no paths leak in
    receipt = json.loads(b1)
    assert receipt["suite_manifest_sha256"] == hashlib.sha256(
        p1.read_bytes()).hexdigest()
    assert receipt["tasks"][0]["samples"][0]["seed"] == \
        me.sample_seed("h/1", 0)


def test_cli_recorded_responses_refuse_multiple_samples(tmp_path, capsys):
    p = make_suite(tmp_path, [_task("h/1")])
    resp = tmp_path / "responses.jsonl"
    _write_responses(resp, [{"task_id": "h/1", "response": "good-proof"}])
    rc = me.main(["--suite", str(p), "--split", "heldout", "--responses",
                  str(resp), "--samples", "2", "--k", "2"],
                 grade_fn=lambda c, r: _receipt())
    assert rc == me.REFUSE
    assert "one recorded rollout" in capsys.readouterr().err


def test_cli_recorded_replay_end_to_end(tmp_path):
    p = make_suite(tmp_path, [_task("h/1"), _task("h/2")])
    resp = tmp_path / "responses.jsonl"
    _write_responses(resp, [{"task_id": "h/1", "response": "good-proof"},
                            {"task_id": "h/2", "response": "bad-proof"}])

    def fake_grade(challenge_text, response):
        if response == "good-proof":
            return _receipt("kernel-pass", 1.0)
        return _receipt("static-refused", 0.0, stage="static",
                        reasons=["forbidden token: sorry"])

    out = tmp_path / "eval.json"
    rc = me.main(["--suite", str(p), "--split", "heldout",
                  "--responses", str(resp), "--k", "1",
                  "--min-score", "0.4", "--out", str(out)],
                 grade_fn=fake_grade)
    assert rc == 0
    r = json.loads(out.read_text())
    assert r["schema"] == me.SCHEMA and r["verdict"] == "PASS"
    assert r["suite"] == SUITE_NAME and r["split"] == "heldout"
    assert r["n_verified"] == 1 and r["n_failed"] == 1
    assert r["n_unknown"] == 0 and r["unknown_rate"] == 0.0
    assert r["min_score"] == 0.4 and r["k"] == 1 and r["samples"] == 1
    assert r["model"] is None and r["temperature"] is None
    lows = {t["task_id"]: t["pass_at_k_lower"] for t in r["tasks"]}
    assert lows == {"h/1": 1.0, "h/2": 0.0}
    assert r["mean_pass_at_k_lower"] == pytest.approx(0.5)
    assert r["not_established"] == list(me.NOT_ESTABLISHED)


def test_cli_recorded_responses_refuse_missing_or_unknown(tmp_path, capsys):
    p = make_suite(tmp_path, [_task("h/1"), _task("h/2")])
    good = tmp_path / "good.jsonl"
    _write_responses(good, [{"task_id": "h/1", "response": "proof"}])
    rc = me.main(["--suite", str(p), "--split", "heldout",
                  "--responses", str(good)], grade_fn=lambda c, r: _receipt())
    assert rc == 44
    assert "no recorded response for suite task 'h/2'" in capsys.readouterr().err

    extra = tmp_path / "extra.jsonl"
    _write_responses(extra, [{"task_id": "h/1", "response": "proof"},
                             {"task_id": "h/2", "response": "proof"},
                             {"task_id": "ghost/9", "response": "x"}])
    rc = me.main(["--suite", str(p), "--split", "heldout",
                  "--responses", str(extra)], grade_fn=lambda c, r: _receipt())
    assert rc == 44
    assert "unknown task_id 'ghost/9'" in capsys.readouterr().err


def test_cli_isolation_violation_refuses_before_generation(tmp_path, capsys):
    p = make_suite(tmp_path, [_task("h/1")])
    train = tmp_path / "train.jsonl"
    _write_responses(train, [{"task_id": "h/1", "response": "proof"}])
    resp = tmp_path / "responses.jsonl"
    _write_responses(resp, [{"task_id": "h/1", "response": "proof"}])
    calls = []

    def spy(challenge_text, response):
        calls.append(response)
        return _receipt()

    rc = me.main(["--suite", str(p), "--split", "heldout",
                  "--responses", str(resp), "--train-tasks", str(train)],
                 grade_fn=spy)
    assert rc == 44
    assert calls == []  # refused before a single generation
    assert "isolation violation" in capsys.readouterr().err


def test_cli_suite_refusal_exits_44_before_generation(tmp_path, capsys):
    tasks = [_task("h/1")]
    p = make_suite(tmp_path, tasks)
    cpath = p.parent / tasks[0]["challenge"]
    cpath.write_text(CHALLENGE + "-- edited after the fact\n",
                     encoding="utf-8")
    calls = []

    def spy(challenge_text, response):
        calls.append(response)
        return _receipt()

    rc = me.main(["--suite", str(p), "--split", "heldout",
                  "--responses", str(p.parent / "none.jsonl")],
                 grade_fn=spy)
    assert rc == 44
    assert calls == []
    assert "sha256 mismatch" in capsys.readouterr().err


def test_cli_fail_and_inconclusive_exit_codes(tmp_path):
    p = make_suite(tmp_path, [_task("h/1"), _task("h/2")])
    resp = tmp_path / "responses.jsonl"
    _write_responses(resp, [{"task_id": "h/1", "response": "bad"},
                            {"task_id": "h/2", "response": "bad"}])

    def all_bad(challenge_text, response):
        return _receipt("build-failed", 0.0, reasons=["build failed"])

    out = tmp_path / "fail.json"
    rc = me.main(["--suite", str(p), "--split", "heldout",
                  "--responses", str(resp), "--min-score", "0.9",
                  "--out", str(out)], grade_fn=all_bad)
    assert rc == 44
    r = json.loads(out.read_text())
    assert r["verdict"] == "FAIL"  # even the upper bound (0.0) misses 0.9

    def broken(challenge_text, response):
        raise lean_proof_gate.LeanUnavailable("no lake toolchain")

    out2 = tmp_path / "inconclusive.json"
    rc = me.main(["--suite", str(p), "--split", "heldout",
                  "--responses", str(resp), "--min-score", "0.5",
                  "--out", str(out2)], grade_fn=broken)
    assert rc == 3
    r = json.loads(out2.read_text())
    assert r["verdict"] == "INCONCLUSIVE"
    assert r["n_unknown"] == 2 and r["unknown_rate"] == 1.0


def test_endpoint_generate_prompt_seed_and_temperature(monkeypatch):
    captured = []

    class _Resp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return json.dumps(
                {"choices": [{"message": {"content": "the proof"}}]}
            ).encode("utf-8")

    def fake_urlopen(req, timeout=None):
        captured.append(req)
        return _Resp()

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

    gen = me._endpoint_generate("http://ep:8000/v1", "mymodel",
                                temperature=None, max_tokens=1024)
    assert gen({"task_id": "h/1", "instruction_text": INSTRUCTION}, 3) == \
        "the proof"
    body = json.loads(captured[0].data)
    assert captured[0].full_url == "http://ep:8000/v1/chat/completions"
    assert body["messages"][0]["content"] == INSTRUCTION  # prompt = instruction
    assert body["seed"] == me.sample_seed("h/1", 3)
    assert body["model"] == "mymodel" and body["max_tokens"] == 1024
    assert "temperature" not in body

    gen2 = me._endpoint_generate("http://ep:8000/v1/", "m", temperature=0.2)
    gen2({"task_id": "h/2", "instruction_text": "prove x"}, 0)
    body2 = json.loads(captured[1].data)
    assert body2["temperature"] == 0.2
    assert captured[1].full_url == "http://ep:8000/v1/chat/completions"
