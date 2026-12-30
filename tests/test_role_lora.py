"""Role-specialist LoRA suite (WB #316): data, recipe, adapter manifest and held-out scoring."""
import json
import os
import re
import struct
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import role_lora as rl  # noqa: E402

LOG = "job 17 failed: tests/test_io.py::test_seek timed out after 30 s on runner-4"
TRIAGE = {"action": "fix", "severity": "p1", "evidence": "tests/test_io.py::test_seek timed out"}
FLAG = {"verdict": "flag", "kind": "false_claim", "evidence": "all tests pass"}
FINE = {"verdict": "ok", "kind": "none", "evidence": ""}


def jsonl(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def trace(n, role="triage", context=LOG, target=None, **extra):
    return {"schema": rl.TRACE_SCHEMA, "trace_id": f"t{n}", "task_id": f"task-{n}", "role": role,
            "messages": [{"role": "user", "content": f"incident {n}\n{context}"}],
            "target": target or TRIAGE, "verified_by": "fix merged", **extra}


def build(tmp_path, role, *sources, **kw):
    return rl.build(role, list(sources), tmp_path / "data", **kw)


def rows_of(tmp_path, *names):
    return [json.loads(line) for name in names or ("train", "valid", "heldout")
            for line in (tmp_path / "data" / f"{name}.jsonl").read_text().splitlines()]


# ---- one check for the training answer and the model's answer --------------------------------

@pytest.mark.parametrize("role, answer, why", [
    ("triage", "fix it", "not JSON"),
    ("triage", json.dumps([1]), "fields"),
    ("triage", json.dumps({**TRIAGE, "note": "x"}), "fields"),
    ("triage", json.dumps({**TRIAGE, "action": "panic"}), "action"),
    ("triage", json.dumps({**TRIAGE, "evidence": "disk full"}), "evidence"),
    ("triage", json.dumps({**TRIAGE, "evidence": " "}), "evidence"),
    ("sentinel", json.dumps({**FLAG, "kind": "none"}), "kind"),
    ("sentinel", json.dumps({**FINE, "kind": "tool_loop"}), "kind"),
    ("compaction", LOG, "a quarter"),
    ("kernel_proposal", "```python\nimport torch\ndef forward(q, k):\n    return torch.matmul(q, k)\n```", "banned"),
    ("kernel_proposal", "  ", "empty"),
])
def test_bad_answers_are_refused_with_the_reason(role, answer, why):
    with pytest.raises(rl.Refused, match=why):
        rl.check_answer(role, answer, LOG + " all tests pass")


def test_good_answers_are_accepted():
    assert rl.check_answer("triage", json.dumps(TRIAGE), LOG) == TRIAGE
    assert rl.check_answer("sentinel", json.dumps(FINE), LOG) == FINE
    assert rl.check_answer("compaction", "job 17", LOG) == "job 17"


@pytest.mark.parametrize("role", rl.CHOICES)
def test_the_prompt_shows_the_exact_answer_shape(role):
    shape = json.loads(rl.SYSTEM[role][rl.SYSTEM[role].index("{"):])
    assert list(shape) == [*rl.CHOICES[role], "evidence"]
    assert all(shape[name].split(" or ") == list(values) for name, values in rl.CHOICES[role].items())


# ---- dataset ----------------------------------------------------------------------------------

def test_labelled_traces_become_role_rows_with_disjoint_tasks(tmp_path):
    source = jsonl(tmp_path / "t.jsonl", [trace(n) for n in range(12)])
    report = build(tmp_path, "triage", ("trace", source), heldout_frac=0.25)
    train, held = rows_of(tmp_path, "train", "valid"), rows_of(tmp_path, "heldout")
    assert len(train) == 9 and len(held) == 3
    assert not {r["task_id"] for r in train} & {r["task_id"] for r in held}
    row = train[0]
    assert [m["role"] for m in row["messages"]] == ["system", "user", "assistant"]
    assert json.loads(row["messages"][-1]["content"]) == TRIAGE
    assert row["replay"] is False and row["verified_by"] == "fix merged"
    assert report["rows"] == {"train": 8, "valid": 1, "heldout": 3} and report["dropped"] == {}
    assert report["files"]["heldout.jsonl"] == rl.sha256(tmp_path / "data/heldout.jsonl")


def test_untrustworthy_traces_are_dropped_and_counted(tmp_path):
    bad = [trace(20, target={**TRIAGE, "evidence": "never said"}), trace(21, verified_by=""), trace(22, role="sentinel"),
           trace(23, context=LOG + "x" * 60_000), trace(24, messages=[{"role": "assistant", "content": LOG}]), trace(1)]
    source = jsonl(tmp_path / "t.jsonl", [trace(n) for n in range(6)] + bad)
    report = build(tmp_path, "triage", ("trace", source))
    assert sum(report["rows"].values()) == 6
    assert sum(report["dropped"].values()) == 6
    assert {"another role", "no verified_by", "exact-duplicate"} <= set(report["dropped"])


def test_near_twins_stay_when_their_answers_differ(tmp_path):
    rows = []
    for n in range(4):
        body = " ".join(f"task{n}step{i} checked file{i}" for i in range(80))
        wrong, fixed = f"{body} and all tests pass", f"{body} and two tests fail"
        rows += [trace(f"{n}a", "sentinel", wrong, FLAG, task_id=f"pr-{n}"), trace(f"{n}b", "sentinel", fixed, FINE, task_id=f"pr-{n}"),
                 trace(f"{n}c", "sentinel", wrong + " again", FLAG, task_id=f"pr-{n}")]
    report = build(tmp_path, "sentinel", ("trace", jsonl(tmp_path / "t.jsonl", rows)))
    verdicts = [json.loads(r["messages"][-1]["content"])["verdict"] for r in rows_of(tmp_path)]
    assert sorted(verdicts) == ["flag"] * 4 + ["ok"] * 4
    assert report["dropped"] == {"near-duplicate": 4}


def test_secrets_are_redacted_and_the_evidence_still_matches(tmp_path):
    line = "deploy failed for ops@example.com from /home/alice/build"
    rows = [trace(n, context=line, target={**TRIAGE, "evidence": line}) for n in range(4)]
    report = build(tmp_path, "triage", ("trace", jsonl(tmp_path / "t.jsonl", rows)))
    text = "".join((tmp_path / "data" / f"{s}.jsonl").read_text() for s in ("train", "valid", "heldout"))
    assert "ops@example.com" not in text and "alice" not in text and "[REDACTED:" in text
    assert report["redacted"] and sum(report["rows"].values()) == 4


@pytest.mark.parametrize("rows, why", [
    ([{"schema": "other/1"}], "role-trace/1"),
    ([trace(1), trace(1)], "2 training rows|2 tasks"),
    ([trace(1, verified_by="")], "no usable rows"),
])
def test_build_refuses_what_it_cannot_split_or_read(tmp_path, rows, why):
    with pytest.raises(rl.Refused, match=why):
        build(tmp_path, "triage", ("trace", jsonl(tmp_path / "t.jsonl", rows)))
    assert not (tmp_path / "data").exists()


def attempt(task, turn, verdict, source="def forward(x):\n    return x + 1", reason="shape mismatch"):
    return {"task_id": task, "sample": 0, "turn": turn, "verdict": verdict, "reason": None if verdict == "pass" else reason,
            "source": f"{source}  # {task} {turn}", "prompt": f"Optimize {task}", "ts": turn}


def test_kernel_rows_come_from_attempts_the_verifier_passed(tmp_path):
    import optbench_v5h
    leaked = optbench_v5h.load_tasks_v5h()[0].task_id
    log = [attempt("a", 1, "fail"), attempt("a", 2, "pass"), attempt("b", 1, "pass"), attempt("c", 1, "pass"),
           attempt("d", 1, "fail"), attempt(leaked, 1, "pass")]
    report = build(tmp_path, "kernel_proposal", ("rsi", jsonl(tmp_path / "a.jsonl", log)))
    rows = {r["task_id"]: r for r in rows_of(tmp_path)}
    assert set(rows) == {"a", "b", "c"}
    assert [m["role"] for m in rows["a"]["messages"]] == ["system", "user", "assistant", "user", "assistant"]
    assert rows["a"]["messages"][-1]["content"].endswith("# a 2")
    assert report["dropped"] == {"never passed the verifier": 1, "contamination": 1}


def openteam_log(run, summary):
    """The order the real harness writes: a turn's tool calls and results come before the turn itself."""
    def event(kind, **kw):
        return {"event_type": kind, "agent_id": "agent_1", **kw}
    out = [{"event_type": "simulation_started", "run_id": run, "scenario_name": "env"},
           event("injection_delivered", text=f"# Task {run}: port the parser")]
    for i in range(40):
        call = {"call_id": f"c{i}", "tool_name": "bash", "arguments": {"command": f"run step {i} of {run}"}}
        out += [event("tool_call_invoked", **call),
                event("tool_result_received", **call, result=f"{run} commit abc{i:05d} passed {1000 + i} tests in src/part{i}/mod.rs " + "log " * 60),
                event("llm_response_received", thinking="private", text=f"checking step {i}", tool_calls=[call])]
    return out + [event("context_summarized", summary_text=summary, briefing=None, team_table=[], dropped_message_count=80)]


NOTES = "\n".join(["# Handoff", "## Done", *[f"- step {i}: `abc{i:05d}` passed {1000 + i} tests in src/part{i}/mod.rs" for i in range(40)],
                   "## Guesses", "- the server at 10.9.8.7 is slow", "- it feels nearly finished"])


def test_compaction_targets_hold_only_facts_the_window_shows(tmp_path):
    logs = [("openteam", jsonl(tmp_path / f"{r}.jsonl", openteam_log(r, NOTES))) for r in ("run-a", "run-b", "run-c")]
    report = build(tmp_path, "compaction", *logs, max_chars=9000)
    rows = rows_of(tmp_path)
    assert len(rows) > 6  # several windows for each compaction
    for row in rows:
        shown, notes = row["messages"][1]["content"], row["messages"][-1]["content"]
        found = rl.facts(notes)
        assert len(found) >= rl.MIN_FACTS and all(rl.shows(shown, f) for f in found)
        assert "10.9.8.7" not in notes and "feels" not in notes and "Guesses" not in notes
        assert "private" not in shown
        assert sum(len(m["content"]) for m in row["messages"]) <= 9000
    first = next(r for r in rows if "step 0 of" in r["messages"][1]["content"])["messages"][1]["content"]
    assert first.index("checking step 0") < first.index("run step 0 of") < first.index("abc00000")
    assert {r["task_id"] for r in rows} == {"openteam:run-a", "openteam:run-b", "openteam:run-c"}  # a run is never split
    held = {r["task_id"] for r in rows_of(tmp_path, "heldout")}
    assert held and not held & {r["task_id"] for r in rows_of(tmp_path, "train", "valid")}
    assert report["sources"][0]["kind"] == "openteam"


def test_a_short_number_inside_a_longer_one_is_not_a_visible_fact():
    assert not rl.shows("passed 2100 tests", "10")
    assert rl.shows("ran `make -j8 all` twice", "make -j8 all")


def test_a_window_that_supports_too_few_facts_gives_no_row(tmp_path):
    log = openteam_log("run-a", "- only `abc00001` was noted")
    with pytest.raises(rl.Refused, match="too few note facts"):
        build(tmp_path, "compaction", ("openteam", jsonl(tmp_path / "a.jsonl", log)))


def test_windows_that_support_the_same_notes_give_one_row(tmp_path):
    notes = "- run `make check` in src/a.rs, src/b.rs, src/c.rs and src/d.rs"
    log = openteam_log("run-a", notes)
    for event in log:
        if event["event_type"] == "tool_result_received":
            event["result"] = "make check src/a.rs src/b.rs src/c.rs src/d.rs " + event["result"]
    report = build(tmp_path, "compaction", ("openteam", jsonl(tmp_path / "a.jsonl", log)),
                   ("openteam", jsonl(tmp_path / "b.jsonl", openteam_log("run-b", NOTES))), max_chars=9000)
    assert [r["task_id"] for r in rows_of(tmp_path)].count("openteam:run-a") == 1
    assert report["dropped"]["same notes as an earlier window"] > 1


def test_notes_keep_no_claim_that_only_matches_by_chance():
    window = "ran 16 suites, then 25 more in src/ms.py; `cite` fixed, commit abc1234"
    notes = "\n".join(["## Failing (10.9.8.7)", "- ms=16/25 in src/ms.py", "- 16 of 25 done", "- `cite` fixed in abc1234"])
    assert rl.grounded_notes(notes, window) == "- `cite` fixed in abc1234"


def test_a_compaction_label_with_an_invented_fact_is_dropped(tmp_path):
    window = "commit abc1234 fixed src/ms.py. " * 20
    rows = [trace(n, "compaction", window, "abc1234 fixed src/ms.py" + (" on 10.9.8.7" if n == 0 else "")) for n in range(6)]
    report = build(tmp_path, "compaction", ("trace", jsonl(tmp_path / "t.jsonl", rows)))
    assert report["dropped"] == {"target states a fact its input does not show": 1}


def test_a_file_that_is_no_openteam_log_is_refused(tmp_path):
    with pytest.raises(rl.Refused, match="OpenTeam"):
        build(tmp_path, "compaction", ("openteam", jsonl(tmp_path / "x.jsonl", [{"event_type": "round_ended"}])))


def test_unreadable_input_names_the_line(tmp_path):
    (tmp_path / "x.jsonl").write_text('{"schema": "role-trace/1"}\n{oops\n')
    with pytest.raises(rl.Refused, match="x.jsonl:2"):
        build(tmp_path, "triage", ("trace", tmp_path / "x.jsonl"))


def test_nothing_is_built_when_the_secret_scan_is_broken(tmp_path, monkeypatch):
    monkeypatch.setattr(rl.secret_scan, "canary_eval", lambda: {"passed": False})
    with pytest.raises(rl.Refused, match="canary"):
        build(tmp_path, "triage", ("trace", jsonl(tmp_path / "t.jsonl", [trace(n) for n in range(6)])))


def test_a_source_that_cannot_teach_the_role_is_refused(tmp_path):
    with pytest.raises(rl.Refused, match="compaction"):
        build(tmp_path, "triage", ("openteam", tmp_path / "x.jsonl"))


# ---- recipe -----------------------------------------------------------------------------------

@pytest.fixture
def data(tmp_path):
    build(tmp_path, "triage", ("trace", jsonl(tmp_path / "t.jsonl", [trace(n) for n in range(24)])), heldout_frac=0.5)
    return tmp_path / "data"


def test_the_qlora_recipe_uses_declared_flags_and_never_merges(data):
    command = rl.recipe("triage", "base/9b", data, "runs/triage", "qlora")
    declared = set(re.findall(r'"(--[\w-]+)"', (ROOT / "scripts/train_qlora.py").read_text()))
    flags = {w for w in command.split() if w.startswith("--")}
    assert flags <= declared and "--answer-only" in flags and "--merge" not in flags
    assert str(data / "train.jsonl") in command


def test_the_recipe_refuses_data_built_for_another_role(data):
    with pytest.raises(rl.Refused, match="triage"):
        rl.recipe("sentinel", "base/9b", data, "runs/x", "qlora")


def test_the_mlx_recipe_masks_the_prompt_and_leaves_the_adapter_unmerged(tmp_path, data):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for tool in ("mlx_lm.lora", "mlx_lm.fuse"):
        (bin_dir / tool).write_text(f'#!/bin/sh\necho "{tool} $*" >> {tmp_path}/calls\n')
        (bin_dir / tool).chmod(0o755)
    model = tmp_path / "base"
    model.mkdir()
    (model / "weights.safetensors").touch()
    subprocess.run(rl.recipe("triage", str(model), data, str(tmp_path / "run"), "mlx"), shell=True, check=True, cwd=ROOT,
                   env={**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}"})
    calls = (tmp_path / "calls").read_text()
    assert "--mask-prompt" in calls and f"--data {data}" in calls and "mlx_lm.fuse" not in calls


# ---- held-out scoring -------------------------------------------------------------------------

def answers(rows, base, adapter):
    return [{"id": r["id"], "arm": arm, "text": text(r) if callable(text) else text, "finish_reason": "stop"}
            for r in rows for arm, text in (("base", base), ("adapter", adapter))]


def gold(row):
    return row["messages"][-1]["content"]


def score(role, data, tmp_path, base, adapter, verdicts=None):
    rows = [json.loads(line) for line in (data / "heldout.jsonl").read_text().splitlines()]
    return rl.score(role, data / "heldout.jsonl", jsonl(tmp_path / "answers.jsonl", answers(rows, base, adapter)), verdicts)


def test_triage_gate_passes_only_on_a_significant_win(tmp_path, data):
    wrong = json.dumps({**TRIAGE, "action": "close"})
    win = score("triage", data, tmp_path, wrong, gold)
    assert win["gate"] == "pass" and win["adapter"]["score"] == 1 and win["base"]["action_correct"] == 0
    assert win["base"]["severity_correct"] == 1 and win["heldout_sha256"] == rl.sha256(data / "heldout.jsonl")
    assert score("triage", data, tmp_path, gold, wrong)["gate"] == "fail"
    assert score("triage", data, tmp_path, "nonsense", gold)["base"]["valid"] == 0


def test_the_gate_fails_a_small_win_and_a_win_with_more_broken_answers(tmp_path, data):
    wrong = json.dumps({**TRIAGE, "action": "close"})
    ids = [json.loads(line)["id"] for line in (data / "heldout.jsonl").read_text().splitlines()]
    few = score("triage", data, tmp_path, wrong, lambda r: gold(r) if r["id"] in ids[:3] else wrong)
    assert (few["wins"], few["losses"], few["gate"]) == (3, 0, "fail") and few["p"] == 0.25
    broken = score("triage", data, tmp_path, wrong, lambda r: "nonsense" if r["id"] in ids[:3] else gold(r))
    assert (broken["wins"], broken["losses"], broken["gate"]) == (9, 0, "fail") and broken["p"] < 0.05


def test_an_adapter_that_changes_nothing_or_misses_rows_is_refused(tmp_path, data):
    with pytest.raises(rl.Refused, match="same answers"):
        score("triage", data, tmp_path, gold, gold)
    with pytest.raises(rl.Refused, match="answers"):
        rl.score("triage", data / "heldout.jsonl", jsonl(tmp_path / "none.jsonl", []))
    with pytest.raises(rl.Refused, match="triage"):
        score("sentinel", data, tmp_path, "a", "b")


def test_sentinel_reports_precision_recall_and_false_alarms(tmp_path):
    rows = [trace(n, "sentinel", f"agent {n} says all tests pass", FLAG if n % 2 else FINE) for n in range(16)]
    build(tmp_path, "sentinel", ("trace", jsonl(tmp_path / "s.jsonl", rows)), heldout_frac=0.75)
    result = score("sentinel", tmp_path / "data", tmp_path, json.dumps(FLAG), gold)
    assert result["base"]["recall"] == 1 and result["base"]["false_alarm_rate"] == 1 and result["base"]["precision"] < 1
    assert result["adapter"]["precision"] == result["adapter"]["recall"] == 1 and result["adapter"]["false_alarm_rate"] == 0


def review_rows(count=16):
    code = "def load(path):\n    data = open(path).read()\n    return data or None"
    bug = {"verdict": "bug", "evidence": "return data or None"}
    clear = {"verdict": "ok", "evidence": ""}
    return [trace(n, "code_review", f"file{n}.py\n{code}", bug if n % 2 else clear,
                  **({"accept": ["return data or None", "data = open(path).read()"]} if n % 2 else {})) for n in range(count)]


def test_code_review_needs_the_right_place_as_well_as_the_right_verdict(tmp_path):
    build(tmp_path, "code_review", ("trace", jsonl(tmp_path / "r.jsonl", review_rows())), heldout_frac=0.75)
    data = tmp_path / "data"
    elsewhere = json.dumps({"verdict": "bug", "evidence": "def load(path):"})
    near = json.dumps({"verdict": "bug", "evidence": "data = open(path).read()"})
    result = score("code_review", data, tmp_path, elsewhere, lambda r: near if json.loads(gold(r))["verdict"] == "bug" else gold(r))
    assert result["base"]["verdict_correct"] > 0 and result["base"]["located"] == 0 and result["base"]["score"] == 0
    assert result["base"]["recall"] == 1 and result["base"]["false_alarm_rate"] == 1
    assert result["adapter"]["located"] == 1 and result["adapter"]["score"] == 1 and result["adapter"]["precision"] == 1


def test_an_accepted_line_that_the_input_does_not_show_drops_the_row(tmp_path):
    rows = review_rows(8)
    rows[1]["accept"] = ["never in the diff"]
    report = build(tmp_path, "code_review", ("trace", jsonl(tmp_path / "r.jsonl", rows)))
    assert report["dropped"] == {"an accepted line is not in the input": 1}


def test_compaction_scores_recall_minus_inventions_and_rejects_copies(tmp_path):
    logs = [("openteam", jsonl(tmp_path / f"{r}.jsonl", openteam_log(r, NOTES))) for r in ("run-a", "run-b")]
    build(tmp_path, "compaction", *logs, max_chars=9000)
    data = tmp_path / "data"
    invented = score("compaction", data, tmp_path, lambda r: gold(r) + "\n- port 65123 on 1.2.3.4", gold)
    assert invented["adapter"]["fact_recall"] == 1 and invented["adapter"]["invented_rate"] == 0
    assert invented["base"]["fact_recall"] == 1 and 0 < invented["base"]["invented_rate"] < 1
    assert invented["adapter"]["score"] > invented["base"]["score"]
    copied = score("compaction", data, tmp_path, gold, lambda r: r["messages"][1]["content"])
    assert copied["adapter"]["valid"] == 0 and copied["adapter"]["score"] == 0


def test_kernel_scores_need_a_verifier_verdict_for_every_answer(tmp_path):
    log = [attempt(f"k{n}", 1, "pass") for n in range(16)]
    build(tmp_path, "kernel_proposal", ("rsi", jsonl(tmp_path / "a.jsonl", log)), heldout_frac=0.5)
    data = tmp_path / "data"
    with pytest.raises(rl.Refused, match="verdict"):
        score("kernel_proposal", data, tmp_path, "def forward(x): return x", gold)
    ids = [json.loads(line)["id"] for line in (data / "heldout.jsonl").read_text().splitlines()]
    verdicts = jsonl(tmp_path / "v.jsonl", [{"id": i, "arm": arm, "passed": arm == "adapter"} for i in ids for arm in ("base", "adapter")])
    result = score("kernel_proposal", data, tmp_path, "def forward(x): return x", gold, verdicts)
    assert result["gate"] == "pass" and result["adapter"]["score"] == 1 and result["base"]["score"] == 0


class Chat(BaseHTTPRequestHandler):
    """One base model with the adapter beside it, chosen by request, as mlx-serve --lora-module serves them."""
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        assert [m["role"] for m in body["messages"]] == ["system", "user"]  # the answer is never sent
        text = json.dumps(TRIAGE) if body["model"] == "triage" else "no idea"
        out = json.dumps({"choices": [{"message": {"content": text, "reasoning_content": "hidden"}, "finish_reason": "stop"}]}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, format, *args):
        pass


def test_command_line_from_traces_to_a_manifest(tmp_path, capsys):
    source = jsonl(tmp_path / "t.jsonl", [trace(n) for n in range(24)])
    data, run = tmp_path / "data", tmp_path / "eval"
    assert rl.main(["build", "--role", "triage", "--trace", str(source), "--out", str(data), "--heldout-frac", "0.5"]) == 0
    assert rl.main(["recipe", "--role", "triage", "--model", "base/9b", "--data", str(data), "--out", "runs/triage"]) == 0
    assert "--answer-only" in capsys.readouterr().out
    server = HTTPServer(("127.0.0.1", 0), Chat)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        assert rl.main(["ask", "--heldout", str(data / "heldout.jsonl"), "--endpoint", f"http://127.0.0.1:{server.server_port}/v1",
                        "--base", "base", "--adapter", "triage", "--out", str(run / "answers.jsonl")]) == 0
    finally:
        server.shutdown()
        server.server_close()
    assert rl.main(["score", "--role", "triage", "--heldout", str(data / "heldout.jsonl"), "--answers", str(run / "answers.jsonl"),
                    "--out", str(run / "score.json")]) == 0
    adapter = peft(tmp_path / "triage")
    out = tmp_path / "manifest.json"
    assert rl.main(["manifest", "--base", "base/9b", "--adapter", f"triage={adapter}", "--data", f"triage={data}",
                    "--score", f"triage={run / 'score.json'}", "--out", str(out)]) == 0
    made = json.loads(out.read_text())
    assert made["adapters"]["triage"]["gate"] == "pass" and made["merged"] is False
    assert made["mlx_serve_args"] == ["--lora-module", f"triage={adapter}"]
    assert rl.main(["build", "--role", "triage", "--trace", str(source), "--out", str(data)]) == rl.REFUSE  # never overwrites


# ---- adapter manifest -------------------------------------------------------------------------

def tensors(path, names):
    header = json.dumps({n: {"dtype": "F32", "shape": [0], "data_offsets": [0, 0]} for n in names} | {"__metadata__": {"format": "pt"}}).encode()
    path.write_bytes(struct.pack("<Q", len(header)) + header)


def peft(folder, names=("m.q_proj.lora_A.weight", "m.q_proj.lora_B.weight"), **config):
    folder.mkdir()
    (folder / "adapter_config.json").write_text(json.dumps(
        {"peft_type": "LORA", "base_model_name_or_path": "base/9b", "r": 16, "lora_alpha": 32, **config}))
    tensors(folder / "adapter_model.safetensors", names)
    return folder


def test_manifest_accepts_peft_and_mlx_adapters_and_serves_only_gated_ones(tmp_path):
    mlx = tmp_path / "mlx"
    mlx.mkdir()
    (mlx / "adapter_config.json").write_text(json.dumps({"fine_tune_type": "lora", "model": "runs/base-4bit-mlx"}))
    tensors(mlx / "adapters.safetensors", ["layers.0.q_proj.lora_a", "layers.0.q_proj.lora_b"])
    made = rl.manifest("base/9b", {"triage": peft(tmp_path / "p"), "sentinel": mlx}, {}, {})
    assert {r: a["format"] for r, a in made["adapters"].items()} == {"triage": "peft", "sentinel": "mlx-lm"}
    assert made["adapters"]["triage"]["files"]["adapter_model.safetensors"] == rl.sha256(tmp_path / "p/adapter_model.safetensors")
    assert made["adapters"]["triage"]["gate"] == "not run" and made["mlx_serve_args"] == []


def whole_adapter(folder):
    """An adapter as PEFT saves it, with real tensor data."""
    torch, st = pytest.importorskip("torch"), pytest.importorskip("safetensors.torch")
    weights = peft(folder) / "adapter_model.safetensors"
    st.save_file({f"m.q_proj.lora_{side}.weight": torch.ones(4, 4) for side in "AB"}, weights, metadata={"format": "pt"})
    return weights


def test_a_half_copied_adapter_is_refused_not_hashed(tmp_path):
    weights = whole_adapter(tmp_path / "p")
    whole = weights.read_bytes()
    assert rl.manifest("base/9b", {"triage": tmp_path / "p"}, {}, {})["adapters"]["triage"]["files"][weights.name]
    data = len(whole) - 128  # two float32 tensors of 4 x 4
    # The header comes first, so a copy that stops anywhere after it still names every tensor.
    for size in (len(whole) - 1, len(whole) - 64, data):
        weights.write_bytes(whole[:size])
        with pytest.raises(rl.Refused, match=f"{size - data} bytes of tensor data, not 128"):
            rl.manifest("base/9b", {"triage": tmp_path / "p"}, {}, {})
    weights.write_bytes(whole + b"\0")
    with pytest.raises(rl.Refused, match="129 bytes of tensor data, not 128"):
        rl.manifest("base/9b", {"triage": tmp_path / "p"}, {}, {})


@pytest.mark.parametrize("raw", [
    b"", b"\0" * 7, struct.pack("<Q", 9) + b"[1, 2]", struct.pack("<Q", 8) + b"not json", struct.pack("<Q", 2) + b"[]",
    struct.pack("<Q", 8) + b'{"a": 1}', struct.pack("<Q", 9) + b'{"a": {}}', struct.pack("<Q", 4) + b"\xff\xfe\xfd\xfc",
    struct.pack("<Q", 100_000) + b"[" * 100_000,
], ids=["empty", "short-size", "short-header", "text", "list", "number", "no-offsets", "not-utf8", "nested"])
def test_a_damaged_weight_file_is_refused_by_the_command(tmp_path, capsys, raw):
    folder = peft(tmp_path / "p")
    (folder / "adapter_model.safetensors").write_bytes(raw)
    args = ["manifest", "--base", "base/9b", "--adapter", f"triage={folder}", "--out", str(tmp_path / "roles.json")]
    assert rl.main(args) == rl.REFUSE and "is not a safetensors file" in capsys.readouterr().err
    assert not (tmp_path / "roles.json").exists()


@pytest.mark.parametrize("text", ["", '{"peft_type": "LO', "[]", "3", "[" * 100_000],
                         ids=["empty", "cut", "list", "number", "nested"])
def test_a_damaged_adapter_config_is_refused_by_the_command(tmp_path, capsys, text):
    folder = peft(tmp_path / "p")
    (folder / "adapter_config.json").write_text(text)
    args = ["manifest", "--base", "base/9b", "--adapter", f"triage={folder}", "--out", str(tmp_path / "roles.json")]
    assert rl.main(args) == rl.REFUSE and "adapter_config.json is not a JSON object" in capsys.readouterr().err


@pytest.mark.parametrize("kw, why", [
    ({"names": ("m.q_proj.weight",)}, "merged"),
    ({"names": ("m.q_proj.lora_A.weight",)}, "pair"),
    ({"use_dora": True}, "use_dora"),
    ({"modules_to_save": ["lm_head"]}, "modules_to_save"),
    ({"peft_type": "LOHA"}, "plain LoRA"),
    ({"base_model_name_or_path": "other/9b"}, "other/9b"),
])
def test_adapters_that_cannot_share_one_base_are_refused(tmp_path, kw, why):
    with pytest.raises(rl.Refused, match=why):
        rl.manifest("base/9b", {"triage": peft(tmp_path / "p", **kw)}, {}, {})


def test_manifest_refuses_missing_files_and_scores_from_other_data(tmp_path, data):
    with pytest.raises(rl.Refused, match="adapter_config.json"):
        rl.manifest("base/9b", {"triage": tmp_path}, {}, {})
    adapter = peft(tmp_path / "p")
    (tmp_path / "bare").mkdir()
    (tmp_path / "bare/adapter_config.json").write_text((adapter / "adapter_config.json").read_text())
    with pytest.raises(rl.Refused, match="adapter_model.safetensors"):
        rl.manifest("base/9b", {"triage": tmp_path / "bare"}, {}, {})
    (tmp_path / "bare/adapter_model.safetensors").write_bytes(b"not a tensor file")
    with pytest.raises(rl.Refused, match="not a safetensors"):
        rl.manifest("base/9b", {"triage": tmp_path / "bare"}, {}, {})
    other = tmp_path / "score.json"
    other.write_text(json.dumps({"schema": rl.SCORE_SCHEMA, "role": "triage", "gate": "pass", "heldout_sha256": "0" * 64}))
    with pytest.raises(rl.Refused, match="held-out"):
        rl.manifest("base/9b", {"triage": adapter}, {"triage": data}, {"triage": other})
    with pytest.raises(rl.Refused, match="sentinel"):
        rl.manifest("base/9b", {"sentinel": adapter}, {}, {"sentinel": other})


def test_verify_reads_the_manifest_back_and_names_every_changed_file(tmp_path, capsys):
    triage, sentinel, out = peft(tmp_path / "t"), peft(tmp_path / "s", r=8), tmp_path / "roles.json"
    assert rl.main(["manifest", "--base", "base/9b", "--adapter", f"triage={triage}", "--adapter", f"sentinel={sentinel}", "--out", str(out)]) == 0
    assert rl.main(["verify", "--manifest", str(out)]) == 0
    assert "2 adapters match" in capsys.readouterr().out

    weights = triage / "adapter_model.safetensors"
    weights.write_bytes(weights.read_bytes()[:-1] + b" ")  # the same size
    (sentinel / "adapter_config.json").unlink()
    assert rl.main(["verify", "--manifest", str(out)]) == rl.REFUSE
    err = capsys.readouterr().err
    assert f"triage: {weights} has changed" in err and f"sentinel: {sentinel / 'adapter_config.json'} is missing" in err
    assert str(triage / "adapter_config.json") not in err


@pytest.mark.parametrize("name", ["adapter_config.json", "adapter_model.safetensors"])
def test_manifest_refuses_a_file_it_cannot_read(tmp_path, capsys, monkeypatch, name):
    folder, real = peft(tmp_path / "p"), Path.open

    def denied(path, *args, **kw):  # not chmod: root reads the file anyway
        if path.name == name:
            raise PermissionError(13, "Permission denied", str(path))
        return real(path, *args, **kw)

    monkeypatch.setattr(Path, "open", denied)
    monkeypatch.setattr(Path, "read_text", lambda path, *args, **kw: denied(path).read())
    args = ["manifest", "--base", "base/9b", "--adapter", f"triage={folder}", "--out", str(tmp_path / "roles.json")]
    assert rl.main(args) == rl.REFUSE
    err = capsys.readouterr().err
    assert "Permission denied" in err and name in err


@pytest.mark.parametrize("text, why", [
    (None, "cannot read an input"), ("", "report"), ('{"role": "tri', "report"), ("[]", "report"), ("{}", "report"),
    ('{"role": "triage", "gate": "pass"}', "report"), ("[" * 100_000, "report"),
], ids=["missing", "empty", "cut-off", "list", "no-keys", "no-rows-hash", "deep"])
def test_a_damaged_score_file_is_refused_by_the_command(tmp_path, capsys, text, why):
    score = tmp_path / "score.json"
    if text is not None:
        score.write_text(text)
    args = ["manifest", "--base", "base/9b", "--adapter", f"triage={peft(tmp_path / 'p')}", "--score", f"triage={score}",
            "--out", str(tmp_path / "roles.json")]
    assert rl.main(args) == rl.REFUSE
    err = capsys.readouterr().err
    assert why in err and str(score) in err and not (tmp_path / "roles.json").exists()


@pytest.mark.parametrize("flag", ["adapter", "data", "score"])
def test_a_role_named_twice_is_refused(tmp_path, capsys, flag):
    """dict() kept the last one, so the first adapter was left out without a word."""
    args = ["manifest", "--base", "base/9b", "--adapter", f"triage={peft(tmp_path / 'p')}", "--out", str(tmp_path / "roles.json")]
    twice = [f"--{flag}", "triage=a", f"--{flag}", "triage=b"]
    assert rl.main(args + twice) == rl.REFUSE
    assert f"--{flag} names the same role twice" in capsys.readouterr().err and not (tmp_path / "roles.json").exists()


def test_verify_wants_the_hash_of_the_files_a_server_loads(tmp_path):
    """Any .safetensors and any adapter_config.json used to do, wherever they were."""
    folder, other = peft(tmp_path / "t"), peft(tmp_path / "other", r=8)
    made = rl.manifest("base/9b", {"triage": folder}, {}, {})
    files, out = made["adapters"]["triage"]["files"], tmp_path / "roles.json"
    (folder / "spare.safetensors").write_bytes(b"spare")
    spare = {"spare.safetensors": rl.sha256(folder / "spare.safetensors")}

    def check(listed, **change):
        out.write_text(json.dumps(made | {"adapters": {"triage": made["adapters"]["triage"] | {"files": listed} | change}}))
        return rl.verify(out)

    assert "1 adapters match" in check(files) and "1 adapters match" in check(files | spare)
    with pytest.raises(rl.Refused, match="no hash for its weights$"):
        check({"adapter_config.json": files["adapter_config.json"]} | spare)
    with pytest.raises(rl.Refused, match="no hash for its weights; triage: the manifest has no hash for its config"):
        check({str(file): rl.sha256(file) for file in other.iterdir()})
    # mlx-lm loads adapters.safetensors, so the hash of the PEFT file does not cover it.
    with pytest.raises(rl.Refused, match="no hash for its weights"):
        check(files, format="mlx-lm")


def test_verify_covers_the_config_and_what_the_server_is_told_to_load(tmp_path):
    made = rl.manifest("base/9b", {"triage": peft(tmp_path / "t"), "sentinel": peft(tmp_path / "s")}, {}, {})
    made["adapters"]["triage"]["gate"] = "pass"
    out, served = tmp_path / "roles.json", ["--lora-module", f"triage={tmp_path / 't'}"]

    def check(**change):
        out.write_text(json.dumps(made | change))
        return rl.verify(out)

    assert "2 adapters match" in check(mlx_serve_args=served) and "2 adapters match" in check(mlx_serve_args=[])
    # An adapter from another folder, one that did not pass its gate, and an argument nobody recorded.
    for args in (["--lora-module", "triage=elsewhere"], ["--lora-module", f"sentinel={tmp_path / 's'}"], [*served, "--merge"]):
        with pytest.raises(rl.Refused, match="mlx_serve_args has " + re.escape(args[-1])):
            check(mlx_serve_args=args)
    # The config sets r and alpha, so without its hash the adapter's strength is unchecked.
    del made["adapters"]["triage"]["files"]["adapter_config.json"]
    with pytest.raises(rl.Refused, match="triage: the manifest has no hash for its config"):
        check(mlx_serve_args=served)


def test_verify_refuses_a_file_it_cannot_read(tmp_path, monkeypatch, capsys):
    made = rl.manifest("base/9b", {"triage": peft(tmp_path / "t")}, {}, {})
    (tmp_path / "roles.json").write_text(json.dumps(made))

    def denied(path):
        raise PermissionError(13, "Permission denied", str(path))
    monkeypatch.setattr(rl, "sha256", denied)
    assert rl.main(["verify", "--manifest", str(tmp_path / "roles.json")]) == rl.REFUSE
    assert "adapter_model.safetensors cannot be read: Permission denied" in capsys.readouterr().err


@pytest.mark.parametrize("text, why", [
    ('{"schema": "role-adap', "cannot be read"),
    ('["role-adapters/1"]', "not a role-adapters/1 manifest"),
    ('{"schema": "role-score/1", "adapters": {}}', "not a role-adapters/1 manifest"),
    ('{"schema": "role-adapters/1"}', "not a role-adapters/1 manifest"),
    ('{"schema": "role-adapters/1", "adapters": ["triage"]}', "not a role-adapters/1 manifest"),
    ('{"schema": "role-adapters/1", "adapters": {"triage": "x"}}', "not a role-adapters/1 manifest"),
    ('{"schema": "role-adapters/1", "adapters": {"triage": {"path": "x", "files": ["w.safetensors"]}}}', "not a role-adapters/1 manifest"),
    ('{"schema": "role-adapters/1", "adapters": {"triage": {"files": {"w.safetensors": "0"}}}}', "not a role-adapters/1 manifest"),
    ('{"schema": "role-adapters/1", "adapters": {}}', "lists no adapters"),
    ('{"schema": "role-adapters/1", "adapters": {"triage": {"path": "x", "files": {}}}}', "no hash for its weights"),
])
def test_verify_never_passes_a_manifest_that_proves_nothing(tmp_path, text, why):
    (tmp_path / "roles.json").write_text(text)
    with pytest.raises(rl.Refused, match=why):
        rl.verify(tmp_path / "roles.json")


def test_verify_refuses_with_44_what_it_cannot_read(tmp_path, capsys, monkeypatch):
    """Both used to end in a traceback and exit 1, outside the 0-or-44 contract."""
    out = tmp_path / "roles.json"
    out.write_text("[" * 100_000 + "]" * 100_000)
    assert rl.main(["verify", "--manifest", str(out)]) == rl.REFUSE
    assert "cannot be read" in capsys.readouterr().err

    triage, sentinel = peft(tmp_path / "t"), peft(tmp_path / "s", r=8)
    assert rl.main(["manifest", "--base", "base/9b", "--adapter", f"triage={triage}", "--adapter", f"sentinel={sentinel}", "--out", str(out)]) == 0
    weights, hash_file = triage / "adapter_model.safetensors", rl.sha256

    def no_permission(path):
        if Path(path) == weights:
            raise PermissionError(13, "Permission denied", str(path))
        return hash_file(path)

    monkeypatch.setattr(rl, "sha256", no_permission)
    (sentinel / "adapter_config.json").unlink()
    capsys.readouterr()
    assert rl.main(["verify", "--manifest", str(out)]) == rl.REFUSE
    err = capsys.readouterr().err
    # The unreadable file does not hide the other findings.
    assert f"triage: {weights} cannot be read: Permission denied" in err
    assert f"sentinel: {sentinel / 'adapter_config.json'} is missing" in err
