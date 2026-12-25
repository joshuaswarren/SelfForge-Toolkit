"""Wiring tests: OptBench-Apple in the Gen-8 gates that consume it (#15978).

  gen8_dataset_hygiene  --bench-apple keeps the split out of training corpora
  bench_gen7_dense_vs_moe  optbench_apple_heldout leg next to coding_canary / general_battery
  optbench_v5_confirm   --apple-leg paired promotion decision

Run: python3 -m pytest tests/test_optbench_apple_wiring.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import bench_gen7_dense_vs_moe as h2h  # noqa: E402
import gen8_dataset_hygiene as hy  # noqa: E402
import gen8_promotion_gate as gate  # noqa: E402
import optbench_apple as public_apple  # noqa: E402
import optbench_apple_heldout as apple  # noqa: E402
import optbench_apple_hf as hf  # noqa: E402
import optbench_v5_confirm as confirm  # noqa: E402
import publish_optbench_apple as publish  # noqa: E402
import token_accounting as ta  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
TASKS = {t.task_id: t for t in apple.load_tasks_apple()}


# ---------------------------------------------------------------------------
# hygiene firewall
# ---------------------------------------------------------------------------

def test_bench_apple_covers_every_task_and_knowledge_item():
    bench = hy.bench_apple_heldout()
    assert bench["name"] == "optbench-apple-heldout"
    assert bench["ids"] == frozenset({t.task_id.lower() for t in apple.load_tasks_apple()}
                                     | {k["id"].lower() for k in apple.APPLE_KNOWLEDGE})
    assert bench["docs"] == 20 * 4 + 24 * 3          # spec/ref/twin/prompt + question/question+options/why
    assert not {"8", "512"} & set(bench["short_docs"])   # no bare numeric option is a short doc
    assert bench["grams"]


def test_hygiene_quarantines_a_leaked_apple_spec_question_and_answer(tmp_path):
    clean = {"id": "row-clean", "prompt": "Explain unified memory on Apple Silicon in two sentences.",
             "response": "CPU and GPU share one memory pool, so copies are avoidable."}
    leaks = [
        {"id": "row-spec", "prompt": TASKS["apl-hld-008"].spec, "response": "x"},
        {"id": "row-prompt", "prompt": apple.task_prompt(TASKS["apl-hld-015"])[:400], "response": "x"},
        {"id": "row-knw-q", "prompt": apple.APPLE_KNOWLEDGE[8]["question"] + " " + apple.APPLE_KNOWLEDGE[8]["options"][1],
         "response": "x"},
        {"id": "row-knw-a", "prompt": "x", "response": apple.APPLE_KNOWLEDGE[16]["why"]},
        {"id": "apl-hld-003", "prompt": "y", "response": "z"},      # task id alone is a hit
    ]
    trace = tmp_path / "traces.jsonl"
    trace.write_text("".join(json.dumps(r) + "\n" for r in [clean, *leaks]))
    report = hy.run_hygiene([trace], {"optbench-apple-heldout": hy.bench_apple_heldout()}, near_dedup=False)
    assert report["counts"]["clean"] == 1 and report["counts"]["contaminated"] == 5
    assert report["benches"]["optbench-apple-heldout"]["hits"] == 5
    assert {c["hits"][0]["bench"] for c in report["contamination"]} == {"optbench-apple-heldout"}
    assert "apl-hld-003" in {c["task_ids"][0] for c in report["contamination"] if c["task_ids"]}
    assert report["clean"][0]["id"] == "row-clean"


def test_apple_specialist_training_corpus_is_clean_against_the_held_out_split():
    """The other direction: the shipped Apple Silicon specialist pairs are training
    data, so none of them may overlap an OptBench-Apple spec or knowledge item."""
    corpus = ROOT / "data" / "applesilicon_m5m6_specialist_pairs.jsonl"
    if not corpus.is_file():
        pytest.skip("specialist corpus not present")
    rows = [json.loads(ln) for ln in corpus.read_text().splitlines() if ln.strip()]
    assert rows and all(hy.row_text(r) for r in rows)
    report = hy.run_hygiene([corpus], {"optbench-apple-heldout": hy.bench_apple_heldout()}, near_dedup=False)
    assert report["counts"]["contaminated"] == 0, report["contamination"]
    assert report["benches"]["optbench-apple-heldout"]["hits"] == 0


def test_hygiene_cli_accepts_bench_apple(tmp_path, capsys):
    trace = tmp_path / "t.jsonl"
    trace.write_text(json.dumps({"id": "a", "prompt": "unrelated kernel trace text"}) + "\n")
    rc = hy.main(["--traces", str(trace), "--bench-apple", "--out-dir", str(tmp_path / "out")])
    assert "1/1 clean" in capsys.readouterr().out
    assert rc == 0 and "optbench-apple-heldout" in json.loads((tmp_path / "out" / "report.json").read_text())["benches"]


# ---------------------------------------------------------------------------
# head-to-head harness leg
# ---------------------------------------------------------------------------

def _args(**over):
    base = dict(apple_min_pass=16, apple_min_knowledge=0.8, leg_timeout=60.0)
    base.update(over)
    return SimpleNamespace(**base)


def test_h2h_metrics_and_legs_include_optbench_apple_heldout():
    keys = [k for k, _, _ in h2h.METRICS]
    assert "optbench_apple_heldout" in keys
    assert keys.index("optbench_apple_heldout") < keys.index("general_battery")   # beside the canary + general legs
    assert h2h.leg_optbench_apple_heldout in h2h.LEGS


def test_h2h_leg_parses_apple_summary(monkeypatch, tmp_path):
    summary = {"schema": apple.SCHEMA_RUN, "tasks": {"n": 20, "passed": 17, "by_domain": {"ane_mil_coreml": {"n": 6, "passed": 5}}},
               "knowledge": {"n": 24, "passed": 21, "score": 0.875},
               "total_tokens_to_solve": {"total_tokens": 1234, "solved": 38}}
    seen = {}

    def runner(cmd, out_json, timeout, schema=None):
        seen["cmd"], seen["schema"] = cmd, schema
        out_json.write_text(json.dumps(summary))
        return 1, json.loads(out_json.read_text()), ""

    monkeypatch.setattr(h2h, "_script", lambda name: Path(name) if name == "optbench_apple_heldout.py" else None)
    monkeypatch.setattr(h2h, "run_receipt_leg", runner)
    out = h2h.leg_optbench_apple_heldout({"key": "dense", "base_url": "u", "model": "m"}, _args(), tmp_path, {"optbench_apple_heldout"})
    cell = out["optbench_apple_heldout"]
    assert cell["status"] == "measured" and (cell["value"], cell["of"]) == (17, 20)
    assert cell["knowledge_score"] == 0.875 and cell["knowledge_of"] == 24
    assert cell["by_domain"]["ane_mil_coreml"] == {"n": 6, "passed": 5}
    assert cell["total_tokens_to_solve"]["total_tokens"] == 1234
    assert seen["schema"] == apple.SCHEMA_RUN
    cmd = seen["cmd"]
    assert cmd[cmd.index("--endpoint") + 1] == "u" and cmd[cmd.index("--model") + 1] == "m"
    assert cmd[cmd.index("--min-pass") + 1] == "16" and cmd[cmd.index("--min-knowledge") + 1] == "0.8"
    assert cmd[cmd.index("--out") + 1].endswith("dense-optbench-apple-heldout.jsonl")
    assert h2h.fmt_metric("optbench_apple_heldout", cell) == "17/20"
    # deselected / missing script / bad receipt
    assert h2h.leg_optbench_apple_heldout({"key": "d", "base_url": "u", "model": "m"}, _args(), tmp_path, set()) == {}
    monkeypatch.setattr(h2h, "_script", lambda name: None)
    cell = h2h.leg_optbench_apple_heldout({"key": "d", "base_url": "u", "model": "m"}, _args(), tmp_path, {"optbench_apple_heldout"})["optbench_apple_heldout"]
    assert cell == {"status": "skipped", "reason": "scripts/optbench_apple_heldout.py missing"}
    monkeypatch.setattr(h2h, "_script", lambda name: Path(name))
    monkeypatch.setattr(h2h, "run_receipt_leg", lambda *a, **k: (1, None, "receipt schema mismatch"))
    cell = h2h.leg_optbench_apple_heldout({"key": "d", "base_url": "u", "model": "m"}, _args(), tmp_path, {"optbench_apple_heldout"})["optbench_apple_heldout"]
    assert cell == {"status": "failed", "reason": "receipt schema mismatch"}


def test_h2h_selfcheck_lists_the_apple_leg(capsys):
    assert h2h.main(["--selfcheck"]) == 0
    out = capsys.readouterr().out
    assert "optbench_apple_heldout" in out and "ready" in out


# ---------------------------------------------------------------------------
# holdout confirmation runner leg
# ---------------------------------------------------------------------------

def _chat(task_answers, knowledge_answers):
    def chat(messages, toks):
        content = messages[0]["content"]
        if "architecture knowledge check" in content:
            body = "```json\n" + json.dumps(knowledge_answers) + "\n```"
        else:
            task = TASKS[content.split()[3]]
            body = "```json\n" + json.dumps(task_answers(task)) + "\n```"
        return body, ta.TokenSample(100, 50, 0, 150, estimated=False), 0.01
    return chat


def test_leg_default_http_path_routes_through_v5_chat_with_usage(tmp_path, monkeypatch):
    """Without a chat_fn injection, the leg must go through the shared
    OpenAI-compatible helper (endpoint, model and max_tokens included)."""
    import optbench_v5_eval as v5eval

    calls = []

    def fake_chat(endpoint, model, messages, max_tokens):
        content = messages[0]["content"]
        calls.append((endpoint, model, max_tokens, content[:24]))
        if "architecture knowledge check" in content:
            body = "```json\n" + json.dumps({k["id"]: k["answer"] for k in apple.APPLE_KNOWLEDGE}) + "\n```"
        else:
            task = TASKS[content.split()[3]]
            body = "```json\n" + json.dumps({"source": task.ref_impl, "python_twin": task.ref_python}) + "\n```"
        return body, ta.TokenSample(120, 400, 0, 520, estimated=False), 0.4

    monkeypatch.setattr(v5eval, "chat_with_usage", fake_chat)
    out = tmp_path / "rows.jsonl"
    run = apple.run_apple_leg("http://stub:9/v1", "gen8-m", out)   # no chat_fn -> default path
    assert {c[0] for c in calls} == {"http://stub:9/v1"} and {c[1] for c in calls} == {"gen8-m"}
    assert {c[2] for c in calls} == {4096} and len(calls) == 21    # 20 tasks + knowledge
    assert run["summary"]["floor"]["ok"] and run["summary"]["tasks"]["passed"] == 20
    assert run["summary"]["knowledge"]["total_tokens"] == 520
    # the receipt is 44 rows: 20 task rows + 24 knowledge rows (one reply, itemised)
    rows = [json.loads(ln) for ln in out.read_text().splitlines() if ln.strip()]
    task_rows = [r for r in rows if r["backend"] != "knowledge"]
    assert len(rows) == 44 and len(task_rows) == 20
    assert task_rows[0]["prompt_tokens"] == 120 and task_rows[0]["tokens_estimated"] is False
    assert task_rows[0]["license"] == apple.LICENSE_ID and task_rows[0]["split"] == apple.APPLE_SPLIT
    assert sum(r["solved"] for r in rows if r["backend"] == "knowledge") == 24
    assert run["summary"]["schema"] == apple.SCHEMA_RUN


def test_confirm_apple_leg_pairs_and_applies_floors(tmp_path):
    right = lambda task: {"source": task.ref_impl, "python_twin": task.ref_python}  # noqa: E731
    wrong = lambda task: {"source": "x", "python_twin": task.ref_python}            # noqa: E731
    perfect = {k["id"]: k["answer"] for k in apple.APPLE_KNOWLEDGE}
    leg = confirm.run_apple_confirm_leg(
        "http://unused", "cand", "http://unused", "base", tmp_path,
        cand_chat_fn=_chat(right, perfect), base_chat_fn=_chat(wrong, {}))
    d = leg["decision"]
    assert d["ok"] and d["n_paired"] == 44 and d["expect_n"] == 44
    assert d["b_cand_only"] == 44 and d["c_base_only"] == 0
    assert d["apple_floor"]["ok"] and d["knowledge"]["score"] == 1.0
    assert leg["meta"]["tasks"]["passed"] == 20
    assert (tmp_path / "cand-optbench-apple-heldout.jsonl").is_file() and (tmp_path / "base-optbench-apple-heldout.jsonl").is_file()
    # candidate ties the baseline on every item but sits below the knowledge floor
    leg = confirm.run_apple_confirm_leg(
        "http://unused", "cand", "http://unused", "base", tmp_path / "tie",
        cand_chat_fn=_chat(right, {}), base_chat_fn=_chat(right, {}))
    d = leg["decision"]
    assert d["apple_floor"]["tasks_ok"] and not d["apple_floor"]["knowledge_ok"]
    assert not d["ok"] and any("optbench_apple_heldout knowledge 0.0 below floor" in r for r in d["reasons"])
    # a significant paired loss never promotes, floor or not
    leg = confirm.run_apple_confirm_leg(
        "http://unused", "cand", "http://unused", "base", tmp_path / "loss",
        cand_chat_fn=_chat(wrong, {}), base_chat_fn=_chat(right, perfect))
    assert not leg["decision"]["ok"] and leg["decision"]["c_base_only"] == 44
    report = confirm.build_report({"optbench_apple_heldout": leg}, candidate_model="cand", baseline_model="base", meta={})
    assert report["promoted"] is False
    md = confirm.report_markdown(report)
    assert "| optbench_apple_heldout | 44 |" in md


def test_confirm_cli_knows_the_apple_flags(capsys):
    endpoints = ["--candidate-endpoint", "u", "--candidate-model", "c",
                 "--baseline-endpoint", "u", "--baseline-model", "b", "--out-dir", "/tmp/never-written"]
    with pytest.raises(SystemExit) as exc:
        confirm.main(endpoints)
    assert exc.value.code == 2
    assert "--apple-leg" in capsys.readouterr().err          # named as a task-source option
    with pytest.raises(SystemExit) as exc:
        confirm.main([*endpoints, "--apple-leg", "--apple-min-pass", "x"])
    assert exc.value.code == 2
    assert "apple-min-pass" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# HF packager + publish gate boundaries
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=False)
def _fake_parquet(monkeypatch):
    """pyarrow is optional; the staging tree is the thing under test."""
    monkeypatch.setattr(hf, "_write_parquet",
                        lambda tasks, path: path.write_bytes(b"parquet-bytes"))


def test_hf_validator_flags_non_object_jsonl_rows(tmp_path):
    """A corrupt line in a staged export is a named issue, not an
    AttributeError inside the publish gate."""
    p = tmp_path / "data.jsonl"
    p.write_text(json.dumps(public_apple.load_tasks_apple()[0].to_public_row())
                 + "\nnull\n[1]\n")
    check = hf.validate_public_jsonl(p)
    assert not check["ok"]
    assert sum("row is not a JSON object" in i for i in check["issues"]) == 2
    clean = tmp_path / "good.jsonl"
    public_apple.export_public_jsonl(public_apple.load_tasks_apple(), clean)
    assert hf.validate_public_jsonl(clean)["issues"] == []


def test_hf_validator_flags_a_shapes_json_that_is_not_a_list():
    """``shapes_json: "{}"`` parses to JSON, so the old check silently
    validated the row; a non-list is now a schema failure."""
    row = public_apple.load_tasks_apple()[0].to_public_row()
    for bad in ("{}", "3", '"[1, 2]"'):
        assert any("shapes_json" in i
                   for i in hf.validate_task_row({**row, "shapes_json": bad})), bad
    assert hf.validate_task_row(row) == []


def test_hf_result_row_validator_reports_garbage_token_counts(tmp_path):
    """Non-numeric token fields must come back as issues, never as a
    TypeError from the prompt+completion coverage check."""
    issues = hf.validate_result_row({"task_id": "oa-pub-001", "solved": True,
                                     "prompt_tokens": "x", "completion_tokens": 1,
                                     "total_tokens": 5})
    assert issues and all("token" in i for i in issues)


def test_hf_export_refuses_a_stale_staging_dir(tmp_path, _fake_parquet):
    """MANIFEST.json hashes every file under the staging dir, so a leftover
    task dir from an earlier export would ship to the hub unnoticed."""
    stale = tmp_path / "stage"
    (stale / "tasks" / "oa-pub-999").mkdir(parents=True)
    (stale / "tasks" / "oa-pub-999" / "prompt.md").write_text("STALE LEAK")
    with pytest.raises(ValueError, match="clean directory"):
        hf.export_hf_dataset(stale)
    strays = tmp_path / "strays"
    (strays / "data").mkdir(parents=True)
    (strays / "data" / "leftover.parquet").write_text("x")
    with pytest.raises(ValueError, match="clean directory"):
        hf.export_hf_dataset(strays)
    # a clean dir stages fine, and re-staging into the same dir stays green
    clean = tmp_path / "clean"
    assert hf.export_hf_dataset(clean)["validation_ok"] is True
    manifest = json.loads((clean / "MANIFEST.json").read_text())
    assert not [k for k in manifest["files"] if "999" in k]
    assert hf.export_hf_dataset(clean)["validation_ok"] is True


def test_publish_gate_reports_a_refused_staging_dir_without_a_traceback(tmp_path, capsys):
    """A reused export dir with a stale task dir fails the gate with exit 2
    and a message; it never uploads and never tracebacks."""
    out = tmp_path / "exports"
    (out / "tasks" / "oa-pub-999").mkdir(parents=True)
    assert publish.main(["--out", str(out)]) == 2
    err = capsys.readouterr().err
    assert "clean directory" in err and "Traceback" not in err


# ---------------------------------------------------------------------------
# the composed gate names all four legs
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# the composed gate names all four legs
# ---------------------------------------------------------------------------

def test_gate_leg_names_match_the_issue():
    assert gate.LEGS == ("optbench_v5h", "coding_canary_50", "general_5", "optbench_apple_heldout")
    assert gate.LEG_SIZES == {"optbench_v5h": 42, "coding_canary_50": 50, "general_5": 5, "optbench_apple_heldout": 44}
    assert "OptBench-Apple held-out" in gate.LEG_LABELS["optbench_apple_heldout"]
