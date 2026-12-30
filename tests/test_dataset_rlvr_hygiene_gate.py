"""One lightweight offline test file for the six WB #343 gates."""
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

from scripts import dataset_rlvr_hygiene_gate as gate

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "dataset_rlvr_hygiene_gate.py"
BENCH_TEXT = "one two three four five six seven eight nine ten eleven twelve thirteen fourteen"
CODE = "def add_one(x):\n    return x + 1\n"
BASE = {"prompt": "Explain this small numerics example.", "response": "The answer is twelve."}


def _receipt(**updates):
    return {"receipt_id": "r1", "artifact_sha256": hashlib.sha256(CODE.encode()).hexdigest(),
            "kind": "compiler", "status": "pass", "executed": True, "exit_code": 0,
            "tool": "clang", **updates}


def _code_row(**extra):
    return {"kind": "sft", "prompt": "Write one small function.", "response": f"```python\n{CODE}```",
            "verification_status": "regex-only", "receipt_id": "r1", **extra}


def _jsonl(path, *rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


def _read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _cli(tmp_path, *rows, options=()):
    benchmark = tmp_path / "bench.txt"
    benchmark.write_text(BENCH_TEXT, encoding="utf-8")
    source = _jsonl(tmp_path / "training.jsonl", *rows)
    out = tmp_path / "audit"
    result = subprocess.run([sys.executable, str(SCRIPT), "--input", str(source), "--bench", str(benchmark),
                             "--out-dir", str(out), *options], capture_output=True, text=True, timeout=75)
    return result, out


@pytest.mark.parametrize("changes", [{"executed": False}, {"status": "fail"}, {"exit_code": False},
                                      {"tool": "regex"}, {"artifact_sha256": "0" * 64}, {"kind": "gpu"}])
def test_unverified_code_requires_an_executed_matching_positive_receipt(changes):
    disposition, reasons, *_ = gate.evaluate_row(_code_row(), receipts={"r1": _receipt(**changes)})
    assert disposition == "quarantine" and reasons == ["missing_real_verification_receipt"]


def test_code_receipt_is_external_and_content_bound():
    row = _code_row(verification_receipt=_receipt(), source="training/code")
    assert gate.evaluate_row(row)[0] == "quarantine"
    assert gate.evaluate_row(row, receipts={"r1": _receipt()})[0] == "clean"
    assert gate.evaluate_row(row, receipts={"r1": _receipt(kind="gpu", tool="runner", device="fixture-gpu")})[0] == "clean"
    row["response"] = row["response"].replace("+ 1", "+ 2")
    assert gate.evaluate_row(row, receipts={"r1": _receipt()})[0] == "quarantine"


def test_negative_provenance_is_not_masked_by_top_level_status():
    row = _code_row(verification_status="pass", meta={"compile_status": "uncompiled"})
    assert "missing_real_verification_receipt" in gate.evaluate_row(row)[1]
    claimed = _code_row(verification_status="pass", response=f"This was not compiled.\n```python\n{CODE}```")
    assert "missing_real_verification_receipt" in gate.evaluate_row(claimed)[1]
    assert gate.evaluate_row(claimed, receipts={"r1": _receipt()})[0] == "clean"
    two_blocks = claimed | {"response": claimed["response"] + "\n```python\nother_source()\n```"}
    assert gate.evaluate_row(two_blocks, receipts={"r1": _receipt()})[0] == "quarantine"


@pytest.mark.parametrize("extra", [{"rejected_status": "ENV_FAIL"}, {"metadata": {"sandbox_collapsed": True}},
                                  {"rejected": {"content": "wrong", "error": "ModuleNotFoundError: fixture"}}])
def test_environment_failures_are_neither_dpo_training_nor_model_rejection(extra):
    row = {"prompt": "Question", "chosen": "Right", "rejected": "Wrong", **extra}
    disposition, reasons, *_ = gate.evaluate_row(row)
    assert (disposition, reasons) == ("env_fail", ["environment_failure"])


@pytest.mark.parametrize("snippet", [
    "import sys\nsys.modules['fixture'] = None",
    "import sys as python_sys\npython_sys.modules.setdefault('fixture', None)",
    "from sys import modules as loaded\ndel loaded['fixture']",
    "import sys\nloaded = sys.modules\nloaded['fixture'] = None",
    "with mock.patch.dict('sys.modules', {}):\n    pass",
])
def test_test_bypass_is_refused_in_chosen_or_sft_but_not_dpo_rejected(snippet):
    snippet = f"```python\n{snippet}\n```"
    assert gate.evaluate_row(BASE | {"response": snippet, "passed": True})[1] == ["positive_sys_modules_test_bypass"]
    pair = {"prompt": "Question", "chosen": "Right", "rejected": snippet}
    assert gate.evaluate_row(pair)[0] == "clean"
    assert gate.evaluate_row(pair | {"chosen": snippet, "rejected": "Wrong"}, kind="grpo")[1] == [
        "positive_sys_modules_test_bypass"]


def test_reading_sys_modules_is_not_a_test_bypass():
    assert gate.evaluate_row(BASE | {"response": "import sys\nassert sys.modules.get('x') is None"})[0] == "clean"


@pytest.mark.parametrize(("labels", "reason"), [
    ({"passed": False, "advantage": 0.02}, "failed_grpo_positive_advantage"),
    ({"passed": False, "advantage": 0}, None),
    ({"passed": False, "advantage": -0.02}, None),
    ({"passed": True, "advantage": 0.5}, None),
    ({"passed": "false", "advantage": 0.5}, "invalid_grpo_evidence"),
    ({"passed": False, "advantage": float("inf")}, "invalid_grpo_evidence"),
    ({"passed": False, "advantage": True}, "invalid_grpo_evidence"),
    ({"passed": False, "advantage": 0, "meta": {"passed": True}}, "invalid_grpo_evidence"),
    ({"advantage": 1.0}, "invalid_grpo_evidence"),
])
def test_grpo_invariant_is_strict_and_does_not_coerce(labels, reason):
    disposition, reasons, *_ = gate.evaluate_row({"kind": "grpo", **BASE, **labels})
    assert reasons == ([reason] if reason else [])
    assert disposition == ("quarantine" if reason else "clean")


def test_single_turn_feedback_leak_and_real_multiturn_are_distinct():
    feedback = "The submitted kernel did not pass verification.\nSubmit a corrected implementation."
    assert "single_turn_retry_leak" in gate.evaluate_row(BASE | {"prompt": feedback})[1]
    assert "single_turn_retry_leak" in gate.evaluate_row(BASE | {"meta": {"retry_feedback": "private"}})[1]
    chat = {"messages": [{"role": "user", "content": "Original question"},
                         {"role": "assistant", "content": "First try"},
                         {"role": "user", "content": feedback},
                         {"role": "assistant", "content": "Fixed result"}]}
    assert gate.evaluate_row(chat)[0] == "clean"
    assert "single_turn_retry_leak" in gate.evaluate_row(chat | {"turns": 1})[1]


def test_no_tool_disclaimer_requires_more_than_an_unexecuted_tool_request():
    messages = [{"role": "user", "content": "Question"},
                {"role": "assistant", "tool_calls": [{"id": "call1", "function": {"name": "run"}}]}]
    response = {"role": "assistant", "content": "I can't run this code here."}
    assert "unexecuted_no_tool_disclaimer" in gate.evaluate_row({"messages": [*messages, response]})[1]
    wrong = {"role": "tool", "tool_call_id": "different", "content": "completed"}
    assert "unexecuted_no_tool_disclaimer" in gate.evaluate_row({"messages": [*messages, wrong, response]})[1]
    right = wrong | {"tool_call_id": "call1"}
    assert gate.evaluate_row({"messages": [*messages, right, response]})[0] == "clean"
    assert gate.evaluate_row(BASE | {"prompt": "What does 'no tool access' mean?"})[0] == "clean"


def test_thinking_provenance_is_not_inferred_from_the_ratio():
    raw = {**BASE, "meta": {"thinking_style": "raw_cot"}, "billed_thinking_tokens": 100,
           "visible_thinking_tokens": 25}
    reply = gate.evaluate_row(raw)
    assert reply[0] == "clean" and reply[2] == [] and reply[3]["thinking_style"] == "raw_cot"
    summary = BASE | {"reasoning_summary": "a summary", "billed_thinking_tokens": 100, "visible_thinking_tokens": 1}
    out = gate.evaluate_row(summary)
    assert out[3]["thinking_style"] == "summarized_thinking"
    assert out[2] == ["abnormal_visible_billed_thinking_ratio"]
    unknown = gate.evaluate_row(BASE | {"billed_thinking_tokens": 0, "visible_thinking_tokens": 1})
    assert unknown[3]["thinking_style"] == "unknown"
    assert set(unknown[2]) == {"unknown_thinking_provenance", "abnormal_visible_billed_thinking_ratio"}
    assert gate.evaluate_row(raw | {"thinking_style": "summarized_thinking"})[1] == ["conflicting_thinking_provenance"]
    assert gate.evaluate_row(raw | {"visible_thinking_tokens": True})[1] == ["invalid_thinking_token_count"]


@pytest.mark.parametrize("source", ["Team/DeepMath-103K@abc", "arvo/cybergym", "princeton/SWE-bench_Verified:42",
                                    "https://hub.invalid/datasets/project/deepmath_103k/resolve/main/train.jsonl"])
def test_source_denylist_runs_before_any_13gram_matching(monkeypatch, source):
    gram_check = Mock(side_effect=AssertionError("a denied row must not be scored against text"))
    monkeypatch.setattr(gate, "_benchmark_hit", gram_check)
    result = gate.evaluate_row(BASE | {"metadata": {"source_dataset": source}}, benchmark={})
    assert result[0] == "quarantine" and result[1][0].startswith("denied_source:")
    gram_check.assert_not_called()


def test_cli_refuses_contamination_and_preserves_clean_and_env_lanes(tmp_path):
    rc, out = _cli(tmp_path,
                   {**BASE, "source_id": "DeepMath-103K"},
                   {"prompt": "Compare", "chosen": "Good", "rejected": BENCH_TEXT},
                   {"prompt": "Compare", "chosen": "Good", "rejected": "Wrong", "rejected_status": "ENV_FAIL"},
                   BASE | {"prompt": " ".join(BENCH_TEXT.split()[:12]), "source_id": "DeepMath-103K-notes"})
    assert rc.returncode == 44, rc.stderr
    receipt = json.loads(rc.stdout)
    assert receipt["counts"] == {"input": 4, "quarantine": 2, "env_fail": 1, "clean": 1}
    assert receipt["reasons"] == {"denied_source:DeepMath-103K": 1, "benchmark_overlap": 1, "environment_failure": 1}
    assert _read_rows(out / "env_fail.jsonl")[0]["disposition"] == "env_fail"
    assert [item["line"] for item in _read_rows(out / "quarantine.jsonl")] == [1, 2]
    clean, = _read_rows(out / "clean.jsonl")
    assert clean["source_id"] == "DeepMath-103K-notes"


def test_confounded_domains_block_release_even_if_overall_teacher_counts_balance(tmp_path):
    rc, out = _cli(tmp_path, BASE | {"teacher": "t1", "domain": "Math"}, BASE | {"teacher": "t2", "domain": "code"})
    assert rc.returncode == 44
    receipt = json.loads(rc.stdout)
    assert receipt["single_teacher_domains"] == ["code", "math"]
    assert receipt["teacher_domain_counts"] == {"code": {"t2": 1}, "math": {"t1": 1}}
    assert not (out / "clean.jsonl").exists() and len(_read_rows(out / "unreleased.jsonl")) == 2


def test_cli_accepts_cross_teacher_domains_and_external_receipts(tmp_path):
    receipts = _jsonl(tmp_path / "compiler.jsonl", _receipt())
    rc, out = _cli(tmp_path, _code_row(teacher="t1", domain="code"),
                   BASE | {"teacher": "t2", "domain": "code", "thinking_style": "summarized_thinking",
                           "billed_reasoning_tokens": 200, "visible_reasoning_tokens": 3},
                   options=("--receipts", str(receipts)))
    assert rc.returncode == 0, rc.stderr
    receipt = json.loads(rc.stdout)
    assert receipt["ok"] and receipt["single_teacher_domains"] == []
    assert receipt["teacher_domain_counts"] == {"code": {"t1": 1, "t2": 1}}
    assert len(_read_rows(out / "clean.jsonl")) == 2
    assert _read_rows(out / "flags.jsonl")[0]["flags"] == ["abnormal_visible_billed_thinking_ratio"]


@pytest.mark.parametrize("broken", ['{"passed":false,"passed":true}', '{"advantage":1e999}', '[]'])
def test_invalid_json_cannot_leave_a_partial_dataset(tmp_path, broken):
    path = _jsonl(tmp_path / "train.jsonl", BASE)
    with path.open("a", encoding="utf-8") as file:
        file.write(broken + "\n")
    output = tmp_path / "audit"
    benchmark = {"grams": set(), "short_docs": set(), "ids": set()}
    with pytest.raises(ValueError, match="train.jsonl:2"):
        gate.audit([path], output, benchmark=benchmark)
    assert not output.exists() and not list(tmp_path.glob(".dataset-gate-*"))


# ---------------- parallel row evaluation ----------------

_EMPTY_BENCH = {"grams": set(), "short_docs": set(), "ids": set()}


def _mixed_corpus(tmp_path):
    """Three input files exercising every disposition lane and ending style."""
    receipts = _jsonl(tmp_path / "receipts.jsonl", _receipt())
    first = _jsonl(tmp_path / "a.jsonl",
                   BASE | {"row_id": "a1", "teacher": "t1", "domain": "code"},
                   _code_row(row_id="a2", teacher="t2", domain="code"),
                   BASE | {"row_id": "a3", "dataset": "DeepMath-103K"},
                   BASE | {"row_id": "a4", "status": "env_fail"})
    second = tmp_path / "b.jsonl"
    second.write_bytes(
        b'{"row_id": "b1", "prompt": "p", "response": "r", "teacher": "t1", "domain": "math"}\r\n'
        b"\r\n"
        b'{"row_id": "b2", "prompt": "p", "response": "r"}\n'
        b'{"row_id": "b3", "prompt": "p"}\r'
        b'{"row_id": "b4", "prompt": "p", "response": "r", "teacher": "t3", "domain": "math"}')
    third = _jsonl(tmp_path / "c.jsonl",
                   BASE | {"row_id": "c1", "teacher": "t4", "domain": "math",
                           "thinking_style": "summarized_thinking",
                           "billed_reasoning_tokens": 200, "visible_reasoning_tokens": 3})
    return [first, second, third], receipts


@pytest.mark.parametrize("endings", [(b"\r",) * 4, (b"\r\n", b"\r", b"\n", b"\r\n")])
def test_parallel_spans_split_universal_newlines(tmp_path, endings):
    path = tmp_path / "universal.jsonl"
    row = '{"prompt":"café"}'.encode()
    path.write_bytes(b"".join(row + end for end in endings) + row)

    # The first read ends at CR, including in the CRLF case.
    spans = gate._spans(path, len(row) + 1)
    assert len(spans) > 1
    assert [item for span in spans for item in gate._span_rows(*span)] == list(gate._rows(path))


def test_parallel_audit_is_byte_identical_to_serial(tmp_path):
    files, receipts_path = _mixed_corpus(tmp_path)
    receipts = gate._load_receipts([receipts_path])
    benchmark = {"grams": {("one", "two")}, "short_docs": {"needle"}, "ids": {"z1"}}
    serial_out, parallel_out = tmp_path / "serial", tmp_path / "parallel"
    serial = gate.audit(files, serial_out, benchmark=benchmark, receipts=receipts)
    parallel = gate.audit(files, parallel_out, benchmark=benchmark, receipts=receipts,
                          workers=4)
    assert serial == parallel
    assert {p.name for p in serial_out.iterdir()} == {p.name for p in parallel_out.iterdir()}
    for name in ("clean.jsonl", "quarantine.jsonl", "env_fail.jsonl",
                 "flags.jsonl", "report.json"):
        assert (serial_out / name).read_bytes() == (parallel_out / name).read_bytes(), name


def test_parallel_keeps_input_order_across_spans(tmp_path):
    files, _ = _mixed_corpus(tmp_path)
    out = tmp_path / "o"
    gate.audit(files, out, benchmark=_EMPTY_BENCH, workers=6)
    quarantined = _read_rows(out / "quarantine.jsonl")
    # rows keep (file, line) order even when spans finish out of order
    assert [row["input"] for row in quarantined] == \
        [str(files[0]), str(files[0]), str(files[1])]
    assert quarantined[-1]["line"] == 4


def test_parallel_parse_failure_matches_serial(tmp_path):
    path = _jsonl(tmp_path / "train.jsonl", BASE, BASE)
    with path.open("a", encoding="utf-8") as file:
        file.write('{"advantage":1e999}\n' + json.dumps(BASE) + "\n")
    with pytest.raises(ValueError) as serial_exc:
        gate.audit([path], tmp_path / "s", benchmark=_EMPTY_BENCH)
    with pytest.raises(ValueError) as parallel_exc:
        gate.audit([path], tmp_path / "p", benchmark=_EMPTY_BENCH, workers=4)
    assert str(parallel_exc.value) == str(serial_exc.value)
    assert not (tmp_path / "p").exists() and not list(tmp_path.glob(".dataset-gate-*"))


@pytest.mark.parametrize("chunk", (4, 8, 64, 1 << 20))
def test_span_rows_match_text_mode(tmp_path, chunk):
    path = tmp_path / "spans.jsonl"
    path.write_bytes(
        b'\n{"a": 1}\r\n\r\n{"b": "h\xc3\xa9llo"}\r{"c": 3}\n\n{"d": 4}')
    expected = list(gate._rows(path))
    got = [item for span in gate._spans(path, chunk)
           for item in gate._span_rows(*span)]
    assert got == expected


def test_cli_workers_flag_matches_serial(tmp_path):
    bench = tmp_path / "bench.txt"
    bench.write_text(" ".join(f"w{i}" for i in range(30)), encoding="utf-8")
    rows = [BASE | {"row_id": f"r{i}", "teacher": f"t{i % 4}", "domain": "code"}
            for i in range(200)]
    source = _jsonl(tmp_path / "training.jsonl", *rows)
    outs = []
    for name, workers in (("one", "1"), ("many", "8")):
        out = tmp_path / name
        result = subprocess.run(
            [sys.executable, str(SCRIPT), "--input", str(source), "--bench", str(bench),
             "--out-dir", str(out), "--workers", workers],
            capture_output=True, text=True, timeout=120)
        assert result.returncode in (0, 44), result.stderr
        outs.append((result, out))
    assert outs[0][0].stdout == outs[1][0].stdout
    for name in ("clean.jsonl", "quarantine.jsonl", "env_fail.jsonl",
                 "flags.jsonl", "report.json"):
        if (outs[0][1] / name).exists():
            assert (outs[0][1] / name).read_bytes() == (outs[1][1] / name).read_bytes()
        else:
            assert not (outs[1][1] / name).exists()
