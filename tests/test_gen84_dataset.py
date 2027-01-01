"""Offline, synthetic Gen-8.4 training traces and independent exact answers."""
import hashlib
import json
import runpy
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import gen84_dataset as gate

KERNEL = {"domain": "kernel", "task_id": "k1", "prompt": "CUDA expression for the global x thread index?",
          "answer": "blockIdx.x * blockDim.x + threadIdx.x"}
SYSTEMS = {"domain": "systems", "task_id": "s1", "prompt": "How many bytes in two 4 KiB pages?",
           "answer": "8192"}
AGENT = {"domain": "agentic", "task_id": "a1", "messages": [
    {"role": "system", "content": "Use the inventory tool."},
    {"role": "user", "content": "How many spare nodes?"},
    {"role": "assistant", "content": None, "tool_calls": [
        {"type": "function", "id": "call_1", "function": {"name": "count", "arguments": {"spare": True}}}]},
    {"role": "tool", "tool_call_id": "call_1", "content": "3"},
    {"role": "assistant", "content": "3 spare nodes."},
]}


def attempt(case, **changes):
    row = dict(case, finish_reason="stop")
    if "answer" in row:
        row["response"] = row.pop("answer")
    return {**row, **changes}


def chat(case):
    return [{"role": "user", "content": case["prompt"]}, {"role": "assistant", "content": case["answer"]}]


def write_rows(path, *rows):
    path.write_bytes(b"\n" + b"".join((row if isinstance(row, bytes) else json.dumps(row).encode()) + b"\n"
                                      for row in rows))
    return str(path)


def run(tmp_path, capsys, cases, *shards, status=0):
    oracle = write_rows(tmp_path / "oracle", *cases)
    paths = [write_rows(tmp_path / f"log-{i}", *rows) for i, rows in enumerate(shards)]
    out = tmp_path / "corpus"
    assert gate.main(["--oracle", oracle, "--traces", *paths, "--out", str(out)]) == status
    captured = capsys.readouterr()
    assert not captured.err
    report = json.loads(captured.out)
    assert captured.out == json.dumps(report, sort_keys=True) + "\n"
    if status:
        assert not out.exists()
        return report
    assert sorted(p.name for p in out.iterdir()) == ["report.json", "train.jsonl"]
    assert (out / "report.json").read_text() == json.dumps(report, sort_keys=True, indent=2) + "\n"
    assert report["corpus_sha256"] == hashlib.sha256((out / "train.jsonl").read_bytes()).hexdigest()
    assert report["read"] == sum(report["kept"].values()) + sum(report["dropped"].values())
    return report


def test_three_domains_first_verified_copy_across_shards(tmp_path, capsys):
    rsi = dict(domain="kernel", task_id="k1", prompt=KERNEL["prompt"], source=KERNEL["answer"],
               verdict="pass", meta={"finish_reason": "stop"})
    alias = dict(SYSTEMS, task_id="s2")
    report = run(tmp_path, capsys, [KERNEL, SYSTEMS, AGENT, alias],
                 [attempt(KERNEL, finish_reason="length"), rsi, attempt(SYSTEMS)],
                 [attempt(KERNEL, trace_id="other"), attempt(alias), attempt(AGENT), attempt(AGENT)])
    assert report["kept"] == {"kernel": 1, "systems": 1, "agentic": 1}
    assert report["dropped"] == {"incomplete": 1, "duplicate": 3}
    rows = [json.loads(line) for line in (tmp_path / "corpus/train.jsonl").read_bytes().splitlines()]
    assert rows == [{"domain": "kernel", "messages": chat(KERNEL)},
                    {"domain": "systems", "messages": chat(SYSTEMS)},
                    {"domain": "agentic", "messages": AGENT["messages"]}]


def test_claims_cannot_verify_an_answer_or_change_its_context(tmp_path, capsys):
    bad = [attempt(SYSTEMS, response="8193", verdict="pass", verified=True, expected="8193"),
           attempt(SYSTEMS, response="8192\n"), attempt(SYSTEMS, response=8192),
           attempt(SYSTEMS, prompt="How many bytes in one page?"), attempt(SYSTEMS, task_id="missing"),
           attempt(SYSTEMS, domain="kernel"), attempt(SYSTEMS, domain="unknown")]
    report = run(tmp_path, capsys, [SYSTEMS], bad, status=44)
    assert report["read"] == len(bad)
    assert report["dropped"] == {"mismatch": 4, "unknown_case": 3}


@pytest.mark.parametrize("field", ["tool_calls", "content", "id", "order"])
def test_full_trajectory_is_graded_not_just_final_answer(tmp_path, capsys, field):
    messages = json.loads(json.dumps(AGENT["messages"]))
    if field == "tool_calls":
        messages[2]["tool_calls"][0]["function"]["arguments"]["spare"] = 1  # != JSON true
    elif field == "content":
        messages[3]["content"] = "4"
    elif field == "id":
        messages[3]["tool_call_id"] = "other"
    else:
        messages[2:4] = reversed(messages[2:4])
    report = run(tmp_path, capsys, [AGENT], [attempt(AGENT, messages=messages)], status=44)
    assert report["dropped"] == {"mismatch": 1}


def test_quality_and_strict_json_before_dedup(tmp_path, capsys):
    bad = [attempt(SYSTEMS, meta={"finish_reason": "length"}), attempt(SYSTEMS, meta={"error": "failed"}),
           attempt(SYSTEMS, error=True), attempt(SYSTEMS, truncated=True), attempt(SYSTEMS, verdict="fail"),
           attempt(SYSTEMS, meta={"used_reasoning_fallback": True}), attempt(SYSTEMS, finish_reason=None),
           attempt(SYSTEMS, verified=False), attempt(SYSTEMS, meta=[]), attempt(SYSTEMS, split="test"),
           attempt(SYSTEMS, meta={"split": "heldout"}), attempt(SYSTEMS, disjoint_from_optbench_v1=False)]
    malformed = [b"\xff", b"{", b"null", b'{"a":1,"a":2}', b'{"a":NaN}', b'{"a":1e400}', b'{"a":"\\ud800"}']
    report = run(tmp_path, capsys, [SYSTEMS], [*bad, *malformed, attempt(SYSTEMS)])
    assert report["dropped"] == {"malformed": 7, "incomplete": 9, "not_train": 3}


@pytest.mark.parametrize("cases", [
    [], [b"{"], [SYSTEMS, SYSTEMS], [SYSTEMS, dict(SYSTEMS, answer="different")],
    [dict(KERNEL, task_id=" ")], [dict(KERNEL, domain=[])], [dict(KERNEL, prompt="")],
    [dict(KERNEL, answer=None)], [dict(KERNEL, answer="<think>unfinished")],
    [dict(KERNEL, answer="<think></think>")], [dict(KERNEL, answer="repeat" * 100)],
    [dict(KERNEL, split="test")], [dict(KERNEL, verifier="semantic")],
    [dict(AGENT, messages=[])], [dict(AGENT, messages=[{}])],
    [dict(AGENT, messages=[{"content": "missing role"}, *AGENT["messages"]])],
    [dict(AGENT, messages=[*AGENT["messages"][:-1], {"role": "assistant", "content": "<think>draft</think>"}])],
    [dict(KERNEL, answer=r'{"nested":"test\u0040example.invalid"}')],
    [dict(KERNEL, answer=r'{"test\u0040example.invalid":true}')],
    [dict(AGENT, messages=AGENT["messages"][:-1])],
    [dict(AGENT, messages=AGENT["messages"][:3] + AGENT["messages"][4:])],
    [dict(AGENT, messages=AGENT["messages"][:2] + AGENT["messages"][3:])],
    [dict(AGENT, messages=[*AGENT["messages"][:-1], dict(AGENT["messages"][-1], name="unreviewed")])],
])
def test_invalid_or_ambiguous_oracle_fails_entire_batch(tmp_path, capsys, cases):
    report = run(tmp_path, capsys, cases, [attempt(SYSTEMS)], status=44)
    assert report["refused"] == "invalid_oracle"


def test_never_emit_private_text_or_metadata(tmp_path, capsys):
    canary = "CANARY-SYNTHETIC"
    private = [attempt(SYSTEMS, meta={"nested": [{canary: 1}]}),
               attempt(SYSTEMS, prompt="sample@example.invalid"), attempt(SYSTEMS, response="/home/example"),
               attempt(AGENT, messages=[{"content": "000-00-0000"}]),
               attempt(SYSTEMS, notes="(000) 000-0000")]
    report = run(tmp_path, capsys, [SYSTEMS, AGENT], [*private, attempt(SYSTEMS, name="withheld", id="rawid")])
    assert report["dropped"] == {"private": len(private)}
    for text in (json.dumps(report), *(p.read_text() for p in (tmp_path / "corpus").iterdir())):
        for marker in (canary, "withheld", "rawid", "example", "000-00-0000", "(000)", str(tmp_path)):
            assert marker not in text


def test_bare_integers_and_timestamps_are_not_phone_numbers(tmp_path, capsys):
    # Regression: bare 10-digit runs (u32 bound, Unix timestamps) were misread
    # as phone numbers, dropping traces or aborting the build.
    for text in ("4294967296", "1735689600", "1767225600"):
        assert gate.CONTACT.search(text) is None
        assert not gate._private({"notes": text})
    for text in ("555-123-4567", "(555) 123-4567", "(555)123-4567", "555.123.4567", "555 123 4567"):
        assert gate.CONTACT.search(text)
        assert gate._private({"notes": text})
    report = run(tmp_path, capsys, [SYSTEMS], [attempt(SYSTEMS, notes="batch 4294967296 ts 1735689600")])
    assert report["kept"]["systems"] == 1


def test_private_oracle_is_not_a_privacy_bypass(tmp_path, capsys):
    private = dict(SYSTEMS, answer="CANARY-SYNTHETIC")
    report = run(tmp_path, capsys, [private], [attempt(private)], status=44)
    assert report["refused"] == "invalid_oracle"
    assert "CANARY" not in json.dumps(report)


def test_held_out_task_cannot_pass_even_with_matching_answer(tmp_path, capsys):
    held = dict(KERNEL, task_id="v5-hld-100")
    report = run(tmp_path, capsys, [held, KERNEL], [attempt(held), attempt(KERNEL)])
    assert report["dropped"] == {"contamination": 1}
    assert report["kept"]["kernel"] == 1


@pytest.mark.parametrize("update", [
    {"tool_calls": None}, {"content": {"unexpected": True}}, {"role": "user"},
    {"tool_calls": [{"id": "call_1", "type": "other", "function": {"name": "count", "arguments": {}}}]},
    {"tool_calls": [{"id": "call_1", "function": {"name": "count", "arguments": {}, "owner": "extra"}}]},
    {"tool_calls": [{"id": "call_1", "function": {"name": "count", "arguments": '{"x":0,"x":1}'}}]},
    {"tool_calls": [{"id": "call_1", "function": {"name": "count", "arguments": r'{"key":"test\u0040example.invalid"}'}}]},
])
def test_reject_invalid_tool_oracle(tmp_path, capsys, update):
    messages = list(AGENT["messages"])
    messages[2] = {**messages[2], **update}
    case = dict(AGENT, messages=messages)
    assert run(tmp_path, capsys, [case], [attempt(case)], status=44)["refused"] == "invalid_oracle"


def test_only_well_formed_user_led_training_conversations(tmp_path, capsys):
    for messages in ([{"role": "assistant", "content": "unprompted"}],
                     [{"role": "user", "content": " "}, {"role": "assistant", "content": "empty prompt"}],
                     [*chat(KERNEL)[:-1], {"role": "assistant", "content": "done", "tool_calls": None}]):
        case = dict(AGENT, messages=messages)
        assert run(tmp_path, capsys, [case], [attempt(case)], status=44)["refused"] == "invalid_oracle"


def test_no_mixed_answer_shapes_or_missing_finish(tmp_path, capsys):
    no_finish = attempt(KERNEL)
    del no_finish["finish_reason"]
    report = run(tmp_path, capsys, [KERNEL], [attempt(KERNEL, source="conflict"), no_finish,
                                              attempt(KERNEL, messages=chat(KERNEL))], status=44)
    assert report["dropped"] == {"mismatch": 2, "incomplete": 1}


def test_no_overwrite_or_partial_publication_on_io_failure(tmp_path, capsys):
    oracle = write_rows(tmp_path / "oracle", SYSTEMS)
    trace = write_rows(tmp_path / "log", attempt(SYSTEMS))
    out = tmp_path / "nested" / "more" / "out"
    marker = "CANARY-PRIVATE"
    args = ["--out", str(out), "--oracle", oracle, "--traces", trace]
    assert gate.main([*args, str(tmp_path / marker)]) == 44
    captured = capsys.readouterr()
    assert not captured.err and marker not in captured.out and str(tmp_path) not in captured.out
    assert json.loads(captured.out)["refused"] == "input_or_output_error"
    assert not list(out.parent.iterdir())
    out.mkdir()
    assert gate.main(args) == 44
    assert json.loads(capsys.readouterr().out)["refused"] == "output_exists"
    assert not list(out.iterdir())


def test_contamination_in_hidden_metadata_does_not_block_a_clean_copy(tmp_path, capsys):
    report = run(tmp_path, capsys, [SYSTEMS], [attempt(SYSTEMS, metadata={"id": "apl-hld-999"}),
                                              attempt(SYSTEMS)])
    assert report["dropped"] == {"contamination": 1}


def test_valid_json_arguments_and_key_order(tmp_path, capsys):
    messages = json.loads(json.dumps(AGENT["messages"]))
    messages[2]["tool_calls"][0]["function"]["arguments"] = r'{"sp\u0061re":true}'
    reference = dict(AGENT, messages=messages)
    trial = [dict(reversed(m.items())) for m in messages]
    report = run(tmp_path, capsys, [reference], [attempt(reference, messages=trial)])
    assert report["kept"]["agentic"] == 1
    assert json.loads((tmp_path / "corpus/train.jsonl").read_text())["messages"] == messages


@pytest.mark.parametrize("missing", ["--oracle", "--traces", "--out"])
def test_required_cli_inputs(missing, capsys):
    with pytest.raises(SystemExit) as exc:
        gate.main([part for flag in ("--oracle", "--traces", "--out") if flag != missing for part in (flag, "file")])
    assert exc.value.code == 2
    assert missing in capsys.readouterr().err


def test_distinct_tool_arguments_cannot_round_to_the_same_float(tmp_path, capsys):
    messages = json.loads(json.dumps(AGENT["messages"]))
    messages[2]["tool_calls"][0]["function"]["arguments"] = {"threshold": 0.1}
    reference = dict(AGENT, messages=messages)
    good = attempt(reference)
    lossy = json.dumps(good).replace("0.1", "0.10000000000000001").encode()
    report = run(tmp_path, capsys, [reference], [lossy, good])
    assert report["dropped"] == {"malformed": 1}


def test_cli_empty_input_publishes_nothing(tmp_path, capsys, monkeypatch):
    oracle = write_rows(tmp_path / "oracle", SYSTEMS)
    trace = write_rows(tmp_path / "empty")
    out = tmp_path / "corpus"
    monkeypatch.setattr(sys, "argv", [gate.__file__, "--oracle", oracle, "--traces", trace, "--out", str(out)])
    with pytest.raises(SystemExit) as exc:
        runpy.run_path(gate.__file__, run_name="__main__")
    assert exc.value.code == 44
    report = json.loads(capsys.readouterr().out)
    assert report["read"] == 0 and report["refused"] == "no_verified_rows"
    assert not out.exists()
