"""Replay curator: which traces are good enough, which label each one gets, and what the recipe gate makes of it."""
from __future__ import annotations

import hashlib
import json
import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import gen81_recipe_gate as gate  # noqa: E402
import optbench_apple_heldout  # noqa: E402
import optbench_v5  # noqa: E402
import optbench_v5h  # noqa: E402
import replay_curator as c  # noqa: E402

BASE = "Base-30B"
CONTRACT = "You write PyTorch kernels. Write a function def forward(x) without any fused op. Reply with only the code. "


def words(rng, n=40):
    return " ".join("".join(rng.choices("abcdefghijklmnopqrstuvwxyz", k=7)) for _ in range(n))


def general(seed=0, **changes):
    rng = random.Random(seed)
    return {"prompt": words(rng), "response": words(rng), "model": BASE, "finish_reason": "stop", **changes}


def attempt(answer="def forward(x):\n    return x * 2", **changes):
    """An RSI-3 attempt, with the field names of the real logs."""
    return {"trace_id": "t-1", "split": "train", "disjoint_from_optbench_v1": True, "task_id": "rsi3-train-003",
            "family": "scale_add", "proposer_model": BASE, "proposer_quant": "Q4_K_M", "turn": 1, "verdict": "pass",
            "meta": {"finish_reason": "stop", "elapsed_s": 1.5}, "prompt": CONTRACT, "source": answer, **changes}


def write(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return path


def curate(tmp_path, rows, name="out"):
    """(report, rows by kind) of a run over ``rows``."""
    out = tmp_path / name
    report = c.curate([write(tmp_path / f"{name}.in.jsonl", rows)], BASE, out)
    return report, {kind: [json.loads(line) for line in (out / f"{kind}.jsonl").read_text().splitlines()]
                    if (out / f"{kind}.jsonl").exists() else [] for kind in c.KINDS}


# ---- labels ---------------------------------------------------------------------------------

def test_labels_come_from_the_trace(tmp_path):
    report, kept = curate(tmp_path, [general(), attempt()])
    [g], [k] = kept["general"], kept["kernel"]
    source = general()
    assert g == {"messages": [{"role": "user", "content": source["prompt"]},
                              {"role": "assistant", "content": source["response"]}],
                 "replay": True, "replay_source": "base-self-generated", "replay_kind": "general", "model": BASE}
    assert k == {"messages": [{"role": "user", "content": CONTRACT},
                              {"role": "assistant", "content": attempt()["source"]}],
                 "replay": True, "replay_source": "base-self-generated", "replay_kind": "kernel", "model": BASE,
                 "task_id": "rsi3-train-003", "trace_id": "t-1", "family": "scale_add", "turn": 1,
                 "proposer_quant": "Q4_K_M"}
    assert report["kept"] == {"general": {"rows": 1, "distinct_prompts": 1}, "kernel": {"rows": 1, "distinct_prompts": 1}}


@pytest.mark.parametrize("claim", [{"replay_kind": "general"}, {"replay": True, "replay_kind": "general",
                                                               "replay_source": "base-self-generated"}])
def test_a_kernel_trace_cannot_claim_to_be_general(tmp_path, claim):
    _, kept = curate(tmp_path, [attempt(**claim)])
    assert kept["general"] == [] and kept["kernel"][0]["replay_kind"] == "kernel"


@pytest.mark.parametrize("field", ["family", "kernel_family", "backend", "target_arch"])
def test_a_kernel_field_makes_a_plain_text_trace_kernel(field):
    row = general()
    assert c.kind_of(row, c.messages_of(row)) == "general"
    assert c.kind_of({**row, field: "x"}, c.messages_of(row)) == "kernel"


@pytest.mark.parametrize("text", [
    "@triton.jit", "import triton.language as tl", "cutlass load_inline(src)", "__global__ void f()",
    "kernel void add()", "#include <metal_stdlib>", "#version 460", "a GLSL file", "def forward(q, s):",
    "write a CUDA kernel", "two gpu kernels", "a compute shader", "an MLX kernel", "a Vulkan shader"])
def test_kernel_text_without_a_verdict_is_not_general_replay(tmp_path, text):
    for field in ("prompt", "response"):
        row = general()
        assert c.trace_problem({**row, field: f"{row[field]} {text}"}, BASE) == "did not pass a verifier"


@pytest.mark.parametrize("text", ["the linux kernel scheduler", "popcorn kernels", "a forward pass", "metal pipes"])
def test_ordinary_words_stay_general(text):
    row = general(prompt=f"Tell me about {text}.")
    assert c.trace_problem(row, BASE) is None
    assert c.kind_of(row, c.messages_of(row)) == "general"


# ---- quality filter -------------------------------------------------------------------------

def chat(*contents, roles=("user", "assistant", "user", "assistant")):
    return [{"role": role, "content": content} for role, content in zip(roles, contents)]


@pytest.mark.parametrize("row, problem", [
    (attempt(meta={"error": "timed out"}, source=""), "the request failed"),
    (general(error="HTTP 500"), "the request failed"),
    (general(model=None), "model not recorded"),
    (general(model="Other-4B"), "written by another model"),
    (general(model=BASE.lower()), "written by another model"),
    (attempt(proposer_model=f"{BASE}-v2"), "written by another model"),
    (attempt(split="private_confirm"), "not a training split"),
    (attempt(disjoint_from_optbench_v1=False), "not a training split"),
    (attempt(prompt=None), "prompt not recorded"),
    (attempt(prompt="  "), "prompt not recorded"),
    (attempt(source=""), "not a chat that ends with an answer"),
    (attempt(source=None), "not a chat that ends with an answer"),
    (general(response=" \n"), "not a chat that ends with an answer"),
    (general(response=["a", "list"]), "not a chat that ends with an answer"),
    # Outside an attempt ``source`` names a data set. It is not the answer.
    (general(response=None, source="some-dataset"), "not a chat that ends with an answer"),
    (general(messages=chat("a question")), "not a chat that ends with an answer"),
    (general(messages=chat("a question", "an answer", "another question")), "not a chat that ends with an answer"),
    (general(messages=[*chat("a question"), {"role": "assistant", "content": None, "tool_calls": [{"name": "ls"}]},
                       {"role": "assistant", "content": "done"}]), "not a chat that ends with an answer"),
    (general(finish_reason="length"), "stopped by length"),
    (attempt(meta={"finish_reason": "length"}), "stopped by length"),
    (general(finish_reason=None), "finish reason not recorded"),
    (attempt(meta=None), "finish reason not recorded"),
    (attempt(meta={"finish_reason": "stop", "used_reasoning_fallback": True}), "the answer was taken from the reasoning"),
    (general(response="<think>so the answer is 4"), "the think block is not closed"),
    (general(response="<think>a</think> 4 <think>wait"), "the think block is not closed"),
    (general(response="and then " * 100), "the answer repeats itself"),
    (attempt(verdict="fail"), "did not pass a verifier"),
    (attempt(verdict=None), "did not pass a verifier"),
    (general(verdict="fail", response=None, source="four"), "did not pass a verifier"),
    (attempt("import unittest.mock\ndef forward(x):\n    return x"), "integrity: mock_override"),
    (attempt("def forward(x:\n    return x"), "integrity: invalid_source"),
    (attempt(skip_verification=True), "integrity: skipped_verification"),
    (general(response="Send it to jane.doe@example.com today."), "private data"),
    (general(prompt="Why does /home/jane/run.sh fail?"), "private data"),
])
def test_bad_traces_are_dropped_with_a_reason(row, problem):
    assert c.trace_problem(row, BASE) == problem


@pytest.mark.parametrize("row", [
    general(), attempt(),
    general(verdict="pass", response=None, source="four"),
    general(split="train"),
    general(response="<think>two and two</think>4"),
    general(response="two and two</think>4"),  # Qwen templates put the opening tag in the prompt
    general(messages=chat("a question", "an answer", "another question", "the last answer")),
    general(finish_reason=None, meta={"finish_reason": "stop"}),
    attempt(meta={"finish_reason": "stop", "used_reasoning_fallback": False}),
])
def test_good_traces_pass(row):
    assert c.trace_problem(row, BASE) is None


def test_the_loop_check_needs_a_long_and_regular_answer():
    loop = "and then " * 100
    assert c.trace_problem(general(response=loop[:398] + "."), BASE) is None
    assert c.trace_problem(general(response=loop[:399] + "."), BASE) == "the answer repeats itself"
    # A table is regular but not a loop.
    table = "\n".join(f"| {i} | {i * i} | {i ** 3} |" for i in range(60))
    assert c.trace_problem(general(response=table), BASE) is None


def test_plain_pytorch_is_a_correct_kernel_but_not_a_verified_win(tmp_path):
    from eval_integrity_gate import check_candidate
    assert [f["kind"] for f in check_candidate(attempt())["findings"]] == ["eager_wrapper"]
    _, kept = curate(tmp_path, [attempt(speedup=14.6)])
    assert not {"grade", "backend", "speedup", "reward"} & set(kept["kernel"][0])


# ---- duplicates and benchmark text ----------------------------------------------------------

def test_other_answers_to_one_kernel_prompt_are_kept(tmp_path):
    answers = ["def forward(x):\n    return x * 2", "def forward(x):\n    return x + x", "def forward(x):\n    return 2 * x"]
    report, kept = curate(tmp_path, [attempt(a) for a in answers + answers[:1]])
    assert [r["messages"][-1]["content"] for r in kept["kernel"]] == answers
    assert report["kept"]["kernel"] == {"rows": 3, "distinct_prompts": 1}
    assert report["dropped"] == {"kernel: exact-duplicate": 1}


def test_near_duplicates_of_general_rows_are_dropped(tmp_path):
    first = general()
    report, kept = curate(tmp_path, [first, {**first, "response": first["response"] + " indeed"}, general(1), general(1)])
    assert [r["messages"][0]["content"] for r in kept["general"]] == [first["prompt"], general(1)["prompt"]]
    assert report["dropped"] == {"general: near-duplicate": 1, "general: exact-duplicate": 1}


def test_benchmark_text_and_ids_are_dropped(tmp_path):
    task = optbench_v5.load_tasks_v5()[0]
    rows = [attempt(prompt=f"{CONTRACT} {task.ref_impl}"), general(1, task_id=task.task_id), general(2, id=task.task_id),
            general(3)]
    report, kept = curate(tmp_path, rows)
    assert report["dropped"] == {"general: contamination": 2, "kernel: contamination": 1}
    assert len(kept["general"]) == 1 and kept["kernel"] == []


@pytest.mark.parametrize("load", [optbench_v5.load_tasks_v5, optbench_v5h.load_tasks_v5h,
                                  optbench_apple_heldout.load_tasks_apple])
@pytest.mark.parametrize("field", ["id", "task", "task_id"])
def test_a_task_id_from_any_benchmark_is_dropped(tmp_path, load, field):
    report, _ = curate(tmp_path, [general(1, **{field: load()[0].task_id}), general(2)])
    assert report["dropped"] == {"general: contamination": 1}


def test_prompts_are_counted_without_the_answer(tmp_path):
    history = chat("a question", "an answer", "another question", "the last answer")
    report, _ = curate(tmp_path, [attempt(), attempt(prompt=CONTRACT + "Hurry."), attempt("def forward(x):\n    return x"),
                                  general(messages=history),
                                  general(messages=[*history[:2], {"role": "user", "content": words(random.Random(5))},
                                                    history[3]])])
    assert report["kept"] == {"general": {"rows": 2, "distinct_prompts": 2}, "kernel": {"rows": 3, "distinct_prompts": 2}}


# ---- the recipe gate ------------------------------------------------------------------------

def test_the_recipe_gate_accepts_every_general_row(tmp_path):
    curate(tmp_path, [general(seed) for seed in range(600)])
    rng = random.Random(9999)
    twin = json.dumps({"source": "void main() {}", "python_twin": "def forward(x):\n    return x"})
    new = {"cuda": [{"messages": chat(words(rng), words(rng)), "backend": "cuda", "grade": "win"} for _ in range(350)],
           "apple": [{"messages": chat(words(rng), f"{words(rng)}\n```json\n{twin}\n```"), "backend": "vulkan",
                      "grade": "win"} for _ in range(250)]}
    files = {group: [write(tmp_path / f"{group}.jsonl", rows)] for group, rows in new.items()}
    report = gate.assemble({"replay": [tmp_path / "out" / "general.jsonl"], **files}, tmp_path / "corpus")
    assert report["groups"]["replay"]["rows"] == 600 and report["dropped"] == {}


def test_the_recipe_gate_refuses_a_kernel_row_in_every_group(tmp_path):
    _, kept = curate(tmp_path, [attempt()])
    assert gate.row_problem(kept["kernel"][0], "replay") == "replay provenance is missing"
    for group in ("cuda", "apple"):
        assert gate.row_problem(kept["kernel"][0], group) == "replay row in the new data"


# ---- files ----------------------------------------------------------------------------------

def test_every_line_is_counted(tmp_path):
    first, second = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    first.write_bytes(json.dumps(general()).encode() + b"\n\n[1, 2]\n" + json.dumps(attempt()).encode() + b'\n{"prompt": "cut o')
    second.write_bytes(b"\xff\xfe\n" + json.dumps(attempt(verdict="fail")).encode() + b"\r\n"
                       + json.dumps(general(1, model="Other-4B")).encode())
    report = c.curate([first, second], BASE, tmp_path / "out")
    assert report["dropped"] == {"not a JSON object": 3, "did not pass a verifier": 1, "written by another model": 1}
    assert report["read"] == 7 == sum(k["rows"] for k in report["kept"].values()) + sum(report["dropped"].values())
    assert report["models"] == {BASE: 3, "Other-4B": 1}
    assert report["inputs"] == {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in (first, second)}


def test_a_unicode_line_separator_does_not_split_a_row(tmp_path):
    row = general(response="one\u2028two\x85three")
    path = tmp_path / "in.jsonl"
    path.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
    c.curate([path], BASE, tmp_path / "out")
    [kept] = [json.loads(line) for line in (tmp_path / "out" / "general.jsonl").read_text().splitlines()]
    assert kept["messages"][-1]["content"] == row["response"]


def test_the_output_is_deterministic_and_hashed(tmp_path):
    rows = [general(seed) for seed in range(20)] + [attempt()]
    (first, _), (second, _) = curate(tmp_path, rows, "one"), curate(tmp_path, rows, "two")
    assert first["schema"] == "selfforge-replay-curator/1" and first["base_model"] == BASE
    assert first["files"] == second["files"] and set(first["files"]) == {"general.jsonl", "kernel.jsonl"}
    for name, digest in first["files"].items():
        assert hashlib.sha256((tmp_path / "one" / name).read_bytes()).hexdigest() == digest
    assert json.loads((tmp_path / "one" / "report.json").read_text()) == first
    assert (tmp_path / "one").stat().st_mode & 0o777 == 0o755


def test_a_kind_without_rows_gets_no_file(tmp_path):
    report, _ = curate(tmp_path, [attempt()])
    assert list(report["files"]) == ["kernel.jsonl"] and not (tmp_path / "out" / "general.jsonl").exists()


def test_a_wrong_model_name_is_refused_with_the_names_seen(tmp_path):
    path = write(tmp_path / "in.jsonl", [general(), attempt()])
    with pytest.raises(c.Refused, match=f"no usable rows.*written by another model': 2.*{BASE}"):
        c.curate([path], "Base-30b", tmp_path / "out")
    assert [p.name for p in tmp_path.iterdir()] == ["in.jsonl"]


def test_a_failed_write_leaves_nothing_behind(tmp_path, monkeypatch):
    path = write(tmp_path / "in.jsonl", [general()])
    monkeypatch.setattr(c.os, "rename", lambda *a: (_ for _ in ()).throw(OSError("disk full")))
    with pytest.raises(OSError, match="disk full"):
        c.curate([path], BASE, tmp_path / "out")
    assert [p.name for p in tmp_path.iterdir()] == ["in.jsonl"]


def test_cli(tmp_path, capsys):
    path, out = write(tmp_path / "in.jsonl", [general(), attempt()]), tmp_path / "new" / "out"
    args = ["--traces", str(path), "--base-model", BASE, "--out", str(out)]
    assert c.main(args) == 0
    assert json.loads(capsys.readouterr().out) == json.loads((out / "report.json").read_text())
    before = {p.name: p.read_bytes() for p in out.iterdir()}
    assert c.main(args) == 44
    assert json.loads(capsys.readouterr().out) == {"refused": f"{out} exists already"}
    assert {p.name: p.read_bytes() for p in out.iterdir()} == before
    assert c.main(["--traces", str(tmp_path / "none.jsonl"), "--base-model", BASE, "--out", str(tmp_path / "x")]) == 44
    assert "none.jsonl" in json.loads(capsys.readouterr().out)["refused"]


# ---- WB #354 gate 7: provider thinking heartbeats are stripped before loop detection -------------

HB = '{"type":"thinking","thinking":"Let me continue.","signature":"sig"}'


def test_embedded_thinking_blocks_do_not_read_as_a_loop():
    body = words(random.Random(1), 90)
    answer = body + HB * 12
    assert len(answer.encode()) >= c.LOOP_CHARS
    assert c.trace_problem(general(response=answer), BASE) is None


def test_sse_heartbeat_lines_are_stripped():
    body = words(random.Random(2), 90)
    sse = ('data: {"type":"content_block_delta","index":0,'
           '"delta":{"type":"thinking_delta","thinking":"still thinking"}}\n') * 10
    assert c.trace_problem(general(response=body + sse), BASE) is None


def test_tagged_thinking_sections_are_stripped():
    body = words(random.Random(0), 90)
    answer = body + "<thinking>working</thinking>" * 8
    assert c.strip_thinking_heartbeats(answer) == body
    assert c.trace_problem(general(response=answer), BASE) is None


def test_a_real_loop_is_still_flagged_when_heartbeats_are_present():
    assert c.trace_problem(general(response="and then " * 100 + HB), BASE) == "the answer repeats itself"


def test_non_heartbeat_json_is_kept_verbatim():
    text = 'prefix {"type":"text","text":"actual answer content"} suffix'
    assert c.strip_thinking_heartbeats(text) == text


def test_a_truncated_heartbeat_fragment_is_kept():
    text = 'the answer ends mid-block {"type":"thinking","thinking":"cut'
    assert c.strip_thinking_heartbeats(text) == text


def test_a_data_line_that_is_not_a_heartbeat_is_kept():
    text = 'data: {"type":"text_delta","delta":{"type":"text_delta","text":"hi"}}'
    assert c.strip_thinking_heartbeats(text) == text
