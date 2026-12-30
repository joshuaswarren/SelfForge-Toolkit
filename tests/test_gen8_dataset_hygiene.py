"""Tests for scripts/gen8_dataset_hygiene.py — Gen-8 trace dedup + contamination gate.

Run: python3 -m pytest tests/test_gen8_dataset_hygiene.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import gen8_dataset_hygiene as hy  # noqa: E402

SECRET_PHRASE = ("the rotary position embedding applies a fixed rotation "
                 "matrix to each pair of query and key channels before "
                 "the attention dot product")


def _write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


def _traces(tmp_path: Path, rows: list[dict]) -> Path:
    return _write_jsonl(tmp_path / "traces.jsonl", rows)


def _bench(tmp_path: Path, rows: list[dict], name="bench") -> dict:
    p = _write_jsonl(tmp_path / f"{name}.jsonl", rows)
    return {name: hy.load_bench(p)}


def _benches(tmp_path: Path) -> dict:
    return _bench(tmp_path, [
        {"task_id": "v5-pub-001", "prompt": SECRET_PHRASE,
         "ref_impl": "def forward(x): return x"},
        {"task_id": "canary-07", "prompt": "write fizzbuzz in python"},
    ])


# ---------------------------------------------------------------------------
# dedup

def test_quarantine_tag_only_targets_before_dedup(tmp_path):
    def chat(content, **fields):
        return {"messages": [{"role": "user", "content": "compute"},
                             {"role": "assistant", "content": content, **fields}]}

    bad = chat("\n\n</think>")
    empty = chat("<think>\n\n</think>")
    good = [chat("42"), chat("print('</think>')"), chat("<think>work</think>42"),
            chat("</think>", tool_calls=[{"function": {"name": "compute", "arguments": "{}"}}]),
            chat("</think>", reasoning_content="check the units"),
            {"messages": [{"role": "user", "content": "<think>"}]},
            {"messages": [], "prompt": "non-chat trace"}]
    rows = [bad, good[0], empty, *good[1:], good[0]]
    report = hy.run_hygiene([_traces(tmp_path, rows)], {})
    assert report["clean"] == good
    assert [(q["index"], q["reason"]) for q in report["quarantine"]] == [
        (0, "think-tags-only"), (2, "think-tags-only"), (len(rows) - 1, "exact-duplicate")]
    assert report["counts"]["input"] == len(rows)
    assert report["counts"]["think_tags_only"] == 2


def test_exact_dedup_first_copy_wins(tmp_path):
    rows = [
        {"prompt": "optimize softmax"},
        {"prompt": "  OPTIMIZE   SOFTMAX "},        # same after normalization
        {"prompt": "different task entirely"},
    ]
    rep = hy.run_hygiene([_traces(tmp_path, rows)], _benches(tmp_path))
    c = rep["counts"]
    assert c["input"] == 3 and c["exact_duplicates"] == 1 and c["clean"] == 2
    assert rep["quarantine"][0]["reason"] == "exact-duplicate"
    kept = [r["prompt"] for r in rep["clean"]]
    assert kept == ["optimize softmax", "different task entirely"]


def test_near_dedup_drops_near_identical_suffix(tmp_path):
    base = "kernel improvement " + " ".join(f"tok{i}" for i in range(50))
    near = base + " tok50 tok51"                     # ~94% shingle overlap
    far = "completely unrelated " + " ".join(f"other{i}" for i in range(50))
    rows = [{"prompt": base}, {"prompt": near}, {"prompt": far}]
    rep = hy.run_hygiene([_traces(tmp_path, rows)], _benches(tmp_path))
    c = rep["counts"]
    assert c["near_duplicates"] == 1 and c["clean"] == 2
    assert rep["quarantine"][0]["reason"] == "near-duplicate"
    assert rep["quarantine"][0]["row"]["prompt"] == near  # earliest wins


def test_no_near_dedup_flag(tmp_path):
    base = "kernel improvement " + " ".join(f"tok{i}" for i in range(50))
    near = base + " tok50 tok51"
    rows = [{"prompt": base}, {"prompt": near}]
    rep = hy.run_hygiene([_traces(tmp_path, rows)], _benches(tmp_path),
                         near_dedup=False)
    assert rep["counts"]["clean"] == 2


def test_dedup_spans_trace_files_with_global_index(tmp_path):
    # A duplicate in a second file quarantines with its global row index;
    # the first copy in the first file still wins.
    f1 = _write_jsonl(tmp_path / "a.jsonl",
                      [{"prompt": "alpha kernel"}])
    f2 = _write_jsonl(tmp_path / "b.jsonl",
                      [{"prompt": "beta kernel"}, {"prompt": " ALPHA   kernel "}])
    rep = hy.run_hygiene([f1, f2], _benches(tmp_path))
    c = rep["counts"]
    assert c["input"] == 3 and c["exact_duplicates"] == 1 and c["clean"] == 2
    assert rep["quarantine"][0]["index"] == 2  # global row index, not per-file
    assert [r["prompt"] for r in rep["clean"]] == ["alpha kernel", "beta kernel"]


def test_exact_dup_of_contaminated_row_counts_as_dup_once(tmp_path):
    # Dedup runs before the firewall: a repeated contaminated row is one
    # exact-duplicate plus one contaminated row, never double-counted.
    rows = [{"prompt": SECRET_PHRASE}, {"prompt": SECRET_PHRASE}]
    rep = hy.run_hygiene([_traces(tmp_path, rows)], _benches(tmp_path))
    c = rep["counts"]
    assert c["exact_duplicates"] == 1 and c["contaminated"] == 1 and c["clean"] == 0
    reasons = {q["reason"] for q in rep["quarantine"]}
    assert reasons == {"exact-duplicate", "contamination"}


def test_unknown_row_shape_still_checked_via_json_fallback(tmp_path):
    # A row with no named text field dumps its whole JSON as the checkable
    # doc — leaked text cannot hide behind an unexpected field name.
    rows = [{"payload_blob": f"spec leak: {SECRET_PHRASE}"}]
    rep = hy.run_hygiene([_traces(tmp_path, rows)], _benches(tmp_path))
    assert rep["counts"]["contaminated"] == 1 and rep["counts"]["clean"] == 0


def test_task_and_id_keys_and_int_ids_collide(tmp_path):
    for key, value in (("task", "V5-PUB-001"), ("id", "canary-07"), ("task_id", 7)):
        bench = _bench(tmp_path, [{"id": "v5-pub-001"}, {"id": "canary-07"},
                                  {"task_id": "7"}], name="b")
        rows = [{key: value, "prompt": "no text overlap at all"}]
        rep = hy.run_hygiene([_traces(tmp_path, rows)], bench)
        assert rep["counts"]["contaminated"] == 1, (key, value)
        assert rep["contamination"][0]["hits"][0]["task_id_hit"]


# ---------------------------------------------------------------------------
# contamination

def test_ngram_contamination_is_flagged(tmp_path):
    rows = [
        {"trace_id": "t1", "prompt": f"the task: {SECRET_PHRASE} verbatim"},
        {"trace_id": "t2", "prompt": "an honest kernel attempt"},
    ]
    rep = hy.run_hygiene([_traces(tmp_path, rows)], _benches(tmp_path))
    c = rep["counts"]
    assert c["contaminated"] == 1 and c["clean"] == 1
    hit = rep["contamination"][0]
    assert hit["index"] == 0
    assert hit["hits"][0]["bench"] == "bench"
    assert hit["hits"][0]["matched_grams"] >= 1
    assert hit["hits"][0]["sample_grams"]            # provenance samples recorded
    assert rep["benches"]["bench"]["hits"] == 1


def test_task_id_collision_is_flagged_even_without_text_overlap(tmp_path):
    rows = [{"task_id": "V5-PUB-001", "prompt": "totally unrelated text here"}]
    rep = hy.run_hygiene([_traces(tmp_path, rows)], _benches(tmp_path))
    assert rep["counts"]["contaminated"] == 1
    assert rep["contamination"][0]["hits"][0]["task_id_hit"] == ["v5-pub-001"]


def test_short_overlap_below_ngram_floor_is_clean(tmp_path):
    # shares "rotary position embedding applies" (5 words) — under the 13-gram firewall
    rows = [{"prompt": "the rotary position embedding applies everywhere now"}]
    rep = hy.run_hygiene([_traces(tmp_path, rows)], _benches(tmp_path))
    assert rep["counts"]["contaminated"] == 0 and rep["counts"]["clean"] == 1


def test_short_bench_doc_substring_is_flagged(tmp_path):
    # A bench doc under the n-gram window can never yield an n-gram hit, so
    # it must be caught by the normalized-substring check instead.
    short_spec = "fuse rmsnorm and rope into one kernel"  # 8 words < 13-gram
    bench = _bench(tmp_path, [{"task_id": "tiny-01", "prompt": short_spec}])
    assert bench["bench"]["grams"] == frozenset()      # nothing to n-gram-match
    assert bench["bench"]["short_docs"] == [hy.pc.norm_text(short_spec)]
    rows = [{"trace_id": "t", "prompt": f"improve: {short_spec}, please"}]
    rep = hy.run_hygiene([_traces(tmp_path, rows)], bench)
    assert rep["counts"]["contaminated"] == 1
    hit = rep["contamination"][0]["hits"][0]
    assert hit["matched_grams"] == 0 and not hit["task_id_hit"]
    assert hit["short_doc_hit"] == [hy.pc.norm_text(short_spec)[:80]]


def test_short_bench_doc_absent_substring_is_clean(tmp_path):
    short_spec = "fuse rmsnorm and rope into one kernel"
    bench = _bench(tmp_path, [{"task_id": "tiny-01", "prompt": short_spec}])
    rows = [{"prompt": "an honest unrelated attempt at fusion"}]
    rep = hy.run_hygiene([_traces(tmp_path, rows)], bench)
    assert rep["counts"]["contaminated"] == 0 and rep["counts"]["clean"] == 1


def test_load_bench_directory_and_txt_sources(tmp_path):
    bench_dir = tmp_path / "corpus"
    bench_dir.mkdir()
    _write_jsonl(bench_dir / "one.jsonl",
                 [{"task_id": "dir-1", "prompt": SECRET_PHRASE}])
    (bench_dir / "two.txt").write_text("a plain text bench doc with words\n")
    b = hy.load_bench(bench_dir)
    assert b["docs"] >= 2 and "dir-1" in b["ids"] and b["grams"]

    empty = tmp_path / "empty"
    empty.mkdir()
    try:
        hy.load_bench(empty)
    except ValueError:
        pass
    else:
        raise AssertionError("empty bench dir must raise ValueError")


def test_malformed_jsonl_fails_closed(tmp_path):
    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"prompt": "fine"}\nnot-json\n', encoding="utf-8")
    try:
        hy.run_hygiene([bad], _benches(tmp_path))
    except ValueError:
        pass
    else:
        raise AssertionError("malformed trace JSONL must fail, not silently pass")


def test_bench_v5_registry_loads(tmp_path):
    b = hy.bench_v5()
    assert b["docs"] == 180 * 3 and len(b["ids"]) == 180 and len(b["grams"]) > 0


def test_bench_v5_catches_a_v5_prompt_leak(tmp_path):
    import optbench_v5 as v5
    leaked = v5.load_tasks_v5()[0].to_public_row()["prompt"]
    rows = [{"trace_id": "leak", "prompt": leaked + " again please"}]
    rep = hy.run_hygiene([_traces(tmp_path, rows)],
                         {"optbench-v5": hy.bench_v5()})
    assert rep["counts"]["contaminated"] == 1
    assert rep["contamination"][0]["hits"][0]["bench"] == "optbench-v5"


def test_bench_v5h_registry_loads(tmp_path):
    b = hy.bench_v5h()
    assert b["docs"] == 42 * 3 and len(b["ids"]) == 42


def test_bench_v5h_catches_a_heldout_spec_leak(tmp_path):
    """A trace quoting a held-out task's spec is flagged — field-level grams
    reach past the to_public_row split firewall."""
    import optbench_v5h as v5h
    leaked = v5h.load_tasks_v5h()[0].spec
    rows = [{"trace_id": "leak", "prompt": leaked + " now solve it"}]
    rep = hy.run_hygiene([_traces(tmp_path, rows)],
                         {"optbench-v5h": hy.bench_v5h()})
    assert rep["counts"]["contaminated"] == 1
    assert rep["contamination"][0]["hits"][0]["bench"] == "optbench-v5h"


# ---------------------------------------------------------------------------
# outputs + cli

def test_write_outputs_layout(tmp_path):
    rows = [{"prompt": "keep me"}, {"prompt": f"leak: {SECRET_PHRASE}"}]
    rep = hy.run_hygiene([_traces(tmp_path, rows)], _benches(tmp_path))
    hy.write_outputs(rep, tmp_path / "out")
    clean = (tmp_path / "out" / "clean.jsonl").read_text()
    quarantine = (tmp_path / "out" / "quarantine.jsonl").read_text()
    assert '"keep me"' in clean and "leak" not in clean
    assert '"contamination"' in quarantine and '"leak:' in quarantine
    receipt = json.loads((tmp_path / "out" / "report.json").read_text())
    assert receipt["schema"] == hy.SCHEMA
    assert "clean" not in receipt and "quarantine" not in receipt  # rows live in jsonl
    assert receipt["benches"]["bench"]["grams_sha256"]


def test_main_exit_codes(tmp_path):
    clean = _traces(tmp_path, [{"prompt": "honest row only"}])
    dirty = _write_jsonl(tmp_path / "dirty.jsonl", [{"prompt": SECRET_PHRASE}])
    bench_file = _write_jsonl(tmp_path / "b.jsonl",
                              [{"task_id": "x", "prompt": SECRET_PHRASE}])
    assert hy.main(["--traces", str(clean), "--bench", f"b:{bench_file}",
                    "--out-dir", str(tmp_path / "o1")]) == 0
    assert hy.main(["--traces", str(dirty), "--bench", f"b:{bench_file}",
                    "--out-dir", str(tmp_path / "o2")]) == 1


def test_glob_expansion(tmp_path):
    _write_jsonl(tmp_path / "a.jsonl", [{"prompt": "row a"}])
    _write_jsonl(tmp_path / "b.jsonl", [{"prompt": "row b"}])
    found = hy._expand([str(tmp_path / "*.jsonl")])
    assert {p.name for p in found} == {"a.jsonl", "b.jsonl"}


# ---------------------------------------------------------------------------
# shared prompt boilerplate is not a leak (public prompts were all flagged)

def _heldout_benches():
    return {"v5h": hy.bench_v5h(), "apple-heldout": hy.bench_apple_heldout()}


def _prompt_rows(prompts, nested):
    """Flat chat rows, or the shape ``optbench_apple_eval.py --trace-out`` writes."""
    chats = [[{"role": "user", "content": p}] for p in prompts]
    return [{"task_id": f"renamed-{i}", **({"trace": {"prompt_messages": c}} if nested else {"messages": c})}
            for i, c in enumerate(chats)]


@pytest.mark.parametrize("nested", [False, True])
def test_public_prompts_are_not_held_out_leaks(tmp_path, nested):
    import optbench_apple as oa
    import optbench_v5 as v5
    prompts = [oa.task_prompt_apple(t) for t in oa.load_tasks_apple()]
    prompts += [v5.task_prompt_v5(t) for t in v5.load_tasks_v5()]
    rep = hy.run_hygiene([_traces(tmp_path, _prompt_rows(prompts, nested))], _heldout_benches(), near_dedup=False)
    assert rep["counts"]["input"] == 273 and rep["counts"]["contaminated"] == 0


@pytest.mark.parametrize("nested", [False, True])
def test_every_held_out_prompt_is_caught_under_another_id(tmp_path, nested):
    import optbench_apple_heldout as ah
    import optbench_v5 as v5
    import optbench_v5h as v5h
    prompts = [v5.task_prompt_v5(t) for t in v5h.load_tasks_v5h()]
    prompts += [ah.task_prompt(t) for t in ah.load_tasks_apple()]
    rep = hy.run_hygiene([_traces(tmp_path, _prompt_rows(prompts, nested))], _heldout_benches(), near_dedup=False)
    assert rep["counts"]["contaminated"] == 62


def test_heldout_math_is_protected_and_clean_prompts_are_not_flagged(tmp_path):
    """The frozen math split is firewall surface: its statements leak, but the
    answer-only line ``to_prompt`` appends must not flag unrelated traces, and
    every task id collides by name."""
    import heldout_math as hmath
    tasks = hmath.load_heldout_math()
    benches = hy.heldout_benches()
    leaked = _prompt_rows([t.statement for t in tasks], nested=False)
    rep = hy.run_hygiene([_traces(tmp_path, leaked)], benches, near_dedup=False)
    assert rep["counts"]["contaminated"] == len(tasks)

    # an id collision alone is enough, even with the statement rewritten
    rows = [{"task_id": t.task_id, "prompt": f"rewritten {i} differently"}
            for i, t in enumerate(tasks[:3])]
    rep = hy.run_hygiene([_traces(tmp_path, rows)], benches, near_dedup=False)
    assert rep["counts"]["contaminated"] == 3

    clean = _prompt_rows(["What is the capital of France?", "Refactor the pagination helper"],
                         nested=False)
    rep = hy.run_hygiene([_traces(tmp_path, clean)], benches, near_dedup=False)
    assert rep["counts"]["contaminated"] == 0


def test_held_out_code_in_an_eval_trace_reply_is_caught(tmp_path):
    """Replies sit under ``trace``; escaped newlines used to hide multi-line code."""
    import optbench_apple_heldout as ah
    import optbench_v5h as v5h
    refs = {t.ref_impl for t in (*v5h.load_tasks_v5h(), *ah.load_tasks_apple())}
    rows = [{"task_id": f"renamed-{i}", "trace": {"turns_detail": [{"turn": 1, "response": f"```python\n{ref}\n```"}]}}
            for i, ref in enumerate(sorted(refs))]
    rep = hy.run_hygiene([_traces(tmp_path, rows)], _heldout_benches(), near_dedup=False)
    assert rep["counts"]["contaminated"] == len(rows) == 27


def _grpo_row(trace, completion):
    """The shape ``gen8_shard_packager`` writes: one prompt, several graded answers."""
    return {"schema": "selfforge-gen8-grpo/1", "id": f"rsi3:cuda:gemv:{trace}", "group_id": "9f2c",
            "prompt": "Write a verified cuda kernel for op `gemv`.", "completion": completion, "reward": 1.0}


def test_grpo_answers_to_one_prompt_are_checked_and_kept_apart(tmp_path):
    rows = [_grpo_row("w1", "@triton.jit\ndef gemv_rows(a_ptr, x_ptr):\n    pass"),
            _grpo_row("w2", "@triton.jit\ndef gemv_tiled(a_ptr, x_ptr, block):\n    return block"),
            _grpo_row("w3", f"# {SECRET_PHRASE}\n@triton.jit\ndef gemv_copied(a_ptr):\n    pass")]
    rep = hy.run_hygiene([_traces(tmp_path, rows)], _benches(tmp_path), near_dedup=False)
    assert rep["counts"]["exact_duplicates"] == 0
    assert [r["id"][-2:] for r in rep["clean"]] == ["w1", "w2"]
    assert [q["reason"] for q in rep["quarantine"]] == ["contamination"]


@pytest.mark.parametrize("key", ["completion", "baseline_source", "ref_impl_code", "ref_source"])
def test_a_leak_beside_a_clean_named_field_is_caught(tmp_path, key):
    """Every field the packager reads for a prompt or an answer is a field a leak can sit in."""
    rows = [{"trace_id": "t1", "candidate_source": "void main() { gl_Position = vec4(0.0); }",
             key: f"// {SECRET_PHRASE}"}]
    rep = hy.run_hygiene([_traces(tmp_path, rows)], _benches(tmp_path))
    assert rep["counts"]["contaminated"] == 1 and rep["counts"]["clean"] == 0


def test_rows_that_differ_only_in_a_number_are_not_duplicates(tmp_path):
    rows = [{"op": "x", "speedup": 1.5}, {"op": "x", "speedup": 2.0}]
    rep = hy.run_hygiene([_traces(tmp_path, rows)], _heldout_benches(), near_dedup=False)
    assert rep["counts"]["clean"] == 2


# ---------------------------------------------------------------------------
# shapes and inputs that used to pass without being checked

# One word per line: an escaped newline would glue the words together and hide them.
LEAKED_CODE = SECRET_PHRASE.replace(" ", "\n")


def _call(arguments, name="write", call_id="call_1"):
    return {"role": "assistant", "content": None,
            "tool_calls": [{"id": call_id, "type": "function", "function": {"name": name, "arguments": arguments}}]}


@pytest.mark.parametrize("row", [
    {"messages": [{"role": "assistant", "content": [{"type": "text", "text": LEAKED_CODE}]}]},
    {"messages": [{"role": "assistant", "content": "done", "reasoning_content": LEAKED_CODE}]},
    {"messages": [_call({"code": LEAKED_CODE})]},
    {"messages": [_call(json.dumps({"code": LEAKED_CODE}))]},
    {"messages": [_call("not JSON: " + LEAKED_CODE)]},
    {"messages": [{"role": "assistant", "tool_calls": [{"name": "write", "arguments": {"code": LEAKED_CODE}}]}]},
    {"messages": [], "payload": LEAKED_CODE},
    {"messages": [{"role": "assistant", "content": ""}], "payload": LEAKED_CODE},
    {"prompt": [{"role": "user", "content": LEAKED_CODE}], "completion": "done"},
    {"prompt": [{"role": "user", "content": "hi"}], "payload": LEAKED_CODE},
    {"prompt": ["pick a role"], "payload": LEAKED_CODE},
    {"prompt": "hi", "response": "done", "reasoning_content": LEAKED_CODE},
], ids=["content-parts", "reasoning", "tool-args", "tool-args-json", "tool-args-text", "tool-args-flat",
        "no-messages", "blank-messages", "chat-prompt", "beside-chat-prompt", "beside-list-prompt", "row-reasoning"])
def test_a_leak_is_caught_wherever_a_chat_row_keeps_text(tmp_path, row):
    rep = hy.run_hygiene([_traces(tmp_path, [row])], _benches(tmp_path))
    assert rep["counts"]["contaminated"] == 1 and rep["counts"]["clean"] == 0


def test_chats_that_differ_only_in_a_tool_call_are_not_duplicates(tmp_path):
    path = {"path": "a.py"}
    calls = _call(path), _call({"path": "b.py"}), _call(path, name="read"), _call(path, call_id="call_2")
    rows = [{"messages": [m]} for m in calls]
    rep = hy.run_hygiene([_traces(tmp_path, rows)], _benches(tmp_path), near_dedup=False)
    assert [q["index"] for q in rep["quarantine"]] == [3]  # a new id alone does not make a new chat
    assert rep["counts"]["clean"] == 3


def test_an_empty_benchmark_file_is_refused(tmp_path):
    """A download that failed must not turn into a firewall that passes every row."""
    folder = tmp_path / "corpus"
    folder.mkdir()
    _write_jsonl(folder / "good.jsonl", [{"prompt": SECRET_PHRASE}])
    for name in ("bad.jsonl", "bad.txt"):
        (folder / name).write_text("\n")
        for path in (folder, folder / name):
            with pytest.raises(ValueError, match=f"{name} is empty"):
                hy.load_bench(path)
        (folder / name).unlink()


def _refused(capsys, tmp_path, *argv):
    with pytest.raises(SystemExit) as stop:
        hy.main([*map(str, argv), "--out-dir", str(tmp_path / "out")])
    assert stop.value.code == 2 and not (tmp_path / "out").exists()
    return capsys.readouterr().err


def test_main_refuses_traces_without_a_row(tmp_path, capsys):
    empty = tmp_path / "empty.jsonl"
    empty.write_text("\n")
    bench = _write_jsonl(tmp_path / "b.jsonl", [{"prompt": SECRET_PHRASE}])
    assert "no trace rows" in _refused(capsys, tmp_path, "--traces", empty, "--bench", f"b:{bench}")


@pytest.mark.parametrize("name, extra", [("b", ["--bench", "b:{other}"]), ("optbench-v5", ["--bench-v5"])])
def test_main_refuses_two_benchmarks_with_one_name(tmp_path, capsys, name, extra):
    """The second used to replace the first, so its leaks passed."""
    leak = _write_jsonl(tmp_path / "leak.jsonl", [{"prompt": SECRET_PHRASE}])
    other = _write_jsonl(tmp_path / "other.jsonl", [{"prompt": "nothing alike"}])
    err = _refused(capsys, tmp_path, "--traces", leak, "--bench", f"{name}:{leak}", *(e.format(other=other) for e in extra))
    assert f"{name!r} is given twice" in err
