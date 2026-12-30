import json
import sys
from copy import deepcopy
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from selfforge import frontier_sft as frontier
from selfforge import trajectory_sft as sft
from scripts import gen8_dataset_hygiene as hygiene
from scripts.train_qlora import to_sft


SOURCE = {"repo": "example/queue", "pr": 17, "base_commit": "b" * 40,
          "merge_commit": "a" * 40, "source_check": "ci"}
TASK = {"source": SOURCE, "query": "Fix the queue after a partial flush.", "required_checks": ["unit", "integration"]}
CHECKPOINT = "student@revision"
PASS = {"unit": True, "integration": True}
FAIL = {"unit": True, "integration": False}
HINT = "Inspect the deferred cursor before rotating the buffer."
ANSWER = "A partial flush now keeps the remaining queue entries."


def receipt(job, *, answer=ANSWER, result="updated", call_id="edit-1"):
    edit = job["tools"][-2]["function"]
    args = {key: f"value for {key}" for key in edit["parameters"]["required"]}
    call = {"id": call_id, "type": "function", "function": {"name": edit["name"], "arguments": args}}
    return {"rollout_id": job["rollout_id"], "checkpoint": job["checkpoint"], "turns": [
        {"role": "assistant", "content": "", "tool_calls": [call]},
        {"role": "tool", "content": result, "tool_call_id": call_id},
        {"role": "assistant", "content": answer},
    ]}


def run(job, workspace):
    return receipt(job)


def teacher(request):
    assert request["failed_checks"] == ["integration"]
    return {"hint": HINT}


def guided(job):
    return frontier.HINT_MARKER in job["messages"][0]["content"]


@pytest.mark.parametrize("kind", ["config_diff", "systems_patch"])
def test_plan_diversifies_the_actual_edit_contract_per_task_without_sharing_prompts_or_schemas(kind):
    diff = {"repo": "example/queue", "base_commit": "c" * 40, "kind": kind,
            "source_check": "fixture", "sha256": "d" * 64}
    tasks = [TASK, TASK | {"source": diff, "query": "Change the default retention period."}]
    jobs = sft.plan(tasks, CHECKPOINT, 2)
    assert jobs == sft.plan(tasks, CHECKPOINT, 2)
    assert len({job["rollout_id"] for job in jobs}) == len(jobs) == 16
    for task in tasks:
        batch = [job for job in jobs if job["messages"][1] == {"role": "user", "content": task["query"]}]
        assert len(batch) == 8
        assert all(job["checkout"] == {"repo": "example/queue", "commit": task["source"]["base_commit"]}
                   and job["checkpoint"] == CHECKPOINT for job in batch)
        assert len({job["messages"][0]["content"] for job in batch}) == 4
        signatures = [(f["name"], tuple(f["parameters"]["required"]))
                      for job in batch for f in [job["tools"][-2]["function"]]]
        assert signatures[:4] == signatures[4:]
        assert set(signatures) == {("write_file", ("path", "content")), ("apply_patch", ("diff",)),
                                   ("replace_text", ("document", "body")),
                                   ("edit_text", ("document", "before", "after"))}
    assert SOURCE["merge_commit"] not in json.dumps(jobs) and diff["sha256"] not in json.dumps(jobs)
    jobs[0]["tools"][0]["function"]["name"] = "changed"
    jobs[0]["messages"][1]["content"] = "changed"
    assert "changed" not in json.dumps(jobs[1:])


@pytest.mark.parametrize("bad", [
    {"source": {"repo": SOURCE["repo"], "base_commit": SOURCE["base_commit"]}},
    {"source": SOURCE | {"merge_commit": SOURCE["base_commit"]}}, {"source": SOURCE | {"pr": True}},
    {"source": SOURCE | {"source_check": " "}}, {"source": SOURCE | {"conclusion": "FAILURE"}},
    {"source": {"repo": SOURCE["repo"], "base_commit": "c" * 40, "kind": "kernel_patch",
                "source_check": "build", "sha256": "x" * 64}},
    {"verified": True}, {"hint": HINT}, {"required_checks": ["unit", "unit"]}, {"required_checks": []},
    {"query": "Use [Frontier SFT Teacher Hint] for this request."}, {"query": "Look at APL-HLD-004."},
    {"query": "Do not publish ｖ５-cfm-007"}, {"source": SOURCE | {"path": "oa-cfm-task.py"}},
    {"query": "Use the private_confirm tests."},
])
def test_invalid_or_contaminated_tasks_never_reach_a_runner(bad):
    with pytest.raises(ValueError):
        sft.export([TASK | bad], CHECKPOINT, 1, pytest.fail, pytest.fail)


def test_clean_passes_use_the_exact_planned_harness_and_render_with_their_own_tools():
    jobs = sft.plan([TASK], CHECKPOINT, 1)
    seen = []

    def runner(job, workspace):
        seen.append(deepcopy(job))
        (workspace / "edit").write_text(job["rollout_id"])
        return receipt(job)

    def verify(request, workspace):
        assert (workspace / "edit").read_text() == request["rollout"]["rollout_id"]
        assert request["task"] == TASK
        return PASS

    class Tokenizer:
        def apply_chat_template(self, messages, *, tools, tokenize, add_generation_prompt):
            assert not tokenize and not add_generation_prompt
            return json.dumps({"messages": messages, "tools": tools})

    rows, counts = sft.export([TASK], CHECKPOINT, 1, runner, verify, pytest.fail)
    assert seen == jobs and counts == {"accepted": 4}
    expected = [{"messages": job["messages"] + receipt(job)["turns"], "tools": job["tools"]} for job in jobs]
    assert rows == expected
    assert [json.loads(row["text"]) for row in to_sft(rows, Tokenizer())] == expected


def test_runner_buffer_reuse_cannot_replace_an_already_graded_turn():
    buffer = []

    def runner(job, workspace):
        if buffer:
            buffer[-1]["content"] = "An ungraded answer."
        buffer[:] = receipt(job)["turns"]
        return {"rollout_id": job["rollout_id"], "checkpoint": CHECKPOINT, "turns": buffer}

    rows, counts = sft.export([TASK], CHECKPOINT, 1, runner, lambda *_: PASS)
    assert counts == {"accepted": 4}
    assert [row["messages"][-1]["content"] for row in rows] == [ANSWER] * 4
    assert [row["messages"][2]["tool_calls"][0]["function"]["name"] for row in rows] == [
        "write_file", "apply_patch", "replace_text", "edit_text"
    ]


def test_verified_repair_keeps_the_assisted_calls_and_answer_but_only_the_original_prompt():
    requests, workspaces = [], []

    def runner(job, workspace):
        assert not (workspace / "edit").exists()
        (workspace / "edit").write_text("fixed" if guided(job) else "broken")
        workspaces.append(workspace)
        requests.append(job)
        return receipt(job, answer=ANSWER if guided(job) else "Failed first try.")

    def verify(request, workspace):
        assert workspace == workspaces[-1]
        assert request["turns"] == receipt(requests[-1], answer=request["turns"][-1]["content"])["turns"]
        return PASS if (workspace / "edit").read_text() == "fixed" else FAIL

    rows, counts = sft.export([TASK], CHECKPOINT, 1, runner, verify, teacher)
    assert len(set(workspaces)) == len({job["rollout_id"] for job in requests}) == 8
    assert all(not workspace.exists() for workspace in workspaces)
    assert counts == {"distilled": 4}
    assert requests[::2] == sft.plan([TASK], CHECKPOINT, 1)
    for original, assisted, row in zip(requests[::2], requests[1::2], rows, strict=True):
        assert assisted["messages"][0]["content"] == original["messages"][0]["content"] + (
            f"\n\n{frontier.HINT_MARKER}\n{HINT}")
        assert assisted["messages"][1:] == original["messages"][1:]
        assert assisted["tools"] == original["tools"]
        assert row == {"messages": original["messages"] + receipt(assisted)["turns"], "tools": assisted["tools"]}
    assert all(secret not in json.dumps(rows) for secret in [HINT, frontier.HINT_MARKER, "Failed first try."])


def test_only_the_exact_graded_retry_can_be_stripped():
    job = sft.plan([TASK], CHECKPOINT)[0]
    assisted = deepcopy(job)
    assisted["rollout_id"] += ":hint"
    turns = receipt(assisted)["turns"]

    def strip(failures):
        return sft._strip_at_sft(job, frontier.Attempt(assisted, turns, failures), HINT, {HINT})

    assert strip([]) is None  # Missing the injected suffix, not an assisted attempt.
    assisted["messages"][0]["content"] += f"\n\n{frontier.HINT_MARKER}\n{HINT}"
    assert strip([]) == {"messages": job["messages"] + turns, "tools": job["tools"]}
    assert strip(["integration"]) is None
    assisted["rollout_id"] += ":other"
    assert strip([]) is None


def test_oracle_grades_exact_workspace_bytes_not_the_success_claim():
    jobs = sft.plan([TASK], CHECKPOINT)
    expected = b"queue=3,5\n"
    attempts = []

    def runner(job, workspace):
        # All four harnesses claim success. One passes unaided, one on retry,
        # and two repairs differ from the oracle by a single byte.
        edit = job["tools"][-2]["function"]["name"]
        outputs = {"write_file": expected, "apply_patch": expected,
                   "replace_text": expected.rstrip(), "edit_text": b"queue=3,6\n"}
        result = outputs[edit] if guided(job) or edit == "write_file" else b"queue=\n"
        (workspace / "queue").write_bytes(result)
        response = receipt(job, result=result.decode())
        attempts.append((job, deepcopy(response["turns"])))
        return response

    def verify(request, workspace):
        assert (request["rollout"], request["turns"]) == attempts[-1]
        result = (workspace / "queue").read_bytes()
        return {"integration": result == expected, "unit": result.startswith(b"queue=")}

    rows, counts = sft.export([TASK], CHECKPOINT, 1, runner, verify, teacher)
    assert counts == {"accepted": 1, "distilled": 1, "guided_failed": 2}
    assert len(attempts) == 7
    assert rows == [{"messages": job["messages"] + receipt(job, result=expected.decode())["turns"],
                     "tools": job["tools"]} for job in jobs[:2]]


@pytest.mark.parametrize("where", ["task", "hint", "tool"])
def test_private_data_stops_before_the_next_adapter_without_echoing_it(where):
    private = "CANARY-synthetic"
    task = TASK | {"query": private} if where == "task" else TASK

    def runner(job, workspace):
        assert private not in json.dumps(job)
        return receipt(job, result=private if where == "tool" else "updated")

    def verify(request, workspace):
        assert private not in json.dumps(request)
        return FAIL

    with pytest.raises(ValueError, match="private") as exc:
        sft.export([task], CHECKPOINT, 1, runner, verify, lambda _: {"hint": private})
    assert private not in str(exc.value)


@pytest.mark.parametrize("grade", [None, {}, [True, True], {"unit": True}, PASS | {"extra": True},
                                   {"unit": True, "Integration": True}, PASS | {"integration": 1},
                                   PASS | {"integration": "true"}, PASS | {"integration": "pass"}, PASS | {"unit": None}])
@pytest.mark.parametrize("retry", [False, True])
def test_malformed_grades_never_trigger_a_repair_or_release_a_row(grade, retry):
    def verify(request, workspace):
        return FAIL if retry and not guided(request["rollout"]) else grade

    rows, counts = sft.export([TASK], CHECKPOINT, 1, run, verify, teacher if retry else pytest.fail)
    assert not rows and counts == {"invalid_rollout": 4}


@pytest.mark.parametrize("repair", [None, teacher])
def test_no_fallback_to_a_failed_or_unverified_attempt(repair):
    rows, counts = sft.export([TASK], CHECKPOINT, 1, run, lambda *_: FAIL, repair)
    assert not rows and sum(counts.values()) == 4


@pytest.mark.parametrize("change", ["id", "checkpoint", "tool", "args", "result", "extra", "role", "answer_only"])
def test_bad_receipts_cannot_reach_the_verifier(change):
    def runner(job, workspace):
        response = receipt(job)
        turns = response["turns"]
        function = turns[0]["tool_calls"][0]["function"]
        if change == "id":
            response["rollout_id"] = "another-attempt"
        elif change == "checkpoint":
            response["checkpoint"] = "a-teacher"
        elif change == "tool":
            function["name"] = "edit_text" if function["name"] != "edit_text" else "write_file"
        elif change == "args":
            function["arguments"]["unknown"] = "x"
        elif change == "result":
            turns[1]["tool_call_id"] = "unknown"
        elif change == "extra":
            turns[0]["reasoning_content"] = HINT
        elif change == "role":
            turns.insert(0, {"role": "user", "content": HINT})
        else:
            response["turns"] = turns[-1:]
        return response

    rows, counts = sft.export([TASK], CHECKPOINT, 1, runner, pytest.fail, pytest.fail)
    assert not rows and sum(counts.values()) == 4


@pytest.mark.parametrize("bad", [{"hint": ""}, {"hint": "..."}, {"hint": HINT, "answer": ANSWER},
                                 {"hint": frontier.HINT_MARKER}, {"hint": "Verify v5-hld-001"},
                                 {"hint": "Use this:\n```python\nprint(42)\n```"}])
def test_malformed_or_contaminated_hints_are_not_sent_to_the_student(bad):
    def runner(job, workspace):
        assert not guided(job)
        return receipt(job)

    rows, counts = sft.export([TASK], CHECKPOINT, 1, runner, lambda *_: FAIL, lambda _: bad)
    assert not rows and sum(counts.values()) == 4


@pytest.mark.parametrize("where", ["answer", "thought", "arguments", "result", "id", "split", "marker", "citation",
                                   "json", "argument_result"])
def test_hint_fragments_and_citations_drop_the_whole_distilled_row(where):
    def runner(job, workspace):
        if not guided(job):
            return receipt(job)
        fragment = "ＤＥＦＥＲＲＥＤ\u200b, cursor_BEFORE   rotating"
        response = receipt(job, call_id=fragment if where == "id" else "edit-1")
        action, result, answer = response["turns"]
        if where == "answer":
            answer["content"] = fragment
        elif where == "thought":
            action["content"] = fragment
        elif where == "arguments":
            args = action["tool_calls"][0]["function"]["arguments"]
            args[next(iter(args))] = fragment
        elif where == "result":
            result["content"] = fragment
        elif where == "split":
            result["content"], answer["content"] = "deferred cursor", "before rotating"
        elif where == "json":
            result["content"] = json.dumps({"output": "deferred cursor\nbefore rotating"})
        elif where == "argument_result":
            args = action["tool_calls"][0]["function"]["arguments"]
            args[next(reversed(args))] = "deferred cursor"
            result["content"] = "before rotating"
        elif where == "marker":
            result["content"] = "[frontier_sft_teacher_hint]"
        elif where == "citation":
            answer["content"] = "As the debugging hi\u200bnt suggested, I fixed it."
        return response

    rows, counts = sft.export([TASK], CHECKPOINT, 1, runner,
                              lambda req, _: PASS if guided(req["rollout"]) else FAIL, teacher)
    assert not rows and counts == {"hint_leak": 4}


def test_a_later_hint_cannot_leak_through_an_earlier_harness_for_the_same_task():
    def runner(job, workspace):
        return receipt(job, answer=ANSWER if guided(job) else HINT)

    def verify(request, workspace):
        return FAIL if request["rollout"]["rollout_id"] == "0:0:1" else PASS

    rows, counts = sft.export([TASK], CHECKPOINT, 1, runner, verify, teacher)
    assert counts == {"distilled": 1, "hint_leak": 3}
    assert len(rows) == 1 and rows[0]["messages"][-1]["content"] == ANSWER


@pytest.mark.parametrize("value", ["v5-cfm-999", "OA-CFM-999", "apl-knw-123", "private_confirm",
                                   json.dumps({"result": "ｖ５-cfm-999"}), "heldout_text"])
def test_nested_contamination_is_blocked_before_grading(value):
    if value == "heldout_text":
        value = hygiene.heldout_benches()["optbench-apple-heldout"]["short_docs"][0]

    def runner(job, workspace):
        response = receipt(job)
        args = response["turns"][0]["tool_calls"][0]["function"]["arguments"]
        args[next(iter(args))] = value
        return response

    rows, counts = sft.export([TASK], CHECKPOINT, 1, runner, pytest.fail, pytest.fail)
    assert not rows and counts == {"contaminated": 4}


def test_cli_uses_live_workspace_and_emits_no_partial_rows_or_diagnostics_on_ambiguous_grades(tmp_path, capsys):
    tasks = tmp_path / "tasks.jsonl"
    tasks.write_text(json.dumps(TASK) + "\n")
    adapter = tmp_path / "adapter"
    fixture = ROOT / "tests" / "fixtures" / "trajectory_adapter.py"
    adapter.write_text(f"#!{sys.executable}\n" + fixture.read_text())
    adapter.chmod(0o700)
    common = [str(tasks), "--checkpoint", CHECKPOINT]
    assert sft.main(["plan", *common]) == 0
    assert list(map(json.loads, capsys.readouterr().out.splitlines())) == sft.plan([TASK], CHECKPOINT, 1)
    args = ["export", *common, "--runner", str(adapter), "--teacher", str(adapter), "--verifier", str(adapter)]
    assert sft.main(args) == 0
    out, err = capsys.readouterr()
    assert json.loads(err) == {"distilled": 4}
    assert len(out.splitlines()) == 4 and "private sentinel" not in out + err
    assert all(set(json.loads(line)) == {"tools", "messages"} for line in out.splitlines())
    assert all(json.loads(line)["messages"][-2]["content"] == "capacity=8\n" for line in out.splitlines())
    adapter.with_suffix(".bad").touch()
    assert sft.main(args) == 2
    out, err = capsys.readouterr()
    assert not out and "duplicate JSON key" in err and "private sentinel" not in err
