import copy
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).absolute().parents[1]
sys.path.insert(0, str(ROOT))
from selfforge.frontier_sft import Attempt, export, main, plan, reverse_queries, verify_hint_stripped
from scripts.train_qlora import answer_only, to_sft


MERGE = "a" * 40
BASE = "b" * 40
SEEDS = ["Can you make cache lookups cheaper without changing the result?"]
QUERY = "Can you reduce scan latency for interleaved rows without changing the results?"
HINT = "Inspect the hidden intermediate accumulator before changing the scan."
MANIFEST = {"repo": "example/kernels", "pr": 37, "source_check": "parity",
            "required_checks": ["correctness", "performance"]}
SOURCE = {"repo": "example/kernels", "pr": 37, "merge_commit": MERGE,
          "base_commit": BASE, "source_check": "parity"}
TASK = {"source": SOURCE, "query": QUERY, "required_checks": MANIFEST["required_checks"]}
PASSED = {"correctness": True, "performance": True}
ANSWER = {"role": "assistant", "content": "The scan now preserves integer parity."}
DIFF = """diff --git a/src/scan.comp b/src/scan.comp
--- a/src/scan.comp
+++ b/src/scan.comp
@@ -1 +1 @@
-scan_rows();
+scan_interleaved_rows();
"""
ORACLES = {"correctness": "Integer outputs match the scalar reference on uneven rows.",
           "performance": "Interleaved inputs finish faster than the baseline."}


def github(args):
    if args[:2] == ["pr", "view"]:
        return json.dumps({"state": "MERGED", "mergeCommit": {"oid": MERGE},
                           "statusCheckRollup": [{"name": "parity", "conclusion": "SUCCESS"}],
                           "files": [{"path": "src/scan.comp"}]})
    if args[0] == "api" and "/compare/" in args[1]:
        assert args[1:] == [f"repos/example/kernels/compare/{BASE}...{MERGE}",
                            "-H", "Accept: application/vnd.github.diff"]
        return DIFF
    if args[0] == "api" and "/git/commits/" in args[1]:
        return json.dumps({"parents": [{"sha": BASE}]})
    assert args[0] == "api" and args[1].endswith(f"contents/src/scan.comp?ref={MERGE}")
    return "void scan() {}"


def test_reverse_queries_uses_seeds_and_verified_artifacts_without_exporting_them():
    seen = []

    def generate(request):
        seen.append(request)
        return {"query": QUERY}

    rows, stats = reverse_queries([MANIFEST | {"test_oracles": ORACLES}], SEEDS, generate, github)
    assert rows == [TASK]
    assert seen[0]["seed_prompts"] == SEEDS
    assert seen[0]["deliverable"] == DIFF
    assert seen[0]["test_oracles"] == list(ORACLES.values())
    assert "correctness" not in json.dumps(seen) and MERGE not in json.dumps(seen)
    assert stats == {"queries": 1, "median_words": len(QUERY.split())}


def test_changed_file_remains_supported_without_oracles():
    def generate(request):
        assert request["deliverable"] == "void scan() {}"
        assert "test_oracles" not in request
        return {"query": QUERY}

    rows, _ = reverse_queries([MANIFEST | {"path": "src/scan.comp"}], SEEDS, generate, github)
    assert rows == [{**TASK, "source": {**SOURCE, "path": "src/scan.comp"}}]


def test_merged_source_still_requires_a_well_formed_diff():
    def fetch(args):
        return DIFF.split("+scan_")[0] if "/compare/" in args[1] else github(args)

    with pytest.raises(ValueError, match="diff"):
        reverse_queries([MANIFEST], SEEDS, pytest.fail, fetch)


def test_bundled_manifest_accepts_cancelled_rerun_after_success():
    manifest = json.loads((ROOT / "configs/frontier-sft-deliverables.json").read_text())
    specs = manifest["deliverables"]

    def fetch(args):
        if args[:2] == ["pr", "view"]:
            spec = next(s for s in specs if str(s["pr"]) == args[2])
            checks = [{"name": spec["source_check"], "conclusion": "SUCCESS"}]
            if spec["pr"] == 12109:
                checks.append({"name": "verify", "conclusion": "CANCELLED"})
            return json.dumps(json.loads(github(args)) | {
                "statusCheckRollup": checks, "files": [{"path": spec.get("path")}]})
        if "/contents/" in args[1]:
            return "verified source"
        if "/compare/" in args[1]:
            return DIFF.replace("scan", "decode" if "neuralsplice" in args[1] else "coopmat")
        return github(args)

    prompts = iter([
        "Scanning interleaved rows is slower than expected on the GPU. Can we speed it up without "
        "changing the integer results, even for uneven row lengths?",
        "Can we stop enabling cooperative matrices by default on older Intel GPUs? Newer devices with "
        "native support should still use the fast path as they do today.",
        "Our fixed-stride decode step is getting expensive. Can you make it faster without changing "
        "the page table or the summary values we return for each batch?",
    ])

    def generate(request):
        assert len(request["test_oracles"]) == 2
        return {"query": next(prompts)}

    rows, stats = reverse_queries(manifest, SEEDS, generate, fetch)
    assert [row["source"]["pr"] for row in rows] == [2942, 12109, 545]
    assert stats == {"queries": 3, "median_words": 26}


@pytest.mark.parametrize("conclusions", [["CANCELLED"], ["SUCCESS", "FAILURE"], ["SUCCESS", None]])
def test_reruns_cannot_hide_missing_or_failed_checks(conclusions):
    def fetch(args):
        checks = [{"name": "parity", "conclusion": c} for c in conclusions]
        return json.dumps(json.loads(github(args)) | {"statusCheckRollup": checks})

    with pytest.raises(ValueError, match="verified"):
        reverse_queries([MANIFEST], SEEDS, pytest.fail, fetch)


@pytest.mark.parametrize("change", [{"state": "OPEN"}, {"mergeCommit": None},
                                    {"statusCheckRollup": []},
                                    {"statusCheckRollup": [{"name": "parity", "conclusion": "SKIPPED"}]}])
def test_reverse_queries_refuses_unverified_prs_before_generation(change):
    def fetch(args):
        assert args[:2] == ["pr", "view"]
        return json.dumps(json.loads(github(args)) | change)

    with pytest.raises(ValueError, match="verified"):
        reverse_queries([MANIFEST], SEEDS, pytest.fail, fetch)


@pytest.mark.parametrize("output", ["", "A\nB", "foo " * 41, "x" * 321, SEEDS[0],
                                   "```stuff```", {"bad": "query"}])
def test_reverse_queries_refuses_bad_model_output(output):
    with pytest.raises(ValueError, match="query"):
        reverse_queries([MANIFEST], SEEDS, lambda _: {"query": output}, github)


@pytest.mark.parametrize("spec", [None, MANIFEST | {"repo": "-R"}, MANIFEST | {"pr": True},
                                 MANIFEST | {"pr": 0}, MANIFEST | {"source_check": ""}])
def test_reverse_queries_rejects_invalid_source_specs(spec):
    with pytest.raises(ValueError, match="deliverable needs"):
        reverse_queries([spec], SEEDS, pytest.fail, pytest.fail)


@pytest.mark.parametrize("path", ["../src/scan.comp", "src/other.comp", "/src/scan.comp"])
def test_reverse_queries_will_not_fetch_an_unverified_path(path):
    with pytest.raises(ValueError, match="changed repository file"):
        reverse_queries([MANIFEST | {"path": path}], SEEDS, pytest.fail, github)


@pytest.mark.parametrize("seeds", [[], [None], "not an array"])
def test_reverse_queries_requires_seed_data(seeds):
    with pytest.raises(ValueError, match="real user queries"):
        reverse_queries([MANIFEST], seeds, pytest.fail, pytest.fail)


def test_plan_varies_actual_templates_for_each_task():
    jobs = plan([TASK], "student@v1", 2)
    assert len(jobs) == 4
    assert jobs == plan([TASK], "student@v1", 2)
    assert len({job["rollout_id"] for job in jobs}) == 4
    assert len({job["messages"][0]["content"] for job in jobs}) == 2
    signatures = {tuple((t["function"]["name"], tuple(t["function"]["parameters"]["required"]))
                        for t in job["tools"]) for job in jobs}
    assert len(signatures) == 2
    assert all(job["messages"][1] == {"role": "user", "content": QUERY} for job in jobs)
    assert all(job["checkout"] == {"repo": SOURCE["repo"], "commit": BASE} for job in jobs)
    assert MERGE not in json.dumps(jobs)


@pytest.mark.parametrize("checks", [[], ["duplicate", "duplicate"], [None], "not an array"])
def test_empty_or_ambiguous_checks_cannot_pass(checks):
    with pytest.raises(ValueError, match="distinct check names"):
        export([TASK | {"required_checks": checks}], "student@v1", 1, pytest.fail, pytest.fail)


@pytest.mark.parametrize("task", [None, TASK | {"source": {}}, TASK | {"query": ""}])
def test_plan_refuses_missing_queries_and_checkouts(task):
    with pytest.raises(ValueError, match="task needs"):
        plan([task], "student@v1", 1)


@pytest.mark.parametrize("checkpoint,samples", [("", 1), ("student@v1", 0), ("student@v1", True)])
def test_plan_validates_sampling_request(checkpoint, samples):
    with pytest.raises(ValueError, match="checkpoint"):
        plan([TASK], checkpoint, samples)


def rollout_response(job, turns):
    return {"rollout_id": job["rollout_id"], "checkpoint": job["checkpoint"], "turns": turns}


def tool_turns(job, tool_result="contents", argument="src/scan.comp", call_id="c1"):
    function = job["tools"][0]["function"]
    key, = function["parameters"]["required"]
    return [{"role": "assistant", "content": "", "tool_calls": [
        {"id": call_id, "type": "function", "function": {
            "name": function["name"], "arguments": {key: argument}}}]},
        {"role": "tool", "tool_call_id": call_id, "content": tool_result}, ANSWER]


def test_reject_keeps_only_exact_verified_rollouts_and_preserves_tools():
    seen = {}

    def run(job, workspace):
        (workspace / "rendered").write_text("result")
        seen[job["rollout_id"]] = (job, tool_turns(job))
        return rollout_response(job, seen[job["rollout_id"]][1])

    def verify(request, workspace):
        assert (workspace / "rendered").read_text() == "result"
        assert request["task"] == TASK
        return PASSED

    rows, counts = export([TASK], "student@v1", 1, run, verify)
    assert counts == {"accepted": 2}
    assert rows == [{"messages": job["messages"] + turns, "tools": job["tools"]}
                    for job, turns in seen.values()]


def test_runner_reusing_its_buffer_cannot_change_a_previously_graded_trace():
    turns = [ANSWER.copy()]

    def run(job, _):
        turns[0]["content"] = job["rollout_id"]
        return rollout_response(job, turns)

    rows, _ = export([TASK], "student@v1", 1, run, lambda *_: PASSED)
    assert [row["messages"][-1]["content"] for row in rows] == ["0:0:0", "0:0:1"]


@pytest.mark.parametrize("round_trip", [False, True])
def test_qlora_renders_each_rollout_with_its_own_tools(round_trip):
    class Tokenizer:
        def __call__(self, text, add_special_tokens=False):
            return {"input_ids": list(map(ord, text))}

        def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, **options):
            assert not tokenize
            return json.dumps(options) + "".join(map(json.dumps, messages))

    rows, _ = export([TASK], "student@v1", 1, lambda j, _: rollout_response(j, tool_turns(j)),
                     lambda *_: PASSED)
    rows.insert(0, {"messages": [ANSWER]})
    expected = [json.dumps({k: v for k, v in row.items() if k != "messages"})
                + "".join(map(json.dumps, row["messages"])) for row in rows]
    assert [row["text"] for row in to_sft(rows, Tokenizer())] == expected
    data = answer_only(rows, Tokenizer(), 10000)
    if round_trip:
        data = pytest.importorskip("datasets").Dataset.from_list(data)
    assert ["".join(map(chr, row["input_ids"])) for row in data] == expected
    assert all(
        "".join(chr(token) for token, label in zip(row["input_ids"], row["labels"], strict=True) if label != -100)
        == json.dumps(ANSWER)
        for row in data
    )


@pytest.mark.parametrize("grade", [{}, {"correctness": True}, {"correctness": True, "performance": 1},
                                   [True, True], {**PASSED, "other": False}, {**PASSED, "extra": True},
                                   {**PASSED, "performance": None}, {**PASSED, "performance": False}])
def test_rejection_requires_all_named_boolean_checks(grade):
    rows, _ = export([TASK], "student@v1", 1, lambda j, _: rollout_response(j, [ANSWER]),
                     lambda *_: grade)
    assert rows == []


@pytest.mark.parametrize("bad", [{"checkpoint": "teacher"}, {"rollout_id": "wrong"},
                                 {"context": HINT}, {"turns": [ANSWER | {"reasoning": HINT}]},
                                 {"turns": [{"role": "user", "content": HINT}, ANSWER]},
                                 {"turns": [{"role": "tool", "content": HINT, "tool_call_id": "x"}, ANSWER]},
                                 {"turns": []}, {"turns": [ANSWER | {"content": None}]}])
def test_export_rejects_invalid_runner_receipts_without_grading(bad):
    rows, counts = export([TASK], "student@v1", 1,
                          lambda j, _: rollout_response(j, [ANSWER]) | bad,
                          lambda *_: pytest.fail("graded invalid rollout"))
    assert rows == [] and counts == {"invalid_rollout": 2}


@pytest.mark.parametrize("defect", ["name", "args", "type", "mismatch", "missing", "repeated", "plain"])
def test_export_refuses_invalid_tool_sequences(defect):
    def run(job, _):
        turns = tool_turns(job)
        call = turns[0]["tool_calls"][0]
        if defect == "name":
            call["function"]["name"] = "nonexistent"
        elif defect == "args":
            call["function"]["arguments"]["extra"] = "bad"
        elif defect == "type":
            call["type"] = "not-a-function"
        elif defect == "mismatch":
            turns[1]["tool_call_id"] = "different-call"
        elif defect == "missing":
            del turns[1]
        elif defect == "repeated":
            turns[2:2] = copy.deepcopy(turns[:2])
        elif defect == "plain":
            turns.insert(0, ANSWER)
        return rollout_response(job, turns)

    rows, counts = export([TASK], "student@v1", 1, run, lambda *_: pytest.fail("graded invalid tools"))
    assert rows == [] and counts == {"invalid_rollout": 2}


def test_hint_verifier_rejects_any_changed_context_even_with_clean_turns():
    job = plan([TASK], "student@v1", 1)[0]
    guided_job = copy.deepcopy(job)
    guided_job["messages"][0]["content"] += "\n" + HINT
    assert verify_hint_stripped(job, Attempt(guided_job, [ANSWER], [])) is None


@pytest.mark.parametrize("hint", [{"hint": ""}, {"hint": "..."}, {"hint": HINT, "other": HINT}])
def test_distill_refuses_malformed_hints(hint):
    attempts = []

    def run(job, _):
        attempts.append(job)
        return rollout_response(job, [ANSWER])

    rows, counts = export([TASK], "student@v1", 1, run,
                          lambda *_: PASSED | {"correctness": False}, lambda _: hint)
    assert len(attempts) == 2 and rows == [] and counts == {"invalid_hint": 2}


def test_distillation_uses_verified_guidance_but_exports_only_fresh_clean_replays():
    requests, workspaces = [], []
    guide = {"role": "assistant", "content": "A paraphrase of advice never exported."}

    def run(job, workspace):
        assert not (workspace / "state").exists()
        (workspace / "state").write_text("run")
        requests.append(copy.deepcopy(job))
        workspaces.append(workspace)
        return rollout_response(job, [guide if len(requests) % 3 == 2 else ANSWER])

    def grade(_, workspace):
        assert workspace == workspaces[-1]
        return PASSED | {"correctness": len(requests) % 3 != 1}

    def teacher(request):
        assert request["failed_checks"] == ["correctness"]
        assert request["turns"] == [ANSWER]
        return {"hint": HINT}

    rows, counts = export([TASK], "student@v1", 1, run, grade, teacher)
    assert counts == {"recovered": 2}
    for clean, guided, replay in (requests[:3], requests[3:]):
        assert HINT in json.dumps(guided) and HINT not in json.dumps(replay)
        assert clean | {"rollout_id": replay["rollout_id"]} == replay
    assert len(set(workspaces)) == 6
    assert all(r["messages"][-1] == ANSWER for r in rows)
    assert HINT not in json.dumps(rows) and guide not in [m for r in rows for m in r["messages"]]


@pytest.mark.parametrize("where", ["answer", "tool_result", "arguments", "call_id", "split", "prompt", "marker"])
def test_hint_gate_covers_the_entire_serialized_training_row(where):
    calls = 0
    fragment = "ＨＩＤＤＥＮ\u200b  intermediate, accumulator\nBEFORE"
    task = TASK if where != "prompt" else TASK | {"query": "Please inspect the hidden intermediate accumulator."}

    def run(job, _):
        nonlocal calls
        calls += 1
        turns = [ANSWER]
        if calls % 3 == 0:
            if where == "answer":
                turns = [ANSWER | {"content": fragment}]
            elif where in {"tool_result", "arguments", "call_id"}:
                key = {"arguments": "argument"}.get(where, where)
                turns = tool_turns(job, **{key: fragment})
            elif where == "split":
                turns = tool_turns(job, tool_result="hidden intermediate")
                turns[-1] = ANSWER | {"content": "accumulator before completing"}
            elif where == "marker":
                turns = [ANSWER | {"content": "[frontier_sft_teacher_hint]"}]
        return rollout_response(job, turns)

    rows, counts = export([task], "student@v1", 1, run,
                          lambda *_: PASSED | {"correctness": calls % 3 != 1},
                          lambda _: {"hint": HINT})
    assert rows == [] and counts == {"hint_leak": 2}


@pytest.mark.parametrize("grades, outcome", [([False, False], "guided_failed"),
                                             ([False, True, False], "replay_failed")])
def test_distill_drops_unverified_repairs(grades, outcome):
    checks = iter(grades * 2)
    rows, counts = export([TASK], "student@v1", 1,
                          lambda j, _: rollout_response(j, [ANSWER]),
                          lambda *_: PASSED | {"performance": next(checks)},
                          lambda _: {"hint": HINT})
    assert rows == [] and counts == {outcome: 2}


def _executable(path, program):
    path.write_text(f"#!{sys.executable}\n" + program)
    path.chmod(0o700)
    return str(path)


def _cli(*args, check=True):
    return subprocess.run([sys.executable, "-m", "selfforge.frontier_sft", *args],
                          cwd=ROOT, capture_output=True, text=True, check=check)


@pytest.mark.parametrize("mode", ["reject", "distill", "duplicate"])
def test_cli_runs_exports_and_refuses_ambiguous_json(tmp_path, capsys, mode):
    tasks = tmp_path / "tasks.jsonl"
    tasks.write_text(json.dumps(TASK) + "\n")
    adapter = _executable(tmp_path / "adapter",
        "import json, sys\n"
        "r = json.load(sys.stdin)\n"
        "if sys.argv[1] == 'rollout':\n"
        "    print(json.dumps(dict(rollout_id=r['rollout_id'], checkpoint=r['checkpoint'], "
        f"turns={[ANSWER]!r})))\n"
        "elif sys.argv[1] == 'hint':\n"
        f"    print(json.dumps({dict(hint=HINT)!r}))\n"
        "else:\n"
        f"    mode = {mode!r}\n"
        f"    grade = {PASSED!r}\n"
        "    if mode == 'duplicate':\n"
        "        print('{\"correctness\":false,\"correctness\":true,\"performance\":true}')\n"
        "    else:\n"
        "        grade['correctness'] = mode != 'distill' or r['rollout']['rollout_id'].count(':') == 3\n"
        "        print(json.dumps(grade))\n")
    base = [str(tasks), "--checkpoint", "student@v1"]
    assert len(_cli("plan", *base).stdout.splitlines()) == 2
    args = ["distill", "--teacher", adapter] if mode == "distill" else ["reject"]
    status = main([*args, *base, "--runner", adapter, "--verifier", adapter])
    out, err = capsys.readouterr()
    if mode == "duplicate":
        assert status == 2 and not out and "duplicate JSON key" in err
    else:
        assert status == 0
        assert json.loads(err) == {("accepted" if mode == "reject" else "recovered"): 2}
        assert len(out.splitlines()) == 2
        assert all(set(json.loads(line)) == {"messages", "tools"} for line in out.splitlines())
        assert HINT not in out


def test_cli_child_failure_does_not_export_or_print_private_stderr(tmp_path, capsys):
    tasks = tmp_path / "tasks.jsonl"
    tasks.write_text(json.dumps(TASK) + "\n")
    adapter = _executable(tmp_path / "runner", f"import sys\nprint({HINT!r}, file=sys.stderr)\nsys.exit(3)\n")
    assert main(["reject", str(tasks), "--checkpoint", "student@v1",
                 "--runner", adapter, "--verifier", adapter]) == 2
    out, err = capsys.readouterr()
    assert not out and "status 3" in err and HINT not in err


def test_cli_synthesis_outputs_clean_tasks_and_median(tmp_path, monkeypatch, capsys):
    import os

    manifest, seeds = tmp_path / "manifest.json", tmp_path / "seeds.json"
    manifest.write_text(json.dumps([MANIFEST | {"test_oracles": ORACLES}]))
    seeds.write_text(json.dumps(SEEDS))
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])
    _executable(tmp_path / "gh",
                "import sys\n"
                f"replies = {{'view': {github(['pr', 'view'])!r}, 'diff': {DIFF!r}, "
                f"'api': {github(['api', '/git/commits/'])!r}}}\n"
                "print(replies['diff' if '/compare/' in sys.argv[2] else "
                "sys.argv[2] if sys.argv[1] == 'pr' else 'api'])\n")
    adapter = _executable(tmp_path / "generator",
                          "import json, sys\n"
                          "request = json.load(sys.stdin)\n"
                          f"assert request['seed_prompts'] == {SEEDS!r}\n"
                          f"assert request['test_oracles'] == {list(ORACLES.values())!r}\n"
                          f"print(json.dumps({dict(query=QUERY)!r}))\n")
    assert main(["synthesize", str(manifest), "--seeds", str(seeds), "--generator", adapter]) == 0
    out, err = capsys.readouterr()
    assert json.loads(out) == TASK
    assert json.loads(err) == {"queries": 1, "median_words": len(QUERY.split())}
