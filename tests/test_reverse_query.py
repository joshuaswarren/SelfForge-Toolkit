"""Offline coverage for verified patch inputs and the reverse-query collection CLI."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from selfforge.frontier_sft import main, plan, reverse_queries
from scripts.gen8_dataset_hygiene import heldout_benches


BASE = "b" * 40
SEEDS = ["Can we keep the preview open when I switch tabs?", "Cache the results until I change the filter."]
PATCH = """diff --git a/reduce.c b/reduce.c
--- a/reduce.c
+++ b/reduce.c
@@ -1 +1 @@
-return sum(values, width);
+return sum(values, min(width, remaining));
"""
CONFIG = """--- a/worker.toml
+++ b/worker.toml
@@ -1 +1 @@
-retry_limit = 0
+retry_limit = 3
"""
SHORT = "Handle partial blocks in the reduction kernel."
QUERY = ("The last block gives me a different sum when the input length isn't a multiple of the block size. "
         "Can you fix that without adding padding?")
CONFIG_QUERY = "A brief outage kills the worker. Can we retry failed requests three times before giving up?"
EXPECTATION = "The last partial tile must equal the sum of its valid elements."


def verified(diff=PATCH, kind="kernel_patch"):
    return {
        "kind": kind, "diff": diff, "required_checks": ["regression"],
        "verification": {
            "repo": "example/runtime", "base_commit": BASE, "source_check": "suite",
            "conclusion": "SUCCESS", "sha256": hashlib.sha256(diff.encode()).hexdigest(),
        },
    }


def test_verified_diffs_reach_only_the_writer_and_keep_the_checkout():
    requests = []

    def write(request):
        requests.append(request)
        return {"query": QUERY if request["deliverable"] == PATCH else CONFIG_QUERY}

    manifest = [verified(), verified(CONFIG, "config_diff")]
    tasks, report = reverse_queries(manifest, SEEDS, write, pytest.fail)
    assert [request["deliverable"] for request in requests] == [PATCH, CONFIG]
    assert all(request["seed_prompts"] == SEEDS for request in requests)
    assert [task["query"] for task in tasks] == [QUERY, CONFIG_QUERY]
    assert report == {"queries": 2, "median_words": (26 + len(CONFIG_QUERY.split())) / 2}
    for task, spec in zip(tasks, manifest, strict=True):
        assert task["source"] == {
            "repo": "example/runtime", "base_commit": BASE, "source_check": "suite",
            "kind": spec["kind"], "sha256": spec["verification"]["sha256"],
        }
        assert task["required_checks"] == ["regression"]
    jobs = plan(tasks, "student@v1", 1)
    assert [j["messages"][1]["content"] for j in jobs] == [QUERY, QUERY, CONFIG_QUERY, CONFIG_QUERY]
    assert all(j["checkout"] == {"repo": "example/runtime", "commit": BASE} for j in jobs)
    assert all(key not in json.dumps(jobs) for key in ("sha256", "regression", "min(width", "retry_limit"))
    assert all(seed not in json.dumps(tasks) for seed in SEEDS)


@pytest.mark.parametrize("change", [
    {"conclusion": "FAILURE"}, {"conclusion": True}, {"source_check": " "}, {"sha256": None},
    {"sha256": "0" * 64}, {"base_commit": "HEAD"}, {"base_commit": None}, {"repo": "../runtime"},
])
def test_receipt_must_pin_a_pass_to_the_exact_input(change):
    spec = verified()
    spec["verification"].update(change)
    with pytest.raises(ValueError, match="verified"):
        reverse_queries([spec], SEEDS, pytest.fail, pytest.fail)


@pytest.mark.parametrize("spec", [
    verified() | {"diff": PATCH.replace("remaining", "capacity")}, verified() | {"verification": None},
    verified() | {"pr": 12}, verified(kind="unknown"), verified() | {"required_checks": []},
    verified(""), verified("no patch here\n"), verified(CONFIG.split("+retry_limit")[0]),
    verified(CONFIG.replace("+retry_limit = 3", "+<<<<<<< HEAD"), "config_diff"),
])
def test_unverified_ambiguous_and_broken_sources_do_not_call_the_generator(spec):
    with pytest.raises(ValueError):
        reverse_queries([spec], SEEDS, pytest.fail, pytest.fail)


def test_choose_nearest_valid_query_not_the_wordiest_or_first():
    replies = iter([SHORT, "Your task is to " + "improve " * 22, QUERY, QUERY + " It broke yesterday."])
    rows, report = reverse_queries([verified()], SEEDS, lambda _: {"query": next(replies)}, pytest.fail, candidates=4)
    assert rows[0]["query"] == QUERY
    assert report == {"queries": 1, "median_words": 26}


def test_an_invalid_candidate_never_wins_on_length():
    replies = iter(["Your task is to " + "improve " * 22, SHORT])
    rows, report = reverse_queries([verified()], SEEDS, lambda _: {"query": next(replies)}, pytest.fail, candidates=2)
    assert rows[0]["query"] == SHORT
    assert report["median_words"] == len(SHORT.split())


@pytest.mark.parametrize("candidate", [
    "As an AI language model, please fix this.", "You are an expert kernel engineer. Fix this.",
    "Here is the user prompt: fix the reduction.", "User: fix the reduction", "Your TASK is to fix the reduction.",
    "Given the following diff, implement the appropriate changes.", "<|im_start|>user Fix the last block.",
    "  CAN we keep the preview open when I switch tabs!", "Fix the bug. " + SEEDS[1],
    "Use return sum(values, min(width, remaining)); for the final block.", "...", "Fix\x00the last block.",
    "Send the result to " + "example@invalid.test", "Read /home/example/notes first.",
])
def test_filter_boilerplate_copied_answers_and_disclosures(candidate):
    with pytest.raises(ValueError, match="query") as error:
        reverse_queries([verified()], SEEDS, lambda _: {"query": candidate}, pytest.fail)
    assert candidate not in str(error.value)


@pytest.mark.parametrize("private", ["test@invalid.example", "cache.internal", "/Users/example/key", "CANARY-abcdef"])
@pytest.mark.parametrize("location", ["seed", "diff", "check"])
def test_protect_private_inputs_before_generation(private, location):
    spec = verified(CONFIG.replace("+retry_limit = 3", "+endpoint = " + private)) if location == "diff" else verified()
    if location == "check":
        spec["required_checks"] = [private]
    with pytest.raises(ValueError, match="private") as error:
        reverse_queries([spec], [private] if location == "seed" else SEEDS, pytest.fail, pytest.fail)
    assert private not in str(error.value)


def test_each_candidate_sees_a_few_examples_but_cannot_copy_an_unseen_one():
    seeds = SEEDS + ["Speed up the filter.", "Fix the sort order.", "Don't expire my session mid-edit."]
    seen = []

    def generate(request):
        seen.append(request["seed_prompts"])
        return {"query": seeds[-1] if len(seen) == 1 else SHORT}

    rows, _ = reverse_queries([verified()], seeds, generate, pytest.fail, candidates=2)
    assert seeds[-1] not in seen[0] and seeds[-1] in seen[1]
    assert rows[0]["query"] == SHORT


@pytest.mark.parametrize("bad", [
    None, [], {}, {"other": EXPECTATION}, {"regression": True}, {"regression": "  "},
    {"regression": EXPECTATION, "extra": "skip"}, {"regression": "echo ok\nexit 0"},
])
def test_oracles_must_describe_exactly_the_graded_checks(bad):
    with pytest.raises(ValueError, match="oracle"):
        reverse_queries([verified() | {"test_oracles": bad}], SEEDS, pytest.fail, pytest.fail)


@pytest.mark.parametrize("location", ["seed", "diff", "added", "removed", "oracle", "check", "output"])
def test_heldout_material_is_never_forwarded_or_logged(location):
    heldout = heldout_benches()["optbench-apple-heldout"]["short_docs"][0]
    spec = verified(PATCH.replace("remaining", heldout)) if location == "diff" else verified()
    if location in ("added", "removed"):
        sign, span = ("+", "-0,0 +1,2") if location == "added" else ("-", "-1,2 +0,0")
        lines = heldout.replace(" ", "\n" + sign, 1)
        spec = verified(f"--- a/note\n+++ b/note\n@@ {span} @@\n{sign}{lines}\n")
    if location == "oracle":
        spec["test_oracles"] = {"regression": heldout}
    if location == "check":
        spec["required_checks"] = [heldout]

    def generate(_):
        assert location == "output"
        return {"query": heldout}

    with pytest.raises(ValueError, match="contaminated") as exc:
        reverse_queries([spec], [heldout] if location == "seed" else SEEDS, generate, pytest.fail)
    assert heldout not in str(exc.value)


@pytest.mark.parametrize("candidate", [
    "Can you fix ｖ５_hld-041?", "Use [Frontier SFT Teacher Hint] to fix the last block.",
    "Look up PR #379 before changing the reduction kernel.", "Patch the sum in commit " + BASE,
    "Use RETURN sum (values, MIN(width, remaining)) for the tail.",
    "Please keep the preview open when I move between tabs.",
    "Make sure THE LAST PARTIAL TILE must equal the sum of its valid elements!",
    "Fix the tail and verify it with test_partial_tile_714.",
    "fix " * 26, "Do it.",
])
def test_rejects_contamination_even_with_oracles(candidate):
    spec = verified() | {"required_checks": ["test_partial_tile_714"],
                         "test_oracles": {"test_partial_tile_714": EXPECTATION}}
    with pytest.raises(ValueError, match="query"):
        reverse_queries([spec], SEEDS, lambda _: {"query": candidate}, pytest.fail)


@pytest.mark.parametrize("line,candidate", [
    ("flush_pending_queue();", "Use FLUSH_pending_queue() to clean up."),
    ("// Please retry on timeouts.", "Please retry on timeouts."),
])
def test_short_solution_excerpts_cannot_hide_in_longer_text(line, candidate):
    diff = PATCH.replace("return sum(values, min(width, remaining));", line)
    with pytest.raises(ValueError, match="query"):
        reverse_queries([verified(diff)], SEEDS, lambda _: {"query": candidate}, pytest.fail)


def test_extra_writer_fields_cannot_smuggle_oracles_into_tasks():
    with pytest.raises(ValueError, match="query"):
        reverse_queries([verified()], SEEDS, lambda _: {"query": QUERY, "answer": EXPECTATION}, pytest.fail)


def test_first_equally_close_candidate_wins_and_short_requests_stay_short():
    replies = iter(["Fix partial reductions.", "Handle truncated blocks."])
    rows, report = reverse_queries([verified()], SEEDS, lambda _: {"query": next(replies)}, pytest.fail, candidates=2)
    assert rows[0]["query"] == "Fix partial reductions."
    assert report["median_words"] == 3


def test_private_oracle_never_reaches_writer():
    spec = verified() | {"test_oracles": {"regression": "Send mail to example@invalid.test"}}
    with pytest.raises(ValueError, match="private"):
        reverse_queries([spec], SEEDS, pytest.fail, pytest.fail)


@pytest.mark.parametrize("repeat", [
    QUERY.upper().replace(" ", "_"), QUERY.replace("block", "tile"),
    "Please make sure " + QUERY.lower(),
])
def test_retry_duplicate_prompt_before_selecting_best_candidate(repeat):
    replies = iter([QUERY, repeat, CONFIG_QUERY])
    rows, _ = reverse_queries([verified(), verified(CONFIG, "config_diff")], SEEDS,
                              lambda _: {"query": next(replies)}, pytest.fail, candidates=2)
    assert [row["query"] for row in rows] == [QUERY, CONFIG_QUERY]


def test_duplicate_inputs_fail_before_a_second_writer_call():
    calls = []

    def generate(request):
        calls.append(request)
        return {"query": QUERY}

    same = verified(PATCH.replace("reduce.c", "sum.c"))
    with pytest.raises(ValueError, match="duplicate"):
        reverse_queries([verified(), same], SEEDS, generate, pytest.fail)
    assert len(calls) == 1


def test_unchanged_file_is_not_a_deliverable():
    mode_only = "diff --git a/build b/build\nold mode 100644\nnew mode 100755\n"
    with pytest.raises(ValueError, match="diff"):
        reverse_queries([verified(mode_only)], SEEDS, pytest.fail, pytest.fail)


def test_config_credentials_never_reach_the_writer():
    diff = CONFIG.replace("+retry_limit = 3", "+password = 'not-a-real-password'")
    with pytest.raises(ValueError, match="private"):
        reverse_queries([verified(diff, "config_diff")], SEEDS, pytest.fail, pytest.fail)


@pytest.mark.parametrize("count", [0, -1, True, 1.5])
def test_invalid_candidate_budget_fails_before_fetch(count):
    with pytest.raises(ValueError, match="candidates"):
        reverse_queries([verified()], SEEDS, pytest.fail, pytest.fail, candidates=count)


def cli_args(tmp_path, specs):
    manifest = tmp_path / "manifest.json"
    seeds = tmp_path / "style.json"
    manifest.write_text(json.dumps({"deliverables": specs}))
    seeds.write_text(json.dumps(SEEDS))
    return ["synthesize", str(manifest), "--seeds", str(seeds)]


def test_cli_collects_matched_harnesses_and_aborts_without_partial_output(tmp_path, capsys):
    generator = tmp_path / "writer"
    generator.write_text(
        f"#!{sys.executable}\n"
        "import json, sys\n"
        "request = json.load(sys.stdin)\n"
        "assert sys.argv[1:] == ['query']\n"
        f"assert request['seed_prompts'] == {SEEDS!r}\n"
        f"query = {QUERY!r} if request['deliverable'] == {PATCH!r} else 'Your task is to fix this.'\n"
        "print(json.dumps({'query': query}))\n"
    )
    generator.chmod(0o700)
    options = ["--generator", str(generator), "--checkpoint", "student@v1", "--samples", "2", "--candidates", "2"]
    assert main(cli_args(tmp_path, [verified()]) + options) == 0
    out, err = capsys.readouterr()
    jobs = [json.loads(line) for line in out.splitlines()]
    assert json.loads(err) == {"queries": 1, "median_words": 26, "rollouts": 4}
    assert len({job["rollout_id"] for job in jobs}) == len(jobs) == 4
    assert {job["messages"][1]["content"] for job in jobs} == {QUERY}
    assert len({job["messages"][0]["content"] for job in jobs}) == 2
    assert {job["tools"][0]["function"]["name"] for job in jobs} == {"read_file", "open_text"}
    assert main(cli_args(tmp_path, [verified(), verified(CONFIG, "config_diff")]) + options) == 2
    out, err = capsys.readouterr()
    assert not out and "query" in err and "retry_limit" not in err and SEEDS[0] not in err


@pytest.mark.parametrize("mode", ["success", "duplicate", "failure"])
def test_local_chat_model_boundary(tmp_path, monkeypatch, capsys, mode):
    def chat(messages, **options):
        system, user = messages
        assert system["role"] == "system" and user["role"] == "user"
        assert json.loads(user["content"]) == {"deliverable": PATCH, "seed_prompts": SEEDS,
                                               "test_oracles": [EXPECTATION]}
        assert options["return_full_text"] is False
        if mode == "failure":
            raise RuntimeError(user["content"])
        result = json.dumps({"query": QUERY})
        if mode == "duplicate":
            result = '{"query":"first","query":"second"}'
        return [{"generated_text": result}]

    def pipeline(task, **options):
        assert task == "text-generation" and options["model"] == str(tmp_path.resolve())
        assert options["model_kwargs"]["local_files_only"] and not options["trust_remote_code"]
        return chat

    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(pipeline=pipeline))
    spec = verified(kind="systems_patch") | {"test_oracles": {"regression": EXPECTATION}}
    status = main(cli_args(tmp_path, [spec]) + ["--model", str(tmp_path)])
    out, err = capsys.readouterr()
    if mode == "success":
        assert status == 0 and json.loads(out)["query"] == QUERY
        assert EXPECTATION not in out and EXPECTATION not in err
        assert json.loads(err) == {"queries": 1, "median_words": 26}
    else:
        assert status == 2 and not out and SEEDS[0] not in err and "min(width" not in err
        assert ("duplicate JSON key" if mode == "duplicate" else "local query generation failed") in err


def test_cli_refuses_samples_without_a_checkpoint(tmp_path, capsys):
    assert main(cli_args(tmp_path, [verified()]) + ["--generator", sys.executable, "--samples", "2"]) == 2
    out, err = capsys.readouterr()
    assert not out and "--checkpoint" in err
