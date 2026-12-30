"""Local trace harvest for the three-model RSI loop: rows are RSI-3 attempts the local verifier passes, the
server's identity is checked, and the file counts per model.

Run: python3 -m pytest tests/test_rsi_trace_harvest.py
Network-free: the servers are fakes behind the ``asker``/``lister`` seams.
"""
from __future__ import annotations

import hashlib
import json
import random
import string
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import clean_trace_loader as loader  # noqa: E402
import replay_curator  # noqa: E402
import rsi_trace_harvest as h  # noqa: E402
import trace_verifier as tv  # noqa: E402
from selfforge import rsi  # noqa: E402

SAMPLING = {"max_tokens": 64, "temperature": 1.0, "top_p": 0.95}
PORTS = {"30B-Dense": 8231, "35B": 8235, "12B-Dense": 8232}


def words(seed, n=30):
    rng = random.Random(seed)
    return " ".join("".join(rng.choices(string.ascii_lowercase, k=6)) for _ in range(n))


def endpoint(slug):
    return f"http://127.0.0.1:{PORTS[slug]}/v1"


class Servers:
    """One llama.cpp-shaped server per model: ``/models`` lists its id, every reply names it."""

    def __init__(self, *, finish="stop", answers=None, faults=None, ids=None, listed=None):
        self.ids = {**{slug: f"selfforge-{slug.lower()}" for slug in rsi.MODELS}, **(ids or {})}
        self.listed = listed or {}
        self.finish, self.answers, self.faults = finish, answers or {}, faults or {}
        self.bodies: list[tuple[str, dict]] = []

    def slug(self, url):
        return next(slug for slug in rsi.MODELS if endpoint(slug) == url)

    def lister(self, url, timeout):
        return self.listed.get(url) or [self.ids[self.slug(url)]]

    def asker(self, url, body, timeout):
        slug = self.slug(url)
        self.bodies.append((url, body))
        if slug in self.faults:
            raise self.faults[slug]
        key = (slug, body["messages"][0]["content"])
        reply = self.answers.get(key)
        if isinstance(reply, Exception):
            raise reply
        finish = self.finish if isinstance(self.finish, str) else self.finish[slug]
        answer = reply if key in self.answers else words(len(self.bodies))
        return {"model": self.ids[slug], "choices": [{"message": {"content": answer}, "finish_reason": finish}],
                "usage": {"prompt_tokens": 9, "completion_tokens": 30, "total_tokens": 39}}


def targets(*slugs, **overrides):
    return [h.Target(slug, endpoint(slug), **overrides) for slug in (slugs or rsi.MODELS)]


def collect(tmp_path, servers, *slugs, prompts=None, out=None, **kwargs):
    out = out or tmp_path / "traces.jsonl"
    slugs = slugs or rsi.MODELS
    return h.collect(targets(*slugs), prompts if prompts is not None else h.PROMPTS, out,
                     sampling=SAMPLING, timeout=1, asker=servers.asker, lister=servers.lister, **kwargs), out


def rows(out):
    return [json.loads(line) for line in out.read_text().splitlines()]


# ---- the prompts and the model check --------------------------------------------------


def test_the_three_models_are_the_loop_models():
    assert h.MODELS == ("30B-Dense", "35B", "12B-Dense") == rsi.MODELS


def test_builtin_prompts_are_general_and_unique():
    ids = [prompt["id"] for prompt in h.PROMPTS]
    assert len(ids) == len(set(ids)) == 6
    assert {prompt["topic"] for prompt in h.PROMPTS} == {"coding", "reasoning", "instruction"}
    for prompt in h.PROMPTS:
        assert replay_curator.kind_of(prompt, [{"role": "user", "content": prompt["prompt"]}]) == "general"
        assert not h.privacy.scan_text(prompt["prompt"])


@pytest.mark.parametrize("slug, ident, expected", [
    ("30B-Dense", "selfforge-30b-dense-gen7", True),
    ("30B-Dense", "SelfForge-30B-Dense-Gen7", True),
    ("30B-Dense", "30b-dense", True),
    ("35B", "selfforge-35b-gen6", True),
    ("12B-Dense", "selfforge-12b-dense-gen8.2", True),
    ("35B", "selfforge-135b-gen6", False),
    ("35B", "selfforge-35bx", False),
    ("12B-Dense", "selfforge-35b-gen6", False),
    ("30B-Dense", "selfforge-12b-dense-gen8.2", False),
    ("35B", "/home/user/models/Qwen3-4B-Q4_K_M.gguf", False),
])
def test_which_ids_name_a_slug(slug, ident, expected):
    assert h.names_slug(slug, ident) is expected


def test_a_key_in_the_endpoint_url_never_reaches_a_trace():
    assert h.safe_endpoint("https://user:s3cret@example.test:8080/v1?api_key=x#frag") == "https://example.test:8080/v1"
    assert h.safe_endpoint("http://127.0.0.1:8231/v1") == "http://127.0.0.1:8231/v1"
    assert h.safe_endpoint("http://[::1]:8231/v1/") == "http://[::1]:8231/v1/"


def test_one_listed_model_that_names_the_slug_is_taken():
    target = h.Target("35B", endpoint("35B"))
    assert h.served_id(target, ["selfforge-35b-gen6"]) == "selfforge-35b-gen6"
    assert h.served_id(h.Target("35B", endpoint("35B"), served_as="door-35b"), ["door-35b", "splice"]) == "door-35b"


@pytest.mark.parametrize("listed, served_as, match", [
    (["selfforge-30b-dense-gen7"], None, "does not name"),
    (["door-35b", "splice"], None, "lists 2 models"),
    (["splice"], "door-35b", "is not served"),
    (["door-35b"], "splice", "is not served"),
])
def test_a_server_that_does_not_name_the_model_refuses(listed, served_as, match):
    with pytest.raises(h.Refused, match=match):
        h.served_id(h.Target("35B", endpoint("35B"), served_as=served_as), listed)


# ---- collect: rows the existing gates accept ---------------------------------------------


def test_collect_writes_verifier_clean_rows_for_each_model(tmp_path):
    report, out = collect(tmp_path, Servers())
    assert report["ok"] is True and report["missing"] == [] and report["dropped"] == {} and report["errors"] == {}
    assert report["sha256"] == hashlib.sha256(out.read_bytes()).hexdigest()
    assert {slug: m["rows"] for slug, m in report["models"].items()} == {slug: 6 for slug in rsi.MODELS}
    assert all(m["finish_reasons"] == {"stop": 6} and m["asked_now"] == m["written_now"] == 6
               for m in report["models"].values())
    written = rows(out)
    assert len(written) == 18 and tv.verify_rsi_jsonl(out) == (18, [], report["sha256"])
    for row in written:
        slug = row["meta"]["model_slug"]
        assert "verdict" not in row  # the harvester runs no verifier
        assert row["schema"] == h.SCHEMA and row["proposer_model"] == f"SelfForge-{slug}" and row["turn"] == 1
        assert row["source"] == row["response"] and isinstance(row["source"], str)
        assert row["meta"]["served_model"] == f"selfforge-{slug.lower()}" and row["meta"]["endpoint"] == endpoint(slug)
        assert row["meta"]["finish_reason"] == "stop" and row["meta"]["usage"]["total_tokens"] == 39
        assert row["meta"]["sampling"] == {**SAMPLING, "seed": h.seed_of(slug, row["task_id"])}
        assert row["trace_id"].startswith(f"{slug}-{row['task_id']}-") and row["ts"].endswith("Z")
        assert loader.kind_problem("rsi", row) is None and loader.kind_problem("inference", row) is None


def test_the_replay_curator_keeps_the_harvest_as_general_replay(tmp_path):
    servers = Servers()
    _report, out = collect(tmp_path, servers)
    report = replay_curator.curate([out], "SelfForge-30B-Dense", tmp_path / "curated")
    assert report["read"] == 18 and report["kept"]["general"] == {"rows": 6, "distinct_prompts": 6}
    assert report["kept"]["kernel"]["rows"] == 0
    assert report["models"] == {f"SelfForge-{slug}": 6 for slug in rsi.MODELS}
    kept = rows(tmp_path / "curated" / "general.jsonl")
    assert all(row["replay_kind"] == "general" and row["model"] == "SelfForge-30B-Dense" for row in kept)
    assert {row["task_id"] for row in kept} == {prompt["id"] for prompt in h.PROMPTS}


def test_each_request_is_the_prompt_with_a_seed_per_model_and_prompt(tmp_path):
    servers = Servers()
    collect(tmp_path, servers)
    assert len(servers.bodies) == 18
    for (url, body), row in zip(servers.bodies, rows(tmp_path / "traces.jsonl")):
        assert url == endpoint(row["meta"]["model_slug"])
        assert body == {"model": row["meta"]["served_model"],
                        "messages": [{"role": "user", "content": row["prompt"]}], **SAMPLING,
                        "seed": h.seed_of(row["meta"]["model_slug"], row["task_id"])}
    assert h.seed_of("35B", "coding-1") != h.seed_of("30B-Dense", "coding-1") != h.seed_of("30B-Dense", "coding-2")


def test_config_fields_are_recorded_not_guessed(tmp_path):
    target = h.Target("30B-Dense", endpoint("30B-Dense"), served_as="selfforge-30b-dense-gen7",
                      proposer_model="SelfForge-30B-Dense-gen7", proposer_quant="Q4_K_M")
    servers = Servers(ids={"30B-Dense": "selfforge-30b-dense-gen7"})
    report = h.collect([target], h.PROMPTS, tmp_path / "t.jsonl", sampling=SAMPLING, timeout=1,
                       asker=servers.asker, lister=servers.lister)
    assert report["ok"] and report["models"]["30B-Dense"]["proposer_model"] == "SelfForge-30B-Dense-gen7"
    [row] = rows(tmp_path / "t.jsonl")[:1]
    assert row["proposer_model"] == "SelfForge-30B-Dense-gen7" and row["proposer_quant"] == "Q4_K_M"
    plain = tmp_path / "plain.jsonl"
    collect(tmp_path, Servers(), "30B-Dense", prompts=h.PROMPTS[:1], out=plain)
    assert "proposer_quant" not in rows(plain)[0]


def test_reasoning_and_fingerprint_are_kept_when_the_server_sends_them(tmp_path):
    servers = Servers()
    original = servers.asker

    def asker(url, body, timeout):
        reply = original(url, body, timeout)
        reply["choices"][0]["message"]["reasoning_content"] = "first I think"
        reply["system_fingerprint"] = "fp-1"
        return reply

    report = h.collect(targets("35B"), h.PROMPTS[:1], tmp_path / "t.jsonl", sampling=SAMPLING, timeout=1,
                       asker=asker, lister=servers.lister)
    [row] = rows(tmp_path / "t.jsonl")
    assert report["ok"] and row["reasoning_content"] == "first I think" and row["system_fingerprint"] == "fp-1"


# ---- collect: what is not written -----------------------------------------------------------


@pytest.mark.parametrize("content, problem", [
    (None, "no answer in the reply"),
    ("", "empty answer"),
    ("  \n\t", "empty answer"),
    ("Deploy with AKIAABCDEFGHIJKLMNOP and go.", "private data"),
])
def test_an_answer_that_would_not_verify_is_counted_not_written(tmp_path, content, problem):
    servers = Servers(answers={("35B", prompt["prompt"]): content for prompt in h.PROMPTS})
    report, out = collect(tmp_path, servers, "35B")
    assert report["ok"] is False and report["missing"] == ["35B"]
    assert report["models"]["35B"]["asked_now"] == 6 and report["models"]["35B"]["written_now"] == 0
    assert report["dropped"] == {problem: 6} and report["errors"] == {}
    assert not rows(out) and tv.verify_rsi_jsonl(out) == (0, [], report["sha256"])


def test_one_bad_answer_leaves_the_others_in_the_file(tmp_path):
    servers = Servers(answers={("35B", h.PROMPTS[0]["prompt"]): "   "})
    report, out = collect(tmp_path, servers, "35B")
    assert report["ok"] is True and report["dropped"] == {"empty answer": 1}
    assert report["models"]["35B"]["asked_now"] == 6 and report["models"]["35B"]["written_now"] == 5
    assert [row["task_id"] for row in rows(out)] == [prompt["id"] for prompt in h.PROMPTS[1:]]


def test_a_cut_off_answer_is_recorded_as_cut_off_without_a_verdict(tmp_path):
    report, out = collect(tmp_path, Servers(finish="length"))
    row = rows(out)[0]
    assert report["ok"] is True and report["models"]["30B-Dense"]["finish_reasons"] == {"length": 6}
    assert row["meta"]["finish_reason"] == "length" and "verdict" not in row
    assert tv.rsi_findings(row, "r") == []  # valid shape: a pass is what a cut-off cannot be
    assert replay_curator.trace_problem(row, "SelfForge-30B-Dense") == "stopped by length"


def test_another_model_answering_stops_the_run_and_writes_no_row_for_it(tmp_path):
    servers = Servers()

    def asker(url, body, timeout):
        reply = servers.asker(url, body, timeout)
        if body["messages"][0]["content"] == h.PROMPTS[2]["prompt"] and url == endpoint("35B"):
            reply["model"] = "qwen3-4b"
        return reply

    with pytest.raises(h.Refused, match="asked selfforge-35b for 35B, but 'qwen3-4b' answered reasoning-1"):
        h.collect(targets(), h.PROMPTS, tmp_path / "traces.jsonl", sampling=SAMPLING, timeout=1,
                  asker=asker, lister=servers.lister)
    assert [row["meta"]["model_slug"] for row in rows(tmp_path / "traces.jsonl")] == ["30B-Dense"] * 6 + ["35B"] * 2


def test_a_server_for_another_model_is_refused_before_anything_is_asked(tmp_path):
    servers = Servers(ids={"35B": "selfforge-12b-dense-gen8.2"})
    with pytest.raises(h.Refused, match="answers as 'selfforge-12b-dense-gen8.2', which does not name it"):
        collect(tmp_path, servers, "35B")
    assert servers.bodies == [] and not (tmp_path / "traces.jsonl").exists()


def test_a_server_that_lists_several_models_needs_served_as(tmp_path):
    servers = Servers(listed={endpoint("35B"): ["splice", "door-35b"]})
    with pytest.raises(h.Refused, match="lists 2 models"):
        collect(tmp_path, servers, "35B")
    assert servers.bodies == [] and not (tmp_path / "traces.jsonl").exists()
    target = h.Target("35B", endpoint("35B"), served_as="door-35b")
    servers.ids["35B"] = "door-35b"
    report = h.collect([target], h.PROMPTS[:1], tmp_path / "t.jsonl", sampling=SAMPLING, timeout=1,
                       asker=servers.asker, lister=servers.lister)
    assert report["ok"] and rows(tmp_path / "t.jsonl")[0]["meta"]["served_model"] == "door-35b"


def test_failed_requests_are_counted_and_five_in_a_row_stop_the_run(tmp_path):
    faults = {slug: OSError("reset") for slug in rsi.MODELS}
    with pytest.raises(h.Refused, match="5 requests in a row failed, the last with OSError: reset"):
        collect(tmp_path, Servers(faults=faults), "30B-Dense")
    assert not (tmp_path / "traces.jsonl").exists() or rows(tmp_path / "traces.jsonl") == []


def test_nothing_to_collect_is_refused_not_passed(tmp_path):
    servers = Servers()
    with pytest.raises(h.Refused, match="nothing to collect"):
        collect(tmp_path, servers, "35B", prompts=[])
    with pytest.raises(h.Refused, match="nothing to collect"):
        h.collect([], h.PROMPTS, tmp_path / "t.jsonl", sampling=SAMPLING, timeout=1,
                  asker=servers.asker, lister=servers.lister)
    assert servers.bodies == [] and not (tmp_path / "traces.jsonl").exists()


def test_a_good_reply_resets_the_failure_count(tmp_path):
    servers = Servers()
    prompts = [{"id": f"p{i}", "prompt": words(i)} for i in range(9)]
    calls = []

    def asker(url, body, timeout):
        calls.append(url)
        if len(calls) % 2:
            raise OSError("flaky")
        return servers.asker(url, body, timeout)

    report = h.collect(targets("30B-Dense"), prompts, tmp_path / "t.jsonl", sampling=SAMPLING, timeout=1,
                       asker=asker, lister=servers.lister)
    assert report["ok"] and report["errors"] == {"OSError: flaky": 5} and report["models"]["30B-Dense"]["rows"] == 4
    assert [row["task_id"] for row in rows(tmp_path / "t.jsonl")] == ["p1", "p3", "p5", "p7"]
    # The unanswered pairs are asked again by the next run; the answered ones are not.
    report = h.collect(targets("30B-Dense"), prompts, tmp_path / "t.jsonl", sampling=SAMPLING, timeout=1,
                       asker=servers.asker, lister=servers.lister)
    assert report["ok"] and report["models"]["30B-Dense"] == {**report["models"]["30B-Dense"], "rows": 9, "asked_now": 5}


@pytest.mark.parametrize("reply, reason", [
    ({"model": "selfforge-35b", "choices": []}, "IndexError"),
    ({"model": "selfforge-35b", "choices": {}}, "TypeError"),
    ({"model": "selfforge-35b", "choices": [{}]}, "KeyError"),
    ({"model": "selfforge-35b"}, "KeyError"),
    ([], "TypeError"),
    (None, "TypeError"),
])
def test_a_reply_without_the_shape_of_a_completion_is_counted_not_written(tmp_path, reply, reason):
    servers = Servers()
    out = tmp_path / "t.jsonl"
    with pytest.raises(h.Refused, match="5 requests in a row failed"):
        h.collect(targets("35B"), h.PROMPTS, out, sampling=SAMPLING, timeout=1,
                  asker=lambda url, body, timeout: reply, lister=servers.lister)
    assert out.read_bytes() == b"" and tv.verify_rsi_jsonl(out)[:2] == (0, [])


def test_a_malformed_reply_between_good_ones_only_costs_its_own_request(tmp_path):
    servers = Servers()
    calls = []

    def asker(url, body, timeout):
        calls.append(url)
        return {"model": "selfforge-35b", "choices": []} if len(calls) == 2 else servers.asker(url, body, timeout)

    report = h.collect(targets("35B"), h.PROMPTS, tmp_path / "t.jsonl", sampling=SAMPLING, timeout=1,
                       asker=asker, lister=servers.lister)
    assert report["ok"] and report["models"]["35B"]["rows"] == 5 and report["errors"] == {
        "IndexError: list index out of range": 1}
    assert [row["task_id"] for row in rows(tmp_path / "t.jsonl")] == [p["id"] for p in h.PROMPTS if p["id"] != "coding-2"]


def test_main_refuses_any_bad_shape_with_44(tmp_path, capsys):
    def broken(url, timeout):
        raise IndexError("models: no data")

    real_list = h.list_models
    h.list_models = broken
    try:
        assert h.main(["collect", "--out", str(tmp_path / "t.jsonl"), "--serve", f"35B={endpoint('35B')}",
                       "--models", "35B"]) == 44
    finally:
        h.list_models = real_list
    assert json.loads(capsys.readouterr().out)["refused"] == "models: no data"


def test_a_pair_is_never_asked_twice_in_one_run(tmp_path):
    servers = Servers()
    report = h.collect(targets("35B", "35B"), [{"id": "p", "prompt": words(1)}] * 2, tmp_path / "t.jsonl",
                       sampling=SAMPLING, timeout=1, asker=servers.asker, lister=servers.lister)
    assert len(servers.bodies) == 1 and report["models"]["35B"]["rows"] == 1
    real_ask, real_list = h.ask, h.list_models
    h.ask, h.list_models = servers.asker, servers.lister
    try:
        args = ["collect", "--out", str(tmp_path / "cli.jsonl"), "--models", "35B", "35B", "12B-Dense",
                *sum([["--serve", f"{s}={endpoint(s)}"] for s in ("35B", "12B-Dense")], []), "--limit", "1"]
        assert h.main(args) == 0
    finally:
        h.ask, h.list_models = real_ask, real_list
    assert len(servers.bodies) == 3 and [r["meta"]["model_slug"] for r in rows(tmp_path / "cli.jsonl")] == ["35B", "12B-Dense"]


# ---- collect: resume and the file it appends to ----------------------------------------------


def test_a_second_run_asks_nothing_and_changes_no_byte(tmp_path):
    servers = Servers()
    collect(tmp_path, servers)
    out = tmp_path / "traces.jsonl"
    before, asked = out.read_bytes(), len(servers.bodies)
    report, _ = collect(tmp_path, servers)
    assert report["ok"] and len(servers.bodies) == asked and out.read_bytes() == before
    assert all(m["asked_now"] == 0 and m["rows"] == 6 for m in report["models"].values())


def test_a_second_run_only_asks_the_unanswered_pairs(tmp_path):
    servers = Servers()
    collect(tmp_path, servers, "30B-Dense")
    report, out = collect(tmp_path, servers)
    assert report["ok"] and len(servers.bodies) == 18
    assert report["models"]["30B-Dense"]["asked_now"] == 0 and report["models"]["35B"]["asked_now"] == 6
    assert len(rows(out)) == 18


def test_rows_of_one_model_from_another_server_are_not_mixed(tmp_path):
    collect(tmp_path, Servers())
    with pytest.raises(h.Refused, match="already holds 35B rows answered by 'selfforge-35b', not 'selfforge-35b-gen6'"):
        collect(tmp_path, Servers(ids={"35B": "selfforge-35b-gen6"}), "35B")


def test_a_file_holding_one_pair_under_two_servers_is_refused(tmp_path):
    _report, out = collect(tmp_path, Servers(), "35B")
    other = json.loads(json.dumps(rows(out)[0]))  # a file a hand or an older run could leave behind
    other["meta"]["served_model"] = "selfforge-35b-gen6"
    out.write_text(out.read_text() + json.dumps(other) + "\n")
    with pytest.raises(h.Refused, match=r"35B 'coding-1' is answered by 'selfforge-35b' and by 'selfforge-35b-gen6'"):
        collect(tmp_path, Servers(ids={"35B": "selfforge-35b-gen6"}), "35B")


def test_a_file_that_is_not_this_tools_output_is_refused(tmp_path):
    out = tmp_path / "attempts.jsonl"
    loop_row = {"trace_id": "r-1", "task_id": "r-1", "prompt": words(3), "source": "def forward(x):\n    return x\n",
                "proposer_model": "SelfForge-30B-Dense-gen7", "verdict": "pass", "meta": {"finish_reason": "stop"}}
    out.write_text(json.dumps(loop_row) + "\n")
    servers = Servers()
    with pytest.raises(h.Refused, match="attempts.jsonl:1: not a row this tool wrote"):
        collect(tmp_path, servers, "30B-Dense", out=out)
    assert servers.bodies == [] and out.read_text() == json.dumps(loop_row) + "\n"


def test_a_half_line_at_the_end_is_refused_not_skipped(tmp_path):
    collect(tmp_path, Servers(), "30B-Dense")
    out = tmp_path / "traces.jsonl"
    with out.open("a") as fh:
        fh.write('{"schema": "selfforge-rsi-trace-harvest/1", "source": "cut o')
    with pytest.raises(h.Refused, match="ends in a half line"):
        collect(tmp_path, Servers(), "35B")


# ---- verify -----------------------------------------------------------------------------------

def test_verify_passes_the_harvest_and_counts_per_model(tmp_path):
    _report, out = collect(tmp_path, Servers())
    report = h.verify([out])
    assert report["ok"] is True and report["missing"] == [] and report["findings"] == [] and report["unattributed_rows"] == 0
    assert report["files"] == {str(out): hashlib.sha256(out.read_bytes()).hexdigest()}
    assert {slug: m["rows"] for slug, m in report["models"].items()} == {slug: 6 for slug in rsi.MODELS}


def test_verify_fails_while_a_model_has_no_row(tmp_path):
    _report, out = collect(tmp_path, Servers(), "30B-Dense", "35B")
    report = h.verify([out])
    assert report["ok"] is False and report["missing"] == ["12B-Dense"]
    assert h.verify([out], ["30B-Dense"])["ok"] is True


def test_verify_fails_on_a_mutated_row_and_does_not_count_it(tmp_path):
    _report, out = collect(tmp_path, Servers(), "30B-Dense", "35B")
    kept = rows(out)
    kept[0]["source"], kept[0]["response"] = "   ", "   "
    out.write_text("".join(json.dumps(row) + "\n" for row in kept))
    report = h.verify([out], ["30B-Dense", "35B"])
    assert report["ok"] is False and report["models"]["30B-Dense"]["rows"] == 5
    assert [(f["code"], f["where"].endswith("traces.jsonl:1")) for f in report["findings"]] == [("empty_source", True)]


def test_verify_reads_the_loops_own_attempt_rows_by_proposer_name(tmp_path):
    path = tmp_path / "attempts.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in [
        {"trace_id": "r-1", "task_id": "r-1", "prompt": words(3), "source": "def forward(x):\n    return x\n",
         "proposer_model": "SelfForge-30B-Dense-gen7", "verdict": "pass", "meta": {"finish_reason": "stop"}},
        {"trace_id": "r-2", "task_id": "r-2", "prompt": words(4), "source": "def forward(x):\n    return x + 1\n",
         "proposer_model": "SelfForge-30B-Dense-gen7", "verdict": "fail", "meta": {"finish_reason": "length"}},
        {"trace_id": "o-1", "task_id": "o-1", "prompt": words(5), "source": words(6),
         "proposer_model": "Qwen3-4B", "meta": {}},
    ]))
    report = h.verify([path])
    assert report["ok"] is False and report["missing"] == ["35B", "12B-Dense"]
    assert report["models"]["30B-Dense"] == {"rows": 2, "finish_reasons": {"stop": 1, "length": 1}}
    assert report["unattributed_rows"] == 1 and report["findings"] == []


def test_verify_refuses_a_file_that_is_not_jsonl(tmp_path):
    path = tmp_path / "bad.jsonl"
    path.write_text('{"prompt": "p"}\nnot json\n')
    with pytest.raises(tv.Refused, match="not JSON"):
        h.verify([path])
    assert h.main(["verify", str(tmp_path / "gone.jsonl")]) == 44


# ---- corpus: the harvest as the input of the next RSI iteration -----------------------------------


def test_corpus_builds_one_training_corpus_per_model_from_its_own_rows(tmp_path):
    _report, out = collect(tmp_path, Servers())
    out_dir = tmp_path / "corpus"
    report = h.build_corpus([out], out_dir)
    assert report["schema"] == h.CORPUS_SCHEMA and report["command"] == "corpus"
    assert report["ok"] is True and report["without_kept_rows"] == [] and report["next_rsi_iteration"] == 2
    assert report["out_dir"] == str(out_dir) and report["files"] == {str(out): hashlib.sha256(out.read_bytes()).hexdigest()}
    assert sorted(path.name for path in out_dir.iterdir()) == sorted(rsi.MODELS)
    harvested = rows(out)
    for slug in rsi.MODELS:
        built = report["models"][slug]
        assert built["proposer_model"] == f"SelfForge-{slug}" and built["rows"] == 6 and built["kept_rows"] == 6
        assert built["served_models"] == [f"selfforge-{slug.lower()}"] and built["proposer_quant"] == []
        assert built["dropped"] == {} and built["rl_prompts_without_task_id"] == 0
        train = [json.loads(line) for line in (out_dir / slug / h.TRAIN).read_text().splitlines()]
        rl = [json.loads(line) for line in (out_dir / slug / h.RL_PROMPTS).read_text().splitlines()]
        assert len(train) == 6 and all(row["replay"] is True and row["model"] == f"SelfForge-{slug}" for row in train)
        assert all(row["replay_source"] == "base-self-generated" and row["replay_kind"] == "general" for row in train)
        own = {row["task_id"]: row for row in harvested if row["meta"]["model_slug"] == slug}
        for row in train:  # the chat is the prompt and the answer that model gave, nothing else
            assert row["messages"] == [{"role": "user", "content": own[row["task_id"]]["prompt"]},
                                       {"role": "assistant", "content": own[row["task_id"]]["response"]}]
        assert {row["task_id"] for row in rl} == set(own)
        assert all({"task_id", "family", "split", "verifier", "prompt", "rollouts"} <= set(row) for row in rl)
        assert all(row["verifier"] == h.NO_VERIFIER and row["model_slug"] == slug and row["rollouts"] == {} for row in rl)
        assert all(row["prompt"] == own[row["task_id"]]["prompt"] and row["family"] == own[row["task_id"]]["meta"]["topic"]
                   for row in rl)
        assert built["rl_prompts_verifiable"] == 0
        assert built["train_jsonl"] == {"path": f"{slug}/{h.TRAIN}", "rows": 6,
                                        "sha256": hashlib.sha256((out_dir / slug / h.TRAIN).read_bytes()).hexdigest()}
        assert built["rl_prompts_jsonl"]["rows"] == 6
        recorded = json.loads((out_dir / slug / "harvest.json").read_text())
        assert recorded["model"] == slug and recorded["files"] == report["files"]
        assert recorded["next_rsi_iteration"] == 2 and recorded["train_jsonl"] == built["train_jsonl"]


def test_corpus_rows_are_the_ones_the_replay_curator_keeps_and_cut_off_answers_are_dropped(tmp_path):
    _report, out = collect(tmp_path, Servers(finish={"35B": "length", "30B-Dense": "stop", "12B-Dense": "stop"}))
    report = h.build_corpus([out], tmp_path / "corpus")
    assert report["ok"] is False and report["without_kept_rows"] == ["35B"]
    assert report["models"]["35B"]["kept_rows"] == 0 and report["models"]["35B"]["dropped"] == {"stopped by length": 6}
    assert report["models"]["30B-Dense"]["kept_rows"] == 6 and report["models"]["12B-Dense"]["kept_rows"] == 6
    assert not (tmp_path / "corpus").exists() and not list(tmp_path.glob(".corpus-*"))  # nothing half-written
    replay_curator.curate([out], "SelfForge-30B-Dense", tmp_path / "curated")
    curated = [json.loads(line) for line in (tmp_path / "curated" / "general.jsonl").read_text().splitlines()]
    train, dropped = h.curate_model([row for row in rows(out) if row["meta"]["model_slug"] == "30B-Dense"],
                                    "SelfForge-30B-Dense")
    assert train == curated and dropped == {}


def test_corpus_refuses_two_proposers_behind_one_model(tmp_path):
    _report, out = collect(tmp_path, Servers(), "35B")
    other = tmp_path / "other.jsonl"
    other.write_text("".join(json.dumps(dict(row, proposer_model="SelfForge-35B-Gen7")) + "\n" for row in rows(out)))
    with pytest.raises(h.Refused, match="35B: rows name 2 proposer models"):
        h.build_corpus([out, other], tmp_path / "corpus", ["35B"])
    assert not (tmp_path / "corpus").exists() and not list(tmp_path.glob(".corpus-*"))


def test_corpus_cli_exit_codes(tmp_path, capsys):
    _report, out = collect(tmp_path, Servers())
    assert h.main(["corpus", str(out), "--out-dir", str(tmp_path / "c")]) == 0
    assert json.loads(capsys.readouterr().out)["ok"] is True
    assert sorted(path.name for path in (tmp_path / "c").iterdir()) == sorted(rsi.MODELS)
    assert h.main(["corpus", str(out), "--out-dir", str(tmp_path / "c")]) == 44
    assert "exists already" in json.loads(capsys.readouterr().out)["refused"]
    _report, one = collect(tmp_path, Servers(), "35B", out=tmp_path / "one.jsonl")
    assert h.main(["corpus", str(one), "--out-dir", str(tmp_path / "d")]) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["ok"] is False and report["verify"]["missing"] == ["30B-Dense", "12B-Dense"]
    assert not (tmp_path / "d").exists()
    assert h.main(["corpus", str(one), "--out-dir", str(tmp_path / "e"), "--models", "35B"]) == 0
    assert sorted(path.name for path in (tmp_path / "e").iterdir()) == ["35B"]
    assert h.main(["corpus", str(tmp_path / "gone.jsonl"), "--out-dir", str(tmp_path / "f")]) == 44


def test_the_next_iteration_is_after_the_latest_turn():
    assert h.iteration_after([]) == 2
    assert h.iteration_after([{"turn": 1}, {"turn": 3}, {"prompt": "p"}]) == 4
    assert h.iteration_after([{"turn": True}, {"turn": "2"}]) == 2  # a bool or a string is not a turn


# ---- the CLI ------------------------------------------------------------------------------------


def test_cli_collect_with_serve_flags_over_http_shaped_fakes(tmp_path, capsys):
    servers = Servers()
    args = ["collect", "--out", str(tmp_path / "t.jsonl"), *sum([["--serve", f"{slug}={endpoint(slug)}"]
                                                                for slug in rsi.MODELS], []),
            "--max-tokens", "64", "--temperature", "1.0", "--top-p", "0.95", "--limit", "2"]
    real_ask, real_list = h.ask, h.list_models
    h.ask, h.list_models = servers.asker, servers.lister
    try:
        assert h.main(args) == 0
    finally:
        h.ask, h.list_models = real_ask, real_list
    report = json.loads(capsys.readouterr().out)
    assert report["ok"] and {slug: m["rows"] for slug, m in report["models"].items()} == {slug: 2 for slug in rsi.MODELS}
    assert h.main(["verify", str(tmp_path / "t.jsonl")]) == 0
    assert json.loads(capsys.readouterr().out)["models"]["35B"]["rows"] == 2


def test_cli_verify_exit_codes(tmp_path, capsys):
    collect(tmp_path, Servers(), "35B")
    assert h.main(["verify", str(tmp_path / "traces.jsonl")]) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["missing"] == ["30B-Dense", "12B-Dense"] and report["ok"] is False
    assert h.main(["verify", str(tmp_path / "traces.jsonl"), "--models", "35B"]) == 0


def test_cli_refuses_a_model_served_twice(tmp_path, capsys):
    args = ["collect", "--out", str(tmp_path / "t.jsonl"), "--models", "35B",
            "--serve", f"35B={endpoint('35B')}", "--serve", f"35B={endpoint('12B-Dense')}"]
    assert h.main(args) == 44
    assert "--serve 35B is given twice" in json.loads(capsys.readouterr().out)["refused"]


def test_cli_refuses_a_model_without_an_endpoint_and_serve_typos(tmp_path, capsys):
    args = ["collect", "--out", str(tmp_path / "t.jsonl"), "--serve", f"30B-Dense={endpoint('30B-Dense')}"]
    assert h.main(args) == 44
    assert "no endpoint for ['35B', '12B-Dense']" in json.loads(capsys.readouterr().out)["refused"]
    assert h.main([*args, "--models", "30B-Dense", "--limit", "0"]) == 44
    assert "limit" in json.loads(capsys.readouterr().out)["refused"]
    for bad in ("9B=http://x/v1", "35B", "=http://x/v1"):
        assert h.main(["collect", "--out", str(tmp_path / "t.jsonl"), "--serve", bad, "--models", "30B-Dense"]) == 44
        assert "--serve" in json.loads(capsys.readouterr().out)["refused"]


def test_cli_reads_a_config_and_serve_overrides_it(tmp_path, capsys):
    config = tmp_path / "harvest.json"
    config.write_text(json.dumps({
        "30B-Dense": {"endpoint": endpoint("30B-Dense"), "served_as": "selfforge-30b-dense-gen7",
                      "proposer_model": "SelfForge-30B-Dense-gen7", "proposer_quant": "Q4_K_M"},
        "35B": {"endpoint": "http://127.0.0.1:9/v1", "proposer_quant": "Q2_K"},
    }))
    servers = Servers(ids={"30B-Dense": "selfforge-30b-dense-gen7"})
    real_ask, real_list = h.ask, h.list_models
    h.ask, h.list_models = servers.asker, servers.lister
    try:
        assert h.main(["collect", "--config", str(config), "--out", str(tmp_path / "t.jsonl"), "--models", "30B-Dense"]) == 0
        report = json.loads(capsys.readouterr().out)
        assert report["models"]["30B-Dense"]["proposer_quant"] == "Q4_K_M"
        assert h.main(["collect", "--config", str(config), "--serve", f"35B={endpoint('35B')}",
                       "--out", str(tmp_path / "t.jsonl"), "--models", "35B", "--limit", "1"]) == 0
        assert json.loads(capsys.readouterr().out)["models"]["35B"]["proposer_quant"] == "Q2_K"
    finally:
        h.ask, h.list_models = real_ask, real_list


@pytest.mark.parametrize("text, match", [
    ("{", "not JSON"),
    ("[]", "keyed by model"),
    ('{"9B": {"endpoint": "http://x/v1"}}', "is not one of"),
    ('{"35B": {"endpoint": "http://x/v1", "quant": "Q2_K"}}', "expected an object of"),
    ('{"35B": {"proposer_model": "x"}}', "expected an object of"),
    ('{"35B": {"endpoint": " "}}', "expected an object of"),
    ('{"35B": {"endpoint": "http://x/v1", "proposer_quant": 4}}', "proposer_quant must be a string"),
])
def test_cli_refuses_a_bad_config(tmp_path, capsys, text, match):
    config = tmp_path / "harvest.json"
    config.write_text(text)
    assert h.main(["collect", "--config", str(config), "--out", str(tmp_path / "t.jsonl")]) == 44
    assert match in json.loads(capsys.readouterr().out)["refused"]


def test_prompts_from_a_file_and_their_refusals(tmp_path):
    path = tmp_path / "prompts.jsonl"
    good = [{"id": "p1", "prompt": words(1), "topic": "coding"}, {"id": "p2", "prompt": words(2)}]
    path.write_text("".join(json.dumps(row) + "\n" for row in good))
    assert h.read_prompts(path) == good and h.read_prompts(None, 2) == list(h.PROMPTS[:2])
    for bad, match in [([{"id": "p1"}], "needs a non-empty prompt"), ([{"id": "", "prompt": "x"}], "non-empty id"),
                       ([{"id": "p", "prompt": " "}], "needs a non-empty prompt"), (["p"], "non-empty id"),
                       ([{"id": "p", "prompt": "x", "topic": 3}], "topic must be a string"),
                       ([{"id": "p", "prompt": "x"}, {"id": "p", "prompt": "y"}], "used twice")]:
        path.write_text("".join(json.dumps(row) + "\n" for row in bad))
        with pytest.raises(h.Refused, match=match):
            h.read_prompts(path)
    path.write_text("".join(json.dumps(row) + "\n" for row in good))
    report, out = collect(tmp_path, Servers(), "35B", prompts=h.read_prompts(path))
    assert report["ok"] and [row["task_id"] for row in rows(out)] == ["p1", "p2"]
    with pytest.raises(h.Refused, match="--limit must be positive"):
        h.read_prompts(None, 0)
