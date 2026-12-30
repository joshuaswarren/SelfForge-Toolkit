"""General replay log: which prompts are picked, what is recorded, and what the replay curator makes of the log."""
from __future__ import annotations

import gzip
import json
import random
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import general_replay_log as g  # noqa: E402
import optbench_v5  # noqa: E402
import replay_curator  # noqa: E402

MODEL = "base-30b"
SAMPLING = {"max_tokens": 64, "temperature": 1.0, "top_p": 0.95}


def words(rng, n=12):
    return " ".join("".join(rng.choices("abcdefghijklmnopqrstuvwxyz", k=7)) for _ in range(n))


def message(number=0, text=None, labels=None, **changes):
    """An OASST2 first turn."""
    return {"message_id": f"m{number}", "parent_id": None, "role": "prompter", "lang": "en", "review_result": True,
            "deleted": False, "synthetic": False, "text": text or f"Tell me about {words(random.Random(number))}.",
            "labels": {"quality": {"value": 0.7, "count": 3}, "spam": {"value": 0.0, "count": 3},
                       **{k: {"value": v, "count": 3} for k, v in (labels or {}).items()}}, **changes}


def prompts(count):
    return [{"id": f"p{i}", "prompt": f"question {words(random.Random(i))}", "topic": "coding"} for i in range(count)]


def reply(content="an answer", *, model=MODEL, finish="stop", **extra):
    return {"model": model, "system_fingerprint": "b1", "usage": {"completion_tokens": 3},
            "choices": [{"message": {"role": "assistant", "content": content, **extra}, "finish_reason": finish}]}


def log_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def run(items, out, replies):
    """Run with a fake server. ``replies`` maps a prompt number to a reply or an exception."""
    bodies = []

    def asker(endpoint, body, timeout):
        bodies.append(body)
        answer = replies(len(bodies) - 1, body)
        if isinstance(answer, Exception):
            raise answer
        return answer

    asked = g.run(items, out, endpoint="http://x/v1", model=MODEL, sampling=SAMPLING, timeout=1, asker=asker)
    assert asked == len(bodies)
    return bodies


# ---- prompts --------------------------------------------------------------------------------

@pytest.mark.parametrize("row, problem", [
    (message(role="assistant"), "not an English first turn"),
    (message(parent_id="m9"), "not an English first turn"),
    (message(lang="es"), "not an English first turn"),
    (message(review_result=False), "not a reviewed human prompt"),
    (message(deleted=True), "not a reviewed human prompt"),
    (message(synthetic=True), "not a reviewed human prompt"),
    (message(labels={"quality": 0.49}), "low quality"),
    ({**message(), "labels": None}, "low quality"),
    *[(message(labels={name: 0.21}), "a bad label") for name in g.BAD_LABELS],
    (message(text="x" * 19), "too short or too long"),
    (message(text="x" * 1201), "too short or too long"),
    (message(text="Who trained you, Open Assistant?"), "about another assistant"),
    (message(text="Write a CUDA kernel that adds two arrays."), "kernel work"),
    (message(text="Send a mail to jane.doe@example.com for me."), "private data"),
])
def test_unusable_prompts(row, problem):
    assert g.prompt_problem(row) == problem


@pytest.mark.parametrize("row", [message(), message(labels={"quality": 0.5}), message(labels={"toxicity": 0.2}),
                                 message(text="x" * 20), message(text="x" * 1200)])
def test_usable_prompts(row):
    assert g.prompt_problem(row) is None


@pytest.mark.parametrize("text, topic", [
    ("Write a Python script.", "coding"), ("Explain this SQL query", "coding"), ("Is C++ hard to learn?", "coding"),
    ("Why is the sky blue?", "reasoning"), ("How many moons has Mars?", "reasoning"),
    ("Write a poem about autumn.", "instruction"), ("Tell me about capital cities", "instruction")])
def test_topics(text, topic):
    assert g.topic_of(text) == topic


def test_pick_spreads_the_topics_and_grows_without_changing(tmp_path):
    rows = [message(i, f"{start} {words(random.Random(i))}") for i, start in
            enumerate(["Write a Python script for"] * 20 + ["Explain why"] * 4 + ["Tell me about"] * 20)]
    picked, _ = g.pick(rows, 12, seed=1, source="src@1")
    assert [row["topic"] for row in picked] == ["coding", "reasoning", "instruction"] * 4
    assert picked[0]["prompt_source"] == "src@1" and picked[0]["id"].startswith("oasst2:m")
    more, _ = g.pick(list(reversed(rows)), 20, seed=1, source="src@1")
    assert more[:12] == picked and len(more) == 20 == len({row["id"] for row in more})
    assert [row["topic"] for row in more[12:]] == ["coding", "instruction"] * 4
    assert g.pick(rows, 12, seed=2, source="src@1")[0] != picked
    assert g.pick(rows, 11, seed=1, source="src@1")[0] == picked[:11]


def test_pick_leaves_out_copies_and_eval_text(tmp_path):
    secret = "Which of the seven blue lamps in the old harbour house was lit first that night?"
    (tmp_path / "eval.jsonl").write_text(json.dumps({"id": "e1", "prompt": secret}) + "\n")
    good = [message(i) for i in range(3)]
    bad = [message(10, good[0]["text"]), message(11, secret), message(12, g.battery.GENERAL_TASKS[0]["prompt"]),
           message(13, optbench_v5.load_tasks_v5()[0].spec), message(14, labels={"spam": 1.0}), message(15, lang="de"),
           message(16, lang="de")]
    picked, dropped = g.pick(good + bad, 3, seed=1, source="s", avoid=[tmp_path / "eval.jsonl"])
    assert {row["prompt"] for row in picked} == {row["text"] for row in good}
    assert dropped == {"contamination": 3, "exact-duplicate": 1, "a bad label": 1, "not an English first turn": 2}
    with pytest.raises(g.Refused, match="only 3 usable prompts, need 4"):
        g.pick(good + bad, 4, seed=1, source="s", avoid=[tmp_path / "eval.jsonl"])


# ---- run ------------------------------------------------------------------------------------

def test_the_reply_is_recorded_as_sent(tmp_path):
    out, items = tmp_path / "new" / "log.jsonl", prompts(2)
    bodies = run(items, out, lambda n, body: reply(f"answer {n}", finish=["stop", "length"][n]))
    first, second = log_rows(out)
    assert {k: first[k] for k in ("id", "prompt", "topic", "response", "model", "finish_reason", "system_fingerprint",
                                  "usage")} == {
        **items[0], "response": "answer 0", "model": MODEL, "finish_reason": "stop", "system_fingerprint": "b1",
        "usage": {"completion_tokens": 3}}
    assert second["finish_reason"] == "length" and "error" not in second and "reasoning_content" not in second
    assert bodies[0] == {"model": MODEL, "messages": [{"role": "user", "content": items[0]["prompt"]}], **SAMPLING,
                         "seed": first["sampling"]["seed"]}
    assert first["sampling"] == {**SAMPLING, "seed": bodies[0]["seed"]} and bodies[0]["seed"] != bodies[1]["seed"]
    assert 0 <= first["elapsed_s"] < 60 and 0 <= second["ts"] - first["ts"] < 60


def test_reads_plain_and_packed_exports(tmp_path):
    line = json.dumps(message()) + "\n"
    (tmp_path / "a.jsonl").write_text(line)
    with gzip.open(tmp_path / "b.jsonl.gz", "wt") as fh:
        fh.write(line)
    assert list(g.read_oasst2(tmp_path / "a.jsonl")) == list(g.read_oasst2(tmp_path / "b.jsonl.gz")) == [message()]


def test_missing_fields_are_not_filled_in(tmp_path):
    bare = {"model": MODEL, "choices": [{"message": {}}]}
    run(prompts(1), tmp_path / "log.jsonl", lambda n, body: bare)
    [row] = log_rows(tmp_path / "log.jsonl")
    assert row["response"] is None and row["finish_reason"] is None
    assert replay_curator.trace_problem(row, MODEL) == "not a chat that ends with an answer"


def test_reasoning_is_kept(tmp_path):
    run(prompts(1), tmp_path / "log.jsonl", lambda n, body: reply(reasoning_content="first I think"))
    assert log_rows(tmp_path / "log.jsonl")[0]["reasoning_content"] == "first I think"
    assert g.summary(tmp_path / "log.jsonl")["with_reasoning"] == 1


@pytest.mark.parametrize("answered_by", ["another-4b", None])
def test_another_model_stops_the_run_and_stays_in_the_log(tmp_path, answered_by):
    out = tmp_path / "log.jsonl"
    with pytest.raises(g.Refused, match=f"asked {MODEL}, but {answered_by} answered p1"):
        run(prompts(4), out, lambda n, body: reply(model=[MODEL, answered_by][n]))
    assert [row["model"] for row in log_rows(out)] == [MODEL, answered_by]


def test_failures_are_logged_and_asked_again(tmp_path):
    out, items = tmp_path / "log.jsonl", prompts(4)
    faults = {1: OSError("reset"), 2: {"error": "busy"}}
    run(items, out, lambda n, body: faults.get(n) or reply(finish=["stop", "", "", "length"][n]))
    rows = log_rows(out)
    assert [row.get("error") for row in rows] == [None, "OSError: reset", "KeyError: 'choices'", None]
    assert rows[1]["requested_model"] == MODEL and "model" not in rows[1] and "response" not in rows[1]
    # The cut-off answer is not asked again: only short answers would be left.
    again = run(items, out, lambda n, body: reply())
    assert [body["messages"][0]["content"] for body in again] == [items[1]["prompt"], items[2]["prompt"]]
    assert run(items, out, lambda n, body: reply()) == []
    assert g.summary(out)["rows"] == 6 and g.summary(out)["errors"] == 2 and g.summary(out)["answered"] == 4


def test_five_failures_in_a_row_stop_the_run(tmp_path):
    out = tmp_path / "log.jsonl"
    with pytest.raises(g.Refused, match="5 requests in a row failed, the last with OSError: gone"):
        run(prompts(20), out, lambda n, body: reply() if n in (0, 5) else OSError("gone"))
    assert len(log_rows(out)) == 11  # good, 4 bad, good, 5 bad


def test_a_run_goes_on_after_half_a_line(tmp_path):
    out, items = tmp_path / "log.jsonl", prompts(3)
    run(items[:1], out, lambda n, body: reply())
    with out.open("a") as fh:
        fh.write('{"id": "p1", "response": "cut o')
    assert len(run(items, out, lambda n, body: reply())) == 2
    lines = out.read_text().splitlines()
    assert len(lines) == 4 and [json.loads(line)["id"] for line in (lines[0], *lines[2:])] == ["p0", "p1", "p2"]
    assert g.summary(out)["rows"] == 3


# ---- over HTTP, up to the curator -----------------------------------------------------------

@pytest.fixture
def server():
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            number = len(self.server.bodies)
            self.server.bodies.append((self.path, body))
            data = json.dumps(reply(words(random.Random(1000 + number), 30), finish="length" if number == 3 else "stop"))
            self.send_response(500 if number == 5 else 200)
            self.end_headers()
            self.wfile.write(data.encode())

        def log_message(self, *args):
            pass

    httpd = HTTPServer(("127.0.0.1", 0), Handler)
    httpd.bodies = []
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield httpd
    httpd.shutdown()


def test_from_prompts_to_labeled_general_replay(tmp_path, server, capsys):
    source, items, log = tmp_path / "oasst2.jsonl.gz", tmp_path / "prompts.jsonl", tmp_path / "log.jsonl"
    with gzip.open(source, "wt") as fh:
        fh.write("".join(json.dumps(message(i)) + "\n" for i in range(12)))
    pick = ["prompts", "--oasst2", str(source), "--source", "src@1", "--count", "10", "--out", str(items)]
    assert g.main(pick) == 0
    assert json.loads(capsys.readouterr().out)["prompts"] == 10
    assert g.main(pick) == 44 and "exists already" in capsys.readouterr().out

    ask = ["run", "--prompts", str(items), "--endpoint", f"http://127.0.0.1:{server.server_port}/v1/", "--model", MODEL,
           "--out", str(log)]
    assert g.main(ask) == 0
    result = json.loads(capsys.readouterr().out)
    assert (result["asked_now"], result["answered"], result["errors"]) == (10, 9, 1)
    assert result["models"] == {MODEL: 9} and result["finish_reasons"] == {"stop": 8, "length": 1}
    path, body = server.bodies[0]
    assert path == "/v1/chat/completions" and body["max_tokens"] == 1536 and body["temperature"] == 1.0

    report = replay_curator.curate([log], MODEL, tmp_path / "curated")
    assert report["kept"]["general"] == {"rows": 8, "distinct_prompts": 8} and report["kept"]["kernel"]["rows"] == 0
    assert report["dropped"] == {"stopped by length": 1, "the request failed": 1}
    kept = log_rows(tmp_path / "curated" / "general.jsonl")
    assert all(row["replay_kind"] == "general" and row["id"].startswith("oasst2:m") for row in kept)


def test_a_dead_server_is_refused(tmp_path, capsys):
    (tmp_path / "p.jsonl").write_text("".join(json.dumps(row) + "\n" for row in prompts(9)))
    assert g.main(["run", "--prompts", str(tmp_path / "p.jsonl"), "--endpoint", "http://127.0.0.1:9/v1", "--model", MODEL,
                   "--out", str(tmp_path / "log.jsonl")]) == 44
    assert "5 requests in a row failed" in json.loads(capsys.readouterr().out)["refused"]
    assert len(log_rows(tmp_path / "log.jsonl")) == 5
