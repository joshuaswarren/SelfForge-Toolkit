"""Offline batch fixtures only. Never check provider transcripts into the repo."""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.gen5_dataset import episode_problem
from scripts import gen8_dataset_hygiene as hygiene
from selfforge import frontier_batch_ingest as batch

ROOT = Path(__file__).resolve().parents[1]
PRIVATE = "CANARY-never-publish"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def jsonl(path, *rows):
    path.write_bytes(b"\r\n".join(json.dumps(r, ensure_ascii=False).encode() for r in rows))
    return path


def msg(role, content):
    return {"role": role, "content": content}


def request(key, prompt="Explain iterators.", **fields):
    return {"custom_id": key, "prompt": prompt, **fields}


def claude(key, text="They yield elements.", **fields):
    message = {"type": "message", "role": "assistant", "model": "claude-opus-5-6",
               "stop_reason": "end_turn", "content": [{"type": "text", "text": text}], **fields}
    return {"custom_id": key, "result": {"type": "succeeded", "message": message}}


def openai(key, **body):
    return {"id": PRIVATE, "custom_id": key, "error": None,
            "response": {"status_code": 200, "request_id": PRIVATE, "body": {"model": "gpt-test", **body}}}


def chat(key, text, finish="stop", **fields):
    answer = dict(msg("assistant", text), **fields)
    return openai(key, choices=[{"message": answer, "finish_reason": finish}])


def responses(key, text):
    return openai(key, status="completed", output=[
        {"type": "reasoning", "summary": PRIVATE},
        {"type": "message", "role": "assistant", "status": "completed",
         "content": [{"type": "output_text", "text": text, "annotations": [PRIVATE]}]}])


def test_unordered_mixed_batches_exact_provenance_and_renderers(tmp_path):
    key = "opaque-id-901"
    a = {"custom_id": key, "params": {"messages": [msg("user", [{"type": "text", "text": "Double π."}])]}}
    b = {"custom_id": "b", "method": "POST", "url": "/v1/chat/completions", "body": {
        "messages": [msg("system", "Answer briefly."), msg("user", "Pick a colour.")]}}
    c = {"custom_id": "c", "url": "/v1/responses", "body": {"input": "Name a fruit."}}
    req = jsonl(tmp_path / "requests", b, c, a)
    first = jsonl(tmp_path / PRIVATE, claude(key, content=[
        {"type": "thinking", "thinking": PRIVATE, "signature": PRIVATE},
        {"type": "redacted_thinking", "data": PRIVATE},
        {"type": "text", "text": "2"}, {"type": "text", "text": "π"}]))
    second = jsonl(tmp_path / "openai", responses("c", "Pear"), chat("b", "Blue", reasoning_content=PRIVATE))
    second.write_bytes(b"\n" + second.read_bytes() + b"\n")
    out = tmp_path / "out"
    report = batch.ingest([first, second], [req], out)
    assert (out / "manifest.json").read_bytes() == (json.dumps(report, sort_keys=True) + "\n").encode()
    assert report["schema"] == "selfforge-frontier-batch-ingest/1"
    assert report["read"] == report["accepted"] == 3 and not report["rejected"]
    assert report["inputs"] == {"requests": [sha(req.read_bytes())], "results": [sha(first.read_bytes()),
                                 sha(second.read_bytes())], "holdouts": []}
    assert set(report["benches"]) == set(hygiene.heldout_benches())
    assert set(report["files"]) == {"sft.jsonl", "distill-sft-12b.jsonl", "distill-sft-35b.jsonl"}
    assert {p.name for p in out.iterdir()} == {*report["files"], "manifest.json"}
    for name, receipt in report["files"].items():
        raw = (out / name).read_bytes()
        assert receipt == {"rows": 2 if "12b" in name else 3, "sha256": sha(raw)}
        assert raw.endswith(b"\n")
    lines = (out / "sft.jsonl").read_bytes().splitlines(keepends=True)
    messages = [[msg("user", "Double π."), msg("assistant", "2π")],
                [msg("user", "Name a fruit."), msg("assistant", "Pear")],
                [*b["body"]["messages"], msg("assistant", "Blue")]]
    assert lines == [(json.dumps({"messages": m}, ensure_ascii=False, sort_keys=True) + "\n").encode()
                     for m in messages]
    assert not any(map(episode_problem, messages))
    request_lines = req.read_bytes().splitlines(keepends=True)
    result_lines = [first.read_bytes(), *second.read_bytes().splitlines(keepends=True)[1:]]
    for i, entry in enumerate(report["rows"]):
        assert entry["provider"] == ("anthropic" if i == 0 else "openai")
        assert entry["request_sha256"] == sha(request_lines[2 - i])
        assert entry["result_sha256"] == sha(result_lines[i])
        assert entry["sft_sha256"] == sha(lines[i])
    for name in ("distill-sft-12b.jsonl", "distill-sft-35b.jsonl"):
        for i, line in enumerate((out / name).read_bytes().splitlines()):
            row = json.loads(line)
            assert row["text"] == row["prompt"] + row["completion"]
            assert all(m["content"] in row["prompt"] for m in messages[i][:-1])
            assert messages[i][-1]["content"] in row["completion"]
            assert row["trace_sha256"] == sha(lines[i])
    for file in out.iterdir():
        assert not any(value in file.read_text() for value in (PRIVATE, key, str(tmp_path)))
    assert batch.ingest([first, second], [req], tmp_path / "runs" / "wave" / "again") == report


def test_bad_envelopes_are_counted_without_fallback_or_logging(tmp_path, capsys):
    bad = [claude("x", stop_reason="max_tokens"), claude("x", role="user"), claude("x", text="  "),
           claude("x", content=[{"type": "thinking", "thinking": PRIVATE}]),
           claude("x", content=[{"type": "tool_use", "text": "not a valid text block"}]),
           claude("x", content=[{"type": "text", "text": "partial"}, {"type": "tool_use"}]),
           {"result": {"type": "errored", "error": PRIVATE}}, {"result": {"type": "canceled"}},
           {"response": None, "error": {"message": PRIVATE}}, {"response": {"status_code": 500}},
           chat("x", "cut", "length"), chat("x", "no", refusal=PRIVATE), chat("x", "partial", tool_calls=[{}]),
           chat("x", None, reasoning_content=PRIVATE), openai("x", choices=[]), openai("x", choices=[{}, {}]),
           openai("x", status="incomplete", output=[]), openai("x", status="completed", output=[{"type": "refusal"}]),
           {**claude("x"), **chat("x", "which?")}, {"response": []}, {"result": 0}]
    req = jsonl(tmp_path / "req", request("good"), *(request(str(i)) for i in range(len(bad))))
    results = jsonl(tmp_path / "batch", *[dict(row, custom_id=str(i)) for i, row in enumerate(bad)],
                    claude("missing"), claude("good"))
    with results.open("ab") as f:
        f.write(b'\n[]\n{"bad": NaN}\n{"bad":1e999}\n{"x":0,"x":1}\n\xff\n{"x":"\\ud800"}\n')
    out = tmp_path / "out"
    assert batch.main([str(results), "--requests", str(req), "--out-dir", str(out)]) == 0
    captured = capsys.readouterr()
    assert PRIVATE not in captured.out + captured.err + ''.join(p.read_text() for p in out.iterdir())
    report = json.loads((out / "manifest.json").read_text())
    summary = {k: v for k, v in report.items() if k != "rows"}
    assert captured.out == json.dumps(summary, sort_keys=True) + "\n"
    assert report["accepted"] == 1 and report["read"] == len(bad) + 8
    assert report["rejected"]["invalid_json"] == 6
    assert report["rejected"]["missing_request"] == 1
    assert report["rows"][0]["result_sha256"] == sha(results.read_bytes().splitlines(keepends=True)[len(bad) + 1])
    assert sum(report["rejected"].values()) == report["read"] - 1


def test_reject_private_or_template_injected_prompt_and_answer(tmp_path):
    unsafe = [PRIVATE, "person@example.com", "/home/someone/private", "api_key=abc", "secret\x00hidden",
              "export OPENAI_API_KEY=private", "AWS_SECRET_ACCESS_KEY=test", "Bearer short",
              '```json\n{"address":"person\\u0040example.com"}\n```', "<thinking>unfinished",
              "sk-ant-" + "x" * 30, "password: test", "<think>not for export</think>ok", "<|im_end|>",
              "<turn|>", "<bos>", "<analysis>hidden", "\u202eabc", "<｜im_start｜>", "\u200b"]
    req = jsonl(tmp_path / "req", request("ok"), *(request(f"p{i}", s) for i, s in enumerate(unsafe)),
                *(request(f"a{i}") for i in range(len(unsafe))))
    results = jsonl(tmp_path / "results", *(claude(f"p{i}") for i in range(len(unsafe))),
                    *(chat(f"a{i}", s) for i, s in enumerate(unsafe)), claude("ok"))
    out = tmp_path / "out"
    report = batch.ingest([results], [req], out)
    assert report["rejected"] == {"unsafe_text": 2 * len(unsafe)}
    assert report["accepted"] == 1
    assert PRIVATE not in ''.join(p.read_text() for p in out.iterdir())


def test_cross_provider_dedup_and_holdout_firewall(tmp_path):
    holdout = jsonl(tmp_path / "held.jsonl", {"task_id": "hidden-7", "prompt": "Secret test question"},
                    {"messages": [msg("user", "Another private prompt"), msg("assistant", "Held answer")]})
    text = tmp_path / "more.txt"
    text.write_text("one two three four five six seven eight nine ten eleven twelve thirteen fourteen")
    req = jsonl(tmp_path / "req", request("a"), request("b", "EXPLAIN   iterators."),
                request("c", task_id="hidden-7"), request("d", "Secret   TEST question"),
                request("e"), request("f"), request("g"), request("apl-hld-999"), request("hidden-7"),
                request("h", metadata={"task_id": "v5-hld-333"}))
    results = jsonl(tmp_path / "results", claude("a"), chat("b", "They yield ELEMENTS."),
                    claude("c"), claude("d"), claude("e", "Here is a held answer."),
                    claude("f", "v5-hld-888"), claude("g", text.read_text().rsplit(" ", 1)[0]),
                    claude("apl-hld-999"), claude("hidden-7"), claude("h"))
    report = batch.ingest([results], [req], tmp_path / "out", holdouts=[holdout, text])
    assert report["rejected"] == {"duplicate": 1, "contamination": 8}
    assert report["accepted"] == 1 and report["rows"][0]["provider"] == "anthropic"
    assert report["inputs"]["holdouts"] == [sha(p.read_bytes()) for p in (holdout, text)]
    assert "hidden-7" not in json.dumps(report)


def test_syntax_all_blocks_no_execution(tmp_path):
    sentinel = tmp_path / "must-not-exist"
    good = [f"```python\nopen({str(sentinel)!r}, 'w')\n```", "def twice(x):\n    return x + x",
            '~~~py\nx = 2\n~~~\n```json\n{"x": 2}\n```  ', "Prose is fine."]
    bad = ["```python\nx = 1\n```\n```py\nx =\n```", "def broken(:\n    pass", "```python3\nreturn 1\n```",
           "```py\nx = 1", "```json\n{bad}\n```", "```bash\necho hi\n```", "```\n \n```", "```\ndef x(:\n```",
           "x = (1 +", "print('unfinished'", '~~~json\n{"broken": NaN}\n~~~']
    req = jsonl(tmp_path / "req", *(request(str(i)) for i in range(len(good + bad))))
    results = jsonl(tmp_path / "results", *(claude(str(i), text) for i, text in enumerate(good + bad)))
    report = batch.ingest([results], [req], tmp_path / "out")
    assert not sentinel.exists()
    assert report["rejected"] == {"syntax": len(bad)}
    assert [r["syntax"] for r in report["rows"]] == [["python"], ["python"], ["python", "json"], []]


@pytest.mark.parametrize("why", ["requests", "holdout", "duplicate", "unmatched", "existing", "missing"])
def test_refuse_without_publish_or_input_disclosure(tmp_path, capsys, why):
    req = jsonl(tmp_path / PRIVATE, request("x"))
    result = jsonl(tmp_path / "batch", claude("x"))
    out = tmp_path / "out"
    args = [str(result), "--requests", str(req), "--out-dir", str(out)]
    if why == "requests":
        req.write_text('{"' + PRIVATE + '":1,"' + PRIVATE + '":2}')
    if why == "holdout":
        args += ["--holdout", str(jsonl(tmp_path / "empty"))]
    if why == "duplicate":
        jsonl(req, request("x"), request("x", "Different question"))
    if why == "unmatched":
        jsonl(result, claude("not-x", PRIVATE))
    if why == "existing":
        out.mkdir()
        (out / "saved").write_text("intact")
    if why == "missing":
        req.unlink()
    assert batch.main(args) == 44
    captured = capsys.readouterr()
    assert PRIVATE not in captured.out + captured.err
    assert json.loads(captured.out)["ok"] is False
    if why == "existing":
        assert (out / "saved").read_text() == "intact"
    else:
        assert not out.exists()


def test_request_context_and_mismatched_provider(tmp_path):
    history = [msg("user", "Say hi."), msg("assistant", "Hi!"), msg("user", "Say bye.")]
    bad = [
        {"params": {"messages": history}, "body": {}}, {"body": {"messages": history}},
        {"params": {"messages": history}, "url": "/v1/responses"}, {"messages": []},
        {"messages": [42]}, {"messages": [msg("user", [{}])]}, {"messages": history[:-1]},
        {"messages": [msg("assistant", "prefill")]}, {"messages": [msg("user", "a"), msg("user", "b")]},
        {"messages": [msg("tool", "hello")]}, {"messages": [dict(msg("user", "ok"), tool_calls=[{}])]},
        {"prompt": "hello", "messages": history}, {"messages": "not an array"},
        {"params": {"input": "not Anthropic"}}, {"params": {"messages": history}, "method": "GET"},
        {"messages": [dict(msg("user", "ok"), function_call={"name": "echo"})]},
        {"messages": 4}, {"messages": [msg("user", "hi"), msg("system", "misplaced")]},
    ]
    a = jsonl(tmp_path / "one", {"custom_id": "a", "params": {
        "system": [{"type": "text", "text": "Be direct."}], "messages": history}},
        *(dict(row, custom_id=str(i)) for i, row in enumerate(bad)))
    b = jsonl(tmp_path / "two", {"custom_id": "b", "body": {"instructions": "Be terse.", "input": [
        msg("user", [{"type": "input_text", "text": "Name a bird."}])]}})
    results = jsonl(tmp_path / "results", claude("a", "Bye."), responses("b", "Heron."),
                    *(claude(str(i)) for i in range(len(bad))))
    out = tmp_path / "out"
    report = batch.ingest([results], [a, b], out)
    assert report["accepted"] == 2
    assert not (out / "distill-sft-12b.jsonl").exists()
    assert [json.loads(line)["messages"] for line in (out / "sft.jsonl").read_bytes().splitlines()] == [
        [msg("system", "Be direct."), *history, msg("assistant", "Bye.")],
        [msg("system", "Be terse."), msg("user", "Name a bird."), msg("assistant", "Heron.")]]


@pytest.mark.parametrize("row", [{}, {"messages": [None]}, {"messages": 1}, {"messages": []}, {"code": {}},
                                 {"messages": [{"role": "user", "content": None}]}, {"prompt": ""}])
def test_invalid_holdouts_fail_closed(tmp_path, row):
    req = jsonl(tmp_path / "req", request("x"))
    result = jsonl(tmp_path / "result", claude("x"))
    out = tmp_path / "out"
    with pytest.raises(ValueError):
        batch.ingest([result], [req], out, holdouts=[jsonl(tmp_path / "held", row)])
    assert not out.exists()


def test_id_only_and_split_holdouts_and_registry_code(tmp_path):
    from scripts import optbench_v5h

    task = optbench_v5h.load_tasks_v5h()[0]
    req = jsonl(tmp_path / "req", request("a"), request("b", split="test"), request("c"),
                request("d"), request("e"), request("f", "What is lenticular printing?"))
    results = jsonl(tmp_path / "results", claude("a"), claude("b"), claude("c", task.spec),
                    claude("d", task.ref_impl), claude("e", "Unrelated answer."), claude("f"))
    held = jsonl(tmp_path / "held", {"custom_id": "a"}, {"question": "What is lenticular printing?"})
    report = batch.ingest([results], [req], tmp_path / "out", holdouts=[held])
    assert report["accepted"] == 1
    assert report["rejected"] == {"contamination": 5}


def test_failed_cli_reports_only_counts(tmp_path, capsys):
    result = jsonl(tmp_path / "result", claude("x", PRIVATE), claude("missing"))
    req = jsonl(tmp_path / "req", request("x"))
    out = tmp_path / "out"
    assert batch.main([str(result), "--requests", str(req), "--out-dir", str(out)]) == 44
    captured = capsys.readouterr()
    assert json.loads(captured.out)["rejected"] == {"unsafe_text": 1, "missing_request": 1}
    assert PRIVATE not in captured.out + captured.err and not out.exists()


def test_unusable_results_and_repeated_ids(tmp_path):
    req = jsonl(tmp_path / "req", *(request(str(i)) for i in range(10)))
    results = jsonl(tmp_path / "results", claude("0"), claude("0", "Contradictory answer."),
                    claude([], "Invalid id."), claude("1", content="not blocks"), claude("2", content=[1]),
                    openai("3", status="completed", output=None), claude("4", "~~~py\nx = 1\n```"),
                    responses("5", '```json\n{"x": 1, "x": 2}\n```'), claude("6", "```py\nx =\n```"))
    report = batch.ingest([results], [req], tmp_path / "out")
    assert report["accepted"] == 1
    assert report["rejected"] == {"duplicate_id": 1, "invalid_id": 1, "invalid_content": 2,
                                  "invalid_response": 1, "syntax": 3}


def test_conflicting_status_incomplete_context_and_split_metadata(tmp_path):
    req = jsonl(tmp_path / "req", request("a"), request("b"), request("c", metadata={"split": "holdout"}),
                {"custom_id": "d", "body": {"input": "Go on.", "previous_response_id": "unknown"}},
                {"custom_id": "e", "messages": [msg("user", "Give code."), msg("assistant", "```py\nx =\n```"),
                                                msg("user", "Continue.")]})
    a = claude("a")
    a["result"]["error"] = PRIVATE
    b = chat("b", "partial")
    b["response"]["body"]["status"] = "incomplete"
    result = jsonl(tmp_path / "result", a, b, claude("c"), responses("d", "more"), claude("e"))
    report = batch.ingest([result], [req], tmp_path / "out")
    assert not report["ok"] and report["accepted"] == 0
    assert report["rejected"] == {"provider_error": 2, "invalid_request": 1, "syntax": 1, "contamination": 1}


def test_publication_rollback(tmp_path, monkeypatch):
    req = jsonl(tmp_path / "req", request("x"))
    result = jsonl(tmp_path / "result", claude("x"))
    original = Path.write_bytes

    def fail_manifest(path, data):
        if path.name == "manifest.json":
            raise OSError("disk full")
        return original(path, data)

    monkeypatch.setattr(Path, "write_bytes", fail_manifest)
    with pytest.raises(OSError, match="disk full"):
        batch.ingest([result], [req], tmp_path / "out")
    assert set(tmp_path.iterdir()) == {req, result}


@pytest.mark.parametrize("args", [["results", "--requests", "prompts"], ["results", "--out-dir", "out"]])
def test_cli_requires_both_prompt_source_and_destination(args):
    with pytest.raises(SystemExit) as exc:
        batch.main(args)
    assert exc.value.code == 2


def test_script_entrypoint(tmp_path):
    result = jsonl(tmp_path / "result", claude("x"))
    req = jsonl(tmp_path / "req", request("x"))
    run = subprocess.run([sys.executable, str(ROOT / "scripts/frontier_batch_ingest.py"), str(result),
                          "--requests", str(req), "--out-dir", str(tmp_path / "out")],
                         cwd=tmp_path, text=True, capture_output=True)
    assert run.returncode == 0 and json.loads(run.stdout)["accepted"] == 1
