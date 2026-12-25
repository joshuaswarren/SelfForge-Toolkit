"""Tests for scripts/muse_glimmer_optbench_v4_endpoint.py eval-integrity
stamping (#15827): the summary records the exact request payload, the
live GPU name, and the llama-server's own /props — nothing hardcoded."""
from __future__ import annotations

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import muse_glimmer_optbench_v4_endpoint as v4ep  # noqa: E402


MODEL = "lab/model:Q4+test"
_NO_LEVELS = object()


class _Handler(BaseHTTPRequestHandler):
    requests: list[dict] = []
    props_queries: list[dict] = []
    levels = _NO_LEVELS
    fail_props = False

    def do_GET(self):
        url = urlsplit(self.path)
        if url.path == "/props" and not self.fail_props:
            query = parse_qs(url.query)
            self.props_queries.append(query)
            props = {"total_slots": 1, "default_generation_settings": {"n_ctx": 16384}}
            if self.levels is not _NO_LEVELS:
                # A router's unscoped capabilities must not authorize this model.
                levels = self.levels if query == {"model": [MODEL]} else ["high"]
                props["chat_template_caps"] = {"reasoning_effort_levels": levels}
            body = json.dumps(props).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_response(404)
        self.end_headers()

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length))
        _Handler.requests.append(body)
        resp = json.dumps({
            "choices": [{"message": {"role": "assistant",
                                     "content": "def forward(): pass"},
                         "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 4,
                      "total_tokens": 9},
        }).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(resp)))
        self.end_headers()
        self.wfile.write(resp)

    def log_message(self, *a):
        pass


@pytest.fixture()
def endpoint(monkeypatch):
    monkeypatch.setattr(_Handler, "requests", [])
    monkeypatch.setattr(_Handler, "props_queries", [])
    with HTTPServer(("127.0.0.1", 0), _Handler) as srv:
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            yield f"http://127.0.0.1:{srv.server_port}/v1"
        finally:
            srv.shutdown()
            t.join(2)


def test_server_props_reads_llama_server_truth(endpoint):
    props = v4ep.server_props(endpoint)
    assert props["total_slots"] == 1
    assert props["default_generation_settings"]["n_ctx"] == 16384


def test_server_props_none_for_non_llama_endpoint():
    # Nothing answering on that port -> None, never a fabricated record.
    assert v4ep.server_props("http://127.0.0.1:1/v1", timeout=1.0) is None


def test_chat_request_carries_stamped_sampling(endpoint):
    sampling = {"temperature": 0.0, "top_p": 0.9, "reasoning_effort": "low"}
    text, sample, _ = v4ep.chat_with_usage(
        endpoint, "m", [{"role": "user", "content": "hi"}],
        sampling=sampling)
    sent = _Handler.requests[-1]
    assert sent["temperature"] == 0.0
    assert sent["top_p"] == 0.9
    assert sent["reasoning_effort"] == "low"
    assert sent["max_tokens"] == 2048 and sent["model"] == "m"
    assert text and sample.total_tokens == 9


def test_chat_request_defaults_unchanged(endpoint):
    v4ep.chat_with_usage(endpoint, "m", [{"role": "user", "content": "hi"}])
    sent = _Handler.requests[-1]
    # Existing callers and prior evals sent exactly this payload.
    assert sent["temperature"] == 0.2
    assert "top_p" not in sent and "reasoning_effort" not in sent


@pytest.fixture()
def shootout(endpoint, tmp_path, monkeypatch):
    out = tmp_path / "run" / "tasks.jsonl"
    calls = []

    def verify(source, task, **kwargs):
        calls.append(source)
        if len(calls) == 1:
            return {"verdict": "fail", "reason": "try again"}
        return {"verdict": "pass", "speedup": 2.0}

    task = SimpleNamespace(task_id="task-1", family="unit", variant="small")
    monkeypatch.setitem(sys.modules, "kernel_verifier", SimpleNamespace(verify_kernel=verify))
    monkeypatch.setitem(sys.modules, "optbench_eval", SimpleNamespace(
        task_prompt=lambda task: "test task", feedback_msg=lambda verdict: verdict["reason"],
    ))
    monkeypatch.setitem(sys.modules, "optbench_v4", SimpleNamespace(
        load_tasks_v4=lambda: [task], MIN_SPEEDUP=1.1,
    ))
    # main prepends the optional external verifier checkout to sys.path.
    monkeypatch.setattr(sys, "path", sys.path.copy())

    def run(*options):
        monkeypatch.setattr(sys, "argv", [
            "muse_glimmer_optbench_v4_endpoint.py", "--endpoint", endpoint, "--model", MODEL,
            "--out", str(out), "--turns", "2", "--gpu-name", "fixture GPU", *options,
        ])
        return v4ep.main()

    return run, out


@pytest.mark.parametrize("pinned", [True, False], ids=["low-floor", "server-default"])
def test_shootout_probes_model_once_and_records_effort_on_all_turns(shootout, pinned, capsys, monkeypatch):
    run, out = shootout
    monkeypatch.setattr(_Handler, "levels", ["low", "high", "xhigh"])
    assert run(*(["--reasoning-effort", "low"] if pinned else [])) == 0
    assert _Handler.props_queries == [{"model": [MODEL]}]
    assert len(_Handler.requests) == 2
    if pinned:
        assert [turn["reasoning_effort"] for turn in _Handler.requests] == ["low", "low"]
    else:
        assert all("reasoning_effort" not in turn for turn in _Handler.requests)
        assert "server/template default (which may be high)" in capsys.readouterr().err
    summary = json.loads(out.with_suffix(".summary.json").read_text())
    env = summary["environment"]
    assert env["reasoning_effort_levels"] == ["low", "high", "xhigh"]
    assert env["reasoning_effort_mode"] == ("pinned" if pinned else "server-default")
    assert env["request_payload"]["reasoning_effort"] == ("low" if pinned else None)
    assert json.loads(out.read_text())["turns_used"] == 2


@pytest.mark.parametrize(("levels", "unavailable", "message"), [
    (["high"], False, "available levels: high"),
    ([], False, "available levels: none"),
    ("low", False, "did not advertise valid"),
    (["low", None], False, "did not advertise valid"),
    (_NO_LEVELS, False, "did not advertise valid"),
    (_NO_LEVELS, True, "did not advertise valid"),
], ids=["unsupported", "empty", "wrong-type", "malformed", "legacy", "unavailable"])
def test_low_floor_refuses_unverified_or_unsupported_effort(shootout, monkeypatch, capsys, levels, unavailable, message):
    run, out = shootout
    monkeypatch.setattr(_Handler, "levels", levels)
    monkeypatch.setattr(_Handler, "fail_props", unavailable)
    with pytest.raises(SystemExit) as exc:
        run("--reasoning-effort", "low")
    assert exc.value.code == 2
    assert message in capsys.readouterr().err
    assert _Handler.requests == [] and not out.parent.exists()


def test_v4_late_failure_preserves_the_prior_receipt_and_summary(shootout, monkeypatch):
    run, out = shootout
    out.parent.mkdir()
    summary = out.with_suffix(".summary.json")
    out.write_text("last good rows\n")
    summary.write_text("last good summary\n")

    def failed_inventory():
        raise RuntimeError("accelerator inventory unavailable")

    monkeypatch.setattr(v4ep.qhg, "gpu_names", failed_inventory)
    with pytest.raises(RuntimeError, match="inventory unavailable"):
        run("--gpu-name", "")
    assert len(_Handler.requests) == 2
    assert out.read_text() == "last good rows\n"
    assert summary.read_text() == "last good summary\n"
    assert set(out.parent.iterdir()) == {out, summary}
@pytest.mark.parametrize(("flag", "value"), [("--turns", "0"), ("--tasks", "-1")])
def test_shootout_rejects_invalid_run_sizes_before_contacting_the_endpoint(shootout, flag, value):
    run, out = shootout
    with pytest.raises(SystemExit) as exc:
        run(flag, value)
    assert exc.value.code == 2
    assert not _Handler.props_queries and not _Handler.requests
    assert not out.exists()


def test_server_default_still_runs_without_advertised_capabilities(shootout, capsys):
    run, out = shootout
    assert run() == 0
    assert "levels: unverified" in capsys.readouterr().err
    summary = json.loads(out.with_suffix(".summary.json").read_text())
    assert summary["environment"]["reasoning_effort_levels"] is None
    assert all("reasoning_effort" not in turn for turn in _Handler.requests)


def test_verifier_fault_is_a_failed_task_not_a_dead_run(shootout, monkeypatch):
    """One candidate faulting the verifier's device backend must fail its own
    task and let the remaining tasks run — the OptBench-Apple evaluator makes
    the same call; a bare verify_kernel raise used to kill the whole endpoint
    run mid-way, leaving a truncated receipt and no summary."""
    run, out = shootout
    tasks = [SimpleNamespace(task_id="task-1", family="unit", variant="small"),
             SimpleNamespace(task_id="task-2", family="unit", variant="big")]
    monkeypatch.setitem(sys.modules, "optbench_v4", SimpleNamespace(
        load_tasks_v4=lambda: tasks, MIN_SPEEDUP=1.1))
    checked = []

    def verify(source, task, **kwargs):
        checked.append(task.task_id)
        if task.task_id == "task-1":
            raise RuntimeError("corrupt device tensor state")
        return {"verdict": "pass", "speedup": 2.0}

    monkeypatch.setitem(sys.modules, "kernel_verifier",
                        SimpleNamespace(verify_kernel=verify))
    assert run() == 0
    # the faulting candidate burns both of its turns, then the run continues
    assert checked == ["task-1", "task-1", "task-2"]
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert [r["task_id"] for r in rows] == ["task-1", "task-2"]
    assert rows[0]["verdict"] == "fail" and rows[0]["solved"] is False
    assert rows[0]["reason"].startswith("verify error: RuntimeError")
    assert rows[1]["verdict"] == "pass" and rows[1]["solved"] is True
    summary = json.loads(out.with_suffix(".summary.json").read_text())
    assert (summary["parity_pass"], summary["fail"], summary["gpu_wins"]) == (1, 1, 1)


def test_a_pass_below_the_speedup_bar_gets_feedback_not_a_break(shootout, monkeypatch):
    # a pass under MIN_SPEEDUP used to end the retry loop and leave the task
    # unsolved; it must feed back like any other miss until the bar is met.
    # The fixture's feedback_msg reads verdict["reason"] — a KeyError on a
    # pass — so a slow pass must build its own message, never reach it.
    run, out = shootout
    calls = []

    def verify(source, task, **kwargs):
        calls.append(source)
        if len(calls) == 1:
            return {"verdict": "pass", "speedup": 1.0}  # below the fixture's 1.1 bar
        return {"verdict": "pass", "speedup": 2.0}

    monkeypatch.setitem(sys.modules, "kernel_verifier",
                        SimpleNamespace(verify_kernel=verify))
    assert run() == 0
    assert len(calls) == 2  # the slow pass fed back instead of ending the loop
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert len(rows) == 1
    assert rows[0]["verdict"] == "pass" and rows[0]["solved"] is True


def test_slow_pass_feedback_names_the_pass_the_speedup_and_the_bar():
    msg = v4ep._slow_pass_feedback({"verdict": "pass", "speedup": 1.0}, 1.1)
    assert "passed verification" in msg
    assert "1x" in msg and "1.1x" in msg
    # a pass verdict carries no reason; nothing here may read one
    assert "reason" not in msg


def test_bar_met_only_when_the_speedup_clears_the_floor():
    assert v4ep._bar_met({"verdict": "pass", "speedup": 2.0}, 1.1)
    assert not v4ep._bar_met({"verdict": "pass", "speedup": 1.0}, 1.1)
    assert not v4ep._bar_met({"verdict": "pass"}, 1.1)
    assert not v4ep._bar_met({"verdict": "fail", "reason": "no_turn"}, 1.1)
