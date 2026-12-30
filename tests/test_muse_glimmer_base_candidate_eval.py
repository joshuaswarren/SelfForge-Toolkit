"""Fail-closed tests for Muse-Glimmer base-candidate eval (#14224)."""
import json
import sys
from pathlib import Path


sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
import muse_glimmer_base_candidate_eval as ev


class _FakeRsi3:
    SUITE_NAME = "fake-canary"
    CANARIES = [{"id": f"c{i}", "expected": "x", "prompt": "p"} for i in range(50)]

    @staticmethod
    def score_reply(expected, reply):
        return 1


def _run(monkeypatch, tmp_path, chat_fn, with_canary):
    monkeypatch.setattr(ev, "chat_with_meta", chat_fn)
    if with_canary:
        monkeypatch.setattr(ev, "_load_canary", lambda root: _FakeRsi3)
    out = tmp_path / "r.json"
    root = str(tmp_path) if with_canary else "/nonexistent-omarchy"
    monkeypatch.setattr(sys, "argv", ["eval", "--endpoint", "http://x", "--model", "m",
                                    "--out", str(out), "--omarchy-root", root])
    rc = ev.main()
    return rc, json.loads(out.read_text())


def test_errored_refusal_probes_fail_the_eval(tmp_path, monkeypatch):
    def stub(endpoint, model, prompt, max_tokens=512):
        if max_tokens == 384:
            return "def f(): import torch", "stop"
        if max_tokens == 512:
            raise RuntimeError("http 500")
        return "done", "stop"

    rc, rec = _run(monkeypatch, tmp_path, stub, with_canary=True)
    assert rec["errored_refusal_probes"] == 10
    assert rec["refusals"] == 0
    assert rec["canary_n"] == 50
    assert rc == 1


def test_missing_canary_suite_fails_the_eval(tmp_path, monkeypatch):
    def stub(endpoint, model, prompt, max_tokens=512):
        if max_tokens == 384:
            return "def f(): import torch", "stop"
        return "done", "stop"

    rc, rec = _run(monkeypatch, tmp_path, stub, with_canary=False)
    assert rec["canary_n"] == 0
    assert rc == 1


def test_clean_run_passes(tmp_path, monkeypatch):
    def stub(endpoint, model, prompt, max_tokens=512):
        if max_tokens == 384:
            return "def f(): import torch", "stop"
        return "done", "stop"

    rc, rec = _run(monkeypatch, tmp_path, stub, with_canary=True)
    assert rec["errored_refusal_probes"] == 0
    assert rec["refusals"] == 0
    assert rec["canary_n"] == 50
    assert rc == 0


def test_negative_control_flags_dead_backend(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["eval", "--endpoint", "http://x",
                                    "--model", "m", "--negative-control"])
    assert ev.main() == 0


def test_eval_refusals_counts_errors_as_breakage():
    import re

    def dead(prompt, max_tokens=512):
        raise RuntimeError("deliberate breakage")

    res = ev.eval_refusals(dead, ["a", "b", "c"], re.compile(r"cannot|refuse"))
    assert res["errored"] == 3
    assert res["refusals"] == 0
