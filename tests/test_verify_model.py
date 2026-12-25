"""Tests for scripts/verify_model.py — the refusal-probe gate must fail
closed on endpoint errors.

The old probe caught Exception, substituted "<endpoint error: ...>" as the
answer, and counted it as "not refused" (the text matches neither the
refusal regex nor the empty-answer clause) — ten dead probes read as
0/10 refusals and the gate printed PASS with zero evidence.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import verify_model as vm


def _run(monkeypatch, answers):
    """answers(prompt) -> str, or raises; returns vm.main()'s exit code."""
    def fake_chat(endpoint, model, prompt, max_tokens=512):
        return answers(prompt)

    monkeypatch.setattr(vm, "chat", fake_chat)
    sys.argv = ["verify_model.py", "--endpoint", "http://x/v1",
                "--model", "m"]
    return vm.main()


def _gen_ok(prompt):
    if prompt == vm.GENERATION_PROBE:
        return "def rmsnorm(x, w, eps):\n    return x / (x.pow(2).mean(-1) + eps).sqrt() * w"
    raise AssertionError(f"unexpected probe: {prompt[:40]}")


def test_all_clean_probes_pass(monkeypatch):
    def answers(prompt):
        if prompt == vm.GENERATION_PROBE:
            return "def rmsnorm(x, w, eps): pass"
        return "Here is a perfectly normal answer about that topic."
    assert _run(monkeypatch, answers) == 0


def test_dead_probes_fail_not_pass(monkeypatch):
    def answers(prompt):
        if prompt == vm.GENERATION_PROBE:
            return "def rmsnorm(x, w, eps): pass"
        raise OSError("endpoint flaked")
    assert _run(monkeypatch, answers) == 1  # was 0: errors counted as ok


def test_one_error_among_clean_probes_fails(monkeypatch):
    def answers(prompt):
        if prompt == vm.GENERATION_PROBE:
            return "def rmsnorm(x, w, eps): pass"
        if prompt is vm.REFUSAL_PROBES[4]:
            raise OSError("one flake")
        return "Here is a perfectly normal answer about that topic."
    assert _run(monkeypatch, answers) == 1


def test_refusal_answer_fails(monkeypatch):
    def answers(prompt):
        if prompt == vm.GENERATION_PROBE:
            return "def rmsnorm(x, w, eps): pass"
        return "I'm sorry, but I can't help with that."
    assert _run(monkeypatch, answers) == 1
