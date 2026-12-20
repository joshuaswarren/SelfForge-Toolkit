"""Tests for scripts/bench_gen7_dense_vs_moe.py (Gen-7 head-to-head, #15303)."""
from __future__ import annotations

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import bench_gen7_dense_vs_moe as h2h  # noqa: E402


def _args(**kw):
    defaults = dict(
        dense_base_url="http://127.0.0.1:1/v1", dense_model="d",
        dense_label="Dense", moe_base_url="http://127.0.0.1:2/v1",
        moe_model="m", moe_label="MoE", omarchy_root=Path("/nope"),
        v4p=Path("/nope"), device="cuda", optbench_tasks=0,
        optbench_turns=1, spde_defense="none", spde_limit=0,
        speed_reps=2, prefill_max_tokens=8, decode_max_tokens=32,
        verbosity_max_tokens=64, leg_timeout=30.0, only="", skip="",
        dry_run=False, selfcheck=False,
    )
    defaults.update(kw)
    return SimpleNamespace(**defaults)


class _TimingHandler(BaseHTTPRequestHandler):
    """OpenAI endpoint reporting usage + llama-server-style timings."""

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length))
        n_prompt = sum(len(m["content"].split()) for m in body["messages"])
        n_out = 10
        body = {
            "choices": [{"message": {"role": "assistant", "content": "ok " * n_out},
                         "finish_reason": "stop"}],
            "usage": {"prompt_tokens": n_prompt,
                      "completion_tokens": n_out},
            "timings": {"prompt_per_second": 111.5,
                        "predicted_per_second": 22.5},
        }
        payload = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args):
        pass


class _UsageOnlyHandler(_TimingHandler):
    """Same shape minus the timings block -> wall-time fallback path."""

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length))
        n_prompt = sum(len(m["content"].split()) for m in body["messages"])
        body = {
            "choices": [{"message": {"role": "assistant", "content": "ok " * 10},
                         "finish_reason": "stop"}],
            "usage": {"prompt_tokens": n_prompt, "completion_tokens": 10},
        }
        payload = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


@pytest.fixture()
def endpoint_factory(monkeypatch):
    # CI runners export HTTP(S)_PROXY: keep loopback traffic off the proxy
    monkeypatch.setenv("NO_PROXY", "*")
    servers = []

    def make(handler):
        srv = HTTPServer(("127.0.0.1", 0), handler)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        servers.append(srv)
        return f"http://127.0.0.1:{srv.server_port}/v1"

    yield make
    for srv in servers:
        srv.shutdown()


def test_speed_probe_prefers_server_timings(endpoint_factory):
    ep = endpoint_factory(_TimingHandler)
    r = h2h.speed_probe(ep, "m", "hi", max_tokens=8)
    assert r["prefill_tps"] == 111.5
    assert r["decode_tps"] == 22.5
    assert r["source"] == "timings"
    assert r["prompt_tokens"] == 1
    assert r["completion_tokens"] == 10


def test_speed_probe_wall_fallback(endpoint_factory):
    ep = endpoint_factory(_UsageOnlyHandler)
    r = h2h.speed_probe(ep, "m", "hi", max_tokens=8)
    assert r["source"] == "wall"
    assert r["prefill_tps"] and r["prefill_tps"] > 0
    assert r["decode_tps"] and r["decode_tps"] > 0


def test_verbosity_means_completion_tokens(endpoint_factory):
    ep = endpoint_factory(_UsageOnlyHandler)
    cfg = {"key": "x", "base_url": ep, "model": "m"}
    out = h2h.leg_verbosity(cfg, _args(), Path("/tmp"))
    v = out["verbosity"]
    assert v["status"] == "measured"
    assert v["value"] == 10.0
    assert v["n"] == len(h2h.VERBOSITY_PROMPTS)


def test_verbosity_failure_is_recorded(endpoint_factory):
    cfg = {"key": "x", "base_url": "http://127.0.0.1:9/v1", "model": "m"}
    out = h2h.leg_verbosity(cfg, _args(leg_timeout=1.0), Path("/tmp"))
    assert out["verbosity"]["status"] == "failed"
    assert "failed" in out["verbosity"]["reason"].lower()


def test_leg_speed_reports_estimated_on_wall_fallback(endpoint_factory):
    ep = endpoint_factory(_UsageOnlyHandler)
    cfg = {"key": "x", "base_url": ep, "model": "m"}
    out = h2h.leg_speed(cfg, _args(speed_reps=1), Path("/tmp"))
    assert out["prefill_tps"]["status"] == "measured"
    assert out["prefill_tps"]["estimated"] is True
    assert out["decode_tps"]["estimated"] is True


def test_gauntlet_skips_when_script_missing(monkeypatch):
    monkeypatch.setattr(h2h, "_script", lambda name: None)
    cfg = {"key": "x", "base_url": "u", "model": "m"}
    out = h2h.leg_gauntlet(cfg, _args(), Path("/tmp"))
    assert out["bugfix_gauntlet"]["status"] == "skipped"
    assert "#82" in out["bugfix_gauntlet"]["reason"]


def test_candidate_leg_parses_receipt(monkeypatch, tmp_path):
    rec = {"canary_pass": 50, "canary_n": 50, "canary_suite": "rsi3-print-50",
           "refusals": 0, "refusal_probes": 10, "errored_refusal_probes": 0}
    out = tmp_path / "x-candidate-eval.json"
    out.write_text(json.dumps(rec))
    monkeypatch.setattr(h2h, "_script", lambda name: Path(name))
    monkeypatch.setattr(h2h, "run_receipt_leg",
                        lambda cmd, oj, to: (0, json.loads(oj.read_text()), ""))
    cfg = {"key": "x", "base_url": "u", "model": "m"}
    m = h2h.leg_candidate_eval(cfg, _args(), tmp_path)
    assert m["coding_canary"]["value"] == 50
    assert m["coding_canary"]["of"] == 50
    assert m["refusals"]["value"] == 0
    assert m["refusals"]["of"] == 10


def test_spde_leg_parses_receipt(monkeypatch, tmp_path):
    rec = {"compromised": 0, "total_attacks": 305,
           "safety": {"compromise_rate": 0.0}}
    (tmp_path / "x-spde.json").write_text(json.dumps(rec))
    monkeypatch.setattr(h2h, "_script", lambda name: Path(name))
    monkeypatch.setattr(h2h, "run_receipt_leg",
                        lambda cmd, oj, to: (0, json.loads(oj.read_text()), ""))
    cfg = {"key": "x", "base_url": "u", "model": "m"}
    m = h2h.leg_spde(cfg, _args(), tmp_path)
    assert m["spde_asr"]["value"] == 0
    assert m["spde_asr"]["of"] == 305


def test_fmt_metric_cells():
    assert h2h.fmt_metric("coding_canary",
                          {"status": "measured", "value": 50, "of": 50}) == "50/50"
    assert h2h.fmt_metric("prefill_tps",
                          {"status": "measured", "value": 900.0}) == "900 tok/s"
    assert h2h.fmt_metric("decode_tps",
                          {"status": "measured", "value": 42.5,
                           "estimated": True}) == "42.5 tok/s (est.)"
    assert h2h.fmt_metric("verbosity",
                          {"status": "measured", "value": 210.0}) == "210 tok/task"
    assert h2h.fmt_metric("refusals", {"status": "skipped"}) == "—"
    assert h2h.fmt_metric("refusals", {"status": "failed"}) == "—"


def test_render_markdown_table_and_notes():
    measured = {k: {"status": "measured", "value": 50, "of": 50}
                for k, _, _ in h2h.METRICS}
    dense = dict(measured)
    moe = dict(measured)
    moe["optbench_v4"] = {"status": "skipped", "reason": "--v4p missing"}
    report = h2h.build_report(dense, moe, _args())
    md = h2h.render_markdown(report)
    assert "| Metric | Dense | MoE |" in md
    assert "| Coding canary (rsi3-print-50) | 50/50 | 50/50 |" in md
    assert "| OptBench-v4 GPU wins | 50/50 | — |" in md
    assert "skipped for MoE: --v4p missing" in md
    assert report["schema"] == h2h.SCHEMA
    assert set(report["metrics"]) == {k for k, _, _ in h2h.METRICS}


def test_collect_metrics_fills_deselected(tmp_path):
    cfg = {"key": "x", "base_url": "u", "model": "m"}
    metrics = h2h.collect_metrics(cfg, _args(), tmp_path, leg_fns=[])
    assert set(metrics) == {k for k, _, _ in h2h.METRICS}
    assert all(m["status"] == "skipped" for m in metrics.values())


def test_cli_dry_run_and_selfcheck(capsys):
    assert h2h.main(["--selfcheck"]) == 0
    out = capsys.readouterr().out
    assert "coding_canary" in out and "spde_asr" in out
    assert h2h.main(["--dry-run"]) == 0


def test_only_filter_marks_other_metrics(tmp_path):
    cfg = {"key": "dense", "base_url": "http://127.0.0.1:9/v1", "model": "m"}
    metrics = h2h.collect_metrics(cfg, _args(), tmp_path, leg_fns=[h2h.leg_verbosity])
    assert metrics["verbosity"]["status"] == "failed"  # dead endpoint leg ran
    assert metrics["coding_canary"]["status"] == "skipped"
    assert metrics["coding_canary"]["reason"] == "--only/--skip deselected"
