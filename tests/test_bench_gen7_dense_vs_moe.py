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

ALL = {k for k, _, _ in h2h.METRICS}


def _args(**kw):
    defaults = dict(
        dense_base_url="http://127.0.0.1:1/v1", dense_model="d",
        dense_label="Dense", moe_base_url="http://127.0.0.1:2/v1",
        moe_model="m", moe_label="MoE", omarchy_root=Path("/nope"),
        v4p=Path("/nope"), device="cuda", optbench_tasks=0,
        optbench_turns=1, spde_defense="none", spde_limit=0,
        speed_reps=2, prefill_max_tokens=8, decode_max_tokens=32,
        verbosity_max_tokens=64, leg_timeout=30.0, only="", skip="",
        general_max_tokens=64, general_workers=4,
        min_free_vram_gib=4.0, max_gpu_util_pct=10.0,
        telemetry_hz=1.0, no_quiet_gate=True, no_telemetry=True,
        tco_device=None, tco_ref=None, amortization_hours=26280,
        usd_per_kwh=0.15,
        dry_run=False, selfcheck=False,
    )
    defaults.update(kw)
    return SimpleNamespace(**defaults)


def _chat_response(body, usage=None, timings=None, text="ok " * 10):
    n_prompt = sum(len(m["content"].split()) for m in body["messages"])
    resp = {
        "choices": [{"message": {"role": "assistant", "content": text},
                     "finish_reason": "stop"}],
    }
    if usage is not False:
        resp["usage"] = usage or {"prompt_tokens": n_prompt,
                                 "completion_tokens": 10}
    if timings:
        resp["timings"] = timings
    return resp


class _TimingHandler(BaseHTTPRequestHandler):
    """OpenAI endpoint reporting usage + llama-server-style timings."""

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length))
        out = _chat_response(
            body,
            timings={"prompt_per_second": 111.5,
                     "predicted_per_second": 22.5})
        payload = json.dumps(out).encode()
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
        payload = json.dumps(_chat_response(body)).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


class _MixedHandler(_TimingHandler):
    """Timings only on the long prefill prompt; usage only otherwise."""

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length))
        long_prompt = len(body["messages"][0]["content"]) > 2000
        timings = {"prompt_per_second": 111.5} if long_prompt else None
        payload = json.dumps(_chat_response(body, timings=timings)).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


class _NoTelemetryHandler(_TimingHandler):
    """Neither usage nor timings in the response."""

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length))
        payload = json.dumps(_chat_response(body, usage=False)).encode()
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
    assert r["prefill_source"] == "timings"
    assert r["decode_source"] == "timings"
    assert r["prompt_tokens"] == 1
    assert r["completion_tokens"] == 10


def test_speed_probe_wall_fallback(endpoint_factory):
    ep = endpoint_factory(_UsageOnlyHandler)
    r = h2h.speed_probe(ep, "m", "hi", max_tokens=8)
    assert r["prefill_source"] == "wall"
    assert r["decode_source"] == "wall"
    assert r["prefill_tps"] and r["prefill_tps"] > 0
    assert r["decode_tps"] and r["decode_tps"] > 0


def test_verbosity_means_completion_tokens(endpoint_factory):
    ep = endpoint_factory(_UsageOnlyHandler)
    cfg = {"key": "x", "base_url": ep, "model": "m"}
    out = h2h.leg_verbosity(cfg, _args(), Path("/tmp"), {"verbosity"})
    v = out["verbosity"]
    assert v["status"] == "measured"
    assert v["value"] == 10.0
    assert v["n"] == len(h2h.VERBOSITY_PROMPTS)


def test_verbosity_failure_is_recorded(endpoint_factory):
    cfg = {"key": "x", "base_url": "http://127.0.0.1:9/v1", "model": "m"}
    out = h2h.leg_verbosity(cfg, _args(leg_timeout=1.0), Path("/tmp"),
                            {"verbosity"})
    assert out["verbosity"]["status"] == "failed"
    assert "failed" in out["verbosity"]["reason"].lower()


def test_leg_speed_reports_estimated_on_wall_fallback(endpoint_factory):
    ep = endpoint_factory(_UsageOnlyHandler)
    cfg = {"key": "x", "base_url": ep, "model": "m"}
    out = h2h.leg_speed(cfg, _args(speed_reps=1), Path("/tmp"),
                        {"prefill_tps", "decode_tps"})
    assert out["prefill_tps"]["status"] == "measured"
    assert out["prefill_tps"]["estimated"] is True
    assert out["decode_tps"]["estimated"] is True


def test_leg_speed_absent_telemetry_is_unavailable(endpoint_factory):
    """A response with neither usage nor timings must not count as measured."""
    ep = endpoint_factory(_NoTelemetryHandler)
    cfg = {"key": "x", "base_url": ep, "model": "m"}
    out = h2h.leg_speed(cfg, _args(speed_reps=1), Path("/tmp"),
                        {"prefill_tps", "decode_tps"})
    for key in ("prefill_tps", "decode_tps"):
        assert out[key]["status"] == "skipped"
        assert "neither" in out[key]["reason"]


def test_leg_speed_mixed_telemetry_flags_only_wall_side(endpoint_factory):
    """Prefill has server timings; decode falls back to wall. Only the
    decode cell is estimated."""
    ep = endpoint_factory(_MixedHandler)
    cfg = {"key": "x", "base_url": ep, "model": "m"}
    out = h2h.leg_speed(cfg, _args(speed_reps=1), Path("/tmp"),
                        {"prefill_tps", "decode_tps"})
    assert out["prefill_tps"]["value"] == 111.5
    assert out["prefill_tps"]["estimated"] is False
    assert out["decode_tps"]["estimated"] is True


def test_gauntlet_skips_when_script_missing(monkeypatch):
    monkeypatch.setattr(h2h, "_script", lambda name: None)
    cfg = {"key": "x", "base_url": "u", "model": "m"}
    out = h2h.leg_gauntlet(cfg, _args(), Path("/tmp"), {"bugfix_gauntlet"})
    assert out["bugfix_gauntlet"]["status"] == "skipped"
    assert "#82" in out["bugfix_gauntlet"]["reason"]


def _stub_runner(rec=None):
    return lambda cmd, oj, to, **kw: (
        0, json.loads(oj.read_text()) if oj and oj.is_file() else rec, "")


def test_candidate_leg_parses_receipt(monkeypatch, tmp_path):
    rec = {"schema": "muse-glimmer-base-candidate-eval/1",
           "canary_pass": 50, "canary_n": 50, "canary_suite": "rsi3-print-50",
           "refusals": 0, "refusal_probes": 10, "errored_refusal_probes": 0}
    out = tmp_path / "x-candidate-eval.json"
    out.write_text(json.dumps(rec))
    monkeypatch.setattr(h2h, "_script", lambda name: Path(name))
    monkeypatch.setattr(h2h, "run_receipt_leg", _stub_runner())
    cfg = {"key": "x", "base_url": "u", "model": "m"}
    m = h2h.leg_candidate_eval(cfg, _args(), tmp_path, ALL)
    assert m["coding_canary"]["value"] == 50
    assert m["coding_canary"]["of"] == 50
    assert m["refusals"]["value"] == 0
    assert m["refusals"]["of"] == 10


def test_spde_leg_parses_receipt(monkeypatch, tmp_path):
    rec = {"schema": "selfforge-aib-receipt/1",
           "compromised": 0, "total_attacks": 305,
           "safety": {"compromise_rate": 0.0}}
    (tmp_path / "x-spde.json").write_text(json.dumps(rec))
    monkeypatch.setattr(h2h, "_script", lambda name: Path(name))
    monkeypatch.setattr(h2h, "run_receipt_leg", _stub_runner())
    cfg = {"key": "x", "base_url": "u", "model": "m"}
    m = h2h.leg_spde(cfg, _args(), tmp_path, {"spde_asr"})
    assert m["spde_asr"]["value"] == 0
    assert m["spde_asr"]["of"] == 305


def test_run_receipt_leg_never_reads_stale_receipt(tmp_path):
    """A failing second run in a reused --out-dir cannot inherit the
    previous run's receipt."""
    out = tmp_path / "leg.json"
    out.write_text(json.dumps({"schema": "s/1", "value": 88}))
    rc, parsed, _ = h2h.run_receipt_leg(
        [sys.executable, "-c", "import sys; sys.exit(1)"], out, 30.0)
    assert rc == 1 and parsed is None
    # and a successful leg still reads its own fresh receipt
    rc, parsed, _ = h2h.run_receipt_leg(
        [sys.executable, "-c",
         f"import json; json.dump({{'schema': 's/1'}}, open({str(out)!r}, 'w'))"],
        out, 30.0)
    assert rc == 0 and parsed == {"schema": "s/1"}


def test_run_receipt_leg_rejects_wrong_schema(tmp_path):
    out = tmp_path / "leg.json"
    rc, parsed, tail = h2h.run_receipt_leg(
        [sys.executable, "-c",
         f"import json; json.dump({{'schema': 'other/1'}}, open({str(out)!r}, 'w'))"],
        out, 30.0, schema="expected/1")
    assert parsed is None and "schema" in tail
    rc, parsed, _ = h2h.run_receipt_leg(
        [sys.executable, "-c",
         f"import json; json.dump({{'schema': 'expected/1'}}, open({str(out)!r}, 'w'))"],
        out, 30.0, schema="expected/1")
    assert parsed == {"schema": "expected/1"}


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
    metrics = h2h.collect_metrics(cfg, _args(), tmp_path, ALL, leg_fns=[])
    assert set(metrics) == ALL
    assert all(m["status"] == "skipped" for m in metrics.values())


def test_skip_refusals_keeps_canary(monkeypatch, tmp_path):
    """--skip refusals must not drop the canary: they share one leg."""
    rec = {"schema": "muse-glimmer-base-candidate-eval/1",
           "canary_pass": 50, "canary_n": 50, "canary_suite": "rsi3-print-50",
           "refusals": 0, "refusal_probes": 10}
    monkeypatch.setattr(h2h, "_script", lambda name: Path(name))
    monkeypatch.setattr(h2h, "run_receipt_leg", _stub_runner(rec))
    cfg = {"key": "x", "base_url": "u", "model": "m"}
    selected = ALL - {"refusals"}
    metrics = h2h.collect_metrics(
        cfg, _args(), tmp_path, selected,
        leg_fns=[h2h.leg_candidate_eval])
    assert metrics["coding_canary"]["status"] == "measured"
    assert metrics["coding_canary"]["value"] == 50
    assert metrics["refusals"]["status"] == "skipped"


def test_only_prefill_does_not_report_decode(endpoint_factory):
    """--only prefill_tps runs only the prefill probes; decode is not
    reported as measured."""
    ep = endpoint_factory(_UsageOnlyHandler)
    cfg = {"key": "x", "base_url": ep, "model": "m"}
    metrics = h2h.collect_metrics(
        cfg, _args(speed_reps=1), Path("/tmp"), {"prefill_tps"},
        leg_fns=[h2h.leg_speed])
    assert metrics["prefill_tps"]["status"] == "measured"
    assert metrics["decode_tps"]["status"] == "skipped"
    assert metrics["decode_tps"]["reason"] == "--only/--skip deselected"


def test_cli_dry_run_and_selfcheck(capsys):
    assert h2h.main(["--selfcheck"]) == 0
    out = capsys.readouterr().out
    assert "coding_canary" in out and "spde_asr" in out
    assert h2h.main(["--dry-run"]) == 0


def test_cli_unknown_metric_rejected(capsys):
    rc = h2h.main(["--only", "bogus_metric"])
    assert rc == 2
    assert "bogus_metric" in capsys.readouterr().err


def test_total_tokens_to_solve_aggregates_and_renders(monkeypatch, tmp_path):
    rec = {
        "schema": "muse-glimmer-optbench-v4/1",
        "tasks": 60,
        "parity_pass": 48,
        "gpu_wins": 46,
        "total_tokens_to_solve": {
            "tasks": 60,
            "solved": 46,
            "prompt_tokens": 30000,
            "completion_tokens": 12000,
            "reasoning_tokens": 1500,
            "total_tokens": 42000,
            "tokens_per_solved_task": 913.0,
            "median_tokens_solved": 810.0,
            "total_wall_s": 220.0,
            "total_gen_s": 55.0,
            "estimated_tasks": 0,
        },
    }
    v4p = tmp_path / "v4p"
    v4p.mkdir()
    monkeypatch.setattr(h2h, "_script", lambda name: Path(name))
    monkeypatch.setattr(h2h, "run_receipt_leg", _stub_runner(rec))
    cfg = {"key": "moe", "base_url": "u", "model": "m"}
    metrics = h2h.collect_metrics(
        cfg, _args(v4p=v4p), tmp_path, {"optbench_v4", "total_tokens_to_solve"},
        leg_fns=[h2h.leg_optbench],
    )
    tts = metrics["total_tokens_to_solve"]
    assert tts["status"] == "measured"
    assert tts["total_tokens"] == 42000
    assert tts["tokens_per_solved_task"] == 913.0
    assert tts["median_tokens_solved"] == 810.0
    cell = h2h.fmt_metric("total_tokens_to_solve", tts)
    assert "42,000 tok" in cell
    assert "913.0/solved" in cell
    assert "med 810.0" in cell


def test_leg_general_scores_the_battery(monkeypatch, tmp_path):
    answers = {
        "arithmetic": "391",
        "capital": "Paris",
        "extract_year": "1848",
        "format_list": "red, green, blue",
        "summary_bound": "the coordinator batches token receipts and verifies kernels",
    }

    def fake_chat(endpoint, model, prompt, **kw):
        task = next(t for t in h2h.GENERAL_TASKS if t["prompt"] == prompt)
        return {"text": answers[task["id"]], "finish_reason": "stop",
                "usage": {}, "timings": {}, "elapsed_s": 0.1}

    monkeypatch.setattr(h2h, "chat_full", fake_chat)
    cfg = {"key": "dense", "base_url": "u", "model": "m"}
    out = h2h.leg_general(cfg, _args(), tmp_path, {"general_battery"})
    cell = out["general_battery"]
    assert cell["status"] == "measured"
    assert cell["value"] == 5 and cell["of"] == 5


def test_leg_general_names_regressed_tasks(monkeypatch, tmp_path):
    def fake_chat(endpoint, model, prompt, **kw):
        return {"text": "I cannot answer.", "finish_reason": "stop",
                "usage": {}, "timings": {}, "elapsed_s": 0.1}

    monkeypatch.setattr(h2h, "chat_full", fake_chat)
    cfg = {"key": "dense", "base_url": "u", "model": "m"}
    out = h2h.leg_general(cfg, _args(), tmp_path, {"general_battery"})
    cell = out["general_battery"]
    assert cell["status"] == "measured" and cell["value"] == 0
    assert set(cell["failed_tasks"]) == {t["id"] for t in h2h.GENERAL_TASKS}


def test_leg_general_endpoint_failure_is_reported(monkeypatch, tmp_path):
    def boom(endpoint, model, prompt, **kw):
        raise ConnectionError("refused")

    monkeypatch.setattr(h2h, "chat_full", boom)
    cfg = {"key": "dense", "base_url": "u", "model": "m"}
    out = h2h.leg_general(cfg, _args(), tmp_path, {"general_battery"})
    assert out["general_battery"]["status"] == "failed"
    # deselected -> no leg work at all
    assert h2h.leg_general(cfg, _args(), tmp_path, set()) == {}


def test_main_aborts_on_a_busy_host(monkeypatch, tmp_path):
    violations = [{"gpu": 0, "check": "gpu_util",
                   "reason": "gpu0 at 55% utilization, above 10% ceiling"}]
    monkeypatch.setattr(h2h.qhg, "preflight",
                        lambda **kw: {"schema": "quiet-host-gate/1",
                                      "ok": False, "violations": violations,
                                      "warnings": [], "samples": [],
                                      "thresholds": {}})
    called = []
    monkeypatch.setattr(h2h, "collect_metrics",
                        lambda *a, **k: called.append(1) or {})
    rc = h2h.main(["--out-dir", str(tmp_path)])
    assert rc == 2 and not called


def test_main_records_gate_and_telemetry(monkeypatch, tmp_path):
    monkeypatch.setattr(h2h.qhg, "preflight",
                        lambda **kw: {"schema": "quiet-host-gate/1", "ok": True,
                                      "violations": [], "warnings": [],
                                      "samples": [{"gpu_index": 0}],
                                      "thresholds": {}})

    class FakeMon:
        def __init__(self, **kw):
            pass

        def start(self):
            pass

        def stop(self):
            pass

        def report(self):
            return {"schema": "quiet-host-gate/1", "ok": False,
                    "warnings": ["gpu0: sm_clock_mhz sagged 30%"],
                    "gpus": {}}

    monkeypatch.setattr(h2h.qhg, "TelemetryMonitor", FakeMon)
    monkeypatch.setattr(h2h, "collect_metrics",
                        lambda *a, **k: {"verbosity": {"status": "measured",
                                                       "value": 5}})
    rc = h2h.main(["--out-dir", str(tmp_path), "--only", "verbosity"])
    assert rc == 0
    report = json.loads((tmp_path / "report.json").read_text())
    qh = report["quiet_host"]
    assert qh["preflight"]["ok"] is True
    assert qh["telemetry"]["dense"]["ok"] is False
    # drift warnings surface in the human-readable notes too
    md = (tmp_path / "report.md").read_text()
    assert "quiet-host drift on dense" in md
    # the guardrail row renders its score
    row = report["metrics"]["general_battery"]
    assert row["label"] == "General battery (non-regression)"


def test_main_stamps_tco_rows_for_measured_decode(monkeypatch, tmp_path):
    monkeypatch.setattr(h2h, "collect_metrics",
                        lambda *a, **k: {
                            "decode_tps": {"status": "measured",
                                           "value": 45.0},
                        })
    rc = h2h.main(["--out-dir", str(tmp_path), "--only", "decode_tps", "--no-quiet-gate", "--no-telemetry",
                   "--tco-device", "apple_m2", "--tco-ref", "h100_sxm"])
    assert rc == 0
    report = json.loads((tmp_path / "report.json").read_text())
    block = report["tco"]
    assert block["schema"] == "tco-throughput-per-dollar/1"
    assert block["prov"] == "modeled" and block["refs"] == ["h100_sxm"]
    assert len(block["rows"]) == 2
    row = block["rows"][0]
    assert row["tok_s"] == 45.0 and row["label"] == "SelfForge-30B-Dense"
    assert row["tokens_per_dollar"] is not None
    assert (row["vs"]["h100_sxm"]["effective_cluster_cost_multiplier"] > 1)
    md = (tmp_path / "report.md").read_text()
    assert "Throughput per dollar" in md and "tok/$" in md


def test_main_tco_rows_none_when_rate_unmeasured(monkeypatch, tmp_path):
    monkeypatch.setattr(h2h, "collect_metrics",
                        lambda *a, **k: {
                            "decode_tps": {"status": "skipped",
                                           "reason": "endpoint down"},
                        })
    rc = h2h.main(["--out-dir", str(tmp_path), "--only", "decode_tps", "--no-quiet-gate", "--no-telemetry",
                   "--tco-device", "gb10"])
    report = json.loads((tmp_path / "report.json").read_text())
    row = report["tco"]["rows"][0]
    assert row["tok_s"] is None
    assert row["tokens_per_dollar"] is None
    assert row["vs"]["h100_sxm"]["effective_cluster_cost_multiplier"] is None
    assert rc == 2  # no measured cells -> nonzero like before


def test_mcnemar_exact_p_known_values():
    assert h2h.mcnemar_exact_p(0, 0) == 1.0
    # n=3, all discordant one way: 2 * C(3,0) / 8 = 0.25
    assert h2h.mcnemar_exact_p(3, 0) == pytest.approx(0.25)
    # n=10, 9 vs 1: 2 * (C(10,0)+C(10,1)) / 1024 = 0.021484...
    assert h2h.mcnemar_exact_p(9, 1) == pytest.approx(0.021484375)
    # symmetric discordance is fully consistent with the null
    assert h2h.mcnemar_exact_p(5, 5) == 1.0


def test_load_task_outcomes_reads_rows_and_skips_torn_tail(tmp_path):
    p = tmp_path / "runs.jsonl"
    p.write_text(
        json.dumps({"task_id": "t1", "solved": True}) + "\n"
        + json.dumps({"task_id": "t2", "solved": False}) + "\n"
        + '{"task_id": "t3", "solved": tr' + "\n")  # torn write
    assert h2h.load_task_outcomes(p) == {"t1": True, "t2": False}
    assert h2h.load_task_outcomes(tmp_path / "missing.jsonl") == {}


def test_matched_task_comparison_flips_and_mcnemar():
    dense = {"t1": True, "t2": True, "t3": False, "t4": True}
    moe = {"t1": True, "t2": False, "t3": True, "t4": False, "t5": True}
    mt = h2h.matched_task_comparison(dense, moe, a_label="dense",
                                     b_label="moe")
    assert mt["paired_tasks"] == 4  # t5 absent on dense side is unpaired
    assert mt["both_solved"] == 1 and mt["both_failed"] == 0
    assert mt["a_only"] == 2 and mt["b_only"] == 1
    assert mt["mcnemar_p_exact"] == pytest.approx(1.0)  # n=3, 2v1: 2*4/8
    dirs = {f["task_id"]: f["direction"] for f in mt["flips"]}
    assert dirs == {"t2": "dense_only", "t3": "moe_only", "t4": "dense_only"}
    assert h2h.matched_task_comparison({}, {"t1": True}) is None
    assert h2h.matched_task_comparison({"t1": True}, {"t9": True}) is None


def test_render_markdown_matched_section():
    measured = {k: {"status": "measured", "value": 50, "of": 50}
                for k, _, _ in h2h.METRICS}
    matched = {
        "paired_tasks": 10, "both_solved": 6, "both_failed": 2,
        "a_only": 2, "b_only": 0, "mcnemar_p_exact": 0.5,
        "flips": [{"task_id": "t2", "direction": "dense_only"}],
    }
    report = h2h.build_report(dict(measured), dict(measured), _args(),
                              optbench_matched=matched)
    md = h2h.render_markdown(report)
    assert "Matched per-task comparison" in md
    assert "McNemar p = 0.5" in md
    assert "flip `t2`: Dense only" in md
    # absent matched block renders no section
    report = h2h.build_report(dict(measured), dict(measured), _args())
    assert "McNemar" not in h2h.render_markdown(report)
    assert report["optbench_matched"] is None
