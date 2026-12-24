"""The timing script for the windowed backward on NAX GPUs (WB #335), tested on MLX's unfused path.

No kernel runs here and no time is checked. What is tested is that the baseline is the graph that MLX builds for a
call it refuses, and that the script stops instead of printing times that mean something else.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

mx = pytest.importorskip("mlx.core")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import nax_window_vjp_bench as bench  # noqa: E402

SMALL = ["--fallback", "--dims", "64", "--lengths", "24", "--window", "8", "--heads", "2", "--reps", "5"]
# `unfused` is written from the fallback of 0.33. An older MLX builds another graph, and the script stops there.
same_graph = pytest.mark.skipif(tuple(map(int, mx.__version__.split(".")[:2])) < (0, 33),
                                reason=f"MLX {mx.__version__} is older than the fallback this script mirrors (0.33)")


@pytest.fixture(autouse=True)
def _default_tiles(monkeypatch):
    # nax_window_vjp_check.py sets these when it is imported, which can happen in the same process.
    for name in ("MLX_SDPA_VJP_BQ", "MLX_SDPA_VJP_BK", "MLX_SDPA_VJP_BLOCK", "MLX_SDPA_VJP_FALLBACK"):
        monkeypatch.delenv(name, raising=False)
    mx.random.seed(335)


@same_graph
@pytest.mark.parametrize("dtype", sorted(bench.DTYPES))
def test_the_baseline_is_the_graph_mlx_builds(dtype):
    assert bench.drift(dtype) == []


def test_a_baseline_with_equal_values_and_another_graph_is_drift(monkeypatch):
    exact = bench.unfused
    monkeypatch.setattr(bench, "unfused", lambda q, k, v, **kw: exact(q, k, v + 0, **kw))
    assert bench.drift("float32") == list(bench.MODES)


@same_graph
def test_a_baseline_with_the_same_graph_and_another_window_is_drift(monkeypatch):
    exact = bench.unfused
    monkeypatch.setattr(bench, "unfused", lambda q, k, v, *, window, **kw: exact(
        q, k, v, window=window + (window > 0), **kw))
    assert bench.drift("float32") == ["causal_window", "window"]


def test_drift_stops_the_run(monkeypatch, capsys):
    monkeypatch.setattr(bench, "drift", lambda dtype: ["window"])
    assert bench.main(SMALL) == 3
    assert "for window" in capsys.readouterr().out


def test_small_tiles_stop_the_run(monkeypatch, capsys):
    monkeypatch.setenv("MLX_SDPA_VJP_BQ", "32")
    assert bench.main(SMALL) == 2
    assert "MLX_SDPA_VJP_BQ" in capsys.readouterr().out


def test_no_gpu_stops_the_run(monkeypatch, capsys):
    monkeypatch.setattr(mx.metal, "is_available", lambda: False)
    assert bench.main(SMALL[1:]) == 2
    assert "no Metal GPU" in capsys.readouterr().out


@same_graph
def test_a_refused_call_is_a_row_and_an_error(monkeypatch, tmp_path):
    # On the CPU force_fused raises, as it does on an MLX that still has the refusal.
    monkeypatch.setattr(mx.metal, "is_available", lambda: True)
    monkeypatch.setattr(mx.metal, "is_nax_available", lambda: True)
    with mx.stream(mx.cpu):
        assert bench.main([*SMALL[1:], "--modes", "window", "--json", str(tmp_path / "r.json")]) == 1
    (row,) = json.loads((tmp_path / "r.json").read_text())["rows"]
    assert "force_fused" in row["refused"] and "speedup" not in row


@same_graph
def test_the_receipt_has_every_time(tmp_path):
    path = tmp_path / "out" / "r.json"
    assert bench.main([*SMALL, "--json", str(path)]) == 0
    receipt = json.loads(path.read_text())
    assert receipt["fused"] is False and [r["mode"] for r in receipt["rows"]] == list(bench.MODES)
    for row in receipt["rows"]:
        assert all(len(row[arm]["ms"]) == 5 and row[arm]["peak_gb"] > 0 for arm in ("fused", "unfused"))
        assert row["speedup"] > 0


def test_the_arms_take_turns():
    order = []

    def arm(name):
        def call(q, k, v):
            order.append(name)
            return q + k + v
        return call

    bench.measure({"a": arm("a"), "b": arm("b")}, bench.tensors(1, 4, 4, "float32"), reps=3)
    assert order[-6:] == ["a", "b"] * 3


@pytest.mark.parametrize("fused, unfused, said", [
    ([1.0, 1.1, 1.0, 1.1, 1.0], [2.0, 2.1, 2.0, 2.1, 2.0], "x"),
    ([2.0, 2.1, 2.0, 2.1, 2.0], [1.0, 1.1, 1.0, 1.1, 1.0], "fused is slower"),
    ([1.0, 1.3, 1.1, 1.2, 1.2], [1.0, 1.2, 1.1, 1.1, 1.1], "too close to call"),  # a higher median, within the noise
    ([1.0, 1.1, 1.0, 1.1, 9.0], [2.0, 2.1, 2.0, 2.1, 2.0], "x"),                  # one slow run does not decide
])
def test_a_verdict_needs_more_than_the_noise(fused, unfused, said):
    row = {"mode": "bool", "dim": 256, "length": 8192, "speedup": 1.0}
    assert bench.show({**row, "fused": {"ms": fused, "peak_gb": 1}, "unfused": {"ms": unfused, "peak_gb": 7}}).endswith(said)


def test_too_few_repetitions_are_refused():
    with pytest.raises(SystemExit):
        bench.main([*SMALL[:-1], "4"])
