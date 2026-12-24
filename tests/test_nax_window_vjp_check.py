"""The hardware check for windowed attention on NAX GPUs (WB #335), tested on MLX's unfused path.

No kernel runs here. What is tested is that the script passes a correct attention, and that it reports
a mask that is one key off at a window edge.
"""
from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

import pytest

mx = pytest.importorskip("mlx.core")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import nax_window_vjp_check as nax  # noqa: E402
import steel_attention_nax_harness as h  # noqa: E402

CASE = h.Case(33, 65, 64, 32, False, 17)


@pytest.fixture(autouse=True)
def _seed():
    mx.random.seed(335)


@pytest.mark.parametrize("dtype", sorted(nax.DTYPES))
@pytest.mark.parametrize("mask", nax.MASKS)
def test_a_correct_attention_passes(dtype, mask):
    assert nax.check(CASE, 64, dtype, mask, fused=False) == []


@pytest.mark.parametrize("case", [
    replace(CASE, do_causal=True), replace(CASE, window_size=1), replace(CASE, window_size=1, do_causal=True),
    h.Case(130, 200, 32, 32, False, 131), h.Case(9, 9, 64, 32, False, 201)])
def test_a_correct_attention_passes_at_other_shapes(case):
    assert nax.check(case, 64, "bfloat16", "none", fused=False) == []


@pytest.mark.parametrize("dtype", sorted(nax.DTYPES))
@pytest.mark.parametrize("wrong, verb", [(1, "sees"), (-1, "misses")])
def test_one_key_too_many_or_too_few_is_reported_in_both_directions(dtype, wrong, verb):
    told = replace(CASE, window_size=CASE.window_size + wrong)
    problems = nax.check(CASE, 64, dtype, "none", fused=False, told=told)
    for name in ("output", "dv"):
        assert any(p.startswith(f"probe {name}: query") and verb in p for p in problems), (name, problems)


def test_the_probe_sees_an_edge_that_bfloat16_tolerance_hides():
    """Why the probe is there: here one row sees one key too many, as with a wrong block edge, and the
    relative error of the whole output and of every gradient stays under 5e-2."""
    case, told = h.Case(130, 132, 64, 32, True, 131), h.Case(130, 132, 64, 32, True, 132)
    want, got = (h.reference_visible(c.qL, c.kL, do_causal=True, window_size=c.window_size) for c in (case, told))
    assert sum((a ^ b).bit_count() for a, b in zip(want, got)) == 1
    problems = nax.check(case, 64, "bfloat16", "none", fused=False, told=told)
    assert problems == ["probe output: query 129 sees key 0", "probe dv: query 129 sees key 0"]


def test_a_weight_that_is_off_or_not_a_number_is_reported():
    visible = mx.array([[True, True, False]])
    assert nax._misses(mx.array([[0.5, 0.5, 0.0]]), visible, 1e-3) is None
    assert "off by" in nax._misses(mx.array([[0.6, 0.6, 0.0]]), visible, 1e-3)  # a wrong logsumexp
    assert "off by" in nax._misses(mx.array([[float("nan"), 0.5, 0.0]]), visible, 1e-3)


def test_the_plan_takes_every_covering_shape_to_every_head_dim_it_reaches():
    todo = nax.plan()
    assert {c for c, *_ in todo} == set(h.minimal_cover(h.edge_cases("nax")))
    assert {(c.bq, dim) for c, dim, *_ in todo} == {(64, 64), (64, 96), (64, 128), (64, 256), (32, 512)}
    assert {dtype for *_, dtype, _ in todo} == set(nax.DTYPES)
    assert all(mask == "none" for c, _, _, mask in todo if c.do_causal)
    with pytest.raises(ValueError, match="not both"):
        nax.check(replace(CASE, do_causal=True), 64, "float16", "bool", fused=False)


def test_without_neural_accelerators_it_stops_unless_asked_for_the_fallback(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(mx.metal, "is_available", lambda: False)
    assert nax.main([]) == 2
    assert "no Neural Accelerators" in capsys.readouterr().out
    receipt = tmp_path / "out" / "r.json"
    assert nax.main(["--fallback", "--limit", "2", "--json", str(receipt)]) == 0
    assert "says nothing about the kernels" in capsys.readouterr().out
    saved = json.loads(receipt.read_text())
    assert saved["checks"] == 2 and saved["failed"] == [] and saved["fused"] is False


@pytest.mark.parametrize("limit", ["0", "-1"])
def test_a_limit_that_leaves_checks_out_without_saying_so_is_refused(limit, tmp_path, capsys):
    receipt = tmp_path / "r.json"
    with pytest.raises(SystemExit) as stopped:
        nax.main(["--fallback", "--limit", limit, "--json", str(receipt)])
    assert stopped.value.code == 2 and "--limit must be at least 1" in capsys.readouterr().err
    assert not receipt.exists()
