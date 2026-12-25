"""Tests for scripts/moe_soup.py (dual-branch WSD model soup + held-out BPB gate)."""
import math
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
import moe_soup as ms


def _sd(value, dtype=torch.float32):
    return {
        "layers.0.w": torch.full((3, 2), float(value), dtype=dtype),
        "layers.0.b": torch.full((2,), float(value) + 1.0, dtype=dtype),
        "step": torch.tensor(7),
    }


def test_soup_is_the_080_020_interpolation_by_default():
    out = ms.soup_state_dicts(_sd(0.0), _sd(10.0))
    assert ms.DEFAULT_W_HQ == 0.80
    assert torch.allclose(out["layers.0.w"], torch.full((3, 2), 2.0))
    assert torch.allclose(out["layers.0.b"], torch.full((2,), 0.8 * 1.0 + 0.2 * 11.0))
    assert out["step"].item() == 7


def test_soup_endpoints_return_each_branch():
    hq, broad = _sd(1.5), _sd(-3.25)
    assert torch.equal(ms.soup_state_dicts(hq, broad, w_hq=1.0)["layers.0.w"], hq["layers.0.w"])
    assert torch.equal(ms.soup_state_dicts(hq, broad, w_hq=0.0)["layers.0.w"], broad["layers.0.w"])


def test_soup_bf16_is_computed_in_float32_then_cast_once():
    a = torch.tensor([1.0078125, -3.140625, 0.001953125], dtype=torch.bfloat16)
    b = torch.tensor([2.5, 7.75, -0.0087890625], dtype=torch.bfloat16)
    out = ms.soup_state_dicts({"w": a}, {"w": b}, w_hq=0.8)["w"]
    expect = (a.float() * 0.8 + b.float() * (1 - 0.8)).to(torch.bfloat16)
    assert out.dtype == torch.bfloat16
    assert torch.equal(out, expect)


def test_soup_does_not_alias_or_mutate_inputs():
    hq, broad = _sd(1.0), _sd(2.0)
    out = ms.soup_state_dicts(hq, broad, w_hq=1.0)
    out["layers.0.w"].add_(100.0)
    assert torch.equal(hq["layers.0.w"], torch.full((3, 2), 1.0))
    assert torch.equal(broad["layers.0.w"], torch.full((3, 2), 2.0))


def test_soup_result_keeps_key_order_of_the_hq_branch():
    hq = _sd(0.0)
    broad = dict(reversed(list(_sd(1.0).items())))
    assert list(ms.soup_state_dicts(hq, broad)) == list(hq)


@pytest.mark.parametrize("bad", [-0.01, 1.01, float("nan"), float("inf")])
def test_soup_rejects_out_of_range_weight(bad):
    with pytest.raises(ValueError, match="w_hq"):
        ms.soup_state_dicts(_sd(0.0), _sd(1.0), w_hq=bad)


def test_soup_rejects_mismatched_keys_shapes_and_dtypes():
    hq = _sd(0.0)
    with pytest.raises(ValueError, match="keys differ"):
        ms.soup_state_dicts(hq, {k: v for k, v in hq.items() if k != "step"})
    wrong_shape = _sd(1.0)
    wrong_shape["layers.0.w"] = torch.zeros(2, 3)
    with pytest.raises(ValueError, match="shape"):
        ms.soup_state_dicts(hq, wrong_shape)
    with pytest.raises(ValueError, match="dtype"):
        ms.soup_state_dicts(hq, _sd(1.0, dtype=torch.bfloat16))


def test_soup_refuses_to_average_non_float_tensors_that_differ():
    other = _sd(1.0)
    other["step"] = torch.tensor(8)
    with pytest.raises(ValueError, match="non-float"):
        ms.soup_state_dicts(_sd(0.0), other)


def test_soup_refuses_non_finite_branch_weights():
    bad = _sd(1.0)
    bad["layers.0.w"][0, 0] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        ms.soup_state_dicts(_sd(0.0), bad)


def test_bits_per_byte_matches_the_definition():
    assert ms.bits_per_byte(math.log(2) * 100, 100) == pytest.approx(1.0)
    assert ms.bits_per_byte(math.log(2) * 50, 100) == pytest.approx(0.5)
    with pytest.raises(ValueError):
        ms.bits_per_byte(1.0, 0)
    with pytest.raises(ValueError):
        ms.bits_per_byte(float("nan"), 10)


DOMAINS = ["science", "code", "encyclopedia", "news", "fiction"]


def _bpb(base, **over):
    return {d: over.get(d, base) for d in DOMAINS}


def test_gate_passes_only_when_strictly_better_on_every_domain_against_every_reference():
    rep = ms.beats_all(_bpb(0.70), {"hq": _bpb(0.75), "broad": _bpb(0.80)})
    assert rep["ok"] is True and rep["failing"] == []
    assert rep["margins"]["hq"]["code"] == pytest.approx(0.05)


def test_gate_fails_on_a_tie_even_in_one_domain():
    rep = ms.beats_all(_bpb(0.70), {"hq": _bpb(0.75, news=0.70), "broad": _bpb(0.80)})
    assert rep["ok"] is False
    assert rep["failing"] == [("hq", "news")]


def test_gate_fails_when_worse_than_the_second_reference():
    rep = ms.beats_all(_bpb(0.70), {"hq": _bpb(0.75), "broad": _bpb(0.80, fiction=0.60)})
    assert rep["ok"] is False
    assert ("broad", "fiction") in rep["failing"]


def test_gate_min_margin_makes_the_bar_higher():
    cand, refs = _bpb(0.70), {"hq": _bpb(0.7005)}
    assert ms.beats_all(cand, refs)["ok"] is True
    assert ms.beats_all(cand, refs, min_margin=0.001)["ok"] is False


@pytest.mark.parametrize("where", ["candidate", "reference"])
def test_gate_fails_closed_on_nan_and_inf(where):
    # max(0.0, nan) == 0.0 in Python; a NaN BPB must never read as a pass.
    for bad in (float("nan"), float("inf"), float("-inf")):
        cand = _bpb(0.70, science=bad) if where == "candidate" else _bpb(0.70)
        refs = {"hq": _bpb(0.75, science=bad) if where == "reference" else _bpb(0.75)}
        rep = ms.beats_all(cand, refs)
        assert rep["ok"] is False
        assert rep["nonfinite"], rep


def test_gate_rejects_domain_mismatch_and_empty_inputs():
    with pytest.raises(ValueError, match="domain"):
        ms.beats_all(_bpb(0.7), {"hq": {"science": 0.8}})
    with pytest.raises(ValueError, match="empty"):
        ms.beats_all({}, {"hq": {}})
    with pytest.raises(ValueError, match="reference"):
        ms.beats_all(_bpb(0.7), {})


def test_soup_and_gate_runs_the_three_evals_and_reports_the_verdict():
    targets = {"science": 0.2, "code": 0.2, "news": 0.2}

    def eval_fn(sd):  # held-out BPB per domain: a bowl around each domain's best weight
        w = float(sd["w"])
        return {d: 1.0 + (w - t) ** 2 for d, t in targets.items()}

    hq, broad = {"w": torch.tensor(0.0)}, {"w": torch.tensor(1.0)}
    res = ms.soup_and_gate(hq, broad, eval_fn)
    assert res.ok is True
    assert float(res.state_dict["w"]) == pytest.approx(0.2)
    assert set(res.bpb) == {"hq", "broad", "soup"}

    targets["code"] = 0.0  # HQ alone is now best on code: the soup must be refused
    res = ms.soup_and_gate(hq, broad, eval_fn)
    assert res.ok is False
    assert ("hq", "code") in res.report["failing"]


def test_check_weight_refuses_whole_numbers_past_the_float_range():
    # a JSON config can carry a whole number past the float range;
    # math.isfinite raises OverflowError on it, which must land in the
    # same named refusal as any other out-of-range weight
    with pytest.raises(ValueError, match=r"finite number in \[0, 1\]"):
        ms._check_weight(10 ** 400)
    assert ms._check_weight(0.8) == 0.8


def test_beats_all_reports_a_whole_number_past_the_float_range():
    # the docstring promises non-finite pairs are listed; a 10**400 BPB
    # must land in nonfinite/failing, not overflow float() with a traceback
    rep = ms.beats_all(_bpb(0.70, code=10 ** 400),
                       {"hq": _bpb(0.75), "broad": _bpb(0.80)})
    assert rep["ok"] is False
    assert ("candidate", "code") in rep["nonfinite"]
    assert ("hq", "code") in rep["failing"]
    rep2 = ms.beats_all(_bpb(0.70),
                        {"hq": _bpb(0.75, news=10 ** 400), "broad": _bpb(0.80)})
    assert rep2["ok"] is False
    assert ("hq", "news") in rep2["nonfinite"]
    assert ("hq", "news") in rep2["failing"]
