"""Tests for scripts/rl_release_gate.py (Joshua #15497).

The gate must fire automatically whenever raw GRPO RL dips below
Stage-1 SFT on OptBench-v4 or Python BPB, and the 0.80/0.20 soup must be
fully evaluated in the same session. These tests pin the trigger with
fake state dicts (no GPU), the fixed soup ratio, and the
same-session ordering: SFT evaluated, then RL, then the soup, all
before any save or teardown.
"""
import json
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
import rl_release_gate as rg


def _sd(value, dtype=torch.float32):
    return {
        "layers.0.w": torch.full((3, 2), float(value), dtype=dtype),
        "layers.0.b": torch.full((2,), float(value) + 1.0, dtype=dtype),
        "step": torch.tensor(7),
    }


def _eval_by_value(metrics_by_value, calls):
    """eval_fn keyed on the first tensor's value; records call order."""

    def eval_fn(sd):
        key = float(sd["layers.0.w"].mean())
        calls.append(key)
        return dict(metrics_by_value[key])

    return eval_fn


def test_no_regression_when_rl_beats_sft_on_both_metrics():
    decision = rg.decide_regression(
        {"optbench_v4": 40.0, "python_bpb": 1.30},
        {"optbench_v4": 42.0, "python_bpb": 1.20})
    assert not decision.regressed
    assert decision.failing_metrics == ()


def test_tie_is_not_a_regression():
    decision = rg.decide_regression(
        {"optbench_v4": 40.0, "python_bpb": 1.30},
        {"optbench_v4": 40.0, "python_bpb": 1.30})
    assert not decision.regressed


def test_regression_on_optbench_only_triggers():
    decision = rg.decide_regression(
        {"optbench_v4": 40.0, "python_bpb": 1.30},
        {"optbench_v4": 39.0, "python_bpb": 1.20})
    assert decision.regressed
    assert decision.failing_metrics == (("optbench_v4", 40.0, 39.0),)


def test_regression_on_python_bpb_only_triggers():
    decision = rg.decide_regression(
        {"optbench_v4": 40.0, "python_bpb": 1.30},
        {"optbench_v4": 41.0, "python_bpb": 1.31})
    assert decision.regressed
    assert decision.failing_metrics == (("python_bpb", 1.30, 1.31),)


def test_regression_on_both_metrics_reports_both():
    decision = rg.decide_regression(
        {"optbench_v4": 40.0, "python_bpb": 1.30},
        {"optbench_v4": 30.0, "python_bpb": 1.40})
    assert decision.regressed
    assert {f[0] for f in decision.failing_metrics} == {"optbench_v4", "python_bpb"}


def test_missing_or_nonfinite_metric_fails_closed():
    with pytest.raises(ValueError, match="missing required metric"):
        rg.decide_regression({"optbench_v4": 40.0},
                             {"optbench_v4": 41.0, "python_bpb": 1.2})
    with pytest.raises(ValueError, match="not a finite number"):
        rg.decide_regression({"optbench_v4": 40.0, "python_bpb": float("nan")},
                             {"optbench_v4": 41.0, "python_bpb": 1.2})


def test_rl_winning_skips_soup_entirely():
    calls = []
    eval_fn = _eval_by_value({
        0.0: {"optbench_v4": 40.0, "python_bpb": 1.30},
        10.0: {"optbench_v4": 42.0, "python_bpb": 1.20},
    }, calls)
    result = rg.auto_soup_on_regression(_sd(0.0), _sd(10.0), eval_fn)
    assert result.chosen == "rl"
    assert not result.regressed
    assert result.soup_state_dict is None
    assert calls == [0.0, 10.0]  # SFT then RL, no soup eval
    assert set(result.evaluations) == {"sft", "rl"}


def test_regression_builds_080_020_soup_and_evaluates_same_session():
    calls = []
    eval_fn = _eval_by_value({
        0.0: {"optbench_v4": 40.0, "python_bpb": 1.30},
        10.0: {"optbench_v4": 38.0, "python_bpb": 1.35},
        2.0: {"optbench_v4": 41.0, "python_bpb": 1.25},
    }, calls)
    result = rg.auto_soup_on_regression(_sd(0.0), _sd(10.0), eval_fn)
    assert result.chosen == "soup"
    assert result.regressed
    assert result.soup_state_dict is not None
    # 0.80*SFT + 0.20*RL: 0.8*0 + 0.2*10 = 2.0 on w, 0.8*1 + 0.2*11 = 3.0 on b
    assert torch.allclose(result.soup_state_dict["layers.0.w"], torch.full((3, 2), 2.0))
    assert torch.allclose(result.soup_state_dict["layers.0.b"], torch.full((2,), 3.0))
    # Same session, same order: SFT, RL, soup — before any save/teardown.
    assert calls == [0.0, 10.0, 2.0]
    assert result.evaluations["soup"] == {"optbench_v4": 41.0, "python_bpb": 1.25}


def test_default_ratio_is_fixed_080():
    assert rg.DEFAULT_W_SFT == 0.80
    calls = []
    eval_fn = _eval_by_value({
        0.0: {"optbench_v4": 40.0, "python_bpb": 1.30},
        10.0: {"optbench_v4": 39.0, "python_bpb": 1.31},
        2.0: {"optbench_v4": 40.0, "python_bpb": 1.30},
    }, calls)
    result = rg.auto_soup_on_regression(_sd(0.0), _sd(10.0), eval_fn)
    assert result.chosen == "soup"
    assert torch.allclose(result.soup_state_dict["layers.0.w"], torch.full((3, 2), 2.0))


def test_soup_key_mismatch_raises_instead_of_partial_soup():
    # Regression first (SFT wins on both), so the soup is actually built
    # and soup_state_dicts' same-keys check fires before any result.
    def eval_fn(sd):
        return {"optbench_v4": 40.0, "python_bpb": 1.3} if "other" not in sd \
            else {"optbench_v4": 39.0, "python_bpb": 1.3}
    with pytest.raises(ValueError, match="keys differ"):
        rg.auto_soup_on_regression(_sd(0.0), {"other": torch.zeros(1)}, eval_fn)


def test_run_release_gate_persists_soup_and_receipt(tmp_path):
    sft_path = tmp_path / "sft.pt"
    rl_path = tmp_path / "rl.pt"
    torch.save(_sd(0.0), sft_path)
    torch.save(_sd(10.0), rl_path)
    calls = []

    def eval_fn(sd):
        key = float(sd["layers.0.w"].mean())
        calls.append(key)
        return {0.0: {"optbench_v4": 40.0, "python_bpb": 1.30},
                10.0: {"optbench_v4": 39.0, "python_bpb": 1.31},
                2.0: {"optbench_v4": 40.5, "python_bpb": 1.28}}[key]

    soup_out = tmp_path / "soup.pt"
    receipt_out = tmp_path / "gate.json"
    result = rg.run_release_gate(sft_path, rl_path, eval_fn,
                                 soup_out=soup_out, receipt_out=receipt_out)
    assert result.chosen == "soup"
    assert calls == [0.0, 10.0, 2.0]
    saved = torch.load(soup_out, map_location="cpu", weights_only=True)
    assert torch.allclose(saved["layers.0.w"], torch.full((3, 2), 2.0))
    receipt = json.loads(receipt_out.read_text())
    assert receipt["chosen"] == "soup"
    assert receipt["regressed"] is True
    assert receipt["w_sft"] == 0.80
    assert receipt["evaluations"]["soup"]["optbench_v4"] == 40.5


def test_run_release_gate_no_regression_saves_no_soup(tmp_path):
    sft_path = tmp_path / "sft.pt"
    rl_path = tmp_path / "rl.pt"
    torch.save(_sd(0.0), sft_path)
    torch.save(_sd(10.0), rl_path)

    def eval_fn(sd):
        key = float(sd["layers.0.w"].mean())
        return {0.0: {"optbench_v4": 40.0, "python_bpb": 1.30},
                10.0: {"optbench_v4": 42.0, "python_bpb": 1.20}}[key]

    soup_out = tmp_path / "soup.pt"
    result = rg.run_release_gate(sft_path, rl_path, eval_fn, soup_out=soup_out)
    assert result.chosen == "rl"
    assert not soup_out.exists()


def test_cli_reports_trigger_without_evaluating(tmp_path, capsys):
    rc = rg.main(["--optbench-v4-sft", "40", "--optbench-v4-rl", "39",
                  "--python-bpb-sft", "1.30", "--python-bpb-rl", "1.20"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["regressed"] is True
    assert out["would_soup"] is True
    assert out["failing_metrics"] == [["optbench_v4", 40.0, 39.0]]


SFT = {"optbench_v4": 40.0, "python_bpb": 1.30, "optbench_v4_no_cot": 20.0}


def test_gain_that_needs_visible_reasoning_is_a_regression():
    rl = {"optbench_v4": 45.0, "python_bpb": 1.20, "optbench_v4_no_cot": 12.0}
    decision = rg.decide_regression(SFT, rl)
    assert decision.failing_metrics == (("optbench_v4_no_cot", 20.0, 12.0),)
    assert not rg.decide_regression(SFT, {**rl, "optbench_v4_no_cot": 20.0}).regressed


def test_no_cot_metric_cannot_be_reported_for_one_side_only():
    rl = {"optbench_v4": 45.0, "python_bpb": 1.20}
    for pair in ((SFT, rl), (rl, SFT)):
        with pytest.raises(ValueError, match="missing required metric 'optbench_v4_no_cot'"):
            rg.decide_regression(*pair)


def test_require_no_cot_refuses_to_judge_without_it():
    plain = {"optbench_v4": 40.0, "python_bpb": 1.30}
    assert not rg.decide_regression(plain, plain).regressed
    with pytest.raises(ValueError, match="optbench_v4_no_cot"):
        rg.decide_regression(plain, plain, require_no_cot=True)


def test_no_cot_regression_builds_the_soup():
    calls = []
    eval_fn = _eval_by_value({
        0.0: SFT,
        10.0: {"optbench_v4": 45.0, "python_bpb": 1.20, "optbench_v4_no_cot": 12.0},
        2.0: {"optbench_v4": 42.0, "python_bpb": 1.25, "optbench_v4_no_cot": 21.0},
    }, calls)
    result = rg.auto_soup_on_regression(_sd(0.0), _sd(10.0), eval_fn, require_no_cot=True)
    assert result.chosen == "soup"
    assert calls == [0.0, 10.0, 2.0]


def test_cli_no_cot_flags(capsys):
    base = ["--optbench-v4-sft", "40", "--optbench-v4-rl", "45",
            "--python-bpb-sft", "1.30", "--python-bpb-rl", "1.20"]
    assert rg.main([*base, "--optbench-v4-no-cot-sft", "20", "--optbench-v4-no-cot-rl", "12"]) == 0
    assert json.loads(capsys.readouterr().out)["regressed"] is True
    with pytest.raises(ValueError, match="optbench_v4_no_cot"):
        rg.main([*base, "--require-no-cot"])
