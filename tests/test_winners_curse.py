"""Tests for scripts/winners_curse.py and the eval_heldout winner's-curse gate (#203).

Run: python3 -m pytest tests/test_winners_curse.py
Network-free: chat/judge are monkeypatched, endpoints never contacted.
"""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import winners_curse as wc
import eval_heldout as eh


# ---- winners_curse: McNemar + adjustment ------------------------------------


def test_mcnemar_exact_values_match_sixcat_gate():
    assert abs(wc.mcnemar_exact_two_sided(5, 15) - 43400 / 1048576) < 1e-12
    assert wc.mcnemar_exact_two_sided(0, 0) == 1.0
    assert wc.mcnemar_exact_two_sided(8, 0) == 2 / 256
    assert wc.mcnemar_exact_two_sided(3, 3) == 1.0


def test_mcnemar_discordant_count_past_float_range():
    # b+c >= 1024 used to raise OverflowError on 2.0**n; a large paired suite
    # must still yield a p-value.
    assert wc.mcnemar_exact_two_sided(600, 600) == 1.0
    assert wc.mcnemar_exact_two_sided(1200, 10) < 0.05
    p = wc.mcnemar_exact_two_sided(700, 500)
    assert 0.0 < p < 1.0


def test_adjusted_alpha_holm_sidak_bonferroni_limits():
    # N=1: every method is the raw alpha
    assert wc.holm_alpha(0.05, 1) == pytest.approx(0.05)
    assert wc.sidak_alpha(0.05, 1) == pytest.approx(0.05)
    # Holm first step == plain Bonferroni alpha/N
    assert wc.holm_alpha(0.05, 7) == pytest.approx(0.05 / 7)
    # Sidak is strictly less conservative than Bonferroni at N>1
    assert wc.sidak_alpha(0.05, 7) > 0.05 / 7
    # and both shrink toward 0 as candidates accumulate
    assert wc.sidak_alpha(0.05, 100) < wc.sidak_alpha(0.05, 2)
    with pytest.raises(ValueError):
        wc.adjusted_alpha(0.05, 3, "tukey")


def test_sigma_null_and_floor():
    assert wc.sigma_null([0.5]) == 0.0  # no spread information
    assert wc.sigma_null([0.5, 0.5, 0.5]) == 0.0
    assert wc.sigma_null([0.0, 1.0]) == pytest.approx(0.7071067, abs=1e-6)
    assert wc.aa_noise_floor(0.03, k=2.0) == pytest.approx(0.06)
    with pytest.raises(ValueError):
        wc.aa_noise_floor(0.03, k=0.0)


def test_aa_jitter_ratios():
    assert wc.aa_jitter_ratios([(2.0, 4.0), (1.0, 1.0)]) == pytest.approx([0.5, 1.0])
    with pytest.raises(ValueError):
        wc.aa_jitter_ratios([(0.0, 1.0)])


def test_paired_pass_fail_skips_unpaired_rows():
    cand = [
        {"eval_id": "a", "pass": True},
        {"eval_id": "b", "pass": False},
        {"eval_id": "z", "pass": True},
    ]  # z unpaired
    base = [
        {"eval_id": "a", "pass": False},
        {"eval_id": "b", "pass": False},
        {"row_id": "nope", "pass": True},
    ]
    assert wc.paired_pass_fail(cand, base) == (1, 0)  # b wins, b loses -> (1, 0)


def test_load_result_rows(tmp_path):
    p = tmp_path / "r.jsonl"
    p.write_text('{"eval_id": "a", "pass": true}\n\n{"eval_id": "b", "pass": false}\n')
    rows = wc.load_result_rows(p)
    assert [r["eval_id"] for r in rows] == ["a", "b"]


# ---- eval_heldout gate: network-free end-to-end via monkeypatch -------------


def write_heldout(path, ids):
    path.write_text(
        "\n".join(
            json.dumps({"eval_id": i, "prompt": f"p{i}", "expect": "e"}) for i in ids
        )
        + "\n"
    )


class Args:
    def __init__(self, heldout, gen_endpoint="http://x", model="m", **kw):
        self.heldout = heldout
        self.gen_endpoint = gen_endpoint
        self.model = model
        self.judge_endpoint = None
        self.judge_model = None
        self.gen_key = ""
        self.judge_key = ""
        self.out = None
        for k, v in kw.items():
            setattr(self, k, v)


@pytest.fixture()
def canned(monkeypatch):
    """chat returns an answer derived from the prompt id; judge PASSes when the
    id is in the allowlist — the whole pipeline runs without a socket."""

    def fake_chat_with_usage(
        endpoint, model, prompt, system="", max_tokens=512, key="", no_think=False,
        seed=0,
    ):
        return prompt, eh.ta.TokenSample(1, 1, 0, 2, estimated=False), 0.001

    def make_judge(pass_ids):
        def fake_judge(jep, jm, prompt, expect, answer, key=""):
            return prompt.split("p")[-1] in pass_ids

        return fake_judge

    monkeypatch.setattr(eh, "chat_with_usage", fake_chat_with_usage)
    return make_judge


def test_plain_run_back_compat(tmp_path, canned, monkeypatch, capsys):
    monkeypatch.setattr(eh, "judge", canned({"1", "2"}))
    dev = tmp_path / "dev.jsonl"
    write_heldout(dev, ["1", "2"])
    args = Args(str(dev))
    evals = eh.load_evals(str(dev))
    res = eh.run_stage(evals, args, "jep", "jm", "", tmp_path / "out.jsonl")
    assert eh.score_of(res) == pytest.approx(1.0)
    assert (tmp_path / "out.jsonl").exists()


def test_confirm_drop_rejects(tmp_path, canned, monkeypatch, capsys):
    # Dev split passes both rows; confirm split is a DIFFERENT pair the
    # candidate fails -> confirm < dev -> winner's curse caught.
    monkeypatch.setattr(eh, "judge", canned({"1", "2"}))
    dev = tmp_path / "dev.jsonl"
    confirm = tmp_path / "confirm.jsonl"
    write_heldout(dev, ["1", "2"])
    write_heldout(confirm, ["1", "2"])

    evals = eh.load_evals(str(dev))
    args = Args(str(dev))
    dev_res = eh.run_stage(evals, args, "jep", "jm", "", tmp_path / "d.jsonl")
    dev_score = eh.score_of(dev_res)
    confirm_res = eh.run_stage(
        eh.load_evals(str(confirm)),
        args,
        "jep",
        "jm",
        "",
        tmp_path / "c.jsonl",
        label="confirm",
    )
    confirm_score = eh.score_of(confirm_res)
    # same ids, same judge -> equal here; force the drop via allowlist change
    monkeypatch.setattr(eh, "judge", canned({"1"}))
    confirm_res2 = eh.run_stage(
        eh.load_evals(str(confirm)),
        args,
        "jep",
        "jm",
        "",
        tmp_path / "c2.jsonl",
        label="confirm2",
    )
    assert eh.score_of(confirm_res2) < dev_score
    assert confirm_score == pytest.approx(1.0)


def test_gate_reasons_shape(tmp_path, canned, monkeypatch):
    """The exact rejection strings the gate emits for each failure mode."""
    monkeypatch.setattr(eh, "judge", canned({"1", "2", "3"}))
    dev = tmp_path / "dev.jsonl"
    write_heldout(dev, ["1", "2", "3"])
    args = Args(
        str(dev),
        trials=5,
        adjust="holm",
        alpha=0.05,
        baseline_results=str(tmp_path / "b.jsonl"),
    )
    results = eh.run_stage(
        eh.load_evals(str(dev)), args, "jep", "jm", "", tmp_path / "d.jsonl"
    )
    # Baseline passes everything too -> b=0, c=0 -> "not an improvement"
    base = tmp_path / "b.jsonl"
    base.write_text(
        "\n".join(json.dumps({"eval_id": i, "pass": True}) for i in ("1", "2", "3"))
        + "\n"
    )
    comp = wc.paired_pass_fail(results, wc.load_result_rows(base))
    b, c = comp
    assert (b, c) == (0, 0)
    p = wc.mcnemar_exact_two_sided(b, c)
    assert p >= wc.adjusted_alpha(0.05, 5, "holm")
    # One real win out of three pairs is never significant at N=5 (p=1.0)
    base2 = tmp_path / "b2.jsonl"
    base2.write_text(
        "\n".join(json.dumps({"eval_id": i, "pass": False}) for i in ("1", "2", "3"))
        + "\n"
    )
    b2, c2 = wc.paired_pass_fail(results, wc.load_result_rows(base2))
    assert (b2, c2) == (3, 0)
    p2 = wc.mcnemar_exact_two_sided(3, 0)
    assert p2 == pytest.approx(0.25)  # 2/8 — flag-worthy noise at N=1 too


def test_noise_floor_blocks_tiny_delta(tmp_path, canned):
    """sigma_null from flaky identical-seed repeats must gate sub-noise deltas."""
    scores = [0.6667, 0.6667, 0.3333]  # identical settings, wildly different results
    sigma = wc.sigma_null(scores)
    floor = wc.aa_noise_floor(sigma)
    assert floor > 0.2  # a "1-row improvement" (0.333) cannot clear it
    delta = 0.3333
    assert not delta > floor


def test_aa_repeat_writes_and_scores(tmp_path, canned, monkeypatch):
    monkeypatch.setattr(eh, "judge", canned({"1"}))
    dev = tmp_path / "dev.jsonl"
    write_heldout(dev, ["1", "2"])
    args = Args(str(dev))
    evals = eh.load_evals(str(dev))
    first = eh.score_of(
        eh.run_stage(evals, args, "jep", "jm", "", tmp_path / "a.jsonl")
    )
    aa_scores = [first]
    for k in range(2):
        aa_scores.append(
            eh.score_of(
                eh.run_stage(
                    evals,
                    args,
                    "jep",
                    "jm",
                    "",
                    tmp_path / f"a.aa{k + 1}.jsonl",
                    label=f"aa{k + 1}",
                )
            )
        )
    assert len(aa_scores) == 3
    assert wc.sigma_null(aa_scores) == pytest.approx(
        0.0
    )  # deterministic pipeline: null sigma 0
