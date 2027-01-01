from decimal import Decimal
import json
import re
from datetime import UTC, date, datetime
from unittest.mock import Mock

import pytest

from selfforge import fireworks_free, rsi

TEACHER = "accounts/fireworks/models/inkling-2-small"
ROUTE = ["route", "--base-model", TEACHER]


@pytest.fixture
def clock(monkeypatch):
    clock = Mock()
    clock.now.return_value = datetime(2027, 1, 6, 23, 59, 59, tzinfo=UTC)
    monkeypatch.setattr(fireworks_free, "datetime", clock)
    return clock


def test_route_at_utc_cutoff(clock, capsys, monkeypatch):
    assert rsi.main(ROUTE) == 0
    assert json.loads(capsys.readouterr().out) == {
        "backends": ["fireworks-free", "colab-g4", "local"]
    }
    clock.now.assert_called_with(UTC)
    clock.now.return_value = datetime(2027, 1, 7, tzinfo=UTC)
    monkeypatch.setenv("FIREWORKS_TRAINING_TIER", "paid")
    assert rsi.main(ROUTE) == 0
    assert json.loads(capsys.readouterr().out) == {"backends": ["colab-g4", "local"]}
    assert rsi.main([*ROUTE, "--paid-budget-usd", "0.50"]) == 0
    assert json.loads(capsys.readouterr().out) == {
        "backends": ["fireworks-paid", "colab-g4", "local"],
        "paid_budget_usd": "0.50",
    }


@pytest.mark.parametrize(
    "args",
    [["--base-model", "35B"], ["--base-model", TEACHER, "--operation", "rollout"]],
)
def test_no_free_claim_for_students_or_sampler(clock, capsys, args):
    assert rsi.main(["route", *args]) == 0
    assert json.loads(capsys.readouterr().out) == {"backends": ["colab-g4", "local"]}


def test_route_accepts_an_explicit_date_without_moving_the_clock(clock):
    assert rsi.route(TEACHER, today=date(2027, 1, 6))["backends"] == [
        "fireworks-free", "colab-g4", "local"
    ]
    assert rsi.route(TEACHER, today=date(2027, 1, 7))["backends"] == [
        "colab-g4", "local"
    ]
    clock.now.assert_not_called()


@pytest.mark.parametrize(
    "flag",
    [
        "--paid-budget-usd=0",
        "--paid-budget-usd=-1",
        "--paid-budget-usd=nan",
        "--paid-budget-usd=inf",
        "--paid-budget-usd=bad",
        "--paid-budget-usd=1_0",
        "--paid=1",
    ],
)
def test_require_explicit_positive_budget(flag, capsys):
    with pytest.raises(SystemExit) as exc:
        rsi.main([*ROUTE, flag])
    assert exc.value.code == 2
    assert not capsys.readouterr().out


RECEIPT = {
    "model": "35B",
    "candidate_score": 81.5,
    "coding_canary": 48,
    "prefix_leaks": 0,
}


@pytest.fixture
def receipt(tmp_path, clock):
    # clock pins 2027-01-06 23:59:59 UTC, inside the Fireworks promo, so the
    # gate tests below stay about scores and evidence once the promo is over.
    path = tmp_path / "eval.json"
    path.write_text(json.dumps(RECEIPT))
    return path


def gate(receipt, model="35B", score="81", *extra):
    return rsi.main(
        [
            "gate",
            "--model",
            model,
            "--receipt",
            str(receipt),
            "--incumbent-score",
            score,
            *extra,
        ]
    )


# G43: the Fireworks promo expiry check. ``clock`` is the simulated Fireworks
# date; free_promo_active() reads it through fireworks_free.datetime.
AFTER_PROMO = datetime(2027, 1, 8, tzinfo=UTC)
ENDED = "Fireworks free-training promo ended at the 2027-01-07 00:00 UTC cutoff"


def test_gate_refuses_the_release_after_the_fireworks_promo_and_logs_the_zero_fallback(
    clock, receipt, capsys
):
    """A Fireworks date after 2027-01-07: the promotion gate refuses the release
    (promote False, exit 1) and logs the $0 paid fallback requirement."""
    assert fireworks_free.FIREWORKS_FREE_PROMO_END == date(2027, 1, 7)
    assert gate(receipt) == 0  # 2027-01-06 23:59:59 UTC: still inside the promo
    assert capsys.readouterr().err == ""
    clock.now.return_value = AFTER_PROMO
    assert gate(receipt) == 1
    captured = capsys.readouterr()
    assert json.loads(captured.out) == {"model": "35B", "promote": False}
    assert captured.err.startswith(f"REFUSED: {ENDED}: ")
    assert "the release needs a $0 paid fallback" in captured.err
    assert "--paid-fallback-usd 0" in captured.err


def test_gate_promo_check_binds_at_the_exclusive_utc_cutoff(clock, receipt, capsys):
    # The cutoff matches free_training_available: 2027-01-07 itself is out.
    clock.now.return_value = datetime(2027, 1, 7, tzinfo=UTC)
    assert gate(receipt) == 1
    assert "the release needs a $0 paid fallback" in capsys.readouterr().err


def test_gate_promo_check_only_applies_to_a_release_that_would_otherwise_go_out(
    clock, receipt, capsys
):
    clock.now.return_value = AFTER_PROMO
    receipt.write_text(json.dumps(RECEIPT | {"coding_canary": 47}))
    assert gate(receipt) == 1
    captured = capsys.readouterr()
    assert json.loads(captured.out) == {"model": "35B", "promote": False}
    assert captured.err == ""


def test_declared_zero_paid_fallback_releases_after_the_promo(clock, receipt, capsys):
    clock.now.return_value = AFTER_PROMO
    assert gate(receipt, "35B", "81", "--paid-fallback-usd", "0") == 0
    captured = capsys.readouterr()
    assert json.loads(captured.out) == {"model": "35B", "promote": True}
    assert captured.err == f"[gate] {ENDED}: paid fallback declared at $0\n"


@pytest.mark.parametrize("cost", ["0.01", "12.50", "1e-999", "-1", "-0", "0." + "0" * 323 + "1"])
def test_non_zero_paid_fallback_still_refuses(clock, receipt, capsys, cost):
    clock.now.return_value = AFTER_PROMO
    assert gate(receipt, "35B", "81", "--paid-fallback-usd", cost) == 1
    captured = capsys.readouterr()
    assert json.loads(captured.out) == {"model": "35B", "promote": False}
    assert "paid fallback is" in captured.err
    assert "the release needs a $0 paid fallback" in captured.err


@pytest.mark.parametrize("cost", ["nan", "inf", "1_0", "bad"])
def test_malformed_paid_fallback_is_invalid_evidence(clock, receipt, cost):
    clock.now.return_value = AFTER_PROMO
    with pytest.raises(SystemExit) as exc:
        gate(receipt, "35B", "81", "--paid-fallback-usd", cost)
    assert exc.value.code == 2


@pytest.mark.parametrize("model", ["30B-Dense", "35B", "12B-Dense"])
def test_gate_promotes_each_model_at_canary_threshold(receipt, capsys, model):
    receipt.write_text(json.dumps(RECEIPT | {"model": model}))
    assert gate(receipt, model) == 0
    assert json.loads(capsys.readouterr().out) == {"model": model, "promote": True}


@pytest.mark.parametrize(
    "change",
    [
        {"candidate_score": 81},
        {"candidate_score": 80},
        {"coding_canary": 47},
        {"coding_canary": 0},
        {"prefix_leaks": 1},
    ],
)
def test_gate_requires_all_three_checks(receipt, capsys, change):
    receipt.write_text(json.dumps(RECEIPT | change))
    assert gate(receipt) == 1
    assert json.loads(capsys.readouterr().out) == {"model": "35B", "promote": False}


@pytest.mark.parametrize(
    "change",
    [
        {"model": "12B-Dense"},
        {"candidate_score": True},
        {"candidate_score": "90"},
        {"candidate_score": float("inf")},
        {"candidate_score": float("nan")},
        {"coding_canary": 51},
        {"coding_canary": 48.5},
        {"coding_canary": -1},
        {"canary_n": 49},
        {"prefix_leaks": False},
        {"prefix_leaks": -1},
    ],
)
def test_gate_refuses_bad_or_mismatched_evidence(receipt, capsys, change):
    receipt.write_text(json.dumps(RECEIPT | change))
    with pytest.raises(SystemExit) as exc:
        gate(receipt)
    assert exc.value.code == 2
    assert not capsys.readouterr().out


@pytest.mark.parametrize(
    "payload", ["{", "[]", "{}", '{"prefix_leaks":1,' + json.dumps(RECEIPT)[1:]]
)
def test_gate_refuses_invalid_missing_or_duplicate_fields(receipt, payload):
    receipt.write_text(payload)
    with pytest.raises(SystemExit) as exc:
        gate(receipt)
    assert exc.value.code == 2


@pytest.mark.parametrize(
    "args",
    [
        [],
        ["route"],
        ["gate", "--model", "35B", "--receipt", "eval.json"],
        ["card", "--receipt", "eval.json"],
        ["card", "--model", "35B"],
        ["card", "--mod", "35B", "--receipt", "eval.json"],
        ["gate", "--model", "35B", "--receipt", "eval.json", "--inc", "81"],
    ],
)
def test_cli_requires_complete_explicit_arguments(receipt, monkeypatch, args, capsys):
    monkeypatch.chdir(receipt.parent)
    with pytest.raises(SystemExit) as exc:
        rsi.main(args)
    assert exc.value.code == 2
    assert "required" in capsys.readouterr().err


@pytest.mark.parametrize("score", ["NaN", "-Infinity", "invalid"])
def test_pin_must_be_finite(receipt, score):
    with pytest.raises(SystemExit) as exc:
        gate(receipt, score=score)
    assert exc.value.code == 2


@pytest.mark.parametrize(
    "model,architecture",
    [("30B-Dense", "Dense"), ("35B", "Mixture of experts"), ("12B-Dense", "Dense")],
)
def test_card_lint_only_specs_measurements_and_usage(
    receipt, capsys, model, architecture
):
    receipt.write_text(
        json.dumps(
            RECEIPT
            | {
                "model": model,
                "notes": "Sorry, not intended for production. See PR #123.",
                "candidate_score": 82.25,
                "coding_canary": 50,
                "prefix_leaks": 2,
            }
        )
    )
    args = ["card", "--model", model, "--receipt", str(receipt)]
    assert rsi.main(args) == 0
    text = capsys.readouterr().out
    assert rsi.main(args) == 0
    assert capsys.readouterr().out == text
    assert re.findall(r"^#+ .+$", text, re.M) == [
        f"# SelfForge-{model}",
        "## Specifications",
        "## Measured benchmarks",
        "## Usage",
    ]
    assert f"Architecture: {architecture}" in text
    assert f"Parameters: {model.split('-')[0]}" in text
    assert "| Candidate score | 82.25 |" in text
    assert "| Coding canary | 50/50 |" in text
    assert "| Prefix leaks | 2 |" in text
    assert "AutoPeftModelForCausalLM.from_pretrained" in text
    assert "mlx_lm.generate --model" in text
    assert "llama-cli -m" in text
    assert not re.search(
        r"(?i)\b(sorry|apolog\w*|unfortunately|disclaimer|caveat|limitations?|however|"
        r"experimental|only|not|no guarantees?|use at your own risk)\b|"
        r"#\s*\d+|(?:pull request|\bPR)\s*[-:]?\s*\d+|/pull/\d+",
        text,
    )


# ---------------------------------------------------------------------------
# The reusable gate. scripts/release_tag.py decides through these functions, so
# the HF release and ``gate`` cannot drift apart.
# ---------------------------------------------------------------------------

def test_reasons_are_one_code_per_failed_check_in_gate_order(receipt):
    data = rsi.read_receipt(receipt, "35B")
    assert rsi.CANARY_FLOOR == 48 and rsi.CANARY_N == 50
    assert rsi.reasons(data, Decimal("81")) == []
    assert rsi.reasons(data, Decimal("81.5")) == [rsi.COMBINED_157_BELOW]  # a tie holds
    assert rsi.reasons(data | {"coding_canary": 48}, Decimal("81")) == []
    assert rsi.reasons(data | {"coding_canary": 47}, Decimal("81")) == [rsi.CANARY_BELOW_FLOOR]
    assert rsi.reasons(data | {"prefix_leaks": 1}, Decimal("81")) == [rsi.PREFIX_LEAKS]
    assert rsi.reasons(data | {"candidate_score": 70, "coding_canary": 0, "prefix_leaks": 4}, Decimal("81")) == [
        rsi.COMBINED_157_BELOW, rsi.CANARY_BELOW_FLOOR, rsi.PREFIX_LEAKS]


def test_decide_is_what_the_gate_cli_prints(clock, receipt, capsys):
    data = rsi.read_receipt(receipt, "35B")
    assert rsi.decide(data, Decimal("81")) == (True, [], "")
    assert rsi.decide(data, Decimal("81.5")) == (False, [rsi.COMBINED_157_BELOW], "")
    clock.now.return_value = AFTER_PROMO
    held = rsi.decide(data, Decimal("81"))
    assert held[0] is False and held[1] == [rsi.PROMO_WITHOUT_FALLBACK]
    assert held[2].startswith(f"{ENDED}: ") and "the release needs a $0 paid fallback" in held[2]
    assert rsi.decide(data, Decimal("81"), paid_fallback_usd=Decimal("0")) == (
        True, [], f"{ENDED}: paid fallback declared at $0")
    # the evidence holds first: a failing canary is never "promo refused"
    assert rsi.decide(data | {"coding_canary": 47}, Decimal("81")) == (False, [rsi.CANARY_BELOW_FLOOR], "")
    # and the CLI agrees with the function on the same inputs
    assert gate(receipt) == 1
    assert json.loads(capsys.readouterr().out) == {"model": "35B", "promote": rsi.decide(data, Decimal("81"))[0]}


@pytest.mark.parametrize("model", ["30B-Dense", "35B", "12B-Dense"])
def test_card_problems_accept_exactly_the_rendered_card(receipt, model):
    card = rsi.render_card(rsi.read_receipt(receipt, "35B") | {"model": model})
    assert rsi.card_problems(card, model) == []
    assert rsi.card_problems(card, "35B") == ([] if model == "35B" else ["headings are not the fixed card sections"])


@pytest.mark.parametrize("text, problems", [
    ("\nSorry, experimental only.\n", ["banned card text: 'Sorry'"]),
    ("\n## Limitations\n", ["headings are not the fixed card sections", "banned card text: 'Limitations'"]),
    ("\nHowever, this is not production ready.\n", ["banned card text: 'However'"]),
    ("\nSee PR #123 and /pull/123.\n", ["banned card text: '#123'"]),
    ("\nUse at your own risk.\n", ["banned card text: 'Use at your own risk'"]),
    ("\nno guarantees\n", ["banned card text: 'no guarantees'"]),
])
def test_card_problems_name_every_problem(receipt, text, problems):
    card = rsi.render_card(rsi.read_receipt(receipt, "35B"))
    assert rsi.card_problems(card + text, "35B") == problems
