"""Tests for scripts/promote_flagship.py."""
from datetime import date
from decimal import Decimal
import sys
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
import promote_flagship as pf

# Inside the Fireworks free-training promo: the tests about overwrites and dry
# runs pin the clock here so they stay about that once the promo has ended.
BEFORE_PROMO = date(2026, 12, 1)
# The day after fireworks_free.FIREWORKS_FREE_PROMO_END (2027-01-07).
AFTER_PROMO = date(2027, 1, 8)


def test_default_flagship_repo_is_selfforge_35b():
    a = pf.build_parser().parse_args(["--from-repo", "o/r=a.gguf"])
    assert a.flagship_repo == "joshuaswarren/SelfForge-35B"


def test_parse_file_spec_and_from_repo():
    assert pf.parse_file_spec("a.gguf") == ("a.gguf", "a.gguf")
    assert pf.parse_file_spec("src/a.gguf:a.gguf") == ("src/a.gguf", "a.gguf")
    c = pf.parse_from_repo_arg("joshuaswarren/SelfForge-35B-Gen7-GGUF=SelfForge-35B-Gen7-Q4_K_M.gguf")
    assert c == pf.CopySpec(
        src_repo="joshuaswarren/SelfForge-35B-Gen7-GGUF",
        src_path="SelfForge-35B-Gen7-Q4_K_M.gguf",
        dst_path="SelfForge-35B-Gen7-Q4_K_M.gguf",
    )
    with pytest.raises(ValueError):
        pf.parse_from_repo_arg("missing-equals")


def test_check_collisions_refuses_overwriting_prior_generations():
    existing = {"SelfForge-35B-gen4-Q4_K_M.gguf", "SelfForge-35B-Gen6-Q4_K_M.gguf"}
    assert pf.check_collisions(["SelfForge-35B-Gen7-Q4_K_M.gguf"], existing) == []
    assert pf.check_collisions(["SelfForge-35B-gen4-Q4_K_M.gguf"], existing) == [
        "SelfForge-35B-gen4-Q4_K_M.gguf"
    ]
    assert pf.check_collisions(
        ["SelfForge-35B-gen4-Q4_K_M.gguf"], existing, allow_overwrite=True
    ) == []


def test_expand_mlx_repo_files_skips_gitattributes():
    specs = pf.expand_mlx_repo_files(
        "joshuaswarren/SelfForge-35B-Gen7-MLX-4bit",
        [".gitattributes", "config.json", "model-00001-of-00007.safetensors"],
        "SelfForge-35B-Gen7-MLX-4bit",
    )
    assert [s.dst_path for s in specs] == [
        "SelfForge-35B-Gen7-MLX-4bit/config.json",
        "SelfForge-35B-Gen7-MLX-4bit/model-00001-of-00007.safetensors",
    ]


def test_dryrun_prints_flagship_plan(capsys, tmp_path):
    gguf = tmp_path / "SelfForge-35B-Gen7-Q4_K_M.gguf"
    gguf.write_bytes(b"GGUF")
    rc = pf.main([
        "--dryrun",
        "--from-repo", "joshuaswarren/SelfForge-35B-Gen7-GGUF=SelfForge-35B-Gen7-Q8_0.gguf",
        "--local-file", str(gguf),
    ], today=BEFORE_PROMO)
    assert rc == 0
    out = capsys.readouterr().out
    assert "joshuaswarren/SelfForge-35B" in out
    assert "COPY  joshuaswarren/SelfForge-35B-Gen7-GGUF:SelfForge-35B-Gen7-Q8_0.gguf" in out
    assert "SelfForge-35B-Gen7-Q4_K_M.gguf" in out


PROMOTE = ["--from-repo", "o/staging=new.gguf"]


@pytest.fixture
def commits(monkeypatch):
    """Stand in for huggingface_hub; collects every commit a promotion makes."""
    made = []

    class HfApi:
        def __init__(self, token=None):
            pass

        def list_repo_files(self, repo, repo_type):
            return ["old.gguf"]

        def create_commit(self, **kw):
            made.append(kw)
            return types.SimpleNamespace(oid="abc", commit_url="https://example.invalid/abc")

    hub = types.ModuleType("huggingface_hub")
    hub.HfApi = HfApi
    hub.CommitOperationAdd = hub.CommitOperationCopy = lambda **kw: kw
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    monkeypatch.setenv("HF_TOKEN", "test-token")
    return made


def test_promotes_new_artifact(commits):
    assert pf.main(PROMOTE, today=BEFORE_PROMO) == 0
    assert len(commits) == 1
    assert commits[0]["operations"][0]["path_in_repo"] == "new.gguf"


def test_existing_artifact_still_requires_explicit_overwrite(commits):
    args = ["--from-repo", "o/staging=old.gguf"]
    assert pf.main(args, today=BEFORE_PROMO) == 2
    assert commits == []
    assert pf.main([*args, "--allow-overwrite"], today=BEFORE_PROMO) == 0
    assert len(commits) == 1


# ---------------------------------------------------------------------------
# G43: the Fireworks promo expiry gate. The clock is injected through main()'s
# ``today``; the CLI has no flag for it, so the check cannot be dodged from the
# command line. It shares fireworks_free.FIREWORKS_FREE_PROMO_END and the
# requirement text with ``selfforge.rsi gate`` (tests/test_rsi.py).
# ---------------------------------------------------------------------------

ENDED = "Fireworks free-training promo ended at the 2027-01-07 00:00 UTC cutoff"


def test_fireworks_promo_expiry_refuses_the_release_after_2027_01_07(commits, capsys):
    """A Fireworks date after 2027-01-07 refuses the release and logs the $0
    paid fallback requirement."""
    assert pf.fireworks_free.FIREWORKS_FREE_PROMO_END == date(2027, 1, 7)
    assert pf.main(PROMOTE, today=AFTER_PROMO) == 2
    assert commits == []  # nothing reached Hugging Face
    captured = capsys.readouterr()
    assert captured.out == ""  # a refusal plans nothing
    assert captured.err == (
        f"REFUSED: {ENDED}: the release needs a $0 paid fallback "
        "-- declare it with --paid-fallback-usd 0\n"
    )


def test_fireworks_promo_expiry_binds_on_a_dry_run_too(capsys):
    assert pf.main(["--dryrun", *PROMOTE], today=AFTER_PROMO) == 2
    captured = capsys.readouterr()
    assert "REFUSED:" in captured.err and "$0 paid fallback" in captured.err
    assert "[dryrun]" not in captured.out


def test_the_day_before_the_cutoff_releases_without_any_declaration(commits, capsys):
    assert pf.main(PROMOTE, today=date(2027, 1, 6)) == 0
    assert len(commits) == 1
    assert "paid fallback" not in capsys.readouterr().out


def test_cutoff_day_itself_already_requires_the_fallback(commits, capsys):
    # Exclusive cutoff, the same one free_training_available() applies.
    assert pf.main(PROMOTE, today=date(2027, 1, 7)) == 2
    assert commits == []
    assert "$0 paid fallback" in capsys.readouterr().err


def test_declared_zero_paid_fallback_releases_after_the_promo(commits, capsys):
    assert pf.main([*PROMOTE, "--paid-fallback-usd", "0"], today=AFTER_PROMO) == 0
    assert len(commits) == 1
    assert (f"[gate] {ENDED}: paid fallback declared at $0\n"
            in capsys.readouterr().out)


@pytest.mark.parametrize("cost", ["0.01", "12.50", "1000"])
def test_non_zero_paid_fallback_still_refuses(cost, commits, capsys):
    assert pf.main([*PROMOTE, "--paid-fallback-usd", cost], today=AFTER_PROMO) == 2
    assert commits == []
    err = capsys.readouterr().err
    assert f"paid fallback is {cost} USD" in err
    assert "the release needs a $0 paid fallback" in err


@pytest.mark.parametrize("raw", ["1e-999", "nan", "inf", "-1", "-0", "+0", "", "$0", "0,00", "free"])
def test_malformed_paid_fallback_is_an_invalid_argument(raw):
    # Refused by the parser whatever the date: an underflowing 1e-999 must not
    # pass as $0 the way the strict cost-header check refuses it.
    with pytest.raises(SystemExit) as e:
        pf.main([*PROMOTE, "--paid-fallback-usd", raw], today=BEFORE_PROMO)
    assert e.value.code == 2


@pytest.mark.parametrize("raw, value", [("0", "0"), ("0.00", "0.00"), (" 0 ", "0"),
                                        ("12.50", "12.50"), ("10000000", "10000000")])
def test_usd_arg_keeps_plain_decimals_exact(raw, value):
    parsed = pf.usd_arg(raw)
    assert isinstance(parsed, Decimal) and str(parsed) == value


# A positive plain decimal with more than 323 zeros before its first digit:
# float() rounds it to 0.0, so a float-based parser would pass it off as $0.
UNDERFLOW = "0." + "0" * 323 + "1"


def test_underflowing_positive_decimal_cannot_declare_a_zero_fallback(commits, capsys):
    """Regression for the codex-rev-sf529 finding: the amount stays an exact
    Decimal through parsing and the zero check, so it refuses after the cutoff."""
    assert pf.usd_arg(UNDERFLOW) != 0 and pf.usd_arg(UNDERFLOW) > 0
    assert pf.main([*PROMOTE, "--paid-fallback-usd", UNDERFLOW], today=AFTER_PROMO) == 2
    assert commits == []
    captured = capsys.readouterr()
    assert captured.out == ""
    assert (f"REFUSED: {ENDED}: paid fallback is {UNDERFLOW} USD, "
            "but the release needs a $0 paid fallback\n") == captured.err


def test_underflowing_decimal_is_still_refused_on_a_dry_run(capsys):
    assert pf.main(["--dryrun", *PROMOTE, "--paid-fallback-usd", UNDERFLOW],
                   today=AFTER_PROMO) == 2
    captured = capsys.readouterr()
    assert "paid fallback declared at $0" not in captured.out + captured.err
    assert "the release needs a $0 paid fallback" in captured.err


def test_no_flag_moves_the_clock():
    with pytest.raises(SystemExit) as e:
        pf.build_parser().parse_args(["--today", "2027-01-08", *PROMOTE])
    assert e.value.code == 2


@pytest.mark.parametrize(
    "today, ok",
    [(date(2026, 12, 31), True), (date(2027, 1, 6), True),
     (date(2027, 1, 7), False), (date(2027, 1, 8), False), (date(2028, 6, 1), False)],
)
def test_check_fireworks_promo_boundary(today, ok):
    gate_ok, message = pf.check_fireworks_promo(today, None)
    assert gate_ok is ok
    assert ("$0 paid fallback" in message) is not ok


@pytest.mark.parametrize("cost", [
    False, float("nan"), float("inf"), 0.0, "0", 0j, Decimal("-0"), Decimal("sNaN"), Decimal("Infinity"),
])
def test_check_fireworks_promo_refuses_any_cost_that_is_not_exactly_zero(cost):
    # bool, NaN, inf, a float zero, text and complex are not $0 even when they
    # look like it: a float has already lost the digits that prove it.
    assert pf.check_fireworks_promo(AFTER_PROMO, cost)[0] is False


@pytest.mark.parametrize("cost", [Decimal("0"), Decimal("0.00"), 0])
def test_check_fireworks_promo_accepts_an_exact_zero(cost):
    ok, message = pf.check_fireworks_promo(AFTER_PROMO, cost)
    assert ok and message == f"{ENDED}: paid fallback declared at $0"
