"""Tests for the G27 zero-OOM KV sizing calculator (16 GB targets)."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
import kv_sizer_16gb as ksz

ROOT = Path(__file__).parent.parent
PROFILE = ROOT / "configs" / "g27-lightweight-profile.json"
RECEIPT = ROOT / "data" / "receipts" / "g27_kv_sizer_receipt.json"


def run_cli(*argv: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "kv_sizer_16gb.py"), *argv],
        cwd=ROOT, capture_output=True, text=True, check=False)


@pytest.fixture(scope="module")
def profile() -> dict:
    return ksz.load_profile(PROFILE)


def machine_budget(profile: dict) -> tuple[dict, int]:
    machine = profile["machine"]
    return machine, ksz.usable_bytes(machine) - machine["runtime_overhead_bytes"] \
        - machine["kv_reserve_bytes"]


# --- profile and machine ---------------------------------------------------

def test_committed_profile_loads():
    profile = ksz.load_profile(PROFILE)
    assert profile["schema"] == ksz.PROFILE_SCHEMA
    assert len(profile["models"]) == 6


def test_usable_budget_is_exact_12_gib(profile):
    assert ksz.usable_bytes(profile["machine"]) == 12 * 1024**3


def test_kv_per_token_matches_sizing_doc(profile):
    per_model = {m["id"]: ksz.kv_per_token_bytes(m) for m in profile["models"]}
    # docs/apple-silicon-sizing.md: 30B-Dense 13.3 KB/token, 35B Gen-6 20.5 KB/token
    # layers x kv_heads x head_dim x (K+V) x bf16 bytes
    assert per_model["selfforge-30b-dense-iq3-xxs"] == 13 * 2 * 128 * 2 * 2
    assert per_model["selfforge-30b-dense-iq3-xxs"] == 13312
    assert per_model["selfforge-35b-gen6-mlx-4bit"] == 10 * 2 * 256 * 2 * 2
    assert per_model["selfforge-35b-gen6-mlx-4bit"] == 20480


def test_swa_bytes_cap_at_window(profile):
    dense = next(m for m in profile["models"] if m["id"] == "selfforge-30b-dense-iq3-xxs")
    assert ksz.swa_fixed_bytes(dense, 2047) == 39 * 2 * 128 * 2 * 2 * 2047
    assert ksz.swa_fixed_bytes(dense, 2048) == 39 * 2 * 128 * 2 * 2 * 2048
    assert ksz.swa_fixed_bytes(dense, 10_000_000) == 39 * 2 * 128 * 2 * 2 * 2048


# --- safe context exactness ------------------------------------------------

def test_safe_context_is_optimal_on_real_budgets(profile):
    """Closed form must be exactly the largest fitting context: monotone KV."""
    _, reserve_floor = machine_budget(profile)
    for model in profile["models"]:
        for budget in {reserve_floor - model["weights_bytes"],
                       10 * 1024**3, 64 * 1024**2, 1, 0, -1}:
            safe = ksz.safe_context_tokens(model, budget, model["max_context_tokens"])
            if safe > 0:
                assert ksz.kv_bytes_at(model, safe) <= max(0, budget)
            if safe < model["max_context_tokens"]:
                # safe+1 must not fit either: proves optimality on a monotone KV
                assert ksz.kv_bytes_at(model, safe + 1) > budget


def test_safe_context_matches_brute_force_on_small_budgets(profile):
    base = profile["models"][0]
    # 8192 lets the 2**29/2**30 budgets cross the 4096-token sliding window,
    # so the above-window solver segment runs against brute force too.
    small = dict(base, max_context_tokens=8192)
    for budget in (0, 1, 4096, 999_999, 4_000_000, 16 * 1024**2, 2**28,
                   2**29, 2**30):
        expected = 0
        for ctx in range(8192 + 1):
            if ksz.kv_bytes_at(small, ctx) <= budget:
                expected = ctx
        assert ksz.safe_context_tokens(small, budget, 8192) == expected


def test_verdict_uses_recommended_not_raw_safe(profile):
    """A safe context inside the granularity window floors below min usable.

    safe 4095 with a 4096 granularity floors the recommendation to 0 tokens:
    the row must read not-viable, never "viable" next to a 0-token plan.
    """
    machine = profile["machine"]
    dflash = next(m for m in profile["models"] if m["id"] == "dflash2-fp8-block")
    target_safe = machine["context_granularity_tokens"] - 1
    budget = target_safe * ksz.kv_per_token_bytes(dflash)
    edge = dict(dflash, id="edge-inside-granularity-window",
                weights_bytes=ksz.usable_bytes(machine)
                - machine["runtime_overhead_bytes"]
                - machine["kv_reserve_bytes"] - budget)
    row = ksz.size_model(edge, machine)
    assert row["safe_context_tokens"] == target_safe
    assert row["recommended_context_tokens"] == 0
    assert row["verdict"] == "not-viable"


def test_safe_context_caps_at_artifact_max(profile):
    dflash = next(m for m in profile["models"] if m["id"] == "dflash2-fp8-block")
    _, reserve_floor = machine_budget(profile)
    assert ksz.safe_context_tokens(
        dflash, reserve_floor - dflash["weights_bytes"], dflash["max_context_tokens"]
    ) == 131072


# --- 16 GB verdicts --------------------------------------------------------

def test_16gb_verdicts_match_sizing_doc(profile):
    rows = {m["id"]: m for m in
            (ksz.size_model(m, profile["machine"]) for m in profile["models"])}
    assert rows["selfforge-9b-q4-k-m"]["verdict"] == "viable"
    assert rows["selfforge-9b-q4-k-m"]["recommended_context_tokens"] == 45056
    assert rows["dflash2-fp8-block"]["verdict"] == "viable"
    for oversized in ("selfforge-9b-q8-0", "selfforge-30b-dense-iq3-xxs",
                      "selfforge-30b-dense-q4-k-m", "selfforge-35b-gen6-mlx-4bit"):
        assert rows[oversized]["verdict"] == "not-viable", oversized
    # docs/apple-silicon-sizing.md tier table: 16 GB runs the 30B/35B artifacts
    # at "~0 ctx - not viable"; the calculator must agree programmatically.
    assert rows["selfforge-30b-dense-iq3-xxs"]["safe_context_tokens"] == 0


def test_viable_recommendations_never_oom(profile):
    machine = profile["machine"]
    usable = ksz.usable_bytes(machine)
    for model in profile["models"]:
        row = ksz.size_model(model, machine)
        if row["verdict"] != "viable":
            continue
        assert row["recommended_context_tokens"] >= machine["min_usable_context_tokens"]
        assert row["recommended_context_tokens"] % machine["context_granularity_tokens"] == 0
        assert row["planned_total_bytes"] <= usable
        assert row["plan_fits"] is True


# --- receipt: deterministic, byte-verified ---------------------------------

def test_committed_receipt_recomputes_byte_identical():
    profile = ksz.load_profile(PROFILE)
    assert ksz.canonical_json(ksz.build_receipt(PROFILE, profile)) == RECEIPT.read_bytes()


def test_receipt_pins_profile_sha256():
    receipt = json.loads(RECEIPT.read_text())
    import hashlib
    assert receipt["profile_sha256"] == hashlib.sha256(PROFILE.read_bytes()).hexdigest()
    assert receipt["all_plans_zero_oom"] is True
    assert receipt["viable_models"] == ["selfforge-9b-q4-k-m", "dflash2-fp8-block"]


def test_emit_is_deterministic(tmp_path):
    out_a, out_b = tmp_path / "a.json", tmp_path / "b.json"
    assert run_cli("emit", "--out", str(out_a)).returncode == 0
    assert run_cli("emit", "--out", str(out_b)).returncode == 0
    assert out_a.read_bytes() == out_b.read_bytes()


def test_verify_detects_tampered_receipt(tmp_path):
    tampered = tmp_path / "receipt.json"
    shutil.copy(RECEIPT, tampered)
    payload = tampered.read_text().replace('"all_plans_zero_oom": true',
                                           '"all_plans_zero_oom": false')
    tampered.write_text(payload)
    proc = run_cli("--verify", "--receipt", str(tampered))
    assert proc.returncode == 1
    assert "does not match" in proc.stderr


def test_verify_detects_profile_drift(tmp_path):
    drifted = tmp_path / "profile.json"
    payload = json.loads(PROFILE.read_text())
    payload["models"][0]["weights_bytes"] += 1
    drifted.write_text(json.dumps(payload))
    proc = run_cli("--verify", "--profile", str(drifted))
    assert proc.returncode == 1


# --- validation and CLI ----------------------------------------------------

@pytest.mark.parametrize("mutation,message", [
    (lambda p: p.update(schema="selfforge-other/1"), "schema"),
    (lambda p: p["models"].append(dict(p["models"][0])), "duplicate model id"),
    (lambda p: p["models"][0].update(kv_elem_bytes=3), "kv_elem_bytes"),
    (lambda p: p["models"][0].update(sliding_attention_layers=4,
                                     sliding_window_tokens=0), "window"),
    (lambda p: p["machine"].update(usable_factor=1.5), "usable_factor"),
    (lambda p: p["machine"].update(ram_bytes=0), "ram_bytes"),
])
def test_refuses_invalid_profiles(mutation, message):
    import copy
    payload = copy.deepcopy(json.loads(PROFILE.read_text()))
    mutation(payload)
    bad = PROFILE.with_name("g27-bad-profile.json")
    bad.write_text(json.dumps(payload))
    try:
        with pytest.raises(ksz.Refused, match=message):
            ksz.load_profile(bad)
        # --profile is a top-level flag: it must precede the subcommand
        proc = run_cli("--profile", str(bad), "plan", "--model",
                       "selfforge-9b-q4-k-m", "--context", "4096")
        assert proc.returncode == 2
        assert "refused" in proc.stderr or "usage" in proc.stderr
    finally:
        bad.unlink()


def test_plan_cli_fits_and_refuses():
    negative = run_cli("plan", "--model", "selfforge-9b-q4-k-m", "--context", "-1")
    assert negative.returncode == 2
    fits = run_cli("plan", "--model", "selfforge-9b-q4-k-m", "--context", "45056")
    assert fits.returncode == 0
    assert json.loads(fits.stdout)["fits"] is True
    over = run_cli("plan", "--model", "selfforge-9b-q4-k-m", "--context", "50000")
    assert over.returncode == 1
    assert "bytes > usable" in json.loads(over.stdout)["refusal"]
    assert run_cli("plan", "--model", "does-not-exist",
                   "--context", "4096").returncode == 2


def test_verify_cli_smoke():
    proc = run_cli("--verify")
    assert proc.returncode == 0, proc.stderr
    assert "zero-OOM" in proc.stdout
