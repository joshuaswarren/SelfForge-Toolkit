"""Tests for the G14 verification-gated Lean 4 proof SFT training recipe.

Hermetic tests exercise the full pipeline (dataset verification, holdout leak
guard, real PyTorch SFT training or command trainer, holdout scoring against a
fake pinned Lean binary and/or local HTTP endpoint, baseline non-regression,
and receipt sealing). Tests marked ``real_lean`` run the same recipe against
the real pinned Lean 4.5.0 toolchain and fail rather than skip when
``LEAN_KERNEL_SPEC_REQUIRE_LEAN=1`` (as in CI).
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import shutil
import stat
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

import export_lean_spec_sft as exporter  # noqa: E402
import lean_kernel_spec_prover as lksp  # noqa: E402
import lean_proof_sft_recipe as recipe  # noqa: E402
import run_lean_holdout_benchmark as bench  # noqa: E402

HAS_TORCH = importlib.util.find_spec("torch") is not None
REQUIRE_LEAN = os.environ.get("LEAN_KERNEL_SPEC_REQUIRE_LEAN") == "1"
REAL_LEAN = os.environ.get("LEAN_KERNEL_SPEC_LEAN") or shutil.which("lean")
if REAL_LEAN is None and REQUIRE_LEAN:
    pytest.fail("LEAN_KERNEL_SPEC_REQUIRE_LEAN=1 but no Lean toolchain is on PATH")

FIXTURES = REPO / "tests/fixtures/lean_holdout_benchmark"
BUILD = exporter.LEAN_BUILD

FAKE_LEAN = '''#!/usr/bin/env python3
import json, re, sys

STATEMENTS = json.load(open("@STATEMENTS@", encoding="utf-8"))
PASS_SET = set(json.load(open("@PASS_SET@", encoding="utf-8")))
MODE = "@MODE@"

if sys.argv[1] == "--version":
    print("@BUILD@")
    sys.exit(0)

path = next(arg for arg in sys.argv[1:] if not arg.startswith("-"))
source = open(path, encoding="utf-8").read()
names = re.findall(r"#print axioms (\\S+)", source)
if MODE == "fail":
    print(f"{path}:1:0: error: type mismatch")
    sys.exit(1)
for name in names:
    if name not in PASS_SET:
        print(f"{path}:1:0: error: failed proof for {name}")
        sys.exit(1)
    print(f"'{name}' does not depend on any axioms")
    statement = STATEMENTS.get(name, "True")
    print(f"{path}:3:0: information: {name} : {statement}")
sys.exit(0)
'''


def make_toolchain(
    tmp_path: Path,
    *,
    mode: str = "pass",
    pass_names: set[str] | None = None,
    label: str = "ok",
) -> Path:
    holdout = bench.load_holdout()
    statements = tmp_path / f"statements-{label}.json"
    statements.write_text(json.dumps(holdout, ensure_ascii=False), encoding="utf-8")
    pass_set = tmp_path / f"pass-{label}.json"
    allowed = sorted(holdout) if pass_names is None else sorted(pass_names)
    pass_set.write_text(json.dumps(allowed), encoding="utf-8")

    lean_dir = tmp_path / f"lean-{label}"
    (lean_dir / "bin").mkdir(parents=True, exist_ok=True)
    (lean_dir / "lib" / "lean").mkdir(parents=True, exist_ok=True)
    (lean_dir / "lib" / "lean" / "Init.olean").write_text("", encoding="utf-8")
    binary = lean_dir / "bin" / "lean"
    script = (
        FAKE_LEAN
        .replace("@STATEMENTS@", str(statements))
        .replace("@PASS_SET@", str(pass_set))
        .replace("@MODE@", mode)
        .replace("@BUILD@", BUILD)
    )
    binary.write_text(script, encoding="utf-8")
    binary.chmod(binary.stat().st_mode | stat.S_IEXEC)
    return binary


def make_sft_row(
    proof_id: str = "add-zero-right",
    theorem_name: str = "add_zero_right",
    statement: str = "∀ (n : Nat), n + 0 = n",
    source: str | None = None,
    *,
    axioms: list[str] | None = None,
    status: str = "proved",
    split: str = "training",
    lean_version: str = BUILD,
    holdout_index_sha256: str | None = None,
) -> dict:
    body = source if source is not None else (
        f"theorem {theorem_name} (n : Nat) : n + 0 = n := rfl\n"
        f"#print axioms {theorem_name}\n"
        f"#check @{theorem_name}\n"
    )
    source_sha = hashlib.sha256(body.encode("utf-8")).hexdigest()
    pinned, _ = lksp.load_manifest(lksp.DEFAULT_MANIFEST)
    h_sha = holdout_index_sha256 or lksp._sha256_file(exporter.BENCHMARK_HOLDOUT)
    proof_receipt = {
        "schema": "lean-spec-sft-proof-receipt/1",
        "proof_id": proof_id,
        "source_sha256": source_sha,
        "toolchain": {
            "version": lean_version,
            "archive_sha256": pinned["lean"]["archive_sha256"],
        },
        "verifier_sha256": "0" * 64,
        "exporter_sha256": "1" * 64,
        "holdout_index_sha256": h_sha,
        "manifest_sha256": "2" * 64,
        "status": status,
        "theorems": {
            theorem_name: {
                "statement": statement,
                "kernel_statement": statement,
                "status": status,
                "axioms": list(axioms or []),
            }
        },
    }
    receipt_sha = exporter._sha256(exporter._json_bytes(proof_receipt))
    return {
        "schema": "lean-spec-sft/1",
        "id": proof_id,
        "split": split,
        "messages": [
            {
                "role": "user",
                "content": (
                    f"Write a self-contained Lean 4 proof of this kernel spec: {proof_id}\n\n"
                    f"Required theorem types:\n- {theorem_name} : {statement}"
                ),
            },
            {"role": "assistant", "content": body},
        ],
        "source_sha256": source_sha,
        "lean_version": lean_version,
        "proof_receipt_sha256": receipt_sha,
        "proof_receipt": proof_receipt,
    }


def write_dataset(path: Path, rows: list[dict]) -> Path:
    path.write_text(
        "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows),
        encoding="utf-8",
    )
    return path


def make_candidates(tmp_path: Path, names: list[str] | None = None, label: str = "cands") -> Path:
    out = tmp_path / label
    out.mkdir(parents=True, exist_ok=True)
    for name in (sorted(bench.load_holdout()) if names is None else names):
        (out / f"{name}.lean").write_text(
            f"theorem {name} : Placeholder := proof\n"
            f"#print axioms {name}\n"
            f"#check @{name}\n",
            encoding="utf-8",
        )
    return out


def make_command_trainer(tmp_path: Path, *, marker: Path | None = None, fail: bool = False) -> str:
    """A stdlib Python trainer script invoked via --trainer command."""
    script = tmp_path / ("fail_trainer.py" if fail else "ok_trainer.py")
    lines = [
        "import json, os, sys",
        "from pathlib import Path",
    ]
    if marker is not None:
        lines.append(f"Path({str(marker)!r}).write_text('ran', encoding='utf-8')")
    if fail:
        lines.append("sys.exit(1)")
    else:
        lines += [
            "ds = Path(os.environ['SELFFORGE_SFT_DATASET'])",
            "out = Path(os.environ['SELFFORGE_SFT_OUT'])",
            "out.mkdir(parents=True, exist_ok=True)",
            "rows = [json.loads(line) for line in ds.read_text(encoding='utf-8').splitlines() if line.strip()]",
            "(out / 'model.json').write_text(json.dumps({'trained_rows': len(rows)}), encoding='utf-8')",
        ]
    script.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return f"{sys.executable} {script}"


# --- config & CLI boundary checks --------------------------------------------

def test_default_config_loads_cleanly():
    cfg = recipe.load_config(recipe.DEFAULT_CONFIG)
    assert cfg["schema"] == "lean-proof-sft-recipe-config/1"
    assert cfg["dataset"]["schema"] == "lean-spec-sft/1"
    assert cfg["training"]["backend"] == "qlora"
    assert cfg["training"]["answer_only"] is True
    assert cfg["validation"]["require_complete"] is True
    assert 0.0 < cfg["validation"]["min_pass_rate"] <= 1.0


def test_invalid_config_is_rejected(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"schema": "wrong/1"}), encoding="utf-8")
    with pytest.raises(recipe.RecipeConfigError):
        recipe.load_config(bad)

    # Disabling holdout leak check or swapping holdout index must be refused
    base = json.loads(recipe.DEFAULT_CONFIG.read_text(encoding="utf-8"))
    base["dataset"]["forbid_holdout_leak"] = False
    no_leak = tmp_path / "no-leak-guard.json"
    no_leak.write_text(json.dumps(base), encoding="utf-8")
    with pytest.raises(recipe.RecipeConfigError):
        recipe.load_config(no_leak)


def test_qlora_command_builder_uses_recipe_hyperparameters(tmp_path):
    cfg = recipe.load_config(recipe.DEFAULT_CONFIG)
    cmd = recipe.build_qlora_command(
        model="/models/selfforge-9b",
        dataset=tmp_path / "train.jsonl",
        out_dir=tmp_path / "training",
        training=cfg["training"],
    )
    assert "train_qlora.py" in cmd[1]
    assert "--answer-only" in cmd
    assert "--lora-r" in cmd and "32" in cmd
    assert "--token-acc-cap" in cmd


def test_cli_refuses_qlora_without_model_or_validation_target(tmp_path):
    ds = write_dataset(tmp_path / "train.jsonl", [make_sft_row()])
    assert recipe.main(["--dataset", str(ds), "--trainer", "qlora", "--out", str(tmp_path / "run")]) == 2
    assert recipe.main([
        "--dataset", str(ds), "--trainer", "qlora", "--model", "base",
        "--out", str(tmp_path / "run2"),
    ]) == 2


# --- Stage 1: data gate & leak guard -----------------------------------------

def test_data_gate_refuses_holdout_leak_before_training(tmp_path):
    lean = make_toolchain(tmp_path)
    cands = make_candidates(tmp_path)
    marker = tmp_path / "trainer_ran"
    cmd = make_command_trainer(tmp_path, marker=marker)

    leaked = make_sft_row(
        proof_id="kernel-zero-add",
        theorem_name="kernel_zero_add",
        statement="∀ (n : Nat), 0 + n = n",
    )
    ds = write_dataset(tmp_path / "leaked.jsonl", [make_sft_row(), leaked])
    out = tmp_path / "run"

    code = recipe.main([
        "--dataset", str(ds),
        "--trainer", "command",
        "--train-cmd", cmd,
        "--eval-candidates-dir", str(cands),
        "--lean", str(lean),
        "--out", str(out),
    ])
    assert code == 44
    assert not marker.exists(), "trainer must never run when the data gate detects a holdout leak"
    receipt = json.loads((out / "recipe_receipt.json").read_text(encoding="utf-8"))
    assert receipt["gate"]["verdict"] == "REFUSED"
    assert receipt["gate"]["promoted"] is False
    assert receipt["data_gate"]["status"] == "REFUSED"
    assert lksp.payload_digest(receipt) == receipt["payload_sha256"]


def test_data_gate_refuses_tampered_receipt_or_unapproved_axiom(tmp_path):
    lean = make_toolchain(tmp_path)
    cands = make_candidates(tmp_path)
    cmd = make_command_trainer(tmp_path)

    # 1. Tampered proof_receipt_sha256
    tampered = make_sft_row()
    tampered["messages"][1]["content"] += "-- edited after verification\n"
    ds1 = write_dataset(tmp_path / "tampered.jsonl", [tampered])
    assert recipe.main([
        "--dataset", str(ds1), "--trainer", "command", "--train-cmd", cmd,
        "--eval-candidates-dir", str(cands), "--lean", str(lean), "--out", str(tmp_path / "r1"),
    ]) == 44

    # 2. Unapproved axiom in receipt (even with freshly re-sealed receipt sha)
    bad_ax = make_sft_row(axioms=["sorryAx"])
    ds2 = write_dataset(tmp_path / "bad_ax.jsonl", [bad_ax])
    assert recipe.main([
        "--dataset", str(ds2), "--trainer", "command", "--train-cmd", cmd,
        "--eval-candidates-dir", str(cands), "--lean", str(lean), "--out", str(tmp_path / "r2"),
    ]) == 44

    # 3. Duplicate row id
    ds3 = write_dataset(tmp_path / "dup.jsonl", [make_sft_row(), make_sft_row()])
    assert recipe.main([
        "--dataset", str(ds3), "--trainer", "command", "--train-cmd", cmd,
        "--eval-candidates-dir", str(cands), "--lean", str(lean), "--out", str(tmp_path / "r3"),
    ]) == 44

    # 4. Self-sealed forged row containing sorry in assistant Lean proof
    forged_sorry = make_sft_row(
        source="theorem add_zero_right (n : Nat) : n + 0 = n := by sorry\n"
               "#print axioms add_zero_right\n#check @add_zero_right\n",
    )
    ds4 = write_dataset(tmp_path / "sorry_row.jsonl", [forged_sorry])
    assert recipe.main([
        "--dataset", str(ds4), "--trainer", "command", "--train-cmd", cmd,
        "--eval-candidates-dir", str(cands), "--lean", str(lean), "--out", str(tmp_path / "r4"),
    ]) == 44


def test_missing_lean_toolchain_exits_inconclusive_before_training(tmp_path):
    cands = make_candidates(tmp_path)
    marker = tmp_path / "trainer_ran"
    cmd = make_command_trainer(tmp_path, marker=marker)
    ds = write_dataset(tmp_path / "clean.jsonl", [make_sft_row()])

    code = recipe.main([
        "--dataset", str(ds),
        "--trainer", "command",
        "--train-cmd", cmd,
        "--eval-candidates-dir", str(cands),
        "--lean", str(tmp_path / "no-such-lean"),
        "--out", str(tmp_path / "run"),
    ])
    assert code == 3
    assert not marker.exists(), "trainer must not run when Lean toolchain is missing"


# --- Stage 2-4: command trainer, HTTP endpoint & verification gate -----------

def test_command_trainer_promotes_when_holdout_passes(tmp_path):
    lean = make_toolchain(tmp_path)
    cands = make_candidates(tmp_path)
    cmd = make_command_trainer(tmp_path)
    ds = write_dataset(tmp_path / "clean.jsonl", [make_sft_row()])
    out = tmp_path / "run"

    code = recipe.main([
        "--dataset", str(ds),
        "--trainer", "command",
        "--train-cmd", cmd,
        "--eval-candidates-dir", str(cands),
        "--lean", str(lean),
        "--out", str(out),
    ])
    assert code == 0
    receipt = json.loads((out / "recipe_receipt.json").read_text(encoding="utf-8"))
    assert receipt["schema"] == "lean-proof-sft-recipe/1"
    assert receipt["gate"]["verdict"] == "PROMOTE"
    assert receipt["gate"]["promoted"] is True
    assert receipt["gate"]["reasons"] == []
    assert receipt["data_gate"]["status"] == "PASS"
    assert receipt["data_gate"]["n_rows"] == 1
    assert receipt["training"]["status"] == "PASS"
    assert receipt["validation"]["pass_rate"] == 1.0
    assert receipt["validation"]["n_pass"] == 10
    assert (out / "holdout_receipt.json").is_file()
    assert lksp.payload_digest(receipt) == receipt["payload_sha256"]


def test_verification_gate_rejects_below_floor_and_incomplete_runs(tmp_path):
    ds = write_dataset(tmp_path / "clean.jsonl", [make_sft_row()])
    cmd = make_command_trainer(tmp_path)
    cands = make_candidates(tmp_path)

    # 3/10 passing (< default 0.5 floor) -> REJECT (exit 1)
    three = set(sorted(bench.load_holdout())[:3])
    lean_low = make_toolchain(tmp_path, pass_names=three, label="low")
    out_low = tmp_path / "run-low"
    code = recipe.main([
        "--dataset", str(ds), "--trainer", "command", "--train-cmd", cmd,
        "--eval-candidates-dir", str(cands), "--lean", str(lean_low), "--out", str(out_low),
    ])
    assert code == 1
    r_low = json.loads((out_low / "recipe_receipt.json").read_text(encoding="utf-8"))
    assert r_low["gate"]["verdict"] == "REJECT"
    assert r_low["gate"]["promoted"] is False
    assert r_low["validation"]["pass_rate"] == 0.3

    # Incomplete candidates (only 6 of 10 present, even if all 6 pass!) -> REJECT (exit 1)
    lean_all = make_toolchain(tmp_path, label="all")
    partial_cands = make_candidates(tmp_path, sorted(bench.load_holdout())[:6], label="partial")
    out_inc = tmp_path / "run-inc"
    code = recipe.main([
        "--dataset", str(ds), "--trainer", "command", "--train-cmd", cmd,
        "--eval-candidates-dir", str(partial_cands), "--lean", str(lean_all), "--out", str(out_inc),
    ])
    assert code == 1
    r_inc = json.loads((out_inc / "recipe_receipt.json").read_text(encoding="utf-8"))
    assert r_inc["gate"]["verdict"] == "REJECT"
    assert r_inc["validation"]["verdict"] == "INCOMPLETE"
    assert r_inc["validation"]["n_skipped"] == 4


def test_failing_trainer_refuses_before_holdout_validation(tmp_path):
    lean = make_toolchain(tmp_path)
    cands = make_candidates(tmp_path)
    cmd = make_command_trainer(tmp_path, fail=True)
    ds = write_dataset(tmp_path / "clean.jsonl", [make_sft_row()])
    out = tmp_path / "run-fail-train"

    code = recipe.main([
        "--dataset", str(ds), "--trainer", "command", "--train-cmd", cmd,
        "--eval-candidates-dir", str(cands), "--lean", str(lean), "--out", str(out),
    ])
    assert code == 44
    receipt = json.loads((out / "recipe_receipt.json").read_text(encoding="utf-8"))
    assert receipt["gate"]["verdict"] == "REFUSED"
    assert receipt["training"]["status"] == "FAILED"
    assert receipt["validation"] is None
    assert not (out / "holdout_receipt.json").exists()


class _EndpointHandler(BaseHTTPRequestHandler):
    def do_POST(self):
        import re
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length))
        prompt = body["messages"][0]["content"]
        name = re.search(r"- ([A-Za-z_]\w*) :", prompt).group(1)
        src = (
            f"theorem {name} : Placeholder := proof\n"
            f"#print axioms {name}\n"
            f"#check @{name}\n"
        )
        payload = json.dumps(
            {"choices": [{"message": {"content": f"```lean\n{src}```"}}]},
        ).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *_args):
        pass


def test_endpoint_validation_promotes_when_endpoint_passes_holdout(tmp_path):
    server = HTTPServer(("127.0.0.1", 0), _EndpointHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        endpoint = f"http://127.0.0.1:{server.server_port}/v1"
        lean = make_toolchain(tmp_path)
        cmd = make_command_trainer(tmp_path)
        ds = write_dataset(tmp_path / "clean.jsonl", [make_sft_row()])
        out = tmp_path / "run-ep"
        code = recipe.main([
            "--dataset", str(ds),
            "--trainer", "command",
            "--train-cmd", cmd,
            "--eval-endpoint", endpoint,
            "--eval-model", "selfforge-lean-sft",
            "--lean", str(lean),
            "--out", str(out),
        ])
        assert code == 0
        receipt = json.loads((out / "recipe_receipt.json").read_text(encoding="utf-8"))
        assert receipt["gate"]["verdict"] == "PROMOTE"
        assert receipt["validation"]["n_pass"] == 10
    finally:
        server.shutdown()
        server.server_close()


# --- Baseline comparison & tamper checks -------------------------------------

def test_baseline_comparison_promotes_gain_and_rejects_regression(tmp_path):
    all_names = sorted(bench.load_holdout())
    cands = make_candidates(tmp_path)
    ds = write_dataset(tmp_path / "clean.jsonl", [make_sft_row()])
    cmd = make_command_trainer(tmp_path)

    # Create a real sealed baseline receipt scoring 7/10
    lean_base = make_toolchain(tmp_path, pass_names=set(all_names[:7]), label="base")
    base_receipt, rc = bench.run_benchmark(
        endpoint=None, model=None, candidates_dir=cands, only=None,
        api_key=None, lean=str(lean_base), request_timeout_s=5.0, kernel_timeout_ms=1000,
    )
    assert rc == 0 and base_receipt["n_pass"] == 7
    base_path = tmp_path / "baseline.json"
    lksp.write_json(base_path, base_receipt)

    # Candidate improves 7/10 -> 9/10 -> PROMOTE
    lean_up = make_toolchain(tmp_path, pass_names=set(all_names[:9]), label="up")
    out_up = tmp_path / "run-up"
    assert recipe.main([
        "--dataset", str(ds), "--trainer", "command", "--train-cmd", cmd,
        "--eval-candidates-dir", str(cands), "--baseline-receipt", str(base_path),
        "--lean", str(lean_up), "--out", str(out_up),
    ]) == 0
    r_up = json.loads((out_up / "recipe_receipt.json").read_text(encoding="utf-8"))
    assert r_up["validation"]["baseline"]["delta_pp"] == 20.0
    assert len(r_up["validation"]["baseline"]["improved"]) == 2
    assert r_up["validation"]["baseline"]["regressed"] == []

    # Candidate regresses 7/10 -> 6/10 (still above 0.5 floor!) -> REJECT
    lean_down = make_toolchain(tmp_path, pass_names=set(all_names[:6]), label="down")
    out_down = tmp_path / "run-down"
    assert recipe.main([
        "--dataset", str(ds), "--trainer", "command", "--train-cmd", cmd,
        "--eval-candidates-dir", str(cands), "--baseline-receipt", str(base_path),
        "--lean", str(lean_down), "--out", str(out_down),
    ]) == 1
    r_down = json.loads((out_down / "recipe_receipt.json").read_text(encoding="utf-8"))
    assert r_down["gate"]["verdict"] == "REJECT"
    assert r_down["validation"]["baseline"]["delta_pp"] == -10.0
    assert len(r_down["validation"]["baseline"]["regressed"]) == 1

    # Tampered baseline receipt -> REFUSED (exit 44) before training
    bad_base = dict(base_receipt)
    bad_base["n_pass"] = 0
    bad_base["pass_rate"] = 0.0
    bad_base_path = tmp_path / "tampered-base.json"
    lksp.write_json(bad_base_path, bad_base)
    marker = tmp_path / "tampered_base_marker"
    assert recipe.main([
        "--dataset", str(ds), "--trainer", "command",
        "--train-cmd", make_command_trainer(tmp_path, marker=marker),
        "--eval-candidates-dir", str(cands), "--baseline-receipt", str(bad_base_path),
        "--lean", str(lean_up), "--out", str(tmp_path / "run-bad-base"),
    ]) == 44
    assert not marker.exists()


# --- Real PyTorch SFT trainer (CPU, zero downloads) --------------------------

@pytest.mark.skipif(not HAS_TORCH, reason="torch not installed")
def test_torch_sft_trains_checkpoint_and_validates_against_holdout(tmp_path):
    lean = make_toolchain(tmp_path)
    cands = make_candidates(tmp_path)
    row1 = make_sft_row()
    row2 = make_sft_row(
        proof_id="mul-one-right",
        theorem_name="mul_one_right",
        statement="∀ (n : Nat), n * 1 = n",
        source="theorem mul_one_right (n : Nat) : n * 1 = n := Nat.mul_one n\n"
               "#print axioms mul_one_right\n#check @mul_one_right\n",
    )
    ds = write_dataset(tmp_path / "proofs.jsonl", [row1, row2])
    out = tmp_path / "torch-run"

    code = recipe.main([
        "--dataset", str(ds),
        "--trainer", "torch-sft",
        "--epochs", "6",
        "--lr", "0.01",
        "--eval-candidates-dir", str(cands),
        "--lean", str(lean),
        "--out", str(out),
    ])
    assert code == 0
    receipt = json.loads((out / "recipe_receipt.json").read_text(encoding="utf-8"))
    assert receipt["gate"]["verdict"] == "PROMOTE"
    metrics = receipt["training"]["metrics"]
    assert metrics["steps"] == 12
    assert metrics["supervised_tokens"] > 0
    assert metrics["final_loss"] < metrics["initial_loss"]
    assert (out / "training" / "model.pt").is_file()
    assert receipt["training"]["artifact_sha256"]


@pytest.mark.skipif(not HAS_TORCH, reason="torch not installed")
def test_torch_sft_self_generates_holdout_candidates_when_no_eval_source_given(tmp_path):
    lean = make_toolchain(tmp_path, mode="fail")
    ds = write_dataset(tmp_path / "proofs.jsonl", [make_sft_row()])
    out = tmp_path / "torch-autogen"

    code = recipe.main([
        "--dataset", str(ds),
        "--trainer", "torch-sft",
        "--epochs", "2",
        "--lr", "0.01",
        "--max-new-tokens", "24",
        "--lean", str(lean),
        "--out", str(out),
    ])
    # Untrained-scale tiny LM on 1 row fails the holdout (0/10) -> honest REJECT (exit 1)
    assert code == 1
    assert len(list((out / "candidates").glob("*.lean"))) == 10
    receipt = json.loads((out / "recipe_receipt.json").read_text(encoding="utf-8"))
    assert receipt["gate"]["verdict"] == "REJECT"
    assert receipt["validation"]["n_total"] == 10
    assert receipt["validation"]["n_pass"] == 0
    assert receipt["validation"]["n_skipped"] == 0


# --- Real pinned Lean 4.5.0 end-to-end tests ---------------------------------

real_lean = pytest.mark.skipif(REAL_LEAN is None, reason="no Lean toolchain on PATH")


@real_lean
def test_real_lean_manifest_export_train_and_holdout_promote(tmp_path):
    cmd = make_command_trainer(tmp_path)
    out = tmp_path / "real-good"
    code = recipe.main([
        "--manifest", str(REPO / "specs/kernel/lean/manifest.json"),
        "--trainer", "command",
        "--train-cmd", cmd,
        "--eval-candidates-dir", str(FIXTURES / "good"),
        "--lean", REAL_LEAN,
        "--out", str(out),
    ])
    assert code == 0
    receipt = json.loads((out / "recipe_receipt.json").read_text(encoding="utf-8"))
    assert receipt["gate"]["verdict"] == "PROMOTE"
    assert receipt["data_gate"]["n_rows"] >= 2
    assert receipt["validation"]["n_pass"] == 10
    assert receipt["validation"]["pass_rate"] == 1.0
    assert receipt["validation"]["lean"]["version"] == BUILD
    assert lksp.payload_digest(receipt) == receipt["payload_sha256"]


@real_lean
def test_real_lean_holdout_rejects_wrong_and_sorry_fixtures(tmp_path):
    cmd = make_command_trainer(tmp_path)
    for split in ("wrong", "sorry", "axiom"):
        out = tmp_path / f"real-{split}"
        code = recipe.main([
            "--manifest", str(REPO / "specs/kernel/lean/manifest.json"),
            "--trainer", "command",
            "--train-cmd", cmd,
            "--eval-candidates-dir", str(FIXTURES / split),
            "--lean", REAL_LEAN,
            "--out", str(out),
        ])
        assert code == 1
        receipt = json.loads((out / "recipe_receipt.json").read_text(encoding="utf-8"))
        assert receipt["gate"]["verdict"] == "REJECT"
        assert receipt["validation"]["n_pass"] == 0
        assert receipt["validation"]["pass_rate"] == 0.0
