"""Tests for the held-out Lean 4 kernel-spec benchmark and the SFT leak check.

Hermetic tests drive the scorer against a fake ``lean`` binary (pinned version
string, canned kernel reports) and a local HTTP endpoint, so verdict mapping,
pass-rate arithmetic, receipt sealing and the leak checker run everywhere. The
tests that need the real pinned Lean skip unless one is on PATH, and fail
instead of skipping when ``LEAN_KERNEL_SPEC_REQUIRE_LEAN=1`` — which is how CI
proves the fixtures really pass and fail through the kernel.
"""
from __future__ import annotations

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

import check_sft_holdout_leak as leak  # noqa: E402
import export_lean_spec_sft as exporter  # noqa: E402
import lean_kernel_spec_prover as lksp  # noqa: E402
import run_lean_holdout_benchmark as bench  # noqa: E402

REQUIRE_LEAN = os.environ.get("LEAN_KERNEL_SPEC_REQUIRE_LEAN") == "1"
REAL_LEAN = os.environ.get("LEAN_KERNEL_SPEC_LEAN") or shutil.which("lean")
if REAL_LEAN is None and REQUIRE_LEAN:
    pytest.fail("LEAN_KERNEL_SPEC_REQUIRE_LEAN=1 but no Lean toolchain is on PATH")
FIXTURES = REPO / "tests/fixtures/lean_holdout_benchmark"
BUILD = exporter.LEAN_BUILD

# The fake kernel replays canned reports from this template. Statements come
# from a JSON file baked next to the binary so the isolated kernel environment
# (which scrubs env vars) still sees them.
FAKE_LEAN = '''#!/usr/bin/env python3
import json, re, sys

STATEMENTS = json.load(open("@STATEMENTS@", encoding="utf-8"))
MODE = "@MODE@"
AXIOMS = "@AXIOMS@"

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
    if AXIOMS:
        print(f"'{name}' depends on axioms: [{AXIOMS}]")
    else:
        print(f"'{name}' does not depend on any axioms")
    statement = STATEMENTS.get(name, "True")
    if MODE == "wrong":
        statement = statement + " tweaked"
    print(f"{path}:3:0: information: {name} : {statement}")
sys.exit(0)
'''


def make_toolchain(tmp_path: Path, mode: str = "pass", axioms: str = "") -> Path:
    """A fake installed Lean release: pinned version string, canned reports."""
    statements = tmp_path / "statements.json"
    statements.write_text(
        json.dumps(bench.load_holdout(), ensure_ascii=False), encoding="utf-8",
    )
    lean_dir = tmp_path / f"lean-{mode}-{axioms or 'clean'}"
    (lean_dir / "bin").mkdir(parents=True)
    (lean_dir / "lib" / "lean").mkdir(parents=True)
    (lean_dir / "lib" / "lean" / "Init.olean").write_text("", encoding="utf-8")
    binary = lean_dir / "bin" / "lean"
    script = (
        FAKE_LEAN
        .replace("@STATEMENTS@", str(statements))
        .replace("@MODE@", mode)
        .replace("@AXIOMS@", axioms)
        .replace("@BUILD@", BUILD)
    )
    binary.write_text(script, encoding="utf-8")
    binary.chmod(binary.stat().st_mode | stat.S_IEXEC)
    return binary


def candidate_source(name: str) -> str:
    return (
        f"theorem {name} : Placeholder := proof\n"
        f"#print axioms {name}\n"
        f"#check @{name}\n"
    )


def make_candidates(tmp_path: Path, names: list[str]) -> Path:
    out = tmp_path / "candidates"
    out.mkdir()
    for name in names:
        (out / f"{name}.lean").write_text(candidate_source(name), encoding="utf-8")
    return out


def score(
    tmp_path: Path, candidates: Path, lean: Path, only: set[str] | None = None,
) -> tuple[dict, int]:
    return bench.run_benchmark(
        endpoint=None,
        model=None,
        candidates_dir=candidates,
        only=only,
        api_key=None,
        lean=str(lean),
        request_timeout_s=5.0,
        kernel_timeout_ms=1000,
    )


# --- held-out index -----------------------------------------------------------

def test_holdout_index_loads_the_fixed_set():
    tasks = bench.load_holdout()
    assert len(tasks) == 10
    assert list(tasks) == sorted(tasks)
    assert "kernel_zero_add" in tasks and "bitxor_assoc" in tasks


def test_holdout_index_rejects_a_tampered_index(tmp_path):
    bad = tmp_path / "index.json"
    bad.write_text(json.dumps({"coreglass_ref": "x", "statements": {}}), encoding="utf-8")
    with pytest.raises(bench.BenchmarkConfigError):
        bench.load_holdout(bad)


def test_fixture_directories_match_the_holdout_set():
    holdout = set(bench.load_holdout())
    assert {p.stem for p in (FIXTURES / "good").glob("*.lean")} == holdout
    for split in ("wrong", "sorry", "axiom"):
        assert {p.stem for p in (FIXTURES / split).glob("*.lean")} == {"kernel_zero_add"}


# --- candidate extraction -----------------------------------------------------

def test_extract_prefers_lean_fence():
    text = "Sure:\n```lean\ntheorem a : True := trivial\n```\nenjoy"
    assert bench._extract_lean(text) == "theorem a : True := trivial"


def test_extract_falls_back_to_any_fence_then_raw():
    assert bench._extract_lean("```\ntheorem a : True := trivial\n```") == "theorem a : True := trivial"
    assert bench._extract_lean("theorem a : True := trivial") == "theorem a : True := trivial"
    assert bench._extract_lean("no source here") == "no source here"


# --- verdict arithmetic on the fake toolchain ---------------------------------

def test_candidates_pass_and_skips_never_count(tmp_path):
    lean = make_toolchain(tmp_path)
    candidates = make_candidates(tmp_path, ["kernel_zero_add", "bitxor_comm"])
    receipt, code = score(tmp_path, candidates, lean)
    assert code == 1  # incomplete: the other 8 theorems were skipped
    assert receipt["verdict"] == "INCOMPLETE"
    assert receipt["n_pass"] == 2 and receipt["n_skipped"] == 8
    assert receipt["pass_rate"] == 0.2
    passed = {r["name"] for r in receipt["theorems"] if r["verdict"] == "pass"}
    assert passed == {"kernel_zero_add", "bitxor_comm"}
    skipped = {r["name"] for r in receipt["theorems"] if r["verdict"] == "skipped"}
    assert len(skipped) == 8


def test_complete_run_with_every_theorem_passing(tmp_path):
    lean = make_toolchain(tmp_path)
    candidates = make_candidates(tmp_path, list(bench.load_holdout()))
    receipt, code = score(tmp_path, candidates, lean)
    assert code == 0
    assert receipt["verdict"] == "COMPLETE"
    assert receipt["n_pass"] == 10 and receipt["pass_rate"] == 1.0


def test_wrong_statement_is_failed_not_passed(tmp_path):
    lean = make_toolchain(tmp_path, mode="wrong")
    candidates = make_candidates(tmp_path, ["kernel_zero_add", "bitxor_comm"])
    receipt, code = score(tmp_path, candidates, lean)
    assert code == 1 and receipt["n_pass"] == 0 and receipt["pass_rate"] == 0.0
    for record in receipt["theorems"]:
        if record["verdict"] == "failed":
            assert record["kernel_status"] == "failed"
            assert "statement" in record["detail"]


def test_added_axiom_is_failed_not_passed(tmp_path):
    lean = make_toolchain(tmp_path, axioms="kernelZeroAddMagic")
    candidates = make_candidates(tmp_path, ["kernel_zero_add"])
    receipt, _code = score(tmp_path, candidates, lean)
    assert receipt["n_pass"] == 0 and receipt["pass_rate"] == 0.0
    record = next(r for r in receipt["theorems"] if r["name"] == "kernel_zero_add")
    assert record["verdict"] == "failed" and record["kernel_status"] == "failed"
    assert "kernelZeroAddMagic" in record["detail"]


def test_kernel_rejection_is_failed_not_passed(tmp_path):
    lean = make_toolchain(tmp_path, mode="fail")
    candidates = make_candidates(tmp_path, ["kernel_zero_add"])
    receipt, _code = score(tmp_path, candidates, lean)
    record = next(r for r in receipt["theorems"] if r["name"] == "kernel_zero_add")
    assert record["verdict"] == "failed" and record["kernel_status"] == "failed"
    assert receipt["n_pass"] == 0 and receipt["pass_rate"] == 0.0


def test_missing_candidate_file_is_skipped(tmp_path):
    lean = make_toolchain(tmp_path)
    candidates = make_candidates(tmp_path, ["kernel_zero_add"])
    (candidates / "not_a_holdout_theorem.lean").write_text("ignored", encoding="utf-8")
    receipt, _code = score(tmp_path, candidates, lean)
    record = next(r for r in receipt["theorems"] if r["name"] == "bitxor_comm")
    assert record["verdict"] == "skipped" and record["kernel_status"] == "no_candidate"
    assert record["candidate_sha256"] is None


def test_only_selection_skips_the_rest(tmp_path):
    lean = make_toolchain(tmp_path)
    candidates = make_candidates(tmp_path, ["kernel_zero_add", "bitxor_comm"])
    receipt, _code = score(tmp_path, candidates, lean, only={"kernel_zero_add"})
    by_name = {r["name"]: r["verdict"] for r in receipt["theorems"]}
    assert by_name["kernel_zero_add"] == "pass"
    assert by_name["bitxor_comm"] == "skipped"
    assert receipt["pass_rate"] == 0.1


def test_receipt_is_sealed_with_a_payload_digest(tmp_path):
    lean = make_toolchain(tmp_path)
    candidates = make_candidates(tmp_path, ["kernel_zero_add"])
    receipt, _code = score(tmp_path, candidates, lean)
    assert receipt["schema"] == "lean-holdout-benchmark/1"
    assert receipt["lean"]["version"] == BUILD
    assert receipt["lean"]["pinned"] == "4.5.0"
    assert lksp.payload_digest(receipt) == receipt["payload_sha256"]


def test_missing_toolchain_is_inconclusive(tmp_path):
    receipt, code = bench.run_benchmark(
        endpoint=None, model=None, candidates_dir=tmp_path, only=None,
        api_key=None, lean=str(tmp_path / "nope" / "lean"),
        request_timeout_s=1.0, kernel_timeout_ms=100,
    )
    assert receipt == {} and code == 3


def test_main_rejects_endpoint_without_model(tmp_path):
    assert bench.main(["--endpoint", "http://127.0.0.1:9", "--out", str(tmp_path / "r.json")]) == 2


def test_main_rejects_unknown_only_names(tmp_path):
    assert bench.main([
        "--candidates-dir", str(tmp_path), "--only", "not_a_holdout_theorem",
        "--out", str(tmp_path / "r.json"),
    ]) == 2


# --- endpoint mode ------------------------------------------------------------

class _Handler(BaseHTTPRequestHandler):
    mode = "pass"

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length))
        if self.mode == "error":
            self.send_response(500)
            self.end_headers()
            self.wfile.write(b"endpoint exploded")
            return
        prompt = body["messages"][0]["content"]
        import re
        name = re.search(r"- ([A-Za-z_]\w*) :", prompt).group(1)
        source = candidate_source(name)
        payload = json.dumps(
            {"choices": [{"message": {"content": f"```lean\n{source}```"}}]},
        ).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *_args):
        pass


@pytest.fixture
def endpoint_server():
    server = HTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}/v1"
    server.shutdown()
    server.server_close()


def test_endpoint_pass_is_scored_by_the_kernel(tmp_path, endpoint_server):
    lean = make_toolchain(tmp_path)
    receipt, code = bench.run_benchmark(
        endpoint=endpoint_server, model="fake", candidates_dir=None, only=None,
        api_key=None, lean=str(lean), request_timeout_s=5.0, kernel_timeout_ms=1000,
    )
    assert code == 0
    assert receipt["mode"] == "endpoint" and receipt["verdict"] == "COMPLETE"
    assert receipt["n_pass"] == 10 and receipt["endpoint"]["model"] == "fake"
    assert all(r["candidate_sha256"] for r in receipt["theorems"])


def test_endpoint_error_never_counts_as_a_pass(tmp_path, endpoint_server):
    lean = make_toolchain(tmp_path)
    _Handler.mode = "error"
    try:
        receipt, code = bench.run_benchmark(
            endpoint=endpoint_server, model="fake", candidates_dir=None, only=None,
            api_key=None, lean=str(lean), request_timeout_s=5.0, kernel_timeout_ms=1000,
        )
    finally:
        _Handler.mode = "pass"
    assert code == 1
    assert receipt["verdict"] == "INCOMPLETE"
    assert receipt["n_error"] == 10 and receipt["n_pass"] == 0
    assert receipt["pass_rate"] == 0.0
    assert all(r["kernel_status"] == "endpoint_error" for r in receipt["theorems"])


# --- leak checker -------------------------------------------------------------

def dataset_row(**overrides) -> dict:
    row = {
        "schema": "lean-spec-sft/1",
        "id": "add-zero-right",
        "split": "training",
        "messages": [
            {"role": "user", "content": "Write a self-contained Lean 4 proof.\n\n- add_zero_right : ∀ (n : Nat), n + 0 = n"},
            {"role": "assistant", "content": "theorem add_zero_right (n : Nat) : n + 0 = n := rfl\n"},
        ],
        "proof_receipt": {
            "theorems": {
                "add_zero_right": {"statement": "∀ (n : Nat), n + 0 = n", "kernel_statement": ""},
            },
        },
    }
    row.update(overrides)
    return row


HOLDOUT_IDS = {exporter._key(name) for name in bench.load_holdout()}
HOLDOUT_STATEMENTS = {lksp.normalize_statement(t) for t in bench.load_holdout().values()}


def test_row_leaks_detect_identity_statement_and_mentions():
    assert not leak.row_leaks(dataset_row(), HOLDOUT_IDS, HOLDOUT_STATEMENTS)
    assert leak.row_leaks(dataset_row(id="kernel-zero-add"), HOLDOUT_IDS, HOLDOUT_STATEMENTS)
    restated = dataset_row()
    restated["proof_receipt"]["theorems"]["kernel_zero_add"] = {
        "statement": "∀ (n : Nat), 0 + n = n", "kernel_statement": "",
    }
    assert leak.row_leaks(restated, HOLDOUT_IDS, HOLDOUT_STATEMENTS)
    kernel_pinned = dataset_row()
    kernel_pinned["proof_receipt"]["theorems"]["add_zero_right"]["kernel_statement"] = (
        "∀ (n : Nat), 0 + n = n"
    )
    assert leak.row_leaks(kernel_pinned, HOLDOUT_IDS, HOLDOUT_STATEMENTS)
    in_message = dataset_row()
    in_message["messages"][0]["content"] = (
        "Required theorem types:\n- kernel_add_comm : ∀ (a b : Nat), a + b = b + a"
    )
    assert leak.row_leaks(in_message, HOLDOUT_IDS, HOLDOUT_STATEMENTS)
    fragment = dataset_row()
    fragment["messages"][1]["content"] = (
        "theorem helper (a b : Nat) : a + b = b + a := Nat.add_comm a b\n"
        "#print axioms helper\n#check @helper\n"
    )
    assert not leak.row_leaks(fragment, HOLDOUT_IDS, HOLDOUT_STATEMENTS)


def test_row_leaks_flag_any_mention_of_a_holdout_name():
    # Any occurrence of a holdout name anywhere in the dataset is
    # contamination — prose, comments and code strings included.
    prose = dataset_row()
    prose["messages"][0]["content"] = (
        "Prove the spec. Note: unlike kernel_zero_add, this one is training data."
    )
    assert leak.row_leaks(prose, HOLDOUT_IDS, HOLDOUT_STATEMENTS)
    comment = dataset_row()
    comment["messages"][1]["content"] = (
        "/- unlike the held-out kernel_zero_add problem -/\n"
        "theorem add_zero_right (n : Nat) : n + 0 = n := rfl\n"
        "#print axioms add_zero_right\n#check @add_zero_right\n"
    )
    assert leak.row_leaks(comment, HOLDOUT_IDS, HOLDOUT_STATEMENTS)


def test_leak_checker_cli(tmp_path):
    clean = tmp_path / "clean.jsonl"
    clean.write_text(json.dumps(dataset_row()) + "\n", encoding="utf-8")
    assert leak.main(["--dataset", str(clean)]) == 0
    leaking = tmp_path / "leaking.jsonl"
    with leaking.open("w", encoding="utf-8") as handle:
        handle.write(json.dumps(dataset_row()) + "\n")
        handle.write(json.dumps(dataset_row(id="kernel-zero-add")) + "\n")
    assert leak.main(["--dataset", str(leaking)]) == 1
    broken = tmp_path / "broken.jsonl"
    broken.write_text("{not json}\n", encoding="utf-8")
    assert leak.main(["--dataset", str(broken)]) == 2


# --- the committed fixtures against the real pinned kernel --------------------

real_lean = pytest.mark.skipif(REAL_LEAN is None, reason="no Lean toolchain on PATH")


@real_lean
def test_real_kernel_passes_every_good_fixture(tmp_path):
    receipt, code = score(tmp_path, FIXTURES / "good", Path(REAL_LEAN))
    assert code == 0
    assert receipt["verdict"] == "COMPLETE" and receipt["n_pass"] == 10
    assert receipt["pass_rate"] == 1.0
    assert receipt["lean"]["version"] == exporter.LEAN_BUILD
    assert all(r["verdict"] == "pass" and not r["detail"] for r in receipt["theorems"])


@real_lean
def test_real_kernel_fails_the_negative_fixtures(tmp_path):
    expected_kernel_status = {"wrong": "failed", "sorry": "refused", "axiom": "refused"}
    for split, kernel_status in expected_kernel_status.items():
        receipt, code = score(tmp_path, FIXTURES / split, Path(REAL_LEAN))
        assert code == 1
        assert receipt["verdict"] == "INCOMPLETE"
        assert receipt["n_pass"] == 0 and receipt["n_error"] == 0 and receipt["n_skipped"] == 9
        assert receipt["pass_rate"] == 0.0
        record = next(r for r in receipt["theorems"] if r["name"] == "kernel_zero_add")
        assert record["verdict"] == "failed"
        assert record["kernel_status"] == kernel_status, record["detail"]
        if split == "sorry":
            assert "sorry" in record["detail"]
        if split == "axiom":
            assert "axiom" in record["detail"]


@real_lean
def test_real_kernel_cli_exit_codes_and_receipt(tmp_path):
    out = tmp_path / "good-receipt.json"
    assert bench.main([
        "--candidates-dir", str(FIXTURES / "good"), "--out", str(out), "--lean", REAL_LEAN,
    ]) == 0
    receipt = json.loads(out.read_text(encoding="utf-8"))
    assert lksp.payload_digest(receipt) == receipt["payload_sha256"]
    negative = tmp_path / "sorry-receipt.json"
    assert bench.main([
        "--candidates-dir", str(FIXTURES / "sorry"), "--out", str(negative), "--lean", REAL_LEAN,
    ]) == 1


@real_lean
def test_real_exported_fixture_dataset_has_no_holdout_leak(tmp_path):
    out = tmp_path / "rows.jsonl"
    result = exporter.export(REPO / "tests/fixtures/lean_sft_export/accepted/manifest.json", out, REAL_LEAN)
    assert result["rows"] == 1
    assert leak.main(["--dataset", str(out)]) == 0
    with out.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(dataset_row(id="kernel-zero-add")) + "\n")
    assert leak.main(["--dataset", str(out)]) == 1
