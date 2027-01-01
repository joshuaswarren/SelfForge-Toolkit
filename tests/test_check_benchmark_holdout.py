"""Tests for the benchmark holdout index checker.

These tests run the real pinned Lean 4.5.0 kernel on a self-contained stand-in
for the pinned Coreglass suite (same required files and theorem names). They
fail instead of skipping when ``LEAN_KERNEL_SPEC_REQUIRE_LEAN=1``, which is how
CI proves the checker's accept, drift, fix and stale-ref paths are live.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

import check_benchmark_holdout as checker  # noqa: E402
import lean_kernel_proof_gate as gate  # noqa: E402

LEAN = os.environ.get("LEAN_KERNEL_SPEC_LEAN") or shutil.which("lean")
REQUIRE = os.environ.get("LEAN_KERNEL_SPEC_REQUIRE_LEAN") == "1"
if LEAN is None and REQUIRE:
    pytest.fail("LEAN_KERNEL_SPEC_REQUIRE_LEAN=1 but no Lean toolchain is on PATH")
pytestmark = pytest.mark.skipif(LEAN is None, reason="no Lean toolchain on PATH")

# Minimal stand-ins for the pinned Coreglass benchmark files: same file names,
# same required theorem names, real kernel-checked proofs, stdlib only.
SUITE_SOURCES = {
    "01_kernel_arithmetic.lean": """
theorem kernel_zero_add (n : Nat) : 0 + n = n := Nat.zero_add n

theorem kernel_add_comm (a b : Nat) : a + b = b + a := Nat.add_comm a b

theorem kernel_add_assoc (a b c : Nat) : (a + b) + c = a + (b + c) := Nat.add_assoc a b c
""",
    "02_bit_lanes.lean": """
inductive Bit where
  | zero
  | one
  deriving DecidableEq

open Bit

def bitXor : Bit → Bit → Bit
  | zero, zero => zero
  | zero, one => one
  | one, zero => one
  | one, one => zero

theorem bitxor_comm (a b : Bit) : bitXor a b = bitXor b a := by
  cases a <;> cases b <;> rfl

theorem bitxor_self (a : Bit) : bitXor a a = zero := by
  cases a <;> rfl

theorem bitxor_zero (a : Bit) : bitXor a zero = a := by
  cases a <;> rfl

theorem bitxor_assoc (a b c : Bit) :
    bitXor (bitXor a b) c = bitXor a (bitXor b c) := by
  cases a <;> cases b <;> cases c <;> rfl
""",
    "03_memory_bounds.lean": """
def clampIndex (i n : Nat) : Nat :=
  if i < n then i else 0

def wrapIndex (i n : Nat) : Nat :=
  i % n

theorem clamp_index_in_bounds (i n : Nat) (hn : 0 < n) :
    clampIndex i n < n := by
  unfold clampIndex
  split
  · rename_i h
    exact h
  · exact hn

theorem wrap_index_in_bounds (i n : Nat) (hn : 0 < n) :
    wrapIndex i n < n := by
  unfold wrapIndex
  exact Nat.mod_lt i hn

theorem clamp_index_zero_when_empty (i : Nat) : clampIndex i 0 = 0 := by
  unfold clampIndex
  exact if_neg (Nat.not_lt_zero i)
""",
}


@pytest.fixture
def suite(tmp_path: Path) -> Path:
    suite = tmp_path / "proofs" / "lean"
    suite.mkdir(parents=True)
    for name, source in SUITE_SOURCES.items():
        (suite / name).write_text(source.lstrip(), encoding="utf-8")
    return suite


def kernel_index(suite: Path) -> dict:
    return {
        "coreglass_ref": gate.COREGLASS_REF,
        "statements": checker.printed_statements(suite, LEAN),
    }


def run_checker(suite: Path, index_path: Path, *extra: str) -> int:
    return checker.main(["--suite", str(suite), "--lean", LEAN, "--index", str(index_path), *extra])


def test_checker_accepts_an_index_matching_kernel_output(suite, tmp_path):
    index_path = tmp_path / "holdout.json"
    index_path.write_text(json.dumps(kernel_index(suite)), encoding="utf-8")

    assert run_checker(suite, index_path) == 0


def test_checker_fails_on_transcription_drift(suite, tmp_path):
    index = kernel_index(suite)
    index["statements"]["kernel_zero_add"] = "∀ (n : Nat), 0 + n = 1"
    index_path = tmp_path / "holdout.json"
    index_path.write_text(json.dumps(index), encoding="utf-8")
    before = index_path.read_text(encoding="utf-8")

    assert run_checker(suite, index_path) == 1
    # A plain check never edits the committed index.
    assert index_path.read_text(encoding="utf-8") == before


def test_fix_rewrites_the_index_from_kernel_output(suite, tmp_path):
    index = kernel_index(suite)
    index["statements"]["bitxor_comm"] = "∀ (a b : Bit), bitXor a b = bitXor a"
    index_path = tmp_path / "holdout.json"
    index_path.write_text(json.dumps(index), encoding="utf-8")

    assert run_checker(suite, index_path, "--fix") == 0
    assert json.loads(index_path.read_text(encoding="utf-8")) == kernel_index(suite)
    assert run_checker(suite, index_path) == 0


def test_checker_fails_on_a_stale_coreglass_ref(suite, tmp_path):
    index = kernel_index(suite)
    index["coreglass_ref"] = "0" * 40
    index_path = tmp_path / "holdout.json"
    index_path.write_text(json.dumps(index), encoding="utf-8")

    assert run_checker(suite, index_path) == 1


def test_checker_fails_on_missing_and_extra_names(suite, tmp_path):
    index = kernel_index(suite)
    del index["statements"]["wrap_index_in_bounds"]
    index["statements"]["not_a_benchmark_theorem"] = "True"
    index_path = tmp_path / "holdout.json"
    index_path.write_text(json.dumps(index), encoding="utf-8")

    assert run_checker(suite, index_path) == 1
