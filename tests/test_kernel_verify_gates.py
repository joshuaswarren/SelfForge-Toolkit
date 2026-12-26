"""Tests for scripts/kernel_verify_gates.py (wxray 4-gate port).

The bounds gate hands the candidate a raw (addr, length) pointer contract,
matching wxray's C kernels; overruns are exercised with ctypes writes.
"""
from __future__ import annotations

import json
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

_SCRIPTS_DIR = str(Path(__file__).resolve().parent.parent / "scripts")
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)


def _run_gate_in_subprocess(snippet: str, timeout: float = 120.0) -> dict:
    """Run a verify-gates call in a fresh interpreter and return its report.

    check_bounds/verify_kernel isolate the candidate with fork(). Forking
    from the pytest parent is hazardous on CI: by the time this file runs,
    the suite holds live C-extension threads and at-fork handlers (tqdm
    monitor, torch/OpenMP arenas) that can corrupt the parent's heap —
    the hosted runner died with a SIGSEGV in unrelated code minutes after
    a deliberately-crashed child. A clean subprocess inherits none of that
    state, so the crash contract stays fully exercised while pytest's own
    process can never receive the signal."""
    script = (
        "import ctypes, json, sys\n"
        f"sys.path.insert(0, {_SCRIPTS_DIR!r})\n"
        "from kernel_verify_gates import check_bounds, verify_kernel\n"
        f"{textwrap.dedent(snippet).rstrip()}\n"
        'print("REPORT_JSON=" + json.dumps(report))\n'
    )
    r = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True, text=True, timeout=timeout,
    )
    assert r.returncode == 0, f"gate subprocess died:\n{r.stderr[-2000:]}"
    line = next(ln for ln in r.stdout.splitlines() if ln.startswith("REPORT_JSON="))
    return json.loads(line[len("REPORT_JSON="):])


from kernel_verify_gates import (
    cold_copy_bandwidth,
    guarded_buffer,
    roofline_pct,
    sha256_parity,
)


def test_guard_page_allocates_user_len_with_guard_page():
    mm, view, offset = guarded_buffer(64)
    try:
        # the usable region ends exactly at the guard boundary (page 4096)
        assert offset == 4096 - 64 and len(view) == 64
        view[:64] = b"a" * 64  # in-bounds write is fine
    finally:
        view.release()
        mm.close()


def test_check_bounds_catches_guard_page_overrun():
    """A candidate that writes one byte past its length faults on the
    PROT_NONE guard page; the fork-isolated grader reports it as a fail."""
    report = _run_gate_in_subprocess("""\
        def overrunner(addr, length):  # pragma: no cover - runs in the child
            ctypes.memset(addr, 0xAA, length + 64)  # crosses the guard page
        report = check_bounds(overrunner, user_len=64, timeout=15.0)
    """)
    assert report["pass"] is False
    assert "crashed" in report["detail"]


def test_check_bounds_passes_in_bounds_memset():
    report = _run_gate_in_subprocess("""\
        def in_bounds(addr, length):  # pragma: no cover - runs in the child
            ctypes.memset(addr, 0x41, length)
        report = check_bounds(in_bounds, user_len=1024, timeout=15.0)
    """)
    assert report["pass"] is True


def test_parity_bit_exact_and_mismatch():
    ok = sha256_parity(bytes.upper, bytes.upper, [b"abc", b"xyz"])
    assert ok["pass"] and ok["payloads"] == 2
    bad = sha256_parity(bytes.upper, bytes.lower, [b"abc"])
    assert not bad["pass"] and bad["mismatches"] == [0]


def test_cold_ring_bandwidth_is_positive_and_sane():
    bw = cold_copy_bandwidth(ring_bytes=256 << 20, rounds=1)
    # DRAM copy on any 2020s machine is >= 1 GB/s; python slice-copy is
    # slower than memmove but should stay above 100 MB/s.
    assert 1e8 < bw < 1e11


def test_cold_ring_rejects_warm_sizes():
    with pytest.raises(ValueError):
        cold_copy_bandwidth(ring_bytes=4 << 20)


def test_roofline_pct_refuses_a_broken_reference_bandwidth():
    # the reuse path divided by ref_bw unguarded: 0 was a raw
    # ZeroDivisionError, and a negative or non-finite value put a negative
    # or NaN percentage into the gate report
    bw = 4e9
    for bad in (0, -bw, float("nan"), float("inf"), True, "4e9"):
        with pytest.raises(ValueError):
            roofline_pct(bw * 0.5, ref_bw=bad)


def test_roofline_pct_refuses_a_broken_achieved_value():
    for bad in (0, -1.0, float("nan"), float("inf"), False):
        with pytest.raises(ValueError):
            roofline_pct(bad, ref_bw=4e9)


def test_roofline_pct_reuse_path_still_scales_exactly():
    bw = 4e9
    assert roofline_pct(bw * 0.5, ref_bw=bw) == 50.0
    assert roofline_pct(bw * 1.25, ref_bw=bw) == 125.0


def test_roofline_pct_bounds():
    bw = cold_copy_bandwidth(rounds=1)
    assert roofline_pct(bw * 0.5, ref_bw=bw) == pytest.approx(50.0, abs=0.1)
    with pytest.raises(ValueError):
        roofline_pct(-1)


def test_verify_kernel_end_to_end():
    rep = _run_gate_in_subprocess(
        "report = verify_kernel(bytes.upper, b\"hello gates\", b\"HELLO GATES\")"
    )
    assert rep["schema"] == "kernel-verify-gates/1"
    assert rep["pass"] is True
    assert rep["roofline_pct"] is not None and 0 < rep["roofline_pct"] < 200
    assert {g["gate"] for g in rep["gates"]} >= {"bounds", "parity"}


@pytest.mark.parametrize("fault", ["ctypes.string_at(0)", "raise ValueError('bad input')", "os._exit(0)"])
def test_verify_kernel_isolates_a_fault_that_needs_the_real_input(fault):
    """The isolated run once saw only zeros, so these passed the bounds gate
    and then took the grader down on the real input."""
    rep = _run_gate_in_subprocess(f"""\
        import os
        def candidate(x):  # pragma: no cover - child body
            if x == b"boom":
                {fault}
            return x.upper()
        report = verify_kernel(candidate, b"boom", b"BOOM")
    """)
    assert rep["pass"] is False
    assert [(g["gate"], g["pass"]) for g in rep["gates"]] == [("bounds", False), ("parity", False)]


def test_verify_kernel_fails_a_candidate_that_is_wrong_on_its_first_call_only():
    """The first call is the warm-up. Its wrong answer used to be thrown away."""
    rep = _run_gate_in_subprocess("""\
        calls = []
        def candidate(x):  # pragma: no cover - child body
            calls.append(x)
            return x.upper() if len(calls) > 1 else b"JUNK"
        report = verify_kernel(candidate, b"boom", b"BOOM")
    """)
    assert rep["pass"] is False


def test_verify_kernel_never_runs_the_candidate_in_the_grader():
    rep = _run_gate_in_subprocess("""\
        import os
        grader = os.getpid()
        def candidate(x):
            if os.getpid() == grader:
                os._exit(3)
            return x.upper()
        report = verify_kernel(candidate, b"boom", b"BOOM")
    """)
    assert rep["pass"] is True and rep["achieved_bytes_per_s"] > 0


def test_verify_kernel_refuses_output_longer_than_its_input():
    rep = _run_gate_in_subprocess('report = verify_kernel(lambda x: x + b"!", b"boom", b"boom!")')
    assert rep["pass"] is False and rep["gates"][0]["pass"] is False


def test_check_bounds_fails_a_child_that_exits_before_finishing():
    report = _run_gate_in_subprocess("""\
        import os
        report = check_bounds(lambda addr, length: os._exit(0), user_len=64, timeout=15.0)
    """)
    assert report["pass"] is False and report["detail"] == "child wrote no result"


def test_verify_kernel_fails_a_wrong_answer_and_takes_an_empty_input():
    rep = _run_gate_in_subprocess("""\
        wrong = verify_kernel(bytes.lower, b"Ab", b"AB")
        empty = verify_kernel(bytes.upper, b"", b"")
        report = {"wrong": wrong["pass"], "bounds": wrong["gates"][0]["pass"], "empty": empty["pass"]}
    """)
    assert rep == {"wrong": False, "bounds": True, "empty": True}


def test_parity_over_no_payloads_is_not_a_pass():
    assert sha256_parity(bytes.upper, bytes.lower, []) == {
        "gate": "parity", "pass": False, "payloads": 0, "mismatches": []}


def test_verify_kernel_bounds_gate_catches_faulting_candidate():
    """wA regression: the bounds gate must run the CANDIDATE, not an
    internal safe helper. A candidate that memsets far past its own small
    buffer segfaults inside the forked child; verify_kernel must report the
    bounds gate failed and the overall pass as False."""
    rep = _run_gate_in_subprocess("""\
        def crasher(x: bytes) -> bytes:  # pragma: no cover - child body
            buf = ctypes.create_string_buffer(4)
            ctypes.memset(buf, 0x41, 65536)  # guaranteed overrun -> SIGSEGV
            return x.upper()
        report = verify_kernel(crasher, b"boom", b"BOOM")
    """)
    bounds = [g for g in rep["gates"] if g["gate"] == "bounds"][0]
    assert bounds["pass"] is False
    assert rep["pass"] is False
