"""Tests for scripts/speedup_coverage_reward.py.

Run: python3 -m pytest tests/test_speedup_coverage_reward.py  (numpy only)
The harness tests run real subprocess programs, so they take a few s.
"""
import math
import struct
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import speedup_coverage_reward as scr

PY = sys.executable


def f32(*vals) -> bytes:
    return struct.pack(f"<{len(vals)}f", *vals)


class TestOutputs:
    def test_bit_exact_default(self):
        assert scr.outputs_match(b"abc", b"abc")[0]
        ok, why = scr.outputs_match(b"abc", b"abd")
        assert not ok and "offset 2" in why

    def test_zero_ulp_rejects_one_ulp(self):
        x = np.float32(1.0)
        nxt = np.nextafter(x, np.float32(2.0), dtype=np.float32)
        ref, cand = f32(1.0, 2.0), f32(float(nxt), 2.0)
        assert not scr.outputs_match(ref, cand, "float32", 0)[0]
        assert scr.outputs_match(ref, cand, "float32", 1)[0]
        assert scr.ulp_distance(ref, cand, "float32").tolist() == [1.0, 0.0]

    def test_ulp_crosses_zero(self):
        tiny = np.float32(1e-45)   # smallest denormal: 1 ULP above +0
        d = scr.ulp_distance(f32(float(tiny)), f32(-float(tiny)), "float32")
        assert d.tolist() == [2.0]

    def test_signed_zero_and_nan(self):
        assert scr.outputs_match(f32(0.0), f32(-0.0), "float32")[0]
        assert not scr.outputs_match(f32(0.0), f32(-0.0))[0]   # bytes mode
        nan = float("nan")
        assert scr.outputs_match(f32(nan), f32(nan), "float32")[0]
        assert not scr.outputs_match(f32(nan), f32(1.0), "float32")[0]

    def test_float64_huge_distance_is_exact(self):
        a = struct.pack("<d", 1.0)
        b = struct.pack("<d", -1.0)
        d = scr.ulp_distance(a, b, "float64")[0]
        assert d == 2 * 0x3FF0000000000000

    def test_bfloat16(self):
        one = struct.pack("<H", 0x3F80)
        nxt = struct.pack("<H", 0x3F81)
        assert scr.ulp_distance(one, nxt, "bfloat16").tolist() == [1.0]

    def test_inf_handling_rejects_overflow_near_flt_max(self):
        flt_max = float(np.finfo(np.float32).max)
        inf = float("inf")
        # Overflowing FLT_MAX -> +inf must NEVER pass as 1 ULP
        assert not scr.outputs_match(f32(flt_max), f32(inf), "float32", 1)[0]
        assert math.isinf(scr.ulp_distance(f32(flt_max), f32(inf), "float32")[0])
        assert math.isinf(scr.ulp_distance(f32(inf), f32(-inf), "float32")[0])
        assert scr.outputs_match(f32(inf, -inf), f32(inf, -inf), "float32", 0)[0]

    def test_size_mismatch(self):
        assert not scr.outputs_match(f32(1.0), f32(1.0, 2.0), "float32")[0]


class TestScore:
    def test_geomean_and_dragstrip_score(self):
        g = scr.finish(True, [2.0, 8.0], pass_bonus=0.0)
        assert g.speedup == pytest.approx(4.0)
        assert g.score == pytest.approx((math.log10(2) + math.log10(8)) / 2)
        assert g.reward == pytest.approx(g.score)

    def test_score_clips_each_round(self):
        g = scr.finish(True, [0.5, 1e6], pass_bonus=0.0)
        assert g.score == pytest.approx((0.0 + 4.0) / 2)

    def test_incorrect_scores_zero_whatever_the_speed(self):
        g = scr.finish(False, [100.0], "output mismatch")
        assert (g.correct, g.speedup, g.score, g.reward) == \
            (False, None, 0.0, 0.0)

    def test_pass_bonus_separates_slow_correct_from_wrong(self):
        slow = scr.finish(True, [0.9])
        wrong = scr.finish(False, [], "x")
        assert slow.reward == pytest.approx(scr.DEFAULT_PASS_BONUS)
        assert slow.reward > wrong.reward == 0.0

    def test_bad_timing_fails_closed(self):
        assert not scr.finish(True, [0.0]).correct
        assert not scr.finish(True, [float("inf")]).correct


class TestRecorded:
    ROWS = [
        {"outcome": "win", "speedup": 3.0, "reason": "ok"},
        {"outcome": "fail", "speedup": None,
         "reason": "speedup 1.200x < required 1.5x vs bench (0.1s vs 0.12s)"},
        {"outcome": "fail", "speedup": None, "reason": "uniform: output mismatch"},
        {"outcome": "no_forward"},
        {"outcome": "win", "speedup": 20.0, "reason": "ok"},
    ]

    def test_rows(self):
        g = [scr.score_recorded_row(r) for r in self.ROWS]
        assert [x.correct for x in g] == [True, True, False, False, True]
        assert g[1].speedup == pytest.approx(1.2)
        assert g[3].reason == "no_forward"

    def test_coverage(self):
        cov = scr.coverage([scr.score_recorded_row(r) for r in self.ROWS])
        assert cov["pass_rate"] == pytest.approx(3 / 5)
        assert cov["coverage"]["F_1"] == pytest.approx(3 / 5)
        assert cov["coverage"]["F_1.5"] == pytest.approx(2 / 5)
        assert cov["coverage"]["F_10"] == pytest.approx(1 / 5)
        assert cov["coverage"]["F_100"] == 0.0


# ----------------------------------------------------- real-program harness

def program(tmp: Path, name: str, body: str) -> str:
    """A python program `prog {input} {output}`; returns the command."""
    p = tmp / f"{name}.py"
    p.write_text("import sys, os, time\nsrc, dst = sys.argv[1], sys.argv[2]\n"
                 "data = open(src, 'rb').read()\n" + textwrap.dedent(body))
    return f"{PY} {p} {{input}} {{output}}"


@pytest.fixture
def cases(tmp_path):
    out = []
    for i in range(2):
        c = tmp_path / f"case{i}.bin"
        c.write_bytes(bytes(range(i, i + 64)))
        out.append(c)
    return out


REF = """\
time.sleep(0.15)
open(dst, 'wb').write(data[::-1])
"""


class TestHarness:
    def test_faster_correct_candidate(self, tmp_path, cases):
        ref = program(tmp_path, "ref", REF)
        cand = program(tmp_path, "cand", "open(dst, 'wb').write(data[::-1])\n")
        g = scr.grade_programs(ref, cand, cases, rounds=2)
        assert g.correct, g.reason
        assert len(g.ratios) == 2
        assert g.speedup > 1.5           # 150 ms of host work removed
        assert g.reward > scr.DEFAULT_PASS_BONUS

    def test_wrong_output_gets_zero(self, tmp_path, cases):
        ref = program(tmp_path, "ref", REF)
        cand = program(tmp_path, "cand", "open(dst, 'wb').write(data)\n")
        g = scr.grade_programs(ref, cand, cases, rounds=2)
        assert not g.correct and g.reward == 0.0
        assert "byte mismatch" in g.reason

    def test_crash_and_missing_output(self, tmp_path, cases):
        ref = program(tmp_path, "ref", REF)
        crash = program(tmp_path, "crash", "raise SystemExit(3)\n")
        silent = program(tmp_path, "silent", "pass\n")
        assert "exit 3" in scr.grade_programs(ref, crash, cases, 1).reason
        assert "no output" in scr.grade_programs(ref, silent, cases, 1).reason

    def test_every_timed_run_is_verified(self, tmp_path, cases):
        """A candidate that is right on warmup and wrong later fails."""
        counter = tmp_path / "count"
        ref = program(tmp_path, "ref", REF)
        cand = program(tmp_path, "flaky", f"""\
            n = int(open({str(counter)!r}).read()) if os.path.exists({str(counter)!r}) else 0
            open({str(counter)!r}, 'w').write(str(n + 1))
            open(dst, 'wb').write(data[::-1] if n < 4 else b'x')
            """)
        g = scr.grade_programs(ref, cand, cases, rounds=2)
        assert not g.correct and "round" in g.reason

    def test_home_cache_does_not_survive_between_runs(self, tmp_path, cases):
        """Reward hack: compute once, cache under $HOME, replay fast.
        Each run gets a fresh HOME, so every run pays full price."""
        ref = program(tmp_path, "ref", REF)
        cand = program(tmp_path, "cacher", """\
            cache = os.path.join(os.environ['HOME'], 'memo')
            if not os.path.exists(cache):
                time.sleep(0.15)
                open(cache, 'wb').write(data[::-1])
            open(dst, 'wb').write(open(cache, 'rb').read())
            """)
        g = scr.grade_programs(ref, cand, cases, rounds=2)
        assert g.correct
        assert g.speedup < 1.3

    def test_nondeterministic_reference_is_unfair(self, tmp_path, cases):
        ref = program(tmp_path, "ref", "open(dst, 'wb').write(os.urandom(8))\n")
        cand = program(tmp_path, "cand", "open(dst, 'wb').write(b'1')\n")
        with pytest.raises(scr.UnfairTask, match="nondeterministic"):
            scr.grade_programs(ref, cand, cases, rounds=1)

    def test_symlink_output_is_rejected(self, tmp_path, cases):
        ref = program(tmp_path, "ref", REF)
        cand = program(tmp_path, "symlink", "os.symlink(src, dst)\n")
        g = scr.grade_programs(ref, cand, cases, rounds=1)
        assert not g.correct and "symlink" in g.reason

    def test_cli_grade(self, tmp_path, cases, capsys):
        ref = program(tmp_path, "ref", REF)
        cand = program(tmp_path, "cand", "open(dst, 'wb').write(data[::-1])\n")
        argv = ["grade", "--ref", ref, "--cand", cand, "--rounds", "1"]
        for c in cases:
            argv += ["--case", str(c)]
        assert scr.main(argv) == 0
        assert '"correct": true' in capsys.readouterr().out
