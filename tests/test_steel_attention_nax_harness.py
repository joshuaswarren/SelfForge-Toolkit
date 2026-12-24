"""Tests for scripts/steel_attention_nax_harness.py (Workbook #335).

Everything here is integer arithmetic on the CPU; no MLX, no GPU.
"""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import sid1_rlvr_guards as sid1
import steel_attention_nax_harness as h

SMALL_BLOCKS = [(4, 2), (2, 4), (8, 2)]


# --- C semantics and host parameters ----------------------------------------


def test_cdiv_truncates_toward_zero_where_python_floors():
    assert h.cdiv(-33, 32) == -1 and -33 // 32 == -2
    assert h.cdiv(-31, 32) == 0 and -31 // 32 == -1
    assert [h.cdiv(a, 4) for a in (-5, -4, -1, 0, 3, 4, 7)] == [-1, -1, 0, 0, 0, 1, 1]


def test_i32_wraps_like_a_32_bit_int():
    assert h.i32(h.INT_MAX) == h.INT_MAX
    assert h.i32(h.INT_MAX + 1) == -(2**31)
    assert h.i32(-(2**31) - 1) == h.INT_MAX
    assert h.i32(-5) == -5


def test_host_params_for_ragged_lengths():
    p = h.host_params(qL=70, kL=100, bq=64, bk=32)
    assert (p.NQ, p.NQ_aligned, p.qL_rem, p.align_Q) == (2, 1, 6, False)
    assert (p.NK, p.NK_aligned, p.kL_rem, p.align_K) == (4, 3, 4, False)
    assert p.qL_off == 30
    p = h.host_params(qL=64, kL=64, bq=64, bk=32)
    assert (p.NQ, p.qL_rem, p.align_Q, p.NK, p.kL_rem, p.align_K) == (1, 0, True, 2, 0, True)
    with pytest.raises(ValueError):
        h.host_params(0, 4, 4, 2)


def test_reference_is_the_documented_window():
    # 3 queries at positions 2, 3, 4 over 5 keys, window 2, not causal.
    rows = h.reference_visible(3, 5, do_causal=False, window_size=2)
    assert [h._bits(r) for r in rows] == [[1, 2, 3], [2, 3, 4], [3, 4]]
    rows = h.reference_visible(3, 5, do_causal=True, window_size=2)
    assert [h._bits(r) for r in rows] == [[1, 2], [2, 3], [3, 4]]
    rows = h.reference_visible(2, 3, do_causal=True, window_size=-1)
    assert [h._bits(r) for r in rows] == [[0, 1], [0, 1, 2]]


# --- the mirror against the definition --------------------------------------


def test_block_arithmetic_matches_definition_for_every_small_shape():
    rep = h.sweep(h.grid(9, SMALL_BLOCKS))
    assert rep.in_domain > 4000
    assert rep.mismatches_in_domain == 0, rep.first_in_domain
    assert rep.ok
    # Every key block a query block reads holds a key one of its rows sees.
    assert rep.wasted_blocks_in_domain == 0


@pytest.mark.parametrize("name", sorted(h.BLOCK_SIZES))
def test_block_arithmetic_matches_definition_at_shipped_block_sizes(name):
    bq, bk = h.BLOCK_SIZES[name]
    element_mask = "predicate" if name.startswith("steel") else "per_flag"
    lens = (9, 31, 32, 33, 64, 65, 97)
    cases = [
        h.Case(qL, kL, bq, bk, causal, window, element_mask)
        for qL in lens for kL in lens if qL <= kL
        for window in (-1, 1, 15, 16, 17, 32, 33, 64, 98)
        for causal in (False, True)
    ]
    rep = h.sweep(cases)
    assert rep.in_domain == len(cases)
    assert rep.mismatches_in_domain == 0, rep.first_in_domain
    assert rep.wasted_blocks_in_domain == 0


def test_both_element_mask_styles_agree():
    for case in h.grid(7, [(4, 2)], element_masks=("per_flag",)):
        p = h.host_params(case.qL, case.kL, case.bq, case.bk)
        kw = dict(do_causal=case.do_causal, window_size=case.window_size)
        if not h.in_kernel_domain(case.qL, case.kL, **kw):
            continue
        assert h.kernel_visible(p, element_mask="per_flag", **kw) == h.kernel_visible(
            p, element_mask="predicate", **kw)
    with pytest.raises(ValueError):
        h.kernel_visible(h.host_params(4, 4, 4, 2), do_causal=True, window_size=-1,
                         element_mask="other")


def _mutant(edit):
    """``block_plan`` with one field changed after the fact."""
    real = h.block_plan

    def plan(p, tid_x, *, do_causal, window_size, range64=False):
        base = real(p, tid_x, do_causal=do_causal, window_size=window_size, range64=range64)
        return edit(base, p, window_size)

    return plan


MUTANTS = {
    # Start the key walk one block late.
    "late start": lambda b, p, w: h.BlockPlan(
        b.q_min, b.q_max, b.kb_start + (1 if w > 0 else 0), b.kb_lim,
        b.kb_min_causal, b.kb_win_lo, b.kb_win_hi),
    # Stop one block early.
    "early stop": lambda b, p, w: h.BlockPlan(
        b.q_min, b.q_max, b.kb_start, b.kb_lim - 1, b.kb_min_causal, b.kb_win_lo, b.kb_win_hi),
    # Round the upper window edge up: the block that holds it goes unmasked.
    "hi edge rounded up": lambda b, p, w: h.BlockPlan(
        b.q_min, b.q_max, b.kb_start, b.kb_lim, b.kb_min_causal, b.kb_win_lo,
        h.cdiv(b.q_min + w + p.BK - 1, p.BK) if w > 0 else b.kb_win_hi),
    # Round the lower window edge down: same for the lower edge.
    "lo edge rounded down": lambda b, p, w: h.BlockPlan(
        b.q_min, b.q_max, b.kb_start, b.kb_lim, b.kb_min_causal,
        h.cdiv(max(0, b.q_max - w), p.BK) if w > 0 else b.kb_win_lo, b.kb_win_hi),
    # Treat the block holding the diagonal as fully visible.
    "causal edge late": lambda b, p, w: h.BlockPlan(
        b.q_min, b.q_max, b.kb_start, b.kb_lim, b.kb_min_causal + 1, b.kb_win_lo, b.kb_win_hi),
}


@pytest.mark.parametrize("range64", [False, True])
@pytest.mark.parametrize("name", sorted(MUTANTS))
def test_sweep_catches_a_planted_boundary_error(name, range64, monkeypatch):
    """The comparison is not vacuous: each off-by-one block edge is caught."""
    monkeypatch.setattr(h, "block_plan", _mutant(MUTANTS[name]))
    rep = h.sweep(h.grid(7, [(4, 2)], range64=range64))
    assert rep.mismatches_in_domain > 0
    assert not rep.ok


# --- what the host gate protects --------------------------------------------


def test_window_gate_is_what_keeps_long_queries_correct():
    """With a window and no causal mask, qL > kL would keep keys the definition
    hides. ``has_fused_kernel`` refuses those lengths, and must keep doing so
    for as long as ``q_min`` is clamped at 0."""
    case = h.Case(qL=3, kL=1, bq=4, bk=2, do_causal=False, window_size=2)
    bad = h.check_case(case)
    assert bad is not None
    # Query 0 sits at position -2: key 0 is 2 away, outside a window of 2.
    assert (bad.row, bad.extra, bad.missing) == (0, [0], [])
    assert not h.in_kernel_domain(3, 1, window_size=2, do_causal=False)
    assert h.fused_refusal(33, 9, window_size=32) == "full attention with a window needs qL <= kL"

    outside = [
        c for c in h.grid(8, SMALL_BLOCKS)
        if not h.in_kernel_domain(c.qL, c.kL, window_size=c.window_size, do_causal=c.do_causal)
    ]
    wrong = [m for m in map(h.check_case, outside) if m]
    assert wrong
    # Only that one mode goes wrong, and only by keeping too much.
    assert all(not m.case.do_causal and m.case.window_size > 0 for m in wrong)
    assert all(m.extra and not m.missing for m in wrong)


def test_fused_refusal_mirrors_the_length_tests():
    assert h.fused_refusal(64, 64) is None
    assert h.fused_refusal(64, 32) is None  # no mask: longer queries are fine
    assert h.fused_refusal(64, 32, do_causal=True) == (
        "full attention with a causal mask needs qL <= kL")
    assert h.fused_refusal(64, 32, do_causal=True, has_arr_mask=True) is None
    assert h.fused_refusal(8, 4) == "the vector kernel needs qL <= kL"
    assert h.fused_refusal(8, 4, window_size=16) == "the vector kernel needs qL <= kL"
    assert h.fused_refusal(64, 64, has_arr_mask=True, output_logsumexp=True) == (
        "the backward pass does not support an array mask")
    assert h.fused_refusal(64, 64, do_causal=True, output_logsumexp=True) is None


def test_main_refuses_a_windowed_backward_on_nax_gpus_only():
    """ml-explore/mlx#5214. The M1 Ultra gets the fused backward, the M5 Max does not."""
    nyi = "the backward pass with a window or an array mask is NYI on NAX GPUs"
    training = dict(output_logsumexp=True, revision="main")
    for call in (dict(window_size=1024, do_causal=True), dict(window_size=16), dict(has_arr_mask=True)):
        assert h.fused_refusal(4096, 4096, **call, **training, nax=True) == nyi
        assert h.fused_refusal(4096, 4096, **call, **training, nax=False) is None
        assert h.fused_refusal(4096, 4096, **call, revision="main") is None  # inference is fused on both
    assert h.fused_refusal(4096, 4096, do_causal=True, **training) is None
    assert h.fused_refusal(8, 64, **training) == "the vector attention kernel does not produce a logsumexp"
    with pytest.raises(ValueError, match="unknown revision"):
        h.fused_refusal(64, 64, revision="v0.1")


def test_hybrid_swa_layers_train_on_the_unfused_path():
    """The audit's main finding for SWA training on MLX v0.33.0: while tracing
    gradients, every sliding-window layer is refused by the fused kernels
    (the windowed backward is not implemented); global layers are not."""
    cfg = sid1.hybrid_swa_from_dict({"pattern": "3L2G", "swa_window": 1024})
    modes = sid1.attention_modes_for_stack(10, cfg)
    windows = [cfg.swa_window if m == "swa" else -1 for m in modes]
    assert windows.count(1024) == 6

    def refusals(training):
        return [
            h.fused_refusal(4096, 4096, window_size=w, do_causal=True,
                            output_logsumexp=training)
            for w in windows
        ]

    assert refusals(training=False) == [None] * 10
    assert refusals(training=True) == [
        "window support for backward attention is NYI" if m == "swa" else None
        for m in modes
    ]


# --- oversized windows --------------------------------------------------------


def test_window_near_int_max_wraps_the_key_range_without_a_causal_mask():
    """``q_max + window_size - 1`` does not fit an int: the key walk ends before
    it starts and the row attends to nothing. (Assumes two's-complement wrap;
    not run on a GPU.)"""
    p = h.host_params(64, 64, 64, 32)
    plan = h.block_plan(p, 0, do_causal=False, window_size=h.INT_MAX)
    assert plan.kb_lim < 0 == plan.kb_start
    bad = h.check_case(h.Case(64, 64, 64, 32, False, h.INT_MAX))
    assert bad is not None and bad.extra == [] and bad.missing == list(range(64))
    # The causal mask bounds the walk by q_max alone.
    assert h.check_case(h.Case(64, 64, 64, 32, True, h.INT_MAX)) is None
    # The largest window that still fits is fine.
    assert h.check_case(h.Case(64, 64, 64, 32, False, h.INT_MAX - 64 - 32 + 2)) is None
    assert h.check_case(h.Case(64, 64, 64, 32, False, h.INT_MAX - 64 - 32 + 3)) is not None


def test_main_takes_every_window_an_int_holds():
    """ml-explore/mlx#5182: the lengths and windows that wrap above are right on ``main``."""
    for less in (0, 1, 64, 93, 94, 95):
        for causal in (False, True):
            for lengths in ((64, 64), (9, 130), (65, 97)):
                case = h.Case(*lengths, 64, 32, causal, h.INT_MAX - less, range64=True)
                assert h.check_case(case) is None and h.wasted_blocks(case) == 0, case
    # A window that did not overflow reads the same key blocks on both.
    for case in h.edge_cases("nax"):
        p = h.host_params(case.qL, case.kL, case.bq, case.bk)
        for tid_x in range(p.NQ):
            old, new = (h.block_plan(p, tid_x, do_causal=case.do_causal, window_size=case.window_size, range64=wide)
                        for wide in (False, True))
            assert (old.kb_start, old.kb_lim, old.kb_win_lo) == (new.kb_start, new.kb_lim, new.kb_win_lo)
            assert min(old.kb_win_hi, p.NK) == min(new.kb_win_hi, p.NK)


def test_main_still_needs_the_length_test_of_the_host():
    """#5182 did not touch ``q_min``: finding 2 of the audit holds on ``main``."""
    assert h.check_case(h.Case(3, 1, 4, 2, False, 2, range64=True)).extra == [0]
    assert h.fused_refusal(64, 32, window_size=4, revision="main") == "full attention with a window needs qL <= kL"


def test_a_widened_key_length_shows_no_row_past_the_end():
    """The NAX host rounds ``kL`` up for causal calls on slices of a longer cache (head dim 256 and 512)."""
    for bq, bk in ((4, 2), (4, 4), (2, 4), (8, 4)):
        for kL in range(1, 14):
            for qL in range(1, kL + 1):
                for window in (-1, *range(1, kL + 2)):
                    p = h.host_params(qL, kL, bq, bk, widen=True)
                    assert p.align_K and p.qL_off == kL - qL
                    for range64 in (False, True):
                        got = h.kernel_visible(p, do_causal=True, window_size=window, range64=range64)
                        assert got == h.reference_visible(qL, kL, do_causal=True, window_size=window)


# --- the backward on main -----------------------------------------------------


def test_the_backward_skips_only_tiles_without_a_visible_key():
    report = h.sweep(h.grid(12, [(4, 2), (4, 4), (2, 4), (8, 2)], element_masks=("per_flag",)), backward=True)
    assert report.ok and report.in_domain > 5000 and report.wasted_blocks_in_domain == 0


@pytest.mark.parametrize("off", [1, -1])
def test_the_backward_sweep_catches_a_tile_edge_that_is_one_off(monkeypatch, off):
    real = h.vjp_tile_skipped

    def shifted(*args, do_causal, window_size):
        return real(*args, do_causal=do_causal, window_size=window_size + off if window_size > 1 else window_size)

    monkeypatch.setattr(h, "vjp_tile_skipped", shifted)
    report = h.sweep(h.grid(9, [(4, 2)], element_masks=("per_flag",)), backward=True)
    # A skip that comes too late only runs tiles for nothing. One that comes too early loses keys.
    if off > 0:
        assert report.ok and report.wasted_blocks_in_domain > 0
    else:
        assert report.mismatches_in_domain > 0


def test_a_window_as_long_as_the_sequences_hides_nothing():
    """So the host could drop it (``window_size = -1``) before picking a kernel."""
    for qL in range(1, 9):
        for kL in range(1, 9):
            for causal in (False, True):
                plain = h.reference_visible(qL, kL, do_causal=causal, window_size=-1)
                for window in range(1, 12):
                    same = h.reference_visible(
                        qL, kL, do_causal=causal, window_size=window) == plain
                    if h.window_is_noop(qL, kL, window):
                        assert same
                    elif not causal:
                        assert not same  # the bound is tight without a causal mask


# --- split kernel -------------------------------------------------------------


def test_split_kernel_skips_only_blocks_left_of_every_diagonal():
    for qL in range(1, 9):
        for kL in range(qL, 30):
            for bk in (2, 4, 8):
                assert h.split_kernel_visible(qL, kL, bk) == h.reference_visible(
                    qL, kL, do_causal=True, window_size=-1), (qL, kL, bk)


# --- header anchors -----------------------------------------------------------


def _synthetic_header(kernel, *, edit=None, revision="v0.33.0"):
    """A file holding each anchor the expected number of times, in a layout
    unlike the original (comments, indentation, joined lines)."""
    parts = ["// Copyright header\n#pragma once\n"]
    for name, (snippet, count) in h.anchors(kernel, revision).items():
        for i in range(count):
            body = snippet
            if edit and edit[0] == name and i == 0:
                assert edit[1] in body
                body = body.replace(edit[1], edit[2])
            lines = [ln.strip() for ln in body.strip().splitlines()]
            parts.append(f"\n  /* {name} #{i} */\n")
            parts.append("\n".join(f"      {ln}  // note" for ln in lines))
            parts.append("\n  void filler_%d();\n" % len(parts))
    return "".join(parts)


@pytest.mark.parametrize("kernel", sorted(h.ANCHORS))
def test_verify_header_ignores_layout_and_comments(kernel):
    rep = h.verify_header(_synthetic_header(kernel), kernel)
    assert rep.ok and rep.problems == [] and rep.revision == "v0.33.0"
    assert not rep.audited_revision  # same statements, but not the audited bytes
    rep = h.verify_header(_synthetic_header(kernel, revision="main"), kernel)
    assert rep.ok and rep.revision == "main"


def test_verify_header_reports_drift_from_the_closest_revision():
    kernel = "steel_attention_nax.h"
    edit = ("key range", "int64_t(q_min) + window_size", "int64_t(q_min) + window_size - 1")
    rep = h.verify_header(_synthetic_header(kernel, edit=edit, revision="main"), kernel)
    assert rep.revision == "main" and rep.problems == ["key range: expected 2 occurrence(s), found 1"]
    # One of the two kernels with the old range: no revision has that.
    half = _synthetic_header(kernel, edit=("key range", h._RANGE64, h._RANGE), revision="main")
    assert not h.verify_header(half, kernel).ok


@pytest.mark.parametrize(
    "kernel,anchor,old,new",
    [
        ("steel_attention_nax.h", "key range", "kb_start = k_min / BK;", "kb_start = (k_min + 1) / BK;"),
        ("steel_attention_nax.h", "key range", "q_min + window_size;", "q_min + window_size - 1;"),
        ("steel_attention_nax.h", "block flags", "(kb < kb_win_lo)", "(kb <= kb_win_lo)"),
        ("steel_attention_nax.h", "element mask", "(c - r) >= window_size", "(c - r) > window_size"),
        ("steel_attention_nax.h", "split skip", "params->qL_off + 1", "params->qL_off"),
        ("steel_attention.h", "predicate", "(r - c) >= window_size", "(r - c) > window_size"),
        ("steel_attention.h", "key range", "max(0, int(tid.x) * BQ", "max(1, int(tid.x) * BQ"),
    ],
)
def test_verify_header_reports_a_changed_statement(kernel, anchor, old, new):
    rep = h.verify_header(_synthetic_header(kernel, edit=(anchor, old, new)), kernel)
    assert not rep.ok
    want = h.ANCHORS[kernel][anchor][1]
    assert rep.problems == [f"{anchor}: expected {want} occurrence(s), found {want - 1}"]


def test_verify_header_reports_missing_and_extra_copies():
    rep = h.verify_header("int main() {}", "steel_attention.h")
    assert len(rep.problems) == len(h.ANCHORS["steel_attention.h"])
    doubled = _synthetic_header("steel_attention.h") * 2
    assert all("found 2" in p for p in h.verify_header(doubled, "steel_attention.h").problems)
    with pytest.raises(ValueError, match="unknown kernel file"):
        h.verify_header("", "steel_gemm.h")


def test_anchor_tables_cover_the_audited_files():
    assert set(h.ANCHORS) == set(h.AUDITED_SHA256)
    assert all(set(shas) == set(h.REVISIONS) for shas in h.AUDITED_SHA256.values())
    # Each replacement in _RANGE64 took: the 32-bit forms are gone.
    assert "auto common" not in h._RANGE64 and "int k_max" not in h._RANGE64
    assert "int64_t k_max" in h._RANGE64 and "int64_t common_k_max" in h._RANGE64
    # The two kernels of steel_attention_nax.h share the range arithmetic.
    assert h.ANCHORS["steel_attention_nax.h"]["key range"][1] == 2
    assert h.ANCHORS["steel_attention.h"]["key range"][1] == 1


# --- shapes for a hardware run --------------------------------------------------


@pytest.mark.parametrize("backend", sorted(h.BACKENDS))
def test_cover_runs_every_windowed_branch_combination(backend):
    pool = h.edge_cases(backend)
    rep = h.coverage_report(backend)
    cover = [h.Case(**c) for c in rep["cover"]]
    assert h.signatures(cover) == h.signatures(pool)
    assert len(cover) < len(pool) / 50
    for c in cover:
        # Each shape reaches a full-attention kernel on a GPU.
        assert c.qL > 8 and c.window_size > 0
        assert h.fused_refusal(c.qL, c.kL, window_size=c.window_size,
                               do_causal=c.do_causal) is None
        assert h.check_case(c) is None
    # Greedy adds a shape only when it runs something new, so the last pick
    # cannot be dropped.
    assert h.signatures(cover[:-1]) != h.signatures(pool)


def test_upstream_window_tests_leave_branch_combinations_unrun():
    """Counts quoted in docs/wb335-swa-nax-audit.md."""
    nax = h.coverage_report("nax")["by_block_size"]
    assert nax == {
        "BQ32_BK32": {"branch_combinations": 68, "run_by_upstream_window_tests": 0},
        "BQ64_BK32": {"branch_combinations": 65, "run_by_upstream_window_tests": 38},
    }
    steel = h.coverage_report("steel")["by_block_size"]
    assert steel == {
        "BQ32_BK16": {"branch_combinations": 68, "run_by_upstream_window_tests": 36},
        "BQ32_BK32": {"branch_combinations": 68, "run_by_upstream_window_tests": 9},
    }
    with pytest.raises(ValueError, match="unknown backend"):
        h.coverage_report("cuda")


def test_upstream_cases_use_the_block_sizes_of_their_head_dim():
    assert {(c.bq, c.bk, c.qL) for c in h.upstream_cases("nax")} == {(64, 32, 16), (64, 32, 2050)}
    assert {(c.bq, c.bk, c.qL) for c in h.upstream_cases("steel")} == {
        (32, 32, 16), (32, 16, 2050)}


def test_minimal_cover_takes_the_wider_shape_then_the_cheaper_one():
    assert h.minimal_cover([]) == []
    one_block = h.Case(4, 4, 4, 4, True, -1)
    three_blocks = h.Case(12, 12, 4, 4, True, -1)
    assert h.branch_signatures(one_block) < h.branch_signatures(three_blocks)
    assert h.minimal_cover([one_block, three_blocks]) == [three_blocks]
    # Same combinations: the smaller qL * kL is the one to run.
    same = [h.Case(16, 16, 4, 4, False, -1), h.Case(8, 8, 4, 4, False, -1)]
    assert h.branch_signatures(same[0]) == h.branch_signatures(same[1])
    assert h.minimal_cover(same) == [same[1]]


# --- CLI ----------------------------------------------------------------------


def test_cli_sweep_and_header_report(tmp_path, capsys):
    good = tmp_path / "steel_attention.h"
    good.write_text(_synthetic_header("steel_attention.h"))
    rc = h.main(["--sweep", "--max-len", "5", "--header", str(good), "--cover", "nax", "--json"])
    out = json.loads(capsys.readouterr().out)
    assert rc == 0
    assert out["mlx_version"] == "0.33.0"
    assert [s["ok"] for s in out["sweeps"]] == [True] * 6
    assert all(s["mismatches_in_domain"] == 0 and s["in_domain"] > 0 for s in out["sweeps"])
    assert out["headers"][0]["ok"] and not out["headers"][0]["audited_revision"]
    assert out["coverage"][0]["backend"] == "nax"


def test_cli_fails_on_drift(tmp_path, capsys):
    drifted = tmp_path / "steel_attention_nax.h"
    drifted.write_text(_synthetic_header(
        "steel_attention_nax.h", edit=("key loop", "kb < kb_lim", "kb <= kb_lim")))
    assert h.main(["--header", str(drifted)]) == 1
    text = capsys.readouterr().out
    assert "DRIFT" in text and "key loop: expected 2 occurrence(s), found 1" in text


def test_cli_text_output_and_empty_invocation(capsys):
    assert h.main(["--cover", "steel"]) == 0
    text = capsys.readouterr().out
    assert "BQ32_BK16: upstream runs 36 of 68" in text
    with pytest.raises(SystemExit):
        h.main([])


@pytest.mark.parametrize("length", ["0", "-3"])
def test_cli_refuses_a_sweep_without_a_grid(length, capsys):
    """The exhaustive grids had 0 cases and the command printed "ok" for them."""
    with pytest.raises(SystemExit) as stop:
        h.main(["--sweep", "--max-len", length])
    assert stop.value.code == 2 and "--max-len" in capsys.readouterr().err


@pytest.mark.parametrize("name, reason", [("steel_attention_nax.h", "No such file"), ("renamed.h", "unknown kernel file")])
def test_cli_tells_an_unreadable_header_from_a_drifted_one(tmp_path, name, reason, capsys):
    """Exit 1 means that the header no longer has the audited statements. A traceback exits 1 too."""
    if name == "renamed.h":
        (tmp_path / name).write_text("int x;")
    with pytest.raises(SystemExit) as stop:
        h.main(["--header", str(tmp_path / name)])
    assert stop.value.code == 2 and reason in capsys.readouterr().err
