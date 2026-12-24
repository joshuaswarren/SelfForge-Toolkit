"""Budget CDF and checkpoint selection from paired multi-effort evals."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import gen7_checkpoint_select as sel  # noqa: E402
from gen7_checkpoint_select import Attempt, Setting  # noqa: E402

SETTINGS = [(b, e) for b in ("terminal-bench-2.1", "swe-bench-pro") for e in sel.EFFORTS]


def published(deltas, tokens=0.8, tools=0.9, lo=-10.0, hi=5.0):
    """Six settings with the given solve-rate changes; a scalar ratio applies to all six."""
    tokens = tokens if isinstance(tokens, tuple) else (tokens,) * 6
    tools = tools if isinstance(tools, tuple) else (tools,) * 6
    return [Setting(b, e, 80, 0.95, d, lo, hi, 60, tok, tool)
            for (b, e), d, tok, tool in zip(SETTINGS, deltas, tokens, tools, strict=True)]


def with_worst(mean, worst):
    """Only the mean and the worst of the six changes were published; spread the rest evenly."""
    return (worst, *((6 * mean - worst) / 5,) * 5)


OPENCODE = {
    "step-120": published(with_worst(-1.4, -7.2)),
    "step-130": published(with_worst(-1.1, -7.2)),
    "step-140": published((-3.0, -1.4, 2.4, -2.6, -2.6, 1.3), (.55, .58, .70, .72, .66, .76),
                          (.87, .80, .88, .90, .85, .91)),
    "step-150": published(with_worst(-2.5, -5.9)),
}
PI_140 = published((-4.5, 1.4, 1.6, -1.0, 0.0, 0.0), (.91, .90, .89, .67, .72, .81),
                   (.93, .92, .92, .87, .83, .91))


def test_opencode_release_step_140():
    out = sel.select(OPENCODE, "compression")
    assert out["chosen"] == "step-140"
    row = out["candidates"]["step-140"]
    assert row["mean_delta"] == pytest.approx(-0.98, abs=0.01)
    assert row["worst_delta"] == -3.0
    assert row["mean_token_ratio"] == pytest.approx(0.66, abs=0.01)
    assert all(out["candidates"][s]["refused"] for s in ("step-120", "step-130", "step-150"))


@pytest.mark.parametrize("tools_100", [0.95, 1.0])
def test_pi_release_step_140_whether_or_not_step_100_saves_tool_calls(tools_100):
    # Step 100 has the better mean (+0.7) but saves fewer tokens. Its per-setting numbers
    # were not published, so both cases must lead to the released step.
    runs = {"step-100": published((0.7,) * 6, 0.88, tools_100), "step-120": published((-12.8,) * 6, 0.72),
            "step-140": PI_140, "step-150": published(with_worst(-1.0, -7.8), 0.79)}
    out = sel.select(runs, "compression")
    assert out["chosen"] == "step-140"
    assert bool(out["candidates"]["step-100"]["refused"]) is (tools_100 == 1.0)


def test_modes_rank_the_same_checkpoints_differently():
    runs = {"accurate": published((1.0,) * 6, 0.95), "short": published((0.0,) * 6, 0.7),
            "too-far": published((-0.6,) * 6, 0.5), "longer": published((2.0,) * 6, 1.1)}
    assert sel.select(runs, "compression")["chosen"] == "short"
    assert sel.select(runs, "compression", tie_points=2.0)["chosen"] == "too-far"
    assert sel.select(runs, "compression", tie_points=0.0)["chosen"] == "accurate"
    # Capability may spend more tokens.
    assert sel.select(runs, "capability")["chosen"] == "longer"
    even = {"spiky": published(with_worst(1.0, -4.0)), "even": published((1.0,) * 6)}
    assert sel.select(even, "capability")["chosen"] == "even"
    # The mean decides first; the worst drop only breaks a tie.
    even["best-mean"] = published(with_worst(1.5, -4.5))
    assert sel.select(even, "capability")["chosen"] == "best-mean"
    with pytest.raises(ValueError, match="mode"):
        sel.select(runs, "speed")


@pytest.mark.parametrize("change,reason", [
    ({"delta": -5.1}, "solve rate -5.1 points"),
    ({"lo": -4.0, "hi": -0.1}, "below zero"),
    ({"coverage": 0.89}, "graded"),
    ({"tasks": 0, "coverage": 0.0, "delta": None, "lo": None, "hi": None}, "graded"),
    ({"token_ratio": 1.0}, "no saving in output tokens"),
    ({"tool_ratio": None}, "no saving in tool calls"),
])
def test_one_bad_setting_refuses_the_checkpoint(change, reason):
    good = published((0.0,) * 6)
    assert sel.select({"ok": good}, "compression")["chosen"] == "ok"
    bad = good[:4] + [Setting(**{**good[4].__dict__, **change})] + good[5:]
    out = sel.select({"bad": bad}, "compression")
    assert out["chosen"] is None
    refused, = out["candidates"]["bad"]["refused"]
    assert refused.startswith("swe-bench-pro/high: ") and reason in refused
    if "saving" in reason:  # only compression has to save
        assert sel.select({"bad": bad}, "capability")["chosen"] == "bad"


def test_limits_are_inclusive():
    edge = published((-5.0,) * 6, hi=0.0)
    edge = [Setting(**{**s.__dict__, "coverage": 0.9}) for s in edge]
    assert sel.select({"edge": edge}, "compression")["chosen"] == "edge"


@pytest.mark.parametrize("earliest_first", [
    ["gen7-step-100", "gen7-final"],  # the 7 is no step
    ["qwen4-omp-checkpoint-90", "qwen4-omp-checkpoint-100", "qwen4-omp-best"],
    ["seed2-step-90", "seed1-step-100"],
    ["lr2e-5/checkpoint-140", "lr1e-5/checkpoint-150"],
    ["global_step90", "global_step100"],
    ["seed1-step-90", "seed2-step-90"],  # one step: the name decides
    ["90", "100", "final"],  # a bare number still counts
])
def test_a_tie_goes_to_the_earliest_step_whatever_else_the_name_holds(earliest_first):
    level = published((0.0,) * 6)
    for names in (earliest_first, earliest_first[::-1]):
        out = sel.select({name: level for name in names}, "compression")
        assert [out["chosen"], *out["tied"]] == earliest_first


def test_compare_pairs_complete_tasks_and_counts_each_shared_task_once():
    def task(*solves):
        return [Attempt(s is not None, *(s or (999_999, 999))) for s in solves]
    base = {"a": task((100, 10), (300, 30), None), "b": task((1000, 4), None, None),
            "c": task(None, None, None), "lost": task((50, 5), None, None), "half": task((1, 1))}
    cand = {"a": task((100, 10), None, None), "b": task((500, 2), (500, 2), (500, 2)),
            "c": task((7, 7), None, None), "lost": task(None, None, None),
            "half": task((1, 1), (1, 1), (1, 1)), "extra": task(None, None, None)}
    s = sel.compare(base, cand, "swe", "low", known=8)
    assert (s.tasks, s.coverage, s.shared) == (4, 0.5, 2)  # a, b, c, lost; both solve a and b
    assert s.delta == pytest.approx(100 * (-1 / 3 + 2 / 3 + 1 / 3 - 1 / 3) / 4)
    assert s.lo <= s.delta <= s.hi
    # Per task: base 200 and 1000 tokens, candidate 100 and 500. Failures and task c do not count.
    assert s.token_ratio == pytest.approx(600 / 1200)
    assert s.tool_ratio == pytest.approx((10 + 2) / (20 + 4))

    nothing = sel.compare({"c": base["c"]}, {"c": cand["c"]}, "swe", "low", known=1)
    assert (nothing.tasks, nothing.shared, nothing.token_ratio, nothing.tool_ratio) == (1, 0, None, None)
    assert sel.compare(base, {}, "swe", "low", known=5).delta is None
    free = {"a": [Attempt(True, 10, 0)] * 3}
    assert sel.compare(free, free, "swe", "low", known=1).tool_ratio is None
    with pytest.raises(ValueError, match="more than 2"):
        sel.compare(base, cand, "swe", "low", known=5, attempts_per_task=2)


def test_budget_curve_is_the_solve_cdf_over_all_attempts():
    attempts = [Attempt(True, 10, 1), Attempt(True, 30, 3), Attempt(True, 20, 8), Attempt(False, 5, 0)]
    curve = sel.budget_curve(attempts, [9, 10, 29, 30, 10**9])
    # A cheap failure is not a solve, and a budget includes its own value.
    assert list(curve["solved_within"].values()) == [0, 0.25, 0.5, 0.75, 0.75]
    assert curve["solve_rate"] == 0.75 and curve["attempts"] == 4
    assert (curve["median_solved_tokens"], curve["median_solved_tool_calls"]) == (20, 3)
    failed = sel.budget_curve([Attempt(False, 5, 0)], [10])
    assert failed["solved_within"] == {10: 0} and failed["median_solved_tokens"] is None
    with pytest.raises(ValueError):
        sel.budget_curve([], [10])


def rows(policy, tokens, *, solved=(True, True, False), skip=(), n_tasks=10):
    return [{"policy": policy, "benchmark": b, "effort": e, "task_id": f"t{t}", "attempt": i,
             "solved": s, "output_tokens": tokens * (1 + SETTINGS.index((b, e))), "tool_calls": tokens // 100}
            for b, e in SETTINGS for t in range(n_tasks) if (b, e, t) not in skip
            for i, s in enumerate(solved)]


def run(tmp_path, capsys, data, *args):
    path = tmp_path / "attempts.jsonl"
    path.write_text("\n".join(map(json.dumps, data)) + "\n\n")
    code = sel.main(["--attempts", str(path), "--mode", "compression", *args])
    out, err = capsys.readouterr()
    return code, json.loads(out) if out else None, err


def test_cli_reports_choice_reasons_and_curves_on_common_tasks(tmp_path, capsys):
    hole = ("terminal-bench-2.1", "low", 0)
    data = (rows("base", 1000) + rows("step-100", 900) + rows("step-140", 600, skip={hole})
            + rows("step-150", 300, solved=(True, False, False)))
    code, out, _ = run(tmp_path, capsys, data, "--budgets", "600", "1000")
    assert code == 0 and out["chosen"] == "step-140"
    assert (out["schema"], out["mode"], out["base"]) == (sel.SCHEMA, "compression", "base")
    assert len(out["candidates"]["step-150"]["refused"]) == 12  # drop and interval, six times
    tb, swe = (out["candidates"]["step-140"]["budget_curves"][b] for b in ("terminal-bench-2.1", "swe-bench-pro"))
    # The task missing at low leaves the curves of every effort in that benchmark only.
    assert (tb["tasks"], tb["xhigh"]["base"]["attempts"], swe["tasks"]) == (9, 27, 10)
    assert tb["low"]["candidate"]["solved_within"] == {"600": pytest.approx(2 / 3), "1000": pytest.approx(2 / 3)}
    assert tb["low"]["base"]["solved_within"] == {"600": 0, "1000": pytest.approx(2 / 3)}
    assert tb["high"]["base"]["median_solved_tokens"] == 2000


def test_report_refuses_a_missing_setting_without_mutating_the_input():
    data = rows("base", 1000) + rows("step-10", 600)
    data += [row for row in rows("step-20", 300) if row["effort"] != "xhigh"]
    loaded = sel.load_attempts(map(json.dumps, data))
    runs = {policy: dict(settings) for policy, settings in loaded.items()}

    out = sel.report(runs, "compression", budgets=[600])
    assert out["chosen"] == "step-10"
    assert len(out["candidates"]["step-20"]["refused"]) == 2
    assert out["candidates"]["step-20"]["budget_curves"]["swe-bench-pro"] == {"tasks": 0}
    assert sel.report(loaded, "compression", budgets=[600]) == out
    assert set(loaded["step-20"]) == set(runs["step-20"]) == {key for key in SETTINGS if key[1] != "xhigh"}


def test_cli_exit_codes(tmp_path, capsys):
    base = rows("base", 1000)
    code, out, _ = run(tmp_path, capsys, base + rows("step-10", 1000))
    assert code == 1 and out["chosen"] is None
    # An effort the checkpoint never ran cannot pass on the others.
    partial = [r for r in rows("step-10", 500) if r["effort"] != "xhigh"]
    code, out, _ = run(tmp_path, capsys, base + partial)
    assert code == 1 and len(out["candidates"]["step-10"]["refused"]) == 2
    assert out["candidates"]["step-10"]["budget_curves"]["swe-bench-pro"] == {"tasks": 0}
    for bad, message in ((base, "at least one checkpoint"), (rows("step-10", 500), "'base'"),
                         ([r for r in base if r["effort"] != "low"] + partial, "no complete 'base' task"),
                         (base + base[:1], "duplicate"), ([[]], "malformed")):
        code, out, err = run(tmp_path, capsys, bad)
        assert code == 2 and out is None and message in err
    assert sel.main(["--attempts", str(tmp_path / "missing"), "--mode", "capability"]) == 2
    code, out, err = run(tmp_path, capsys, base + rows("step-10", 500), "--budgets", "1000", "-30000")
    assert code == 2 and out is None and "-30000" in err
    for flag, value, message in (
        ("--attempts-per-task", "0", "attempts_per_task"),
        ("--max-drop", "inf", "finite"),
        ("--tie-points", "inf", "finite"),
    ):
        code, out, err = run(tmp_path, capsys, base + rows("step-10", 500), flag, value)
        assert code == 2 and out is None and message in err
    runs = sel.load_attempts(map(json.dumps, base + rows("step-10", 500)))
    for budget in (float("nan"), 10.5, True):
        with pytest.raises(ValueError, match="budget"):
            sel.report(runs, "compression", budgets=[10, budget])


@pytest.mark.parametrize("change,message", [
    ({"solved": 1}, "malformed"), ({"output_tokens": -1}, "malformed"), ({"tool_calls": True}, "malformed"),
    ({"attempt": None}, "malformed"), ({"task_id": ""}, "malformed"), ({"effort": "medium"}, "medium"),
])
def test_loader_names_the_bad_line(change, message):
    good, bad = rows("base", 100)[:2]
    with pytest.raises(ValueError, match=f"line 2.*{message}"):
        sel.load_attempts([json.dumps(good), json.dumps({**bad, **change})])


def test_a_log_cut_short_is_refused_by_its_line(tmp_path, capsys):
    """A killed eval leaves half a line, and one that went on in the same file has more after it. JSON's own
    message said "line 1" for every line of the file."""
    good = [json.dumps(row) for row in rows("base", 100)[:3]]
    for lines in ([*good, good[0][:40]], [*good, good[0][:40] + good[1], good[2]]):
        with pytest.raises(ValueError, match="line 4: not JSON"):
            sel.load_attempts(lines)
    path = tmp_path / "evals.jsonl"
    path.write_text("\n".join([*good, good[0][:40]]))
    assert sel.main(["--attempts", str(path), "--mode", "capability"]) == 2
    assert "line 4: not JSON" in capsys.readouterr().err
