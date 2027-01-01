"""Tests for selfforge/rd_trajectory.py and its two harvester hooks.

Run: python3 -m pytest tests/test_rd_trajectory.py -q
"""
from __future__ import annotations

import copy
import hashlib
import json
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import campaign_state as cs  # noqa: E402
import rsi3_stage_verified_wins as stager  # noqa: E402
from selfforge import rd_trajectory as rd  # noqa: E402

SHA = "0123456789abcdef0123456789abcdef01234567"
PROFILE = {"report_sha256": "ab" * 32, "counters": {"gemv_gpu_ms": 4.2, "share_pct": 61}}
DIFF = "--- a/gemv.comp\n+++ b/gemv.comp\n@@ -1 +1 @@\n-x[i]=x[i]+1.0;\n+x[i]=subgroupAdd(x[i]);\n"
MISSING = object()


def turn(**changes):
    """One RSI-1 turn that is kept: 40.0 -> 42.0 tok/s against a 1.02 bar."""
    measured = dict(
        trajectory_id="t-1", loop="rsi1", hardware_id="m4-max", commit_sha=SHA,
        hypothesis="Fuse the mask into P1", coreglass_profile=PROFILE, patch_diff=DIFF,
        bit_parity={"ok": True, "base_digest": "d1", "patch_digest": "d1"},
        matched_abba={"rounds": 4, "unit": "decode_tok_s", "higher_is_better": True,
                      "before_median": 40.0, "after_median": 42.0},
        min_speedup=1.02)
    measured.update(changes)
    return rd.build(**measured)


def abba(before, after, higher_is_better=True):
    return {"rounds": 4, "unit": "decode_tok_s" if higher_is_better else "ms",
            "higher_is_better": higher_is_better, "before_median": before, "after_median": after}


def changed(path, value):
    """A kept turn with one field replaced, added or (MISSING) removed."""
    row = copy.deepcopy(turn())
    *parents, leaf = path.split(".")
    holder = row
    for name in parents:
        holder = holder[name]
    if value is MISSING:
        del holder[leaf]
    else:
        holder[leaf] = value
    return row


# ---- the row -------------------------------------------------------------------


def test_a_measured_turn_becomes_a_conforming_row():
    row = turn()
    assert rd.validate(row) == []
    assert list(row) == ["schema", "trajectory_id", "loop", "hardware_id", "commit_sha", "hypothesis",
                         "coreglass_profile", "patch", "bit_parity", "matched_abba", "decision"]
    assert row["schema"] == "selfforge-rd-trajectory/1"
    assert row["hardware_id"] == "m4-max" and row["commit_sha"] == SHA
    assert row["hypothesis"] == {"text": "Fuse the mask into P1",
                                 "fingerprint": rd.fingerprint("fuse the  MASK into p1")}
    assert row["patch"] == {"diff": DIFF, "sha256": hashlib.sha256(DIFF.encode()).hexdigest()}
    assert row["bit_parity"] == {"ok": True, "base_digest": "d1", "patch_digest": "d1", "max_abs_err": None}
    assert (row["matched_abba"]["before_median"], row["matched_abba"]["after_median"]) == (40.0, 42.0)
    assert row["decision"] == {"verdict": "keep", "min_speedup": 1.02, "dead_end": None}
    assert rd.loads(rd.dumps(row)) == row


def test_the_documented_example_conforms():
    text = (ROOT / "docs" / "rd-trajectory.md").read_text(encoding="utf-8")
    example = text.split("```json\n", 1)[1].split("```", 1)[0]
    assert rd.loads(example)["decision"] == {"verdict": "keep", "min_speedup": 1.02, "dead_end": None}


def test_the_typed_shape_and_the_validator_name_the_same_fields():
    assert set(rd.Trajectory.__annotations__) == set(rd._ROW)
    for stage, shape in (("hypothesis", rd.Hypothesis), ("coreglass_profile", rd.CoreglassProfile),
                         ("patch", rd.Patch), ("bit_parity", rd.BitParity),
                         ("matched_abba", rd.MatchedAbba), ("decision", rd.Decision)):
        assert set(shape.__annotations__) == set(rd._STAGES[stage]), stage


@pytest.mark.parametrize("measured, verdict, dead_end", [
    (abba(40.0, 42.0), "keep", None),
    (abba(40.0, 40.8), "keep", None),                 # exactly the 1.02 bar
    (abba(40.0, 40.4), "revert", None),               # a gain, under the bar: not a dead end
    (abba(40.0, 40.0), "revert", "no_gain"),
    (abba(40.0, 39.0), "revert", "no_gain"),
    (abba(0.012, 0.0089, False), "keep", None),       # milliseconds: lower is better
    (abba(0.0089, 0.012, False), "revert", "no_gain"),
    (abba(0.0101, 0.01, False), "revert", None),
])
def test_the_measurements_fix_the_decision(measured, verdict, dead_end):
    assert turn(matched_abba=measured)["decision"] == {
        "verdict": verdict, "min_speedup": 1.02, "dead_end": dead_end}


def test_a_parity_failure_is_a_dead_end_with_no_timing():
    row = turn(bit_parity={"ok": False, "base_digest": "d1", "patch_digest": "d2"}, matched_abba=None)
    assert row["matched_abba"] is None
    assert row["decision"] == {"verdict": "revert", "min_speedup": 1.02, "dead_end": "parity_mismatch"}
    with pytest.raises(rd.TrajectoryError, match="matched_abba: must be null when parity failed"):
        turn(bit_parity={"ok": False, "base_digest": "d1", "patch_digest": "d2"})


@pytest.mark.parametrize("measured", [abba(11.8, 12.036), abba(0.102, 0.1, False)])
def test_the_bar_is_compared_in_decimals_not_floats(measured):
    before, after = measured["before_median"], measured["after_median"]
    ratio = after / before if measured["higher_is_better"] else before / after
    assert ratio < 1.02  # the float quotient falls just short of a bar the decimals meet
    assert rd.speedup(measured) == Fraction("1.02")
    assert turn(matched_abba=measured)["decision"]["verdict"] == "keep"


def test_parity_needs_evidence():
    assert turn(bit_parity={"ok": True, "max_abs_err": 0.0})["bit_parity"]["base_digest"] is None
    with pytest.raises(rd.TrajectoryError, match="bit_parity: needs both digests or max_abs_err"):
        turn(bit_parity={"ok": True})


@pytest.mark.parametrize("path, value, problem", [
    ("schema", "selfforge-rd-trajectory/2", 'schema: must be "selfforge-rd-trajectory/1"'),
    ("loop", "rsi2", "loop: must be one of rsi1, rsi3"),
    ("loop", ["rsi1"], "loop: must be one of rsi1, rsi3"),
    ("trajectory_id", "", "trajectory_id: must be a one-line label"),
    ("trajectory_id", " t-1", "trajectory_id: must be a one-line label"),
    ("hardware_id", "m4\nmax", "hardware_id: must be a one-line label"),
    ("hardware_id", 7, "hardware_id: must be a one-line label"),
    ("hardware_id", MISSING, "hardware_id: missing"),
    ("commit_sha", SHA[:12], "commit_sha: must be a full 40-character lowercase git SHA"),
    ("commit_sha", SHA.upper(), "commit_sha: must be a full 40-character lowercase git SHA"),
    ("commit_sha", SHA + "\n", "commit_sha: must be a full 40-character lowercase git SHA"),
    ("hypothesis", "fuse the mask", "hypothesis: must be an object"),
    ("hypothesis.text", "   ", "hypothesis.text: must be non-empty UTF-8 text"),
    ("hypothesis.fingerprint", "0" * 16, "hypothesis.fingerprint: is not the fingerprint of hypothesis.text"),
    ("coreglass_profile.report_sha256", "ab" * 31, "coreglass_profile.report_sha256: must be a lowercase SHA-256"),
    ("coreglass_profile.counters", {}, "coreglass_profile.counters: must map one or more"),
    ("coreglass_profile.counters", {"tok_s": True}, "coreglass_profile.counters: must map one or more"),
    ("coreglass_profile.counters", {"tok_s": "412"}, "coreglass_profile.counters: must map one or more"),
    ("coreglass_profile.counters", {"tok_s": float("nan")}, "coreglass_profile.counters: must map one or more"),
    ("patch.diff", "", "patch.diff: must be non-empty UTF-8 text"),
    ("patch.sha256", "0" * 64, "patch.sha256: is not the SHA-256 of patch.diff"),
    ("patch.target", "gemv.comp", "patch.target: unknown field"),
    ("bit_parity.ok", 1, "bit_parity.ok: must be true or false"),
    ("bit_parity.max_abs_err", -1e-9, "bit_parity.max_abs_err: must be a finite number >= 0 or null"),
    ("bit_parity.patch_digest", None, "bit_parity: base_digest and patch_digest are recorded together"),
    ("bit_parity.patch_digest", "d2", "bit_parity.ok: must say whether base_digest equals patch_digest"),
    ("matched_abba", None, "matched_abba: required when parity passed"),
    ("matched_abba.rounds", 0, "matched_abba.rounds: must be an integer >= 1"),
    ("matched_abba.rounds", True, "matched_abba.rounds: must be an integer >= 1"),
    ("matched_abba.rounds", 4.0, "matched_abba.rounds: must be an integer >= 1"),
    ("matched_abba.rounds", 10**400, "matched_abba.rounds: must be an integer >= 1"),
    ("matched_abba.unit", "", "matched_abba.unit: must be a one-line label"),
    ("matched_abba.higher_is_better", "yes", "matched_abba.higher_is_better: must be true or false"),
    ("matched_abba.before_median", 0, "matched_abba.before_median: must be a finite number > 0"),
    ("matched_abba.before_median", "40", "matched_abba.before_median: must be a finite number > 0"),
    ("matched_abba.before_median", True, "matched_abba.before_median: must be a finite number > 0"),
    ("matched_abba.after_median", float("inf"), "matched_abba.after_median: must be a finite number > 0"),
    ("matched_abba.after_median", -42.0, "matched_abba.after_median: must be a finite number > 0"),
    ("matched_abba.after_median", 10**400, "matched_abba.after_median: must be a finite number > 0"),
    ("decision.verdict", "kept", "decision.verdict: must be one of keep, revert"),
    ("decision.verdict", "revert", "decision: the measurements give verdict keep with dead_end null"),
    ("decision.dead_end", "no_gain", "decision: the measurements give verdict keep with dead_end null"),
    ("decision.dead_end", "noise", "decision.dead_end: must be null or one of parity_mismatch, no_gain"),
    ("decision.dead_end", MISSING, "decision.dead_end: missing"),
    ("decision.min_speedup", 0.99, "decision.min_speedup: must be a finite number >= 1"),
    ("decision.min_speedup", 1.5, "decision: the measurements give verdict revert with dead_end null"),
    ("extra", 1, "extra: unknown field"),
])
def test_one_wrong_field_is_named(path, value, problem):
    problems = rd.validate(changed(path, value))
    assert len(problems) == 1 and problems[0].startswith(problem), problems


def test_every_shape_problem_is_reported_at_once():
    row = changed("commit_sha", "main")
    row["matched_abba"]["rounds"] = 0
    row["note"] = "hand edit"
    assert rd.validate(row) == [
        "note: unknown field",
        "commit_sha: must be a full 40-character lowercase git SHA",
        "matched_abba.rounds: must be an integer >= 1",
    ]
    assert rd.validate([row]) == ["row: must be an object"]


def test_a_dead_end_tag_must_match_the_measurements():
    under_bar = turn(matched_abba=abba(40.0, 40.4))
    under_bar["decision"]["dead_end"] = "no_gain"
    assert rd.validate(under_bar) == ["decision: the measurements give verdict revert with dead_end null"]
    no_gain = turn(matched_abba=abba(40.0, 39.0))
    no_gain["decision"]["dead_end"] = None
    assert rd.validate(no_gain) == ['decision: the measurements give verdict revert with dead_end "no_gain"']


def test_build_names_bad_inputs_instead_of_crashing():
    with pytest.raises(rd.TrajectoryError) as caught:
        turn(hypothesis=None, patch_diff=None, bit_parity="pass", matched_abba={"rounds": 4})
    assert caught.value.problems == [
        "hypothesis.text: must be non-empty UTF-8 text",
        "hypothesis.fingerprint: must be 16 lowercase hex characters",
        "patch.diff: must be non-empty UTF-8 text",
        "patch.sha256: must be a lowercase SHA-256",
        "bit_parity: must be an object",
        "matched_abba.unit: missing",
        "matched_abba.higher_is_better: missing",
        "matched_abba.before_median: missing",
        "matched_abba.after_median: missing",
    ]


def test_the_fingerprint_is_the_campaign_dead_end_fingerprint():
    for text in ("Fuse the mask into P1", "  transpose KV\tbefore  quant ", "Ünïcode Idea"):
        assert rd.fingerprint(text) == cs.fingerprint(text)
    assert rd.fingerprint("Fuse the mask into P1") == rd.fingerprint("fuse   the MASK\ninto p1")
    assert rd.fingerprint("Fuse the mask into P1") != rd.fingerprint("Fuse the mask into P2")


# ---- JSON and files --------------------------------------------------------------


@pytest.mark.parametrize("edit, problem", [
    (lambda text: text.replace("42.0", "NaN"), "not strict JSON: NaN is not a JSON number"),
    (lambda text: text.replace("42.0", "Infinity"), "not strict JSON: Infinity is not a JSON number"),
    (lambda text: text.replace("42.0", "1e999"), "matched_abba.after_median: must be a finite number > 0"),
    (lambda text: text[:-1] + ',"loop":"rsi3"}', "not strict JSON: an object repeats a key"),
    (lambda text: text[:-1], "not strict JSON: "),
    (lambda text: text.replace("Fuse", "\\ud800Fuse"), "hypothesis.text: must be non-empty UTF-8 text"),
    (lambda text: text.replace("--- a/", "\\udfff--- a/"), "patch.diff: must be non-empty UTF-8 text"),
    (lambda text: f"[{text}]", "row: must be an object"),
])
def test_only_strict_json_is_read(edit, problem):
    with pytest.raises(rd.TrajectoryError) as caught:
        rd.loads(edit(rd.dumps(turn())))
    assert caught.value.problems[0].startswith(problem)


def test_a_file_round_trips_in_one_canonical_form(tmp_path):
    rows = [turn(), turn(trajectory_id="t-2", matched_abba=abba(40.0, 39.0))]
    path = tmp_path / "out" / "trajectories.jsonl"
    assert rd.write(path, rows) == 2
    first = path.read_bytes()
    assert first == "".join(rd.dumps(row) + "\n" for row in rows).encode()
    assert first.startswith(b'{"bit_parity":{"base_digest":"d1","max_abs_err":null,"ok":true,')
    assert rd.load(path) == rows
    rd.write(path, rd.load(path))
    assert path.read_bytes() == first


def test_write_leaves_the_file_alone_when_a_row_is_wrong(tmp_path):
    path = tmp_path / "trajectories.jsonl"
    rd.write(path, [turn()])
    before = path.read_bytes()
    with pytest.raises(rd.TrajectoryError, match=r"row 1: commit_sha: must be a full 40"):
        rd.write(path, [turn(trajectory_id="t-2"), changed("commit_sha", "main")])
    with pytest.raises(rd.TrajectoryError, match=r"row 1: trajectory_id 't-1' appears twice"):
        rd.write(path, [turn(), turn()])
    assert path.read_bytes() == before
    assert [entry.name for entry in tmp_path.iterdir()] == ["trajectories.jsonl"]


def test_load_names_the_file_and_line(tmp_path):
    path = tmp_path / "trajectories.jsonl"
    good = rd.dumps(turn())
    path.write_text(good + "\n\n" + good.replace('"rounds":4', '"rounds":0') + "\n")
    with pytest.raises(rd.TrajectoryError) as caught:
        rd.load(path)
    assert caught.value.problems == [f"{path}:3: matched_abba.rounds: must be an integer >= 1"]
    path.write_text(good + "\n" + good + "\n")
    with pytest.raises(rd.TrajectoryError, match=rf"{path}:2: trajectory_id 't-1' appears twice"):
        rd.load(path)
    path.write_text(good + "\n" + good[:40])  # a write cut short
    with pytest.raises(rd.TrajectoryError, match=rf"{path}:2: not strict JSON"):
        rd.load(path)
    path.write_bytes(b"\xff\xfe")
    with pytest.raises(rd.TrajectoryError, match="is not UTF-8 text"):
        rd.load(path)


def test_append_adds_one_row_to_a_valid_file(tmp_path):
    path = tmp_path / "campaign" / "trajectories.jsonl"
    rd.append(path, turn())
    path.write_text(path.read_text().rstrip("\n"))  # last newline lost
    rd.append(path, turn(trajectory_id="t-2"))
    assert [row["trajectory_id"] for row in rd.load(path)] == ["t-1", "t-2"]
    before = path.read_bytes()
    with pytest.raises(rd.TrajectoryError, match="trajectory_id 't-2' is already recorded"):
        rd.append(path, turn(trajectory_id="t-2"))
    with pytest.raises(rd.TrajectoryError, match="extra: unknown field"):
        rd.append(path, changed("extra", 1))
    assert path.read_bytes() == before
    path.write_text("{}\n")
    with pytest.raises(rd.TrajectoryError, match=rf"{path}:1: schema: missing"):
        rd.append(path, turn(trajectory_id="t-3"))
    assert path.read_text() == "{}\n"


def test_validate_command(tmp_path, capsys):
    good, bad = tmp_path / "good.jsonl", tmp_path / "bad.jsonl"
    rd.write(good, [turn(), turn(trajectory_id="t-2", matched_abba=abba(40.0, 39.0)),
                    turn(trajectory_id="t-3", matched_abba=abba(40.0, 40.4))])
    bad.write_text(rd.dumps(turn()).replace(SHA, "main") + "\n")
    assert rd.main(["validate", str(good)]) == 0
    assert capsys.readouterr().out == f"{good}: 3 trajectories, 1 keep, 2 revert, 1 dead ends\n"
    assert rd.main(["validate", str(good), str(bad), str(tmp_path / "absent.jsonl")]) == 1
    printed = capsys.readouterr()
    assert printed.out == f"{good}: 3 trajectories, 1 keep, 2 revert, 1 dead ends\n"
    assert printed.err == (f"{bad}:1: commit_sha: must be a full 40-character lowercase git SHA\n"
                           f"{tmp_path / 'absent.jsonl'}: No such file or directory\n")
    ran = subprocess.run([sys.executable, "-m", "selfforge.rd_trajectory", "validate", str(bad)],
                         cwd=ROOT, capture_output=True, text=True)
    assert ran.returncode == 1 and ran.stdout == "" and ":1: commit_sha:" in ran.stderr


# ---- RSI-3: the verified-win stager ------------------------------------------------

GLSL_BASE = "#version 460\nlayout(local_size_x=64) in;\nvoid main() { x[i]=x[i]+1.0; }\n"
GLSL_CAND = "#version 460\nlayout(local_size_x=64) in;\nvoid main() { x[i]=subgroupAdd(x[i]); }\n"


def harvested(**changes):
    """A Vulkan gemv win as the harvester writes it, plus the four fields only the loop knows."""
    row = {
        "trace_id": "aaa111bbb222", "op": "gemv", "backend": "vulkan", "host": "bench-host-1",
        "baseline_code": GLSL_BASE, "candidate_source": GLSL_CAND,
        "parity_pass": True, "max_abs_err": 0.0, "speedup_vs_prod": 1.35,
        "baseline_median_ms": 0.012, "cand_median_ms": 0.0089, "abba_rounds": 4,
        "hypothesis": "Sum the row with one subgroup add", "commit_sha": SHA,
        "coreglass_profile": PROFILE,
    }
    row.update(changes)
    return {key: value for key, value in row.items() if value is not MISSING}


def stage(tmp_path, rows, **options):
    traces = tmp_path / "traces.jsonl"
    traces.write_text("".join(json.dumps(row) + "\n" for row in rows))
    out = tmp_path / "trajectories.jsonl"
    manifest = stager.stage_wins([traces], tmp_path / "staged", trajectory_out=out, **options)
    return manifest, rd.load(out)


def test_the_stager_writes_a_trajectory_for_every_closed_turn(tmp_path):
    manifest, rows = stage(tmp_path, [
        harvested(),
        harvested(trace_id="reg-1", speedup_vs_prod=0.8, cand_median_ms=0.015),
        harvested(trace_id="tie-1", speedup_vs_prod=1.01, baseline_median_ms=0.0101, cand_median_ms=0.01),
        harvested(trace_id="par-1", parity_pass=False, max_abs_err=0.5),
    ])
    assert manifest["counts"]["staged"] == 1
    assert manifest["trajectories"] == {"schema": "selfforge-rd-trajectory/1",
                                        "path": str(tmp_path / "trajectories.jsonl"),
                                        "emitted": 4, "skipped": []}
    by_id = {row["trajectory_id"]: row for row in rows}
    assert list(by_id) == ["rsi3:aaa111bbb222", "rsi3:par-1", "rsi3:reg-1", "rsi3:tie-1"]
    win = by_id["rsi3:aaa111bbb222"]
    assert (win["loop"], win["hardware_id"], win["commit_sha"]) == ("rsi3", "bench-host-1", SHA)
    assert win["hypothesis"]["text"] == "Sum the row with one subgroup add"
    assert win["coreglass_profile"] == PROFILE
    assert win["bit_parity"] == {"ok": True, "base_digest": None, "patch_digest": None, "max_abs_err": 0.0}
    assert win["matched_abba"] == {"rounds": 4, "unit": "ms", "higher_is_better": False,
                                   "before_median": 0.012, "after_median": 0.0089}
    assert win["decision"] == {"verdict": "keep", "min_speedup": 1.02, "dead_end": None}
    # the same patch and medians as the staged receipt
    staged = manifest["staged"][0]
    assert win["patch"]["diff"] == (tmp_path / "staged" / staged["patch"]).read_text()
    receipt = json.loads((tmp_path / "staged" / staged["receipt"]).read_text())
    assert (receipt["abba"]["baseline_median_ms"], receipt["abba"]["candidate_median_ms"]) == (0.012, 0.0089)
    assert {key: row["decision"]["dead_end"] for key, row in by_id.items() if key != "rsi3:aaa111bbb222"} == {
        "rsi3:reg-1": "no_gain", "rsi3:tie-1": None, "rsi3:par-1": "parity_mismatch"}
    assert by_id["rsi3:par-1"]["matched_abba"] is None
    assert all(row["decision"]["verdict"] == "revert" for key, row in by_id.items() if key != "rsi3:aaa111bbb222")


def test_a_row_that_did_not_record_the_whole_loop_gets_no_trajectory(tmp_path):
    manifest, rows = stage(tmp_path, [
        harvested(trace_id="a", hypothesis=MISSING, commit_sha=MISSING, coreglass_profile=MISSING, host=MISSING),
        harvested(trace_id="b", hypothesis=""),
        harvested(trace_id="c", commit_sha="main"),
        harvested(trace_id="d", baseline_code=MISSING),
        harvested(trace_id="e", baseline_median_ms=MISSING),
        harvested(trace_id="f", max_abs_err=MISSING),
        harvested(trace_id="g", cand_median_ms=0.012),           # graded a win, timed as none
        harvested(trace_id="h"),
        harvested(trace_id="h"),                                   # the same trace exported twice
        harvested(trace_id="i", gpu="M5", host=MISSING),          # a GPU model is not a hardware id
        harvested(trace_id="j", host=MISSING, hardware_id="gpu-0042"),
    ])
    assert [row["trajectory_id"] for row in rows] == ["rsi3:h", "rsi3:j"]
    assert rows[1]["hardware_id"] == "gpu-0042"
    assert {skip["trace_id"]: skip["reason"] for skip in manifest["trajectories"]["skipped"]} == {
        "a": "missing_hypothesis+commit_sha+coreglass_profile+hardware_id",
        "b": "missing_hypothesis",
        "c": "invalid: commit_sha: must be a full 40-character lowercase git SHA",
        "d": "patch_missing",
        "e": "missing_matched_abba_medians",
        "f": "invalid: bit_parity: needs both digests or max_abs_err",
        "g": "decision_revert_but_grade=win",
        "h": "duplicate_trace_id",
        "i": "missing_hardware_id",
    }
    assert manifest["trajectories"]["emitted"] == 2


@pytest.mark.parametrize("trajectory_enabled", [False, True])
@pytest.mark.parametrize(("baseline", "candidate", "trace_claim", "min_speedup", "stages"), [
    (0.010, 0.012, 1.35, 1.02, False),  # measured regression with stale winning scalar
    (0.010, 0.010, 1.35, 1.0, False),  # equal medians are never an improvement
    (0.0101, 0.010, 1.02, 1.02, False),  # gain below the floor despite the scalar
    (0.0102, 0.010, 1.02, 1.02, True),  # exact decimal boundary, inclusive
    (0.012, 0.010, 1.2, 1.02, True),
])
def test_win_staging_requires_the_same_measured_gain_as_the_trajectory(
    tmp_path, trajectory_enabled, baseline, candidate, trace_claim, min_speedup, stages
):
    traces = tmp_path / "traces.jsonl"
    traces.write_text(json.dumps(harvested(
        baseline_median_ms=baseline, cand_median_ms=candidate, speedup_vs_prod=trace_claim,
    )) + "\n")
    out = tmp_path / "staged"
    trajectory_out = tmp_path / "trajectories.jsonl" if trajectory_enabled else None

    manifest = stager.stage_wins([traces], out, min_speedup=min_speedup, trajectory_out=trajectory_out)

    assert manifest["counts"]["staged"] == int(stages)
    if stages:
        assert len(manifest["files"]) == 2
        assert all((out / name).is_file() for name in manifest["files"])
    else:
        [skip] = manifest["skipped"]
        assert skip["grade"]["grade"] == "win"
        assert skip["reason"] == "matched_abba_does_not_clear_speedup_floor"
        assert manifest["files"] == []
        assert not (out / "patches").exists() and not (out / "receipts").exists()
    if trajectory_out is not None:
        assert [row["decision"]["verdict"] for row in rd.load(trajectory_out)] == (["keep"] if stages else [])
        if not stages:
            assert manifest["trajectories"]["skipped"][0]["reason"] == "decision_revert_but_grade=win"


def test_the_stager_is_unchanged_without_the_flag_and_repeatable_with_it(tmp_path, capsys):
    traces = tmp_path / "traces.jsonl"
    traces.write_text(json.dumps(harvested(coreglass_profile=repr(PROFILE))) + "\n")
    manifest = stager.stage_wins([traces], tmp_path / "plain")
    assert "trajectories" not in manifest and manifest["counts"]["staged"] == 1
    assert sorted(entry.name for entry in tmp_path.iterdir()) == ["plain", "traces.jsonl"]

    out = tmp_path / "trajectories.jsonl"
    arguments = ["--traces", str(traces), "--out", str(tmp_path / "staged"), "--trajectory-out", str(out)]
    assert stager.main(arguments) == 0
    assert capsys.readouterr().out.endswith(f"wrote 1 trajectories, 0 row(s) without one -> {out}\n")
    first = out.read_bytes()
    assert rd.load(out)[0]["coreglass_profile"] == PROFILE  # a Python-repr sub-object, like timing
    assert stager.main(arguments) == 0
    assert out.read_bytes() == first

    traces.write_text(json.dumps(harvested(hypothesis=MISSING)) + "\n")
    assert stager.main(arguments) == 0
    assert out.read_bytes() == b""  # a stale trajectory does not outlive its row


def test_incremental_harvest_stops_at_target_and_replays_safely(tmp_path):
    out = tmp_path / "trajectories.jsonl"
    prior = [turn(trajectory_id=f"rsi1:old:{i}") for i in range(225)]
    rd.write(out, prior)
    batch = [harvested(trace_id=f"new-{i:03d}") for i in range(76)]
    manifest, rows = stage(tmp_path, batch, trajectory_target=300)
    assert rows[:225] == prior
    assert len(rows) == 300 and rows[-1]["trajectory_id"] == "rsi3:new-074"
    assert manifest["trajectories"]["progress"] == {
        "previous": 225, "added": 75, "replayed": 0, "deferred": 1,
        "deferred_no_matched_abba": 0, "verified": 300, "target": 300,
    }
    before = out.read_bytes()
    manifest, replay = stage(tmp_path, batch, trajectory_target=300)
    assert replay == rows and out.read_bytes() == before
    assert manifest["trajectories"]["emitted"] == 0
    assert manifest["trajectories"]["progress"]["replayed"] == 75
    _, resumed = stage(tmp_path, batch, trajectory_target=500)
    assert len(resumed) == 301 and resumed[:-1] == rows
    assert resumed[-1]["trajectory_id"] == "rsi3:new-075"


def test_matched_abba_only_extension_defers_the_parity_failed_turns(tmp_path):
    """A matched-ABBA harvest extends with measured turns only; unmeasured rows stay deferred."""
    out = tmp_path / "trajectories.jsonl"
    unmeasured = harvested(trace_id="par-1", parity_pass=False, max_abs_err=0.5)
    measured = harvested(trace_id="win-1")
    manifest, rows = stage(tmp_path, [unmeasured, measured], trajectory_target=1,
                           trajectory_require_matched_abba=True)
    assert [row["trajectory_id"] for row in rows] == ["rsi3:win-1"]
    assert rows[0]["matched_abba"]["before_median"] == 0.012
    assert manifest["trajectories"]["require_matched_abba"] is True
    assert manifest["trajectories"]["progress"] == {
        "previous": 0, "added": 1, "replayed": 0, "deferred": 1,
        "deferred_no_matched_abba": 1, "verified": 1, "target": 1,
    }
    before = out.read_bytes()
    manifest, replay = stage(tmp_path, [unmeasured, measured], trajectory_target=1,
                             trajectory_require_matched_abba=True)
    assert replay == rows and out.read_bytes() == before
    assert manifest["trajectories"]["emitted"] == 0
    assert manifest["trajectories"]["progress"]["deferred_no_matched_abba"] == 1

    # the unfiltered harvest closes the deferred parity-failed turn next
    _, both = stage(tmp_path, [unmeasured, measured], trajectory_target=2)
    assert [row["trajectory_id"] for row in both] == ["rsi3:win-1", "rsi3:par-1"]
    assert both[1]["matched_abba"] is None


def test_resume_from_seeds_an_absent_output_and_binds_the_seed(tmp_path):
    """An incremental harvest reproduces from recorded state, not live checkout state."""
    _, prior_rows = stage(tmp_path, [harvested(trace_id="old-1")])
    prior = tmp_path / "prior.jsonl"
    rd.write(prior, prior_rows)
    traces = tmp_path / "new-traces.jsonl"
    traces.write_text(json.dumps(harvested(trace_id="new-1")) + "\n")

    out = tmp_path / "fresh" / "trajectories.jsonl"
    manifest = stager.stage_wins([traces], tmp_path / "staged-fresh", trajectory_out=out,
                                 trajectory_target=2, trajectory_resume_from=prior)
    assert [row["trajectory_id"] for row in rd.load(out)] == ["rsi3:old-1", "rsi3:new-1"]
    assert manifest["trajectories"]["progress"]["previous"] == 1
    assert manifest["trajectories"]["progress"]["added"] == 1
    assert manifest["trajectories"]["resume_from"] == {
        "path": str(prior), "sha256": hashlib.sha256(prior.read_text().encode("utf-8")).hexdigest()}

    # an existing output is never overwritten by a seed: it resumes from its own rows
    manifest, replay = stage(tmp_path, [harvested(trace_id="old-1"),
                                        harvested(trace_id="new-1")], trajectory_target=2,
                             trajectory_resume_from=prior)
    assert [row["trajectory_id"] for row in replay] == ["rsi3:old-1", "rsi3:new-1"]

    # a broken seed stops the run before the output file exists
    bad = tmp_path / "bad-seed.jsonl"
    bad.write_text("{not json\n")
    nowhere = tmp_path / "never" / "trajectories.jsonl"
    with pytest.raises(rd.TrajectoryError, match="not strict JSON"):
        stager.stage_wins([traces], tmp_path / "staged-bad", trajectory_out=nowhere,
                          trajectory_target=2, trajectory_resume_from=bad)
    assert not nowhere.exists()


def test_require_matched_abba_needs_a_target(tmp_path, capsys):
    traces = tmp_path / "traces.jsonl"
    journal_file(traces, [harvested()])
    arguments = ["--traces", str(traces), "--out", str(tmp_path / "staged"),
                 "--trajectory-out", str(tmp_path / "trajectories.jsonl"),
                 "--trajectory-require-matched-abba"]
    with pytest.raises(SystemExit) as exc:
        stager.main(arguments)
    assert exc.value.code == 2
    assert "--trajectory-require-matched-abba requires --trajectory-target" in capsys.readouterr().err


def test_incremental_harvest_refuses_bad_baseline_or_changed_evidence(tmp_path):
    out = tmp_path / "trajectories.jsonl"
    out.write_text(json.dumps(dict(turn(), coreglass_profile={})) + "\n")
    before = out.read_bytes()
    with pytest.raises(rd.TrajectoryError, match="coreglass_profile"):
        stage(tmp_path, [harvested()], trajectory_target=2)
    assert out.read_bytes() == before

    original = harvested()
    changed = harvested(hypothesis="Different hypothesis")
    stage(tmp_path, [original])
    before = out.read_bytes()
    for batch in ([changed], [original, changed]):
        with pytest.raises(ValueError, match="conflicting trajectory_id"):
            stage(tmp_path, batch, trajectory_target=2)
        assert out.read_bytes() == before


def test_incremental_cli_counts_only_profiled_turns_and_signals_shortfall(tmp_path, capsys):
    traces = tmp_path / "traces.jsonl"
    out = tmp_path / "trajectories.jsonl"
    args = ["--traces", str(traces), "--out", str(tmp_path / "staged"),
            "--trajectory-out", str(out), "--trajectory-target", "2"]
    journal_file(traces, [harvested(trace_id="a"), harvested(trace_id="b", coreglass_profile=MISSING),
                          harvested(trace_id="c", coreglass_profile=dict(PROFILE, counters={}))])
    assert stager.main(args) == 1
    assert "verified 1/2 trajectories with schema-valid Coreglass profiles" in capsys.readouterr().out
    assert [row["trajectory_id"] for row in rd.load(out)] == ["rsi3:a"]
    context = journal_file(tmp_path / "context.jsonl", [{"trace_id": "b", "coreglass_profile": PROFILE}])
    assert stager.main([*args, "--loop-context", str(context)]) == 0
    assert "verified 2/2" in capsys.readouterr().out
    assert [row["trajectory_id"] for row in rd.load(out)] == ["rsi3:a", "rsi3:b"]


# ---- RSI-3: the loop-context journal ------------------------------------------------


def journal_file(path, entries):
    path.write_text("".join(json.dumps(entry) + "\n" for entry in entries))
    return path


def test_the_loop_context_journal_closes_the_remaining_verified_wins(tmp_path):
    """225 turns the rows close on their own, plus 75 whose loop fields live only in the journal."""
    closed = [harvested(trace_id=f"closed-{n:03d}") for n in range(225)]
    remaining = [harvested(trace_id=f"win-{n:03d}", hypothesis=MISSING, commit_sha=MISSING,
                           coreglass_profile=MISSING, host=MISSING) for n in range(75)]
    journal = journal_file(tmp_path / "loop-context.jsonl", [
        {"trace_id": f"win-{n:03d}", "hypothesis": f"Win {n} hypothesis",
         "commit_sha": SHA, "coreglass_profile": PROFILE, "hardware_id": "bench-host-1"}
        for n in range(75)])

    manifest, rows = stage(tmp_path, closed + remaining, loop_context=journal)

    assert manifest["counts"]["staged"] == 300
    assert manifest["trajectories"]["emitted"] == 300
    assert manifest["trajectories"]["loop_context"] == {
        "path": str(journal), "entries": 75,
        "sha256": hashlib.sha256(journal.read_text().encode()).hexdigest(),
    }
    assert manifest["trajectories"]["skipped"] == []
    assert len(rows) == 300
    assert sum(1 for row in rows if row["trajectory_id"].startswith("rsi3:win-")) == 75
    win = next(row for row in rows if row["trajectory_id"] == "rsi3:win-000")
    assert (win["loop"], win["hypothesis"]["text"], win["commit_sha"], win["hardware_id"]) == \
        ("rsi3", "Win 0 hypothesis", SHA, "bench-host-1")
    assert win["coreglass_profile"] == PROFILE
    assert win["decision"] == {"verdict": "keep", "min_speedup": 1.02, "dead_end": None}
    # the validation gate passes on every one of the 300 rows
    assert rd.main(["validate", manifest["trajectories"]["path"]]) == 0


def test_the_journal_fills_only_what_the_row_lacks(tmp_path):
    journal = journal_file(tmp_path / "loop-context.jsonl", [
        {"trace_id": "aaa111bbb222", "hypothesis": "Journal hypothesis", "commit_sha": "f" * 40}])

    manifest, rows = stage(tmp_path, [harvested()], loop_context=journal)

    assert manifest["trajectories"]["emitted"] == 1
    # the row's own loop fields win; the journal never overrides them
    assert rows[0]["hypothesis"]["text"] == "Sum the row with one subgroup add"
    assert rows[0]["commit_sha"] == SHA


def test_the_journal_cannot_complete_a_row_it_only_half_knows(tmp_path):
    journal = journal_file(tmp_path / "loop-context.jsonl", [
        {"trace_id": "a", "hypothesis": "Half a journal"},
        {"trace_id": "b", "commit_sha": SHA},
        {"trace_id": "c", "hypothesis": "Journal", "commit_sha": SHA,
         "coreglass_profile": PROFILE, "hardware_id": "gpu-journal-9"},
        {"trace_id": "d", "hypothesis": "Journal", "commit_sha": SHA,
         "coreglass_profile": PROFILE, "hardware_id": "gpu-journal-9"},
    ])
    manifest, rows = stage(tmp_path, [
        harvested(trace_id="a", hypothesis=MISSING, commit_sha=MISSING, coreglass_profile=MISSING),
        harvested(trace_id="b", hypothesis=MISSING, host=MISSING),
        harvested(trace_id="c", hypothesis=MISSING, host=MISSING),
        harvested(trace_id="d", hypothesis=MISSING, commit_sha=MISSING, coreglass_profile=MISSING,
                  host=MISSING, hardware_id="gpu-row-7"),
    ], loop_context=journal)

    assert {skip["trace_id"]: skip["reason"] for skip in manifest["trajectories"]["skipped"]} == {
        "a": "missing_commit_sha+coreglass_profile",
        "b": "missing_hypothesis+hardware_id",
    }
    assert [row["trajectory_id"] for row in rows] == ["rsi3:c", "rsi3:d"]
    # the journal fills a missing device, and never overrides the row's own
    assert rows[0]["hardware_id"] == "gpu-journal-9"
    assert rows[1]["hardware_id"] == "gpu-row-7"


def test_a_broken_journal_is_refused_loudly(tmp_path):
    journal = tmp_path / "loop-context.jsonl"
    for lines, why in (
        ([{"hypothesis": "no trace_id"}], "needs a trace_id string"),
        (["{not json"], "not JSON"),
        (['"a bare string"'], "not a JSON object"),
        ([{"trace_id": "x", "hypothesis": "y"}, {"trace_id": "x", "commit_sha": SHA}],
         "recorded twice with different context"),
    ):
        journal.write_text("".join(
            line if isinstance(line, str) else json.dumps(line) + "\n" for line in lines))
        with pytest.raises(SystemExit, match=why):
            stager.load_loop_context(journal)
    same = {"trace_id": "x", "hypothesis": "y", "commit_sha": SHA}
    journal.write_text(json.dumps(same) + "\n" + json.dumps(dict(same)) + "\n")
    assert stager.load_loop_context(journal) == {"x": {"hypothesis": "y", "commit_sha": SHA}}


def test_the_stager_command_takes_the_loop_context_journal(tmp_path, capsys):
    traces = tmp_path / "traces.jsonl"
    traces.write_text(json.dumps(harvested(hypothesis=MISSING, commit_sha=MISSING,
                                           coreglass_profile=MISSING, host=MISSING)) + "\n")
    journal = journal_file(tmp_path / "loop-context.jsonl", [
        {"trace_id": "aaa111bbb222", "hypothesis": "Journal", "commit_sha": SHA,
         "coreglass_profile": repr(PROFILE), "hardware_id": "bench-host-1"}])
    arguments = ["--traces", str(traces), "--out", str(tmp_path / "staged"),
                 "--trajectory-out", str(tmp_path / "trajectories.jsonl"),
                 "--loop-context", str(journal)]

    assert stager.main(arguments) == 0

    out = tmp_path / "trajectories.jsonl"
    assert capsys.readouterr().out.endswith(f"wrote 1 trajectories, 0 row(s) without one -> {out}\n")
    manifest = json.loads((tmp_path / "staged" / "staging-manifest.json").read_text())
    assert manifest["trajectories"]["loop_context"] == {
        "path": str(journal), "entries": 1,
        "sha256": hashlib.sha256(journal.read_text().encode()).hexdigest(),
    }
    [row] = rd.load(out)
    assert row["hardware_id"] == "bench-host-1"  # the journal's device, the row named none
    assert row["hypothesis"]["text"] == "Journal"
    assert row["coreglass_profile"] == PROFILE  # a Python-repr sub-object in the journal, too


# ---- RSI-1: the per-GPU campaign journal --------------------------------------------


def campaign(tmp_path):
    return cs.new_campaign(tmp_path, "gen9-fp8", "m4-max")["id"]


def test_a_campaign_records_kept_turns(tmp_path):
    cid = campaign(tmp_path)
    row = turn()
    assert cs.add_trajectory(tmp_path, cid, row) == row
    assert rd.load(cs.trajectories_path(tmp_path, cid)) == [row]
    brief = cs.resume(tmp_path, cid)
    assert brief["trajectories"] == {"n": 1, "keep": 1, "revert": 0, "dead_ends": 0}
    assert brief["deadends"]["n"] == 0
    memory = cs._jsonl_rows(tmp_path / "memory.jsonl")
    assert [(m["event"], m["body"]) for m in memory] == [("trajectory", "keep: Fuse the mask into P1")]
    assert memory[0]["data"] == {"trajectory_id": "t-1", "verdict": "keep", "dead_end": None,
                                 "fingerprint": row["hypothesis"]["fingerprint"]}


def test_a_dead_end_turn_enters_the_dead_end_corpus(tmp_path):
    cid = campaign(tmp_path)
    cs.add_trajectory(tmp_path, cid, turn(trajectory_id="t-2", matched_abba=abba(40.0, 39.0)))
    cs.add_trajectory(tmp_path, cid, turn(
        trajectory_id="t-3", hypothesis="Reorder the KV write", matched_abba=None,
        bit_parity={"ok": False, "base_digest": "d1", "patch_digest": "d2"}))
    cs.add_trajectory(tmp_path, cid, turn(
        trajectory_id="t-4", hypothesis="Unroll the inner loop", matched_abba=abba(40.0, 40.4)))
    hits = cs.check_deadend(tmp_path, "fuse   the MASK into p1")
    assert [(hit["falsified_by"], hit["evidence"]) for hit in hits] == [
        ("no_gain: 40.0 -> 39.0 decode_tok_s", "trajectory t-2")]
    assert cs.check_deadend(tmp_path, "Reorder the KV write")[0]["falsified_by"] == "parity_mismatch"
    assert cs.check_deadend(tmp_path, "Unroll the inner loop") == []  # under the bar is not falsified
    assert cs.resume(tmp_path, cid)["trajectories"] == {"n": 3, "keep": 0, "revert": 3, "dead_ends": 2}


def test_recording_a_turn_again_changes_nothing(tmp_path):
    cid = campaign(tmp_path)
    row = turn(matched_abba=abba(40.0, 39.0))
    cs.add_trajectory(tmp_path, cid, row)
    files = {path: path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()}
    assert cs.add_trajectory(tmp_path, cid, row) == {**row, "duplicate": True}
    with pytest.raises(ValueError, match="'t-1' is already recorded with different content"):
        cs.add_trajectory(tmp_path, cid, turn())
    assert {path: path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()} == files


def test_a_campaign_refuses_a_turn_it_cannot_vouch_for(tmp_path):
    cid = campaign(tmp_path)
    files = {path: path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()}
    with pytest.raises(ValueError, match="was measured on 'm2-max'; campaign .* is for 'm4-max'"):
        cs.add_trajectory(tmp_path, cid, turn(hardware_id="m2-max", matched_abba=abba(40.0, 39.0)))
    with pytest.raises(rd.TrajectoryError, match="commit_sha: must be a full 40"):
        cs.add_trajectory(tmp_path, cid, changed("commit_sha", "main"))
    with pytest.raises(KeyError):
        cs.add_trajectory(tmp_path, "no-such-campaign", turn())
    assert {path: path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()} == files


def test_the_campaign_command_records_a_row_file(tmp_path, capsys):
    cid = campaign(tmp_path)
    row_file = tmp_path / "turn.json"
    row_file.write_text(json.dumps(turn(), indent=2))
    arguments = ["--root", str(tmp_path), "trajectory", "--campaign", cid, "--row", str(row_file)]
    assert cs.main(arguments) == 0
    assert json.loads(capsys.readouterr().out) == turn()
    assert rd.load(cs.trajectories_path(tmp_path, cid)) == [turn()]
    row_file.write_text(json.dumps(changed("decision.verdict", "revert")))
    with pytest.raises(SystemExit, match="trajectory not recorded: decision: the measurements give verdict keep"):
        cs.main(arguments)
    row_file.unlink()
    with pytest.raises(SystemExit, match="trajectory not recorded: .*No such file"):
        cs.main(arguments)
    assert rd.load(cs.trajectories_path(tmp_path, cid)) == [turn()]
