"""Tests for the replay pass-rate reporter (selfforge/upgrade_pack.py `replay`, goal G07).

`replay` verifies a completed swap's pack, then reports the pass rates its baselines froze: one
entry per baseline, recomputed from the frozen per-case results, plus an aggregate over all of
them. A recorded metric that disagrees with those results is a refusal, so the report cannot
contradict the frozen eval results; a pack that verifies but was damaged after the fact is a
refusal too.

Offline, standard library and pytest only. Everything is built under tmp_path.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from selfforge import upgrade_pack as up  # noqa: E402

WHEN = "2026-12-24T20:00:00Z"
OLD = {"id": "selfforge/gen8", "revision": "a1b2c3d"}
NEW = {"id": "selfforge/gen9", "revision": "e4f5a6b"}


def put_rows(path: Path, values: list) -> None:
    path.write_text("".join(json.dumps(value) + "\n" for value in values))


def make_pack(tmp_path: Path, suites: list[dict], name: str = "pack", as_tar: bool = False,
              description: str | None = None) -> Path:
    """One pack from `suites`, each {"id", "results": {case: passed}} with optional "metrics",
    "version", "eval", "model", "frozen_at" and "baseline" (default true; false freezes nothing on
    the suite). A spec that names an existing suite under "suite" is a further baseline on it and
    makes no suite of its own. Exported at the fixed WHEN, so the same inputs give the same bytes."""
    source = tmp_path / "src"
    source.mkdir(exist_ok=True)
    request: dict = {"source_model": OLD, "target_model": NEW, "eval_suites": [], "baselines": []}
    if description:
        request["description"] = description
    for spec in suites:
        sid = spec["id"]
        if "suite" not in spec:
            (source / sid).mkdir(exist_ok=True)
            put_rows(source / sid / "cases.jsonl",
                     [{"id": case, "prompt": f"question {case}"} for case in spec["results"]])
            request["eval_suites"].append({"id": sid, "version": spec.get("version", "1.0.0"),
                                           "root": sid, "cases": "cases.jsonl"})
        if not spec.get("baseline", True):
            continue
        metrics = spec.get("metrics")
        if metrics is None:
            metrics = {"pass_rate": sum(spec["results"].values()) / len(spec["results"]),
                       "cases": len(spec["results"])}
        (source / f"{sid}-results.json").write_text(json.dumps({
            "schema": up.BASELINE_SCHEMA, "metrics": metrics,
            "cases": [{"id": case, "passed": ok, "output": "out"} for case, ok in spec["results"].items()],
        }))
        request["baselines"].append({"id": spec.get("eval", sid), "suite": spec.get("suite", sid),
                                     "results": f"{sid}-results.json", "model": spec.get("model", OLD),
                                     "frozen_at": spec.get("frozen_at", WHEN)})
    out = tmp_path / (f"{name}.tar" if as_tar else name)
    up.export_pack(request, out, base=source, created_at=WHEN)
    return out


# ---- the report ----------------------------------------------------------------------

def test_report_matches_the_frozen_results(tmp_path):
    pack = make_pack(tmp_path, [{"id": "sixcat", "results": {"c1": True, "c2": True, "c3": False}}])
    report = up.replay_report(pack)
    assert report["schema"] == up.REPLAY_SCHEMA == "selfforge/upgrade-pack-replay/v1"
    assert report["source_model"] == OLD and report["target_model"] == NEW
    assert report["manifest_sha256"] == json.loads((pack / "manifest.json").read_text())["manifest_sha256"]
    assert report["created_at"] == WHEN
    [entry] = report["evals"]
    assert entry["eval"] == "sixcat" and entry["suite"] == "sixcat" and entry["suite_version"] == "1.0.0"
    assert entry["model"] == OLD and entry["frozen_at"] == WHEN
    assert entry["cases"] == 3 and entry["passed"] == 2 and entry["failed"] == 1
    assert entry["pass_rate"] == 2 / 3
    assert entry["metrics"] == {"pass_rate": 2 / 3, "cases": 3}
    assert entry["failed_cases"] == ["c3"]
    assert report["aggregate"] == {"evals": 1, "suites": 1, "cases": 3, "passed": 2, "failed": 1,
                                   "pass_rate": 2 / 3}


def test_tar_and_directory_give_the_same_json(tmp_path):
    suites = [{"id": "sixcat", "results": {"c1": True, "c2": False}}]
    as_dir = make_pack(tmp_path, suites, name="pack")
    as_tar = make_pack(tmp_path, suites, name="pack", as_tar=True)
    assert up.replay_report(as_dir) == up.replay_report(as_tar)
    assert up._replay_json(up.replay_report(as_dir)) == up._replay_json(up.replay_report(as_tar))


def test_replay_is_deterministic(tmp_path):
    pack = make_pack(tmp_path, [{"id": "sixcat", "results": {"c1": True, "c2": False}}])
    assert up._replay_json(up.replay_report(pack)) == up._replay_json(up.replay_report(pack))


def test_aggregate_sums_the_baselines(tmp_path):
    pack = make_pack(tmp_path, [
        {"id": "sixcat", "results": {"c1": True, "c2": True, "c3": True, "c4": False}},
        {"id": "agents", "results": {"a1": False, "a2": False}},
        {"id": "sixcat-after", "eval": "zeta", "suite": "sixcat", "results": {"c1": True, "c2": True,
                                                                             "c3": True, "c4": True},
         "model": NEW},
    ])
    report = up.replay_report(pack)
    assert [entry["eval"] for entry in report["evals"]] == ["agents", "sixcat", "zeta"]  # rising id
    assert report["aggregate"] == {"evals": 3, "suites": 2, "cases": 10, "passed": 7, "failed": 3,
                                   "pass_rate": 0.7}


def test_two_baselines_on_one_suite_share_the_aggregate(tmp_path):
    pack = make_pack(tmp_path, [
        {"id": "sixcat", "results": {"c1": True, "c2": False}},
        {"id": "sixcat-new", "suite": "sixcat", "results": {"c1": True, "c2": True}, "model": NEW},
    ])
    report = up.replay_report(pack)
    assert report["aggregate"]["suites"] == 1 and report["aggregate"]["cases"] == 4
    assert report["aggregate"]["passed"] == 3 and report["aggregate"]["pass_rate"] == 3 / 4


def test_all_failed_and_unsorted_case_ids(tmp_path):
    pack = make_pack(tmp_path, [{"id": "sixcat", "results": {"c9": False, "c1": False, "c5": False,
                                                             "c2": True}}])
    entry = up.replay_report(pack)["evals"][0]
    assert entry["passed"] == 1 and entry["failed"] == 3 and entry["pass_rate"] == 0.25
    assert entry["failed_cases"] == ["c1", "c5", "c9"]  # sorted, without the passed case


def test_description_is_carried(tmp_path):
    pack = make_pack(tmp_path, [{"id": "sixcat", "results": {"c1": True}}],
                     description="what gen8 learned, for gen9")
    assert up.replay_report(pack)["description"] == "what gen8 learned, for gen9"


# ---- what is refused -----------------------------------------------------------------

@pytest.mark.parametrize("metric,want", [("pass_rate", 0.5), ("cases", 99), ("passed", 3), ("failed", 0)])
def test_a_recorded_metric_that_disagrees_is_refused(tmp_path, metric, want):
    pack = make_pack(tmp_path, [{"id": "sixcat", "results": {"c1": True, "c2": True, "c3": False},
                                 "metrics": {metric: want}}])
    with pytest.raises(up.PackError) as error:
        up.replay_report(pack)
    text = str(error.value)
    assert repr(metric) in text and repr(want) in text and "baselines/sixcat/results.json" in text


def test_a_rounded_pass_rate_is_refused(tmp_path):
    pack = make_pack(tmp_path, [{"id": "sixcat", "results": {"c1": True, "c2": True, "c3": False},
                                 "metrics": {"pass_rate": 0.666667}}])
    with pytest.raises(up.PackError, match="pass_rate"):
        up.replay_report(pack)


def test_a_pack_without_baselines_has_nothing_to_replay(tmp_path):
    pack = make_pack(tmp_path, [{"id": "sixcat", "results": {"c1": True}, "baseline": False}])
    with pytest.raises(up.PackError, match="freezes no baseline"):
        up.replay_report(pack)


def test_metrics_that_agree_in_other_spellings_are_accepted(tmp_path):
    pack = make_pack(tmp_path, [{"id": "clean", "results": {"c1": True, "c2": True},
                                 "metrics": {"pass_rate": 1, "cases": 2.0, "passed": 2.0, "failed": 0.0,
                                             "mean_score": 0.9}}])
    entry = up.replay_report(pack)["evals"][0]
    assert entry["metrics"] == {"pass_rate": 1, "cases": 2.0, "passed": 2.0, "failed": 0.0,
                                "mean_score": 0.9}


def test_damaged_results_are_not_reported(tmp_path):
    pack = make_pack(tmp_path, [{"id": "sixcat", "results": {"c1": True, "c2": False}}])
    results = pack / "baselines" / "sixcat" / "results.json"
    body = json.loads(results.read_text())
    body["cases"][1]["passed"] = True                      # rewrite history by hand
    results.write_text(json.dumps(body))
    with pytest.raises(up.PackError):                      # verify first: the SHA-256 no longer matches
        up.replay_report(pack)


# ---- the command line ----------------------------------------------------------------

def test_main_prints_the_json_report(tmp_path, capsys):
    pack = make_pack(tmp_path, [{"id": "sixcat", "results": {"c1": True, "c2": True, "c3": False}}])
    assert up.main(["replay", str(pack)]) == up.EXIT_OK
    report = json.loads(capsys.readouterr().out)
    assert report["schema"] == up.REPLAY_SCHEMA and report["aggregate"]["pass_rate"] == 2 / 3


def test_main_summary(tmp_path, capsys):
    pack = make_pack(tmp_path, [{"id": "sixcat", "results": {"c1": True, "c2": True, "c3": False}}])
    assert up.main(["replay", str(pack), "--summary"]) == up.EXIT_OK
    out = capsys.readouterr().out
    assert "sixcat" in out and "2/3 passed" in out and "failed: c3" in out
    assert "aggregate: 2/3 cases" in out and "0.666667" in out


def test_out_writes_the_report_and_refuses_an_existing_file(tmp_path, capsys):
    pack = make_pack(tmp_path, [{"id": "sixcat", "results": {"c1": True, "c2": True, "c3": False}}])
    target = tmp_path / "replay" / "gen8.json"
    target.parent.mkdir()
    assert up.main(["replay", str(pack), "--out", str(target)]) == up.EXIT_OK
    assert json.loads(target.read_text()) == up.replay_report(pack)
    assert target.read_text().endswith("}\n")
    assert up.main(["replay", str(pack), "--out", str(target)]) == up.EXIT_REFUSED
    assert "exists already" in capsys.readouterr().err


def test_main_refuses_a_bad_pack(tmp_path, capsys):
    assert up.main(["replay", str(tmp_path / "absent")]) == up.EXIT_REFUSED
    assert "REFUSED" in capsys.readouterr().err


def run(*argv: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, *argv], capture_output=True, text=True, cwd=ROOT,
                          env=dict(os.environ, PYTHONPATH=str(ROOT)))


def test_module_cli_end_to_end(tmp_path):
    pack = make_pack(tmp_path, [{"id": "sixcat", "results": {"c1": True, "c2": True, "c3": False}}])
    done = run("-m", "selfforge.upgrade_pack", "replay", str(pack))
    assert done.returncode == up.EXIT_OK
    assert json.loads(done.stdout)["aggregate"]["cases"] == 3
    assert run("-m", "selfforge.upgrade_pack", "replay").returncode == 2          # wrong arguments
    assert run("-m", "selfforge.upgrade_pack", "replay", str(tmp_path / "absent")).returncode == 1


def test_script_wrapper(tmp_path):
    pack = make_pack(tmp_path, [{"id": "sixcat", "results": {"c1": True, "c2": True, "c3": False}}])
    script = ROOT / "scripts" / "replay_upgrade_pack.py"
    done = run(str(script), str(pack), "--summary")
    assert done.returncode == up.EXIT_OK and "aggregate" in done.stdout
    assert run(str(script)).returncode == 2
