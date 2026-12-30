"""Offline full-157 sweeps: no model, network, or GPU required."""

import json
import subprocess
import sys
from hashlib import sha256
from pathlib import Path
from statistics import geometric_mean

import pytest

from scripts import gen83_compare_and_promote as gate
from scripts import lora_sweep_leaderboard

SCRIPT = Path(gate.__file__).with_name("lora_sweep_leaderboard.py")


def _write(path, obj):
    path.write_text(json.dumps(obj) + "\n", encoding="utf-8")


def _receipt(root, name, *, general=5, canary=48, v4=20, v5h=10, public=2.0, unseen=3.0):
    folder = root / name
    data = folder / "eval"
    data.mkdir(parents=True)
    artifact = folder / "adapter_model.safetensors"
    artifact.write_bytes(b"\xff\x00" + name.encode())
    summary: dict[str, dict[str, float]] = {"combined_157": {"passed": general + canary + v4 + v5h, "total": 157}}
    for suite, passed, speed in [(gate.GENERAL, general, None), (gate.CANARY, canary, None),
                                 (gate.V4, v4, public), (gate.V5H, v5h, unseen)]:
        ids = sorted(gate.EXPECTED[suite])
        rows = []
        for i, task in enumerate(ids):
            ok = i < passed
            row = {"id": task, "passed": ok}
            if speed is not None:
                row = {"task_id": task, "passed": ok, "verdict": "pass" if ok else "fail",
                       "speedup": speed * (4 if i % 2 else 1) if ok else 100}
            rows.append(row)
        # Order is irrelevant, and even a fast failed task must not influence the mean.
        (data / f"{suite}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in reversed(rows)))
        score: dict[str, float] = {"passed": passed, "total": len(ids)}
        summary[suite] = score
        if speed is not None:
            values = [r["speedup"] for r in rows if r["passed"]]
            score["geomean_speedup"] = round(geometric_mean(values), 3) if values else 0.0
    _write(data / "summary.json", summary)
    path = folder / "receipt.json"
    _write(path, {"family": "12B-Dense", "artifact": artifact.name,
                  "artifact_sha256": sha256(artifact.read_bytes()).hexdigest(),
                  "eval_summary": "eval/summary.json"})
    return path


def _args(root, base, *runs):
    args = ["--baseline", f"base={base}", "--out-dir", str(root / "out")]
    for path in runs:
        args += ["--run", f"{path.parent.name}={path}"]
    return args


def _main(*args):
    return lora_sweep_leaderboard.main(list(args))


def _report(root):
    return json.loads((root / "out/leaderboard.json").read_text())


def test_cli_ranks_multiple_runs_checks_deltas_and_fingerprints_exact_bytes(tmp_path):
    base = _receipt(tmp_path, "base")
    best = _receipt(tmp_path, "best", v4=22, canary=49, public=2.25, unseen=4)
    risky = _receipt(tmp_path, "risky", v4=24, unseen=2)
    args = _args(tmp_path, base, best, risky)
    proc = subprocess.run([sys.executable, str(SCRIPT), *args, "--verify", "best"],
                          cwd=tmp_path, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    report = _report(tmp_path)
    assert report["schema"] == "lora-sweep-leaderboard/1"
    assert report["family"] == "12B-Dense"
    assert report["baseline"]["metrics"]["combined_157"] == 83
    first, second = report["leaderboard"]
    assert [(r["rank"], r["name"], r["decision"]) for r in (first, second)] == [
        (1, "risky", "hold"), (2, "best", "eligible")]
    assert first["deltas"]["optbench_v5h_geomean"] == -2.0
    assert second["deltas"] == {"combined_157": 3, "optbench_v4_geomean": 0.5,
                                "optbench_v5h_geomean": 2.0, "general_5": 0,
                                "coding_canary_50": 1, "optbench_v4": 2, "optbench_v5h": 0}
    assert report["verification"] == {"name": "best", "decision": "eligible"}
    for path, run in [(base, report["baseline"]), (best, second), (risky, first)]:
        data = path.parent / "eval"
        assert run["evidence"] == {
            "receipt_sha256": sha256(path.read_bytes()).hexdigest(),
            "artifact_sha256": sha256((path.parent / "adapter_model.safetensors").read_bytes()).hexdigest(),
            "summary_sha256": sha256((data / "summary.json").read_bytes()).hexdigest(),
            "rows_sha256": {s: sha256((data / f"{s}.jsonl").read_bytes()).hexdigest() for s in gate.EXPECTED},
        }
    table = (tmp_path / "out/leaderboard.md").read_text()
    for text in ("Combined-157", "OptBench-v4", "Unseen v5h", "General-5", "Canary-50",
                 "86/157 (+3)", "4.500x (+0.500)", "8.000x (+2.000)", "49/50 (+1)",
                 "optbench_v5h_geomean", second["evidence"]["artifact_sha256"]):
        assert text in table


def test_sort_ties_by_unseen_then_public_then_name_and_never_overwrite(tmp_path):
    runs = [_receipt(tmp_path, name, public=v4, unseen=v5h)
            for name, v4, v5h in [("b", 2, 3), ("a", 2, 3), ("c", 3, 3), ("d", 1, 4)]]
    base = _receipt(tmp_path, "base", v4=19)
    args = _args(tmp_path, base, *runs)
    assert _main(*args) == 0
    assert [r["name"] for r in _report(tmp_path)["leaderboard"]] == ["d", "c", "a", "b"]
    other = tmp_path / "other"
    assert _main(*_args(other, base, *reversed(runs))) == 0
    assert _report(tmp_path) == _report(other)
    assert _main(*args, "--verify", "a") == 2
    assert _report(tmp_path) == _report(other)


@pytest.mark.parametrize("baseline,changes,reason", [
    ({}, {}, "combined_157"),
    ({}, {"v4": 18}, "combined_157"),
    ({}, {"general": 4, "v4": 24}, "general_5"),
    ({"canary": 46}, {"canary": 47, "v4": 22}, "coding_canary_50"),
    ({"canary": 50}, {"canary": 49, "v4": 22}, "coding_canary_50"),
    ({}, {"v4": 18, "v5h": 14}, "optbench_v4"),
    ({}, {"v4": 24, "v5h": 8}, "optbench_v5h"),
    ({}, {"v4": 24, "public": 1}, "optbench_v4_geomean"),
    ({}, {"v4": 24, "unseen": 2}, "optbench_v5h_geomean"),
])
def test_verify_holds_on_ties_regressions_or_floor_misses(tmp_path, baseline, changes, reason):
    base = _receipt(tmp_path, "base", **baseline)
    trial = _receipt(tmp_path, "trial", **changes)
    assert _main(*_args(tmp_path, base, trial), "--verify", "trial") == 1
    report = _report(tmp_path)
    assert report["verification"] == {"name": "trial", "decision": "hold"}
    assert any(reason in msg for msg in report["leaderboard"][0]["reasons"])


def test_publication_rejects_a_nonfinite_computed_delta(tmp_path, monkeypatch):
    args = _args(tmp_path, _receipt(tmp_path, "base"), _receipt(tmp_path, "trial"))
    build = lora_sweep_leaderboard.build_leaderboard

    def diverged(*args):
        report = build(*args)
        report["leaderboard"][0]["deltas"]["optbench_v4_geomean"] = float("nan")
        return report

    monkeypatch.setattr(lora_sweep_leaderboard, "build_leaderboard", diverged)
    assert _main(*args) == 2
    assert not (tmp_path / "out").exists()


def test_zero_solves_and_rounded_means_match_the_evaluator(tmp_path):
    base = _receipt(tmp_path, "base", v4=0, v5h=0)
    trial = _receipt(tmp_path, "trial", v4=3, v5h=0)
    assert _main(*_args(tmp_path, base, trial), "--verify", "trial") == 0
    row = _report(tmp_path)["leaderboard"][0]
    assert row["metrics"]["optbench_v4_geomean"] == 3.175
    assert row["deltas"]["optbench_v5h_geomean"] == 0


@pytest.mark.parametrize("file,old,new,error", [
    ("receipt.json", '"12B-Dense"', '"30B-Dense"', "family"),
    ("receipt.json", '"12B-Dense"', '"   "', "family"),
    ("receipt.json", '"12B-Dense"', 'null', "family"),
    ("receipt.json", '"artifact_sha256": "', '"artifact_sha256": "z', "SHA-256"),
    ("receipt.json", '"adapter_model', '"/adapter_model', "relative"),
    ("eval/summary.json", '"total": 157', '"total": 156', "combined_157"),
    ("eval/summary.json", '"total": 157', '"total": 157.0', "combined_157"),
    ("eval/summary.json", '"passed": 83', '"passed": 83.0', "combined_157"),
    ("eval/summary.json", '"combined_157"', '"unrelated"', "combined_157"),
    ("eval/summary.json", '"passed": 83', '"passed": 84', "combined_157"),
    ("eval/summary.json", '"passed": 48', '"passed": 49', "summary"),
    ("eval/summary.json", '"geomean_speedup": 4.0', '"geomean_speedup": 4.001', "geomean"),
    ("eval/summary.json", '"geomean_speedup": 6.0', '"other": 6.0', "geomean"),
    ("eval/summary.json", '"geomean_speedup": 6.0', '"geomean_speedup": NaN', "finite"),
    ("eval/summary.json", '"total": 157', '"total": 157, "total": 157', "duplicate"),
    ("eval/optbench_v5h.jsonl", '"speedup": 12.0', '"speedup": 0', "speedup"),
    ("eval/optbench_v5h.jsonl", '"speedup": 12.0', '"speedup": true', "speedup"),
    ("eval/optbench_v4.jsonl", '"speedup": 8.0', '"other": 8', "speedup"),
    ("eval/optbench_v4.jsonl", '"verdict": "fail"', '"verdict": "pass"', "verdict"),
    ("eval/general_5.jsonl", '"capital"', '"arithmetic"', "duplicate"),
])
def test_bad_evidence_fails_closed(tmp_path, capsys, file, old, new, error):
    base = _receipt(tmp_path, "base")
    trial = _receipt(tmp_path, "trial")
    path = trial.parent / file
    text = path.read_text()
    assert old in text
    path.write_text(text.replace(old, new, 1))
    assert _main(*_args(tmp_path, base, trial)) == 2
    assert error in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("flag", ["--baseline", "--out-dir", "--run"])
def test_requires_both_arms_and_output(tmp_path, flag):
    args = _args(tmp_path, tmp_path / "base", tmp_path / "trial")
    index = args.index(flag)
    with pytest.raises(SystemExit) as exc:
        _main(*args[:index], *args[index+2:])
    assert exc.value.code == 2


def test_empty_weights_are_not_evidence_even_with_a_matching_hash(tmp_path, capsys):
    base = _receipt(tmp_path, "base")
    trial = _receipt(tmp_path, "trial")
    (trial.parent / "adapter_model.safetensors").write_bytes(b"")
    _write(trial, {**json.loads(trial.read_text()), "artifact_sha256": sha256(b"").hexdigest()})
    assert _main(*_args(tmp_path, base, trial)) == 2
    assert "artifact" in capsys.readouterr().err


def test_rejects_tampered_artifact_even_on_baseline(tmp_path, capsys):
    base = _receipt(tmp_path, "base")
    trial = _receipt(tmp_path, "trial")
    (base.parent / "adapter_model.safetensors").write_bytes(b"tampered")
    assert _main(*_args(tmp_path, base, trial)) == 2
    assert "SHA-256" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("extra,error", [
    (["--verify", "base"], "--verify"), (["--verify", "missing"], "--verify"),
    (["--run", "trial={trial}"], "duplicate run name"), (["--run", "base={trial}"], "duplicate run name"),
    (["--run", "copy={base}"], "SHA-256"), (["--run", "copy={trial}"], "SHA-256"),
    (["--run", "bad|name={trial}"], "NAME=RECEIPT"), (["--run", "missing"], "NAME=RECEIPT"),
    (["--run", "empty=  "], "NAME=RECEIPT"),
])
def test_rejects_ambiguous_comparisons(tmp_path, capsys, extra, error):
    base = _receipt(tmp_path, "base")
    trial = _receipt(tmp_path, "trial")
    args = _args(tmp_path, base, trial) + [s.format(base=base, trial=trial) for s in extra]
    assert _main(*args) == 2
    assert error in capsys.readouterr().err
    assert not (tmp_path / "out").exists()
