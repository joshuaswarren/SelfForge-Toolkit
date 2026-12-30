"""CPU-only release gate tests in the full-157 evaluator's on-disk format."""

import json
import subprocess
import sys
from hashlib import sha256
from pathlib import Path

import pytest

from scripts import gen83_compare_and_promote as gate

FAMILY = "12B-Dense"
SCRIPT = Path(gate.__file__).resolve()


def _write(path, value):
    path.write_text(json.dumps(value) + "\n", encoding="utf-8")


def _edit(path, fn):
    data = json.loads(path.read_text(encoding="utf-8"))
    fn(data)
    _write(path, data)


def _set_outcomes(root, suite, passing, *, reverse=False):
    ids = sorted(gate.EXPECTED[suite])
    id_key = "task_id" if suite in gate.PAIRED else "id"
    rows = []
    for i, tid in enumerate(ids):
        row = {id_key: tid, "passed": i in passing}
        if suite in gate.PAIRED:
            row.update(verdict="pass" if row["passed"] else "fail", speedup=1.5)
        rows.append(row)
    if reverse:
        rows.reverse()
    (root / f"{suite}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    _edit(root / "summary.json", lambda summary: summary.update({suite: {"total": len(ids), "passed": len(passing)}}))


def _run(root, family, generation):
    eval_dir = root / "eval"
    eval_dir.mkdir(parents=True)
    _write(eval_dir / "summary.json", {"name": "eval"})
    receipt = {"schema": "gen83-eval-receipt/1", "family": family, "generation": generation,
               "artifact_sha256": sha256(f"{family}/{generation}".encode()).hexdigest(),
               "eval_summary": "eval/summary.json"}
    for suite in gate.PAIRED:
        _set_outcomes(eval_dir, suite, set(range(20)), reverse=generation == "8.3")
    if generation == "8.3":
        corpus_hash = sha256(f"corpus/{family}".encode()).hexdigest()
        receipt.update(corpus_sha256=corpus_hash, holdout="holdout.json")
        for suite, n in ((gate.GENERAL, 5), (gate.CANARY, 48)):
            _set_outcomes(eval_dir, suite, set(range(n)))
        _write(root / "holdout.json", {
            "sha256": corpus_hash, "counts": {"input": 101, "clean": 101, "contaminated": 0},
            "suite": {suite: sorted(ids) for suite, ids in gate.EXPECTED.items()}, "rejections": [],
            "benches": {name: {"task_ids": len(gate.EXPECTED[suite]), "hits": 0,
                               "docs": len(gate.EXPECTED[suite]), "gram_count": 10,
                               "grams_sha256": "a" * 64} for suite, name in gate.AUDIT_BENCHES.items()},
        })
    path = root / "release-input.json"
    _write(path, receipt)
    return path


@pytest.fixture
def runs(tmp_path):
    return tuple({family: _run(tmp_path / generation / family, family, generation) for family in gate.FAMILIES}
                 for generation in ("8.3", "8.2"))


def _invoke(runs, output):
    args = [arg for role, paths in zip(("candidate", "baseline"), runs, strict=True)
            for family, path in reversed(paths.items()) for arg in (f"--{role}", f"{family}={path}")]
    return subprocess.run([sys.executable, str(SCRIPT), *args, "--out-dir", str(output)],
                          capture_output=True, text=True, check=False)


def test_full_cli_promote_with_paired_deltas_and_evidence(runs, tmp_path):
    eval_dir = runs[0][FAMILY].parent / "eval"
    # 18 shared passes, 8 candidate-only, 2 baseline-only (order is immaterial).
    _set_outcomes(eval_dir, gate.V4, set(range(18)) | set(range(20, 28)), reverse=True)
    output = tmp_path / "gate"
    proc = _invoke(runs, output)
    assert proc.returncode == 0, proc.stderr
    decision = json.loads((output / "receipt.json").read_text())
    assert decision["schema"] == "gen83-promotion-gate/1"
    assert decision["decision"] == "promote"
    assert tuple(decision["models"]) == ("12B-Dense", "30B-Dense", "35B-A3B")
    assert all(m["decision"] == "promote" for m in decision["models"].values())
    model = decision["models"][FAMILY]
    v4 = model["comparisons"][gate.V4]
    assert v4 == {"n_paired": 60, "candidate_passed": 26, "baseline_passed": 20,
                  "candidate_only": 8, "baseline_only": 2, "both_passed": 18, "neither_passed": 32,
                  "delta_passes": 6, "delta_percentage_points": 10.0, "mcnemar_p_two_sided_exact": 0.109375}
    tied = model["comparisons"][gate.V5H]
    assert (tied["n_paired"], tied["delta_passes"], tied["mcnemar_p_two_sided_exact"]) == (42, 0, 1.0)
    assert model["contamination_audit"]["rows_scanned"] == 101
    assert model["contamination_audit"]["contaminated"] == 0
    assert model["candidate"]["rows_sha256"][gate.V4] == sha256((eval_dir / "optbench_v4.jsonl").read_bytes()).hexdigest()
    assert model["baseline"]["receipt_sha256"] == sha256(runs[1][FAMILY].read_bytes()).hexdigest()
    md = (output / "comparison.md").read_text()
    assert "| 12B-Dense | PROMOTE | 0 | 5/5 | 48/50 | 26/60 vs 20/60; +6 (+10.00 pp); p=0.109375 |" in md
    assert "Unseen-v5h" in md and "Batch decision: PROMOTE" in md


@pytest.mark.parametrize(("suite", "passed", "reason"), [
    (gate.GENERAL, 4, "4/5 below 5/5"), (gate.CANARY, 47, "47/50 below 48/50"),
    (gate.V4, 19, "solve-count regression"), (gate.V5H, 12, "solve-count regression"),
])
def test_floors_and_any_observed_regression_hold_the_batch(runs, suite, passed, reason):
    _set_outcomes(runs[0][FAMILY].parent / "eval", suite, set(range(passed)))
    report = gate.build_gate(*runs)
    assert report["decision"] == "hold"
    model = report["models"][FAMILY]
    assert model["decision"] == "hold" and reason in " ".join(model["reasons"])
    assert report["models"]["30B-Dense"]["decision"] == "promote"
    if suite == gate.V4:  # one loss is not significant, but the observed regression still holds
        assert model["comparisons"][suite]["mcnemar_p_two_sided_exact"] == 1.0
    if suite == gate.V5H:
        pair = model["comparisons"][suite]
        assert (pair["candidate_only"], pair["baseline_only"], pair["delta_passes"]) == (0, 8, -8)
        assert pair["mcnemar_p_two_sided_exact"] == 2 / 2**8


@pytest.mark.parametrize(("mutation", "reason"), [
    (lambda a: a["counts"].update(contaminated=1), "zero contaminated rows"),
    (lambda a: a["counts"].update(contaminated=False), "zero contaminated rows"),
    (lambda a: a["counts"].update(input=0, clean=0), "nonempty training corpus"),
    (lambda a: a["counts"].update(clean=100), "no rejections"),
    (lambda a: a["rejections"].append({"reason": "contamination"}), "no rejections"),
    (lambda a: a["benches"]["optbench-v5h"].update(hits=1), "zero hits"),
    (lambda a: a["benches"].update(extra={"hits": 1}), "zero hits"),
    (lambda a: a["benches"].pop(gate.CANARY), "incomplete index"),
    (lambda a: a["benches"][gate.V4].update(gram_count=0), "incomplete index"),
    (lambda a: a["suite"][gate.V5H].__setitem__(0, "v5-pub-001"), "wrong task inventory"),
    (lambda a: a.update(sha256="0" * 64), "does not match training receipt"),
])
def test_contamination_audit_requires_positive_complete_evidence(runs, mutation, reason):
    _edit(runs[0][FAMILY].with_name("holdout.json"), mutation)
    model = gate.build_gate(*runs)["models"][FAMILY]
    assert model["decision"] == "hold" and model["contamination_audit"] is None
    assert reason in " ".join(model["reasons"])
    assert set(model["comparisons"]) == {gate.V4, gate.V5H}


@pytest.mark.parametrize(("side", "replace", "reason"), [
    (0, lambda rows: rows[:-1], "incomplete task coverage"),
    (0, lambda rows: [rows[1], *rows[1:]], "duplicate task ID"),
    (1, lambda rows: [rows[0].replace("v5-hld-001", "v5-pub-001"), *rows[1:]], "unexpected or missing task ID"),
    (1, lambda rows: [rows[0].replace('"passed": true', '"passed": 1'), *rows[1:]], "must be a boolean"),
    (1, lambda rows: [rows[0].replace('"verdict": "pass"', '"verdict": "fail"'), *rows[1:]], "verifier verdict"),
    (1, lambda rows: [rows[0].replace('"passed": true', '"passed": false, "passed": true'), *rows[1:]], "duplicate JSON key"),
    (0, lambda rows: [rows[0].replace("1.5", "NaN"), *rows[1:]], "non-finite JSON constant"),
    (0, lambda rows: [rows[0].replace("1.5", "1e500"), *rows[1:]], "non-finite JSON number"),
])
def test_invalid_task_rows_cannot_supply_pairs(runs, side, replace, reason):
    path = runs[side][FAMILY].parent / "eval" / "optbench_v5h.jsonl"
    path.write_text("\n".join(replace(path.read_text().splitlines())), encoding="utf-8")
    model = gate.build_gate(*runs)["models"][FAMILY]
    assert model["decision"] == "hold" and not model["comparisons"]
    assert reason in " ".join(model["reasons"])


def test_missing_audit_or_paired_rows_cannot_promote_on_aggregates(runs):
    runs[0][FAMILY].with_name("holdout.json").unlink()
    (runs[1][FAMILY].parent / "eval" / "optbench_v4.jsonl").unlink()
    report = gate.build_gate(*runs)
    model = report["models"][FAMILY]
    assert report["decision"] == "hold" and model["decision"] == "hold"
    assert not model["comparisons"]
    assert model["reasons"] == ["Gen-8.2: cannot read optbench_v4 rows", "cannot read holdout audit"]


def test_summary_cannot_override_measured_outcomes(runs):
    summary = runs[0][FAMILY].parent / "eval" / "summary.json"
    _edit(summary, lambda value: value[gate.CANARY].update(passed=50))
    model = gate.build_gate(*runs)["models"][FAMILY]
    assert model["decision"] == "hold"
    assert "summary does not match per-task outcomes" in " ".join(model["reasons"])


@pytest.mark.parametrize(("mutation", "reason"), [
    (lambda r: r.update(family="30B-Dense"), "expected 12B-Dense Gen-8.2"),
    (lambda r: r.update(generation="8.3"), "expected 12B-Dense Gen-8.2"),
    (lambda r: r.update(artifact_sha256="main"), "invalid evaluated artifact SHA-256"),
    (lambda r: r.update(artifact_sha256=sha256(f"{FAMILY}/8.3".encode()).hexdigest()), "same artifact SHA-256"),
])
def test_cross_family_or_mislabeled_baseline_fails_closed(runs, mutation, reason):
    _edit(runs[1][FAMILY], mutation)
    model = gate.build_gate(*runs)["models"][FAMILY]
    assert model["decision"] == "hold"
    assert reason in " ".join(model["reasons"])


def test_partial_batch_writes_hold_receipt_and_requires_fresh_output_dir(runs, tmp_path):
    output = tmp_path / "hold"
    runs[0].pop("30B-Dense")
    runs[1]["35B-A3B"].unlink()
    assert _invoke(runs, output).returncode == 1
    path = output / "receipt.json"
    original = path.read_bytes()
    report = json.loads(original)
    assert report["decision"] == "hold"
    assert report["models"]["30B-Dense"]["reasons"] == ["missing Gen-8.3 receipt"]
    assert report["models"]["35B-A3B"]["reasons"] == ["Gen-8.2: cannot read eval receipt"]
    assert "HOLD | n/a" in (output / "comparison.md").read_text()
    assert _invoke(runs, output).returncode == 2
    assert path.read_bytes() == original


def test_duplicate_cli_family_is_a_usage_error(runs, tmp_path, capsys):
    assignment = f"{FAMILY}={runs[0][FAMILY]}"
    output = tmp_path / "gate"
    assert gate.main(["--candidate", assignment, "--candidate", assignment, "--out-dir", str(output)]) == 2
    assert "duplicate --candidate" in capsys.readouterr().err
    assert not output.exists()
