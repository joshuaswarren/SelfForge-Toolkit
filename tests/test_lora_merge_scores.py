"""CPU-only scoring tests for trusted offline LoRA-merge eval receipts."""

import json
from hashlib import sha256
from statistics import geometric_mean

import pytest

from scripts import gen83_compare_and_promote as gate
from scripts import lora_merge_scores as scores


def _write(path, value):
    path.write_text(json.dumps(value) + "\n", encoding="utf-8")


def _edit(path, fn):
    data = json.loads(path.read_text(encoding="utf-8"))
    fn(data)
    _write(path, data)


def _adapter(root):
    for name in (scores.WEIGHTS, scores.CONFIG):
        (root / name).write_bytes(f"{name}:{root.name}".encode(encoding="utf-8"))
    return tuple(sha256((root / name).read_bytes()).hexdigest() for name in (scores.WEIGHTS, scores.CONFIG))


def _evaluation(root, passes=(21, 7), speedup=2.0, family="12B-Dense", reverse=False, claim=True):
    root.mkdir(parents=True)
    artifact_sha, config_sha = _adapter(root)
    eval_dir = root / "eval"
    eval_dir.mkdir()
    speeds = list(speedup) if isinstance(speedup, (list, tuple)) else [speedup]
    summary = {}
    for suite, n in zip(gate.PAIRED, passes, strict=True):
        ids = sorted(gate.EXPECTED[suite])
        is_pass = (lambda i: i < n) if isinstance(n, int) else (lambda i: i in n)
        rows = [dict(task_id=t, passed=is_pass(i), verdict="pass" if is_pass(i) else "fail",
                     speedup=speeds[i % len(speeds)] if is_pass(i) else None) for i, t in enumerate(ids)]
        if reverse:
            rows.reverse()
        (eval_dir / f"{suite}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        entry = dict(passed=sum(1 for i in range(len(ids)) if is_pass(i)), total=len(ids))
        if claim is True:
            passed_speeds = [speeds[i % len(speeds)] for i in range(len(ids)) if is_pass(i)]
            entry["geomean_speedup"] = round(geometric_mean(passed_speeds), 3) if passed_speeds else 0.0
        elif claim is not False:
            entry["geomean_speedup"] = claim
        summary[suite] = entry
    _write(eval_dir / "summary.json", summary)
    receipt = root / "receipt.json"
    _write(receipt, {"family": family, "eval_summary": "eval/summary.json",
                     "artifact_sha256": artifact_sha, "config_sha256": config_sha})
    return receipt


def _edit_rows(path, fn):
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    fn(rows)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def _reject(receipt):
    with pytest.raises(ValueError) as excinfo:
        scores.read_run(receipt)
    return str(excinfo.value)


def test_read_run_scores_outcomes_provenance_and_ignores_extra_suites(tmp_path):
    receipt = _evaluation(tmp_path / "run")
    _edit(receipt.parent / "eval/summary.json", lambda value: value.update(general_5={"passed": 5, "total": 5}))
    run = scores.read_run(receipt)
    assert set(run) == {"family", "evidence", "scores", "outcomes"}
    assert run["family"] == "12B-Dense"
    assert set(run["evidence"]) == {"artifact_sha256", "config_sha256", "receipt_sha256",
                                    "summary_sha256", "rows_sha256"}
    assert set(run["scores"]) == set(gate.PAIRED) and set(run["outcomes"]) == set(gate.PAIRED)
    assert run["scores"][gate.V4] == {"passed": 21, "total": 60, "geomean_speedup": 2.0}
    assert run["scores"][gate.V5H] == {"passed": 7, "total": 42, "geomean_speedup": 2.0}
    for suite, passed in zip(gate.PAIRED, (21, 7), strict=True):
        outcomes = run["outcomes"][suite]
        assert set(outcomes) == gate.EXPECTED[suite]
        assert len(outcomes) == len(gate.EXPECTED[suite]) and sum(outcomes.values()) == passed
        assert all(type(value) is bool for value in outcomes.values())
        assert [task for task, ok in outcomes.items() if ok] == sorted(gate.EXPECTED[suite])[:passed]
    eval_dir = receipt.parent / "eval"
    evidence = run["evidence"]
    assert evidence["receipt_sha256"] == sha256(receipt.read_bytes()).hexdigest()
    assert evidence["summary_sha256"] == sha256((eval_dir / "summary.json").read_bytes()).hexdigest()
    for suite in gate.PAIRED:
        assert evidence["rows_sha256"][suite] == sha256((eval_dir / f"{suite}.jsonl").read_bytes()).hexdigest()
    assert evidence["artifact_sha256"] == sha256((receipt.parent / scores.WEIGHTS).read_bytes()).hexdigest()
    assert evidence["config_sha256"] == sha256((receipt.parent / scores.CONFIG).read_bytes()).hexdigest()


def test_geomean_rounds_to_three_decimals(tmp_path):
    receipt = _evaluation(tmp_path / "run", passes=(20, 2), speedup=[2.0, 3.0])
    run = scores.read_run(receipt)
    assert run["scores"][gate.V4]["geomean_speedup"] == 2.449  # 2.0 and 3.0, ten of each
    assert run["scores"][gate.V5H]["geomean_speedup"] == 2.449


def test_zero_passes_score_zero(tmp_path):
    run = scores.read_run(_evaluation(tmp_path / "none", passes=(0, 0)))
    assert all(run["scores"][suite]["geomean_speedup"] == 0.0 for suite in gate.PAIRED)
    assert all(sum(values.values()) == 0 for values in run["outcomes"].values())


def test_rejects_missing_summary_geomean(tmp_path):
    receipt = _evaluation(tmp_path / "run", claim=False)
    assert "geomean_speedup does not match passing tasks" in _reject(receipt)


def test_row_and_key_order_is_immaterial(tmp_path):
    straight = scores.read_run(_evaluation(tmp_path / "straight"))
    reversed_rows = scores.read_run(_evaluation(tmp_path / "reversed", reverse=True))
    assert reversed_rows["scores"] == straight["scores"] and reversed_rows["outcomes"] == straight["outcomes"]


def test_failing_rows_need_no_speedup(tmp_path):
    receipt = _evaluation(tmp_path / "run")
    path = receipt.parent / "eval/optbench_v5h.jsonl"
    _edit_rows(path, lambda rows: rows[-1].update(speedup="garbage"))
    run = scores.read_run(receipt)
    assert run["outcomes"][gate.V5H][sorted(gate.EXPECTED[gate.V5H])[-1]] is False


@pytest.mark.parametrize("family", [None, "", "   ", 12, ["12B-Dense"]])
def test_rejects_missing_or_blank_family(tmp_path, family):
    receipt = _evaluation(tmp_path / "run")
    _edit(receipt, lambda value: value.update(family=family))
    assert "missing model family" in _reject(receipt)


@pytest.mark.parametrize("digest", ["A" * 64, "ab", 123, None])
def test_rejects_malformed_adapter_digests(tmp_path, digest):
    receipt = _evaluation(tmp_path / "run")
    _edit(receipt, lambda value: value.update(artifact_sha256=digest, config_sha256=digest))
    assert "invalid adapter_config.json SHA-256" in _reject(receipt)


def test_rejects_malformed_weights_digest(tmp_path):
    receipt = _evaluation(tmp_path / "run")
    _edit(receipt, lambda value: value.update(artifact_sha256="ab"))
    assert "invalid evaluated artifact SHA-256" in _reject(receipt)


def test_rejects_missing_config_digest(tmp_path):
    receipt = _evaluation(tmp_path / "run")
    _edit(receipt, lambda value: value.pop("config_sha256"))
    assert "invalid adapter_config.json SHA-256" in _reject(receipt)


@pytest.mark.parametrize("summary_ref, reason", [
    ("/etc/passwd", "must be relative"), ("", "missing eval summary path"), (42, "missing eval summary path"),
    ("eval/nope.json", "cannot read eval summary"),
])
def test_rejects_bad_summary_reference(tmp_path, summary_ref, reason):
    receipt = _evaluation(tmp_path / "run")
    _edit(receipt, lambda value: value.update(eval_summary=summary_ref))
    assert reason in _reject(receipt)


@pytest.mark.parametrize("raw, reason", [
    ("{oops", None), ("[]", "expected a JSON object"),
    ('{"family": "a", "family": "b"}', "duplicate JSON key"), ('{"family": NaN}', "non-finite JSON constant"),
    ('{"family": "a", "eval_summary": 1e999}', "non-finite JSON number"),
])
def test_rejects_corrupt_receipt_json(tmp_path, raw, reason):
    receipt = _evaluation(tmp_path / "run")
    receipt.write_text(raw, encoding="utf-8")
    error = _reject(receipt)
    assert reason is None or reason in error


def test_rejects_unreadable_summary(tmp_path):
    receipt = _evaluation(tmp_path / "run")
    (receipt.parent / "eval/summary.json").unlink()
    assert "cannot read eval summary" in _reject(receipt)


@pytest.mark.parametrize("suite", gate.PAIRED)
def test_rejects_missing_leg(tmp_path, suite):
    receipt = _evaluation(tmp_path / "run")
    (receipt.parent / "eval" / f"{suite}.jsonl").unlink()
    assert f"cannot read {suite} rows" in _reject(receipt)


@pytest.mark.parametrize("suite", gate.PAIRED)
@pytest.mark.parametrize("mutation, reason", [
    (lambda rows: rows.pop(), "incomplete task coverage"),
    (lambda rows: rows.insert(0, dict(rows[0])), "duplicate task ID"),
    (lambda rows: rows[0].update(task_id="opt-999"), "unexpected or missing task ID"),
    (lambda rows: rows[0].update(passed=1), "passed must be a boolean"),
    (lambda rows: rows[0].update(verdict="fail"), "verifier verdict does not match passed"),
])
def test_rejects_corrupt_leg_rows(tmp_path, suite, mutation, reason):
    receipt = _evaluation(tmp_path / "run")
    path = receipt.parent / "eval" / f"{suite}.jsonl"
    _edit_rows(path, mutation)
    error = _reject(receipt)
    assert error.startswith(suite) and reason in error


@pytest.mark.parametrize("suite", gate.PAIRED)
@pytest.mark.parametrize("replacement, reason", [
    ('"passed": false, "passed": true', "duplicate JSON key"),
    ("NaN", "non-finite JSON constant"), ("1e999", "non-finite JSON number"),
])
def test_rejects_strict_json_violations_in_rows(tmp_path, suite, replacement, reason):
    receipt = _evaluation(tmp_path / "run")
    path = receipt.parent / "eval" / f"{suite}.jsonl"
    text = path.read_text(encoding="utf-8")
    needle = '"passed": true' if reason == "duplicate JSON key" else "2.0"
    path.write_text(text.replace(needle, replacement, 1), encoding="utf-8")
    assert reason in _reject(receipt)


@pytest.mark.parametrize("mutation, reason", [
    (lambda rows: rows[0].pop("speedup"), "invalid passing speedup"),
    (lambda rows: rows[0].update(speedup=0), "invalid passing speedup"),
    (lambda rows: rows[0].update(speedup=-1.5), "invalid passing speedup"),
    (lambda rows: rows[0].update(speedup="2.0"), "invalid passing speedup"),
    (lambda rows: rows[0].update(speedup=True), "invalid passing speedup"),
])
def test_rejects_missing_or_nonpositive_passing_speedups(tmp_path, mutation, reason):
    receipt = _evaluation(tmp_path / "run")
    _edit_rows(receipt.parent / "eval/optbench_v4.jsonl", mutation)
    assert reason in _reject(receipt)


@pytest.mark.parametrize("suite", gate.PAIRED)
def test_rejects_summary_disagreeing_with_legs(tmp_path, suite):
    receipt = _evaluation(tmp_path / "run")
    _edit(receipt.parent / "eval/summary.json", lambda value: value[suite].update(passed=50))
    assert "summary does not match per-task outcomes" in _reject(receipt)


def test_rejects_summary_missing_a_scored_suite(tmp_path):
    receipt = _evaluation(tmp_path / "run")
    _edit(receipt.parent / "eval/summary.json", lambda value: value.pop(gate.V5H))
    assert "optbench_v5h: summary does not match per-task outcomes" in _reject(receipt)


@pytest.mark.parametrize("claimed", [2.5, None, "2.0"])
def test_rejects_claimed_geomean_that_disagrees(tmp_path, claimed):
    receipt = _evaluation(tmp_path / "run", claim=claimed)
    assert "geomean_speedup does not match passing tasks" in _reject(receipt)


def test_rejects_boolean_claimed_geomean(tmp_path):
    receipt = _evaluation(tmp_path / "run", claim=2.5)
    _edit(receipt.parent / "eval/summary.json", lambda value: value[gate.V4].update(geomean_speedup=True))
    assert "geomean_speedup does not match passing tasks" in _reject(receipt)


def test_compare_pairs_suites_with_sorted_gained_and_lost_ids(tmp_path):
    baseline = scores.read_run(_evaluation(tmp_path / "base", passes=(20, 10), speedup=1.0))
    v4 = set(range(18)) | set(range(20, 24))  # 18 shared passes, 4 gained, 2 lost
    candidate = scores.read_run(_evaluation(tmp_path / "cand", passes=(v4, set(range(10))),
                                            speedup=2.0, reverse=True))
    paired = scores.compare(candidate, baseline)
    assert tuple(paired) == gate.PAIRED
    ids = sorted(gate.EXPECTED[gate.V4])
    assert paired[gate.V4] == {"n_paired": 60, "candidate_passed": 22, "baseline_passed": 20,
                               "candidate_only": 4, "baseline_only": 2, "both_passed": 18, "neither_passed": 36,
                               "delta_passes": 2, "delta_percentage_points": 100 * 2 / 60,
                               "mcnemar_p_two_sided_exact": gate.mcnemar_exact_two_sided(4, 2),
                               "delta_geomean_speedup": 1.0,
                               "gained": ids[20:24], "lost": ids[18:20]}
    assert paired[gate.V5H]["gained"] == [] and paired[gate.V5H]["lost"] == []
    assert paired[gate.V5H]["delta_passes"] == 0 and paired[gate.V5H]["delta_geomean_speedup"] == 1.0
    assert paired[gate.V5H]["mcnemar_p_two_sided_exact"] == 1.0


def test_compare_of_identical_runs_is_a_zeroed_pair(tmp_path):
    run = scores.read_run(_evaluation(tmp_path / "run"))
    paired = scores.compare(run, scores.read_run(_evaluation(tmp_path / "same")))
    for suite in gate.PAIRED:
        assert paired[suite]["delta_passes"] == 0
        assert paired[suite]["delta_geomean_speedup"] == 0.0
        assert paired[suite]["gained"] == [] == paired[suite]["lost"]
        assert paired[suite]["mcnemar_p_two_sided_exact"] == 1.0


def test_compare_rejects_family_mismatch(tmp_path):
    candidate = scores.read_run(_evaluation(tmp_path / "cand"))
    baseline = scores.read_run(_evaluation(tmp_path / "base", family="30B-Dense"))
    with pytest.raises(ValueError) as excinfo:
        scores.compare(candidate, baseline)
    assert "family mismatch" in str(excinfo.value)
