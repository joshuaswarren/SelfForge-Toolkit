"""Exercise the G44 receipt reducer with synthetic scores and logits, not live measurements."""

import json
import math
from hashlib import sha256
from zipfile import ZipFile

import numpy as np
import pytest

from scripts import g44_12b_baseline as g44

def _write(path, value):
    path.write_text(json.dumps(value) + "\n", encoding="utf-8")


@pytest.fixture
def evidence(tmp_path, monkeypatch):
    monkeypatch.setattr(g44, "VOCAB_SIZE", 2)
    reference = g44.gate.load_eval_run(g44.ROOT / g44.REFERENCE)
    modified = {True: 5, False: 1}
    base_dir, adapted_dir = tmp_path / "base", tmp_path / "adapted"
    base_dir.mkdir()
    adapted_dir.mkdir()
    summary = {}
    for suite, rows in reference.rows.items():
        unadapted = []
        for source in rows.values():
            row = source.copy()
            result = row["passed"]
            if modified[result]:
                modified[result] -= 1
                row["passed"] = not result
                if "verdict" in row:
                    row["verdict"] = "fail" if result else "pass"
            unadapted.append(row)
        (base_dir / f"{suite}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in unadapted))
        (adapted_dir / f"{suite}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows.values()))
        summary[suite] = {"total": len(rows), "passed": sum(row["passed"] for row in unadapted)}
    _write(base_dir / "summary.json", summary)
    _write(adapted_dir / "summary.json", reference.summary)

    ids = sorted(g44.TASK_IDS)
    prompts = {tid: [int(bit) for bit in f"{i:08b}"] for i, tid in enumerate(ids)}
    prefixes = [sha256(json.dumps(prompts[tid], separators=(",", ":")).encode()).hexdigest() for tid in ids]
    scores = np.zeros((len(ids), 2), dtype=np.float32)
    # An identical, nonuniform row in both arms contributes zero only when
    # aligned by task ID; the adapted export is saved in reverse order.
    scores[-1] = [math.log(7), 0.0]
    base, adapted = tmp_path / "base.npz", tmp_path / "adapted.npz"
    np.savez(base, task_ids=ids, prefix_sha256=prefixes, logits=scores,
             base_weights_sha256=g44.WEIGHTS_SHA, adapter_sha256="")
    scores[0] = [math.log(3), 0.0]
    np.savez(adapted, task_ids=ids[::-1], prefix_sha256=prefixes[::-1], logits=scores[::-1],
             base_weights_sha256=g44.WEIGHTS_SHA, adapter_sha256=g44.ADAPTER_SHA)
    base_receipt, adapted_receipt = base_dir / "receipt.json", adapted_dir / "receipt.json"
    for receipt, archive, adapter in ((base_receipt, base, None), (adapted_receipt, adapted, g44.ADAPTER_SHA)):
        rows_sha = {suite: sha256((receipt.parent / f"{suite}.jsonl").read_bytes()).hexdigest()
                    for suite in g44.gate.EXPECTED}
        _write(receipt, {"schema": g44.gate.INPUT_SCHEMA, "family": "12B-Dense", "base": g44.BASE,
                         "revision": g44.REVISION, "artifact_sha256": adapter or g44.WEIGHTS_SHA,
                         "base_weights_sha256": g44.WEIGHTS_SHA, "tokenizer_sha256": g44.TOKENIZER_SHA,
                         "adapter_sha256": adapter, "dtype": "bf16", "harness_bundle_sha256": g44.HARNESS_SHA,
                         "eval_summary": "summary.json", "prompt_token_ids": prompts, "settings_sha256": "1" * 64,
                         "logits_sha256": sha256(archive.read_bytes()).hexdigest(), "rows_sha256": rows_sha,
                         "summary_sha256": sha256((receipt.parent / "summary.json").read_bytes()).hexdigest()})
    return base_receipt, adapted_receipt, base, adapted


def _args(evidence, out):
    return [part for flag, value in zip(
        ("--unadapted-eval", "--adapted-eval", "--unadapted-logits", "--adapted-logits", "--out"),
        (*evidence, out), strict=True) for part in (flag, str(value))]


def test_paired_mcnemar_and_directional_kl(evidence, tmp_path):
    out = tmp_path / "output.json"
    assert g44.main(_args(evidence, out)) == 0
    receipt = json.loads(out.read_text())
    assert receipt["status"] == "measured"
    assert receipt["mcnemar"] == {
        "method": "exact two-sided", "pairs": 157, "both_passed": 128, "both_failed": 23,
        "adapted_only": 5, "unadapted_only": 1, "p_value": 0.21875,
    }
    assert receipt["kl_divergence"]["positions"] == 157
    assert receipt["kl_divergence"]["mean"] == pytest.approx(0.5 * math.log(4 / 3) / 157)


@pytest.mark.parametrize("tamper, error", [
    (lambda x: x["task_ids"].__setitem__(0, x["task_ids"][1]), "unique task IDs"),
    (lambda x: x["prefix_sha256"].__setitem__(0, "b" * 64), "differs from the evaluator prompt"),
    (lambda x: x["logits"].__setitem__((0, 0), np.nan), "finite float32 logits"),
    (lambda x: x.update(logits=x["logits"][:, :1]), "full vocabulary"),
    (lambda x: x.update(adapter_sha256=""), "unexpected adapter_sha256"),
])
def test_bad_logits_are_rejected(evidence, tamper, error):
    path = evidence[3]
    with np.load(path, allow_pickle=False) as archive:
        data = dict(archive)
    tamper(data)
    np.savez(path, **data)
    receipt = json.loads(evidence[1].read_text())
    receipt["logits_sha256"] = sha256(path.read_bytes()).hexdigest()
    _write(evidence[1], receipt)
    with pytest.raises(ValueError, match=error):
        g44.build_receipt(*evidence)


@pytest.mark.parametrize("name", ["base_weights_sha256", "logits"])
def test_non_array_npz_member_is_rejected(evidence, tmp_path, capsys, name):
    path = evidence[2]
    with ZipFile(path, "a") as archive:
        archive.writestr(name, b"not a NumPy array")
    receipt = json.loads(evidence[0].read_text())
    receipt["logits_sha256"] = sha256(path.read_bytes()).hexdigest()
    _write(evidence[0], receipt)

    out = tmp_path / "output.json"
    assert g44.main(_args(evidence, out)) == 1
    assert f"expected {name} to be a NumPy array" in capsys.readouterr().err
    assert not out.exists()


@pytest.mark.parametrize("missing", ["receipt.json", "summary.json", "optbench_v4.jsonl", "base.npz"])
def test_missing_unadapted_files_cannot_produce_a_measured_receipt(evidence, tmp_path, missing):
    path = evidence[2] if missing == "base.npz" else evidence[0].with_name(missing)
    path.unlink()
    out = tmp_path / "output.json"
    assert g44.main(_args(evidence, out)) == 1
    assert not out.exists()


def test_missing_adapter_identity_leaves_blocked_receipt_untouched(evidence, tmp_path):
    data = json.loads(evidence[0].read_text())
    del data["adapter_sha256"]
    _write(evidence[0], data)
    out = tmp_path / "output.json"
    out.write_text("blocked")
    assert g44.main(_args(evidence, out)) == 1
    assert out.read_text() == "blocked"


@pytest.mark.parametrize("key, value, error", [
    ("base_weights_sha256", "1" * 64, "expected base_weights_sha256"),
    ("tokenizer_sha256", "1" * 64, "expected tokenizer_sha256"),
    ("dtype", "int8", "expected dtype"),
    ("settings_sha256", "e" * 64, "eval settings differ"),
    ("prompt_token_ids", {}, "evaluator prompts differ"),
    ("logits_sha256", "e" * 64, "logits digest does not match"),
])
def test_unmatched_or_unpinned_evidence_is_rejected(evidence, key, value, error):
    path = evidence[1]
    receipt = json.loads(path.read_text())
    receipt[key] = value
    _write(path, receipt)
    with pytest.raises(ValueError, match=error):
        g44.build_receipt(*evidence)


def test_count_preserving_outcome_swap_is_rejected(evidence):
    path = evidence[0].with_name("optbench_v4.jsonl")
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    passing = next(r for r in rows if r["passed"])
    failing = next(r for r in rows if not r["passed"])
    passing.update(passed=False, verdict="fail")
    failing.update(passed=True, verdict="pass")
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match="rows_sha256 differs from evaluator receipt"):
        g44.build_receipt(*evidence)


def test_kl_retains_tiny_signal_and_handles_large_ratios():
    base = np.array([0, 0, -1000], dtype=np.float32)
    assert g44.forward_kl(base, base) == 0
    close = np.array([1e-9, 0, -1000], dtype=np.float32)
    assert g44.forward_kl(base, close) == pytest.approx(1.25e-19, rel=1e-6, abs=0)
    far = np.array([-1000, -1000, 0], dtype=np.float32)
    assert g44.forward_kl(base, far) == pytest.approx(1000 - math.log(2))


def test_checked_in_blocker_has_no_inferred_results():
    receipt = json.loads((g44.ROOT / "data/receipts/g44_unadapted_12b_baseline.json").read_text())
    assert receipt["schema"] == g44.SCHEMA
    assert receipt["unadapted"]["revision"] == g44.REVISION
    assert receipt["adapted"]["artifact_sha256"] == g44.ADAPTER_SHA
    if receipt["status"] == "blocked":
        assert receipt["unadapted"]["combined_157_passed"] is None
        assert receipt["mcnemar"] is None
        assert receipt["kl_divergence"] is None
        assert receipt["missing_evidence"]
    else:
        assert receipt["status"] == "measured"
        assert 0 <= receipt["mcnemar"]["p_value"] <= 1
        assert 0 <= receipt["kl_divergence"]["mean"] < math.inf
