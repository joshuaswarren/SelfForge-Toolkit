"""Exercise the G44 receipt reducer with synthetic scores and logits, not live measurements."""

import json
import math
from hashlib import sha256

import numpy as np
import pytest

from scripts import g44_12b_baseline as g44

WEIGHTS = "a" * 64


def _write(path, value):
    path.write_text(json.dumps(value) + "\n", encoding="utf-8")


@pytest.fixture
def evidence(tmp_path, monkeypatch):
    monkeypatch.setattr(g44, "VOCAB_SIZE", 2)
    reference = g44.gate.load_eval_run(g44.ROOT / g44.REFERENCE)
    modified = {True: 5, False: 1}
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
        (tmp_path / f"{suite}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in unadapted))
        summary[suite] = {"total": len(rows), "passed": sum(row["passed"] for row in unadapted)}
    _write(tmp_path / "summary.json", summary)
    receipt = tmp_path / "receipt.json"
    _write(receipt, {"schema": g44.gate.INPUT_SCHEMA, "family": "12B-Dense",
                     "base": g44.BASE, "revision": g44.REVISION, "artifact_sha256": WEIGHTS,
                     "adapter_sha256": None, "dtype": "bf16", "harness_bundle_sha256": g44.HARNESS_SHA,
                     "eval_summary": "summary.json"})

    ids = sorted(g44.TASK_IDS)
    prefixes = [sha256(tid.encode()).hexdigest() for tid in ids]
    scores = np.zeros((len(ids), 2), dtype=np.float32)
    base, adapted = tmp_path / "base.npz", tmp_path / "adapted.npz"
    np.savez(base, task_ids=ids, prefix_sha256=prefixes, logits=scores,
             base_weights_sha256=WEIGHTS, adapter_sha256="")
    scores[0] = [math.log(3), 0.0]
    np.savez(adapted, task_ids=ids[::-1], prefix_sha256=prefixes[::-1], logits=scores[::-1],
             base_weights_sha256=WEIGHTS, adapter_sha256=g44.ADAPTER_SHA)
    return receipt, base, adapted


def test_paired_mcnemar_and_directional_kl(evidence, tmp_path):
    out = tmp_path / "output.json"
    args = ["--unadapted-eval", str(evidence[0]), "--unadapted-logits", str(evidence[1]),
            "--adapted-logits", str(evidence[2]), "--out", str(out)]
    assert g44.main(args) == 0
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
    (lambda x: x["prefix_sha256"].__setitem__(0, "b" * 64), "prefixes differ"),
    (lambda x: x["logits"].__setitem__((0, 0), np.nan), "finite float32 logits"),
    (lambda x: x.update(logits=x["logits"][:, :1]), "full vocabulary"),
    (lambda x: x.update(adapter_sha256=""), "unexpected adapter_sha256"),
])
def test_bad_logits_are_rejected(evidence, tamper, error):
    with np.load(evidence[2], allow_pickle=False) as archive:
        data = dict(archive)
    tamper(data)
    np.savez(evidence[2], **data)
    with pytest.raises(ValueError, match=error):
        g44.build_receipt(*evidence)


def test_missing_adapter_identity_leaves_blocked_receipt_untouched(evidence, tmp_path):
    data = json.loads(evidence[0].read_text())
    del data["adapter_sha256"]
    _write(evidence[0], data)
    out = tmp_path / "output.json"
    out.write_text("blocked")
    assert g44.main(["--unadapted-eval", str(evidence[0]), "--unadapted-logits", str(evidence[1]),
                     "--adapted-logits", str(evidence[2]), "--out", str(out)]) == 1
    assert out.read_text() == "blocked"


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
