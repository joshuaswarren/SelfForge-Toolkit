"""CPU-only tests for the Gen-8.3 eval-bundle producer: bundle writing,
self-validation, and the holdout-audit projection. No endpoint needed."""

import hashlib
import json

import pytest

from scripts import gen83_eval_bundle as producer
from scripts import gen83_compare_and_promote as gate


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _paired(suite, passed, **extra):
    return [{"task_id": tid, "passed": i < passed, "verdict": "pass" if i < passed else "fail",
             "speedup": 1.5, **extra} for i, tid in enumerate(sorted(gate.EXPECTED[suite]))]


def _rows(suite, passed):
    return [{"id": tid, "passed": i < passed} for i, tid in enumerate(sorted(gate.EXPECTED[suite]))]


def _audit(corpus_sha, *, contaminated=0, hits=None, clean=729, input_n=729):
    bench_meta = {}
    for suite, name in gate.AUDIT_BENCHES.items():
        bench_meta[name] = {"task_ids": len(gate.EXPECTED[suite]),
                            "hits": (hits or {}).get(name, 0),
                            "docs": len(gate.EXPECTED[suite]),
                            "gram_count": 10, "grams_sha256": "a" * 64}
    return {"schema": "gen83-holdout-audit/1", "sha256": corpus_sha,
            "counts": {"input": input_n, "clean": clean, "contaminated": contaminated},
            "suite": {s: sorted(ids) for s, ids in gate.EXPECTED.items()},
            "rejections": [], "benches": bench_meta}


def test_build_bundle_gen83_self_validates(tmp_path):
    out = tmp_path / "35b-a3b"
    audit = _audit(_sha("corpus"))
    path = producer.build_bundle(
        out, family="35B-A3B", generation="8.3", artifact_sha256=_sha("adapter"),
        v4_rows=_paired(gate.V4, 26), v5h_rows=_paired(gate.V5H, 26),
        general_rows=_rows(gate.GENERAL, 5), canary_rows=_rows(gate.CANARY, 48),
        holdout_audit=audit)
    assert path.is_file()
    loaded = gate.load_eval_run(path, release=("35B-A3B", "8.3"))
    assert gate._audit(loaded)["contaminated"] == 0
    assert json.loads((out / "eval" / "summary.json").read_text())[gate.CANARY] == {"total": 50, "passed": 48}


def test_build_bundle_gen82_only_optbench_legs(tmp_path):
    out = tmp_path / "baseline"
    path = producer.build_bundle(
        out, family="35B-A3B", generation="8.2", artifact_sha256=_sha("base"),
        v4_rows=_paired(gate.V4, 20), v5h_rows=_paired(gate.V5H, 20))
    receipt = json.loads(path.read_text())
    assert "holdout" not in receipt and "corpus_sha256" not in receipt
    gate.load_eval_run(path, release=("35B-A3B", "8.2"))


def test_build_bundle_refuses_contaminated_audit(tmp_path):
    out = tmp_path / "dirty"
    with pytest.raises(ValueError, match="contaminated"):
        producer.build_bundle(
            out, family="35B-A3B", generation="8.3", artifact_sha256=_sha("adapter"),
            v4_rows=_paired(gate.V4, 26), v5h_rows=_paired(gate.V5H, 26),
            general_rows=_rows(gate.GENERAL, 5), canary_rows=_rows(gate.CANARY, 48),
            holdout_audit=_audit(_sha("corpus"), contaminated=1, clean=728))


def test_load_v4_receipt_normalizes_verdict_and_rejects_short(tmp_path):
    good = tmp_path / "v4.jsonl"
    raw = []
    for i, tid in enumerate(sorted(gate.EXPECTED[gate.V4])):
        if i == 0:
            # Parity pass below min_speedup (solved=False) must NOT count as a solve.
            raw.append({"task_id": tid, "verdict": "pass", "solved": False, "speedup": 0.9, "min_speedup": 1.02})
        elif i < 21:
            raw.append({"task_id": tid, "verdict": "pass", "solved": True, "speedup": 2.0, "min_speedup": 1.02})
        elif i == 21:
            raw.append({"task_id": tid, "verdict": "fail", "solved": False, "speedup": None,
                        "reason": "verify error: OSError: device unavailable"})
        else:
            raw.append({"task_id": tid, "verdict": "fail", "speedup": None})
    good.write_text("".join(json.dumps(r) + "\n" for r in raw))
    rows = producer.load_v4_receipt(good)
    assert len(rows) == 60 and sum(r["passed"] for r in rows) == 20
    assert rows[0]["passed"] is False and rows[0]["verdict"] == "fail"
    assert rows[21]["reason"] == "verify error: OSError: device unavailable"
    assert "reason" not in rows[0]
    short = tmp_path / "short.jsonl"
    short.write_text(json.dumps({"task_id": "opt-001", "verdict": "pass", "speedup": 2.0}) + "\n")
    with pytest.raises(ValueError, match="exactly"):
        producer.load_v4_receipt(short)


@pytest.mark.parametrize("bad_patch,match", [
    ({"verdict": "skipped"}, "verdict must be"),
    ({"verdict": "error"}, "verdict must be"),
    ({"status": "skipped"}, "invalid status"),
    ({"status": None}, "invalid status"),
    ({"skipped": True}, "skipped/errored"),
    ({"error": "worker crash"}, "skipped/errored"),
])
def test_load_v4_receipt_rejects_skipped_errored_and_unrecognized_rows(tmp_path, bad_patch, match):
    raw = [{"task_id": tid, "verdict": "pass", "solved": True, "speedup": 2.0}
           for tid in sorted(gate.EXPECTED[gate.V4])]
    raw[-1].update(bad_patch)
    path = tmp_path / "bad_v4.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in raw), encoding="utf-8")
    with pytest.raises(ValueError, match=match):
        producer.load_v4_receipt(path)


def test_run_v5h_preserves_verifier_error_reason(monkeypatch):
    import types

    task = types.SimpleNamespace(task_id="v5-hld-001", min_speedup=1.0)
    monkeypatch.setitem(
        __import__("sys").modules,
        "optbench_v5h",
        types.SimpleNamespace(load_tasks_v5h=lambda: [task]),
    )
    monkeypatch.setitem(
        __import__("sys").modules,
        "optbench_v5_eval",
        types.SimpleNamespace(
            chat_with_usage=lambda *a, **kw: ("", {}),
            run_task_eval=lambda *a, **kw: {
                "verdict": "fail",
                "speedup": None,
                "reason": "verifier runtime error: OSError: device unavailable",
            },
        ),
    )
    rows = producer.run_v5h("http://127.0.0.1:0", "m", device="cpu")
    assert rows == [{
        "task_id": "v5-hld-001",
        "passed": False,
        "verdict": "fail",
        "speedup": None,
        "reason": "verifier runtime error: OSError: device unavailable",
    }]


def test_general_grader_matches_battery():
    by_id = {t["id"]: t for t in producer.GENERAL_TASKS}
    assert producer.grade_general(by_id["arithmetic"], "391")
    assert not producer.grade_general(by_id["arithmetic"], "390")
    assert producer.grade_general(by_id["capital"], "Paris")
    assert producer.grade_general(by_id["format_list"], "red, blue, green")
    assert not producer.grade_general(by_id["format_list"], "red blue green")
    assert producer.grade_general(by_id["summary_bound"], "The kernel rollout token receipt.")
    assert not producer.grade_general(by_id["summary_bound"], "kernel " * 30)


def test_canary_rejects_wrong_id_set(tmp_path):
    bad = tmp_path / "canary.jsonl"
    bad.write_text("".join(json.dumps({"id": f"canary-{i:02d}", "prompt": "p", "expected": "x"}) + "\n"
                           for i in range(1, 50)))  # only 49 tasks
    with pytest.raises(ValueError, match="exactly the 50"):
        producer._load_canary(bad)


def test_holdout_audit_screens_all_four_gate_benches(tmp_path):
    """A synthetic clean corpus produces a gate-shaped audit with real counts."""
    v4 = tmp_path / "v4.jsonl"
    v4.write_text("".join(json.dumps({"task_id": t, "spec": f"kernel task {t} unique spec text"}) + "\n"
                          for t in sorted(gate.EXPECTED[gate.V4])))
    canary = tmp_path / "canary.jsonl"
    canary.write_text("".join(json.dumps({"id": t, "prompt": f"canary prompt {t} unique"}) + "\n"
                              for t in sorted(gate.EXPECTED[gate.CANARY])))
    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text(json.dumps({"id": "r1", "messages": [
        {"role": "user", "content": "unrelated training row about inference techniques"},
        {"role": "assistant", "content": "answer text unrelated"}]}) + "\n")
    audit = producer.build_holdout_audit(corpus, v4_tasks=v4, canary=canary,
                                         corpus_sha256=hashlib.sha256(b"x").hexdigest())
    assert audit["counts"] == {"input": 1, "clean": 1, "contaminated": 0}
    assert {k: v["task_ids"] for k, v in audit["benches"].items()} == {
        "general_5": 5, "coding_canary_50": 50, "optbench_v4": 60, "optbench-v5h": 42}
    assert all(v["hits"] == 0 for v in audit["benches"].values())


def test_run_canary_scores_substring_and_never_fabricates(tmp_path, monkeypatch):
    good = tmp_path / "canary.jsonl"
    good.write_text("".join(json.dumps({"id": f"canary-{i:02d}", "prompt": "p", "expected": "42"}) + "\n"
                            for i in range(1, 51)))
    monkeypatch.setattr(producer, "chat", lambda *a, **k: "the answer is 42")
    assert all(r["passed"] for r in producer.run_canary("http://x", "m", good))

    def boom(*a, **k):
        raise OSError("endpoint down")
    monkeypatch.setattr(producer, "chat", boom)
    assert not any(r["passed"] for r in producer.run_canary("http://x", "m", good))
