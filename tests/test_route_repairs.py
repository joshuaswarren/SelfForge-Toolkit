"""Practice chooses a repair; the same paired Gen-8 gate judges every tier."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import gen8_promotion_gate as gate
import optbench_apple_heldout as apple
import optbench_v5h
import route_repairs as router


def census(tmp_path, *attempts):
    path = tmp_path / "census.jsonl"
    path.write_text("".join(json.dumps({"task_id": f"v5-pub-{i:03d}", "solved": False,
                                       "repairs": results}) + "\n"
                            for i, results in enumerate(attempts, 1)))
    return path


def arm(root, tier):
    folder = root / tier
    folder.mkdir()
    ids = {gate.LEG_V5H: [task.task_id for task in optbench_v5h.load_tasks_v5h()],
           gate.LEG_CANARY: [f"canary-{i:02d}" for i in range(1, 51)],
           gate.LEG_GENERAL: gate.GENERAL_IDS,
           gate.LEG_APPLE: [t.task_id for t in apple.load_tasks_apple()] + apple.knowledge_ids()}
    for leg, tasks in ids.items():
        (folder / f"{leg}.jsonl").write_text("".join(
            json.dumps({"task_id": tid, "solved": True}) + "\n" for tid in tasks))
    return folder


def test_cluster_needs_one_arm_that_solves_every_case(tmp_path):
    assert router.route(census(tmp_path, {}))["tier"] == "harness"
    path = census(tmp_path, {"harness": True}, {"harness": False})
    assert router.route(path)["tier"] == "rewrite"
    path = census(tmp_path, {"harness": False, "rewrite": True}, {"harness": True, "rewrite": False})
    assert router.route(path)["tier"] == "training"
    path = census(tmp_path, dict.fromkeys(router.TIERS, False))
    assert router.main([str(path)]) == 1
    assert router.route(path)["action"] == "retry-exhausted"


@pytest.mark.parametrize("results", [({}, {"harness": True}), ({"rewrite": True},),
                                     ({"harness": None},), ({"harness": True, "rewrite": True},)])
def test_refuse_incomplete_skipped_or_post_success_attempts(tmp_path, results):
    with pytest.raises(ValueError):
        router.route(census(tmp_path, *results))


def test_practice_cannot_contain_holdout_or_duplicate_ids(tmp_path):
    path = census(tmp_path, {})
    first = path.read_text()
    for text in (first * 2, first.replace("pub", "hld"), ""):
        path.write_text(text)
        with pytest.raises(ValueError):
            router.route(path)


def test_fifty_unrelated_ids_cannot_replace_the_canary_suite(tmp_path):
    folder = arm(tmp_path, "harness")
    path = folder / f"{gate.LEG_CANARY}.jsonl"
    path.write_text(path.read_text().replace("canary-", "case-"))
    with pytest.raises(ValueError, match="coding_canary_50"):
        router._leg(path, gate.LEG_CANARY)


@pytest.mark.parametrize("tier", router.TIERS)
def test_paired_gate_controls(tmp_path, tier, capsys):
    results = dict.fromkeys(router.TIERS[:router.TIERS.index(tier)], False)
    results[tier] = True
    path = census(tmp_path, results)
    folder = arm(tmp_path, tier)
    paired = (folder / f"{gate.LEG_V5H}.jsonl").read_text()
    baseline = tmp_path / "baseline-v5h.jsonl"
    baseline.write_text(paired.replace("true", "false", 6))
    if tier == "rewrite":
        patch = folder / "patch.gguf"
        patch.write_bytes(bytes(100_000))
        with pytest.raises(ValueError, match="100 KB"):
            router.verify(tmp_path, router.route(path))
        patch.write_bytes(bytes(99_999))
    args = [str(path), "--verify", str(tmp_path)]
    assert router.main(args) == 0
    report = json.loads(capsys.readouterr().out)["gate"]
    assert report["promoted"] and report["legs"][gate.LEG_V5H]["paired"]["n_paired"] == 42
    baseline.write_text(paired)
    assert not router.verify(tmp_path, router.route(path))["promoted"]
    baseline.write_text(paired.replace("true", "false", 6))
    general = folder / f"{gate.LEG_GENERAL}.jsonl"
    rows = general.read_text()
    general.write_text(rows.replace("true", "false", 1))
    assert router.main(args) == 1
    refused = json.loads(capsys.readouterr().out)
    assert not refused["gate"]["promoted"] and refused["tier"] == tier
    for invalid in (rows.replace("true", "1", 1), rows + rows, rows.replace("arithmetic", "other")):
        general.write_text(invalid)
        with pytest.raises(ValueError):
            router.verify(tmp_path, router.route(path))
