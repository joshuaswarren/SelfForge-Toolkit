"""Tests for OptBench-Apple (93-task Apple Silicon benchmark + split firewall, #15987)."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import optbench_apple as oa  # noqa: E402


def test_public_registry_counts_and_frozen_manifest():
    tasks = oa.load_tasks_apple()
    assert len(tasks) == 93
    assert 90 <= len(tasks) <= 120
    assert len({t.task_id for t in tasks}) == 93
    assert len(oa.TIERS) == 6
    assert len(oa.FAMILY_SPECS) == 31
    assert oa.manifest_sha256(tasks) == oa.PUBLIC_MANIFEST_SHA256

    # Every public task strictly tagged and prefixed; each tier >= 15 tasks
    for t in tasks:
        assert t.split == oa.PUBLIC_SPLIT
        assert t.task_id.startswith("oa-pub-")
        assert t.min_speedup == oa.MIN_SPEEDUP_APPLE
        assert len(t.inputs) == len(t.dtypes) == len(t.shapes)
        prompt = oa.task_prompt_apple(t)
        assert "def forward(" in prompt
        # Prompt must never leak ref_impl or bench_impl
        assert t.ref_impl not in prompt
        assert t.bench_impl not in prompt
    for tier in oa.TIERS:
        tier_tasks = oa.load_tasks_apple(tier=tier)
        assert len(tier_tasks) >= 15, f"{tier} below 30+ family bar"


def test_manifest_drift_fails_closed():
    with pytest.raises(RuntimeError, match="manifest drift"):
        oa.load_tasks_apple(expected_sha256="0" * 64)


def test_all_31_families_bench_vs_ref_parity_cpu():
    """Every one of the 31 production operator families must compile and pass
    strict numerical parity between bench_impl and ref_impl across uniform,
    sparse, and unaligned strided distributions."""
    tasks = oa.load_tasks_apple()
    seen = set()
    for t in tasks:
        if t.family in seen:
            continue
        seen.add(t.family)
        smoke = oa.FAMILY_SPECS[t.family]["smoke_shapes"]
        verdict = oa.verify_apple_pair(
            t.bench_impl, t, device="cpu", shapes_override=smoke,
            dists=("uniform", "sparse", "unaligned"),
        )
        assert verdict["verdict"] == "pass", f"{t.family} failed parity: {verdict}"
    assert len(seen) == 31


def test_verify_apple_pair_rejects_broken_candidate():
    t = oa.load_tasks_apple(families=["apple_residual_rmsnorm_decode"])[0]
    smoke = oa.FAMILY_SPECS[t.family]["smoke_shapes"]
    bad_src = "def forward(x, residual, w):\n    return torch.zeros_like(x)"
    v = oa.verify_apple_pair(bad_src, t, device="cpu", shapes_override=smoke)
    assert v["verdict"] == "fail"
    assert "max_abs_err" in v["reason"]


def test_verify_apple_pair_catches_runtime_exception_and_dtype_mismatch():
    t = oa.load_tasks_apple(families=["apple_residual_rmsnorm_decode"])[0]
    smoke = oa.FAMILY_SPECS[t.family]["smoke_shapes"]

    crash_src = "def forward(x, residual, w):\n    raise RuntimeError('boom inside kernel')"
    v_crash = oa.verify_apple_pair(crash_src, t, device="cpu", shapes_override=smoke)
    assert v_crash["verdict"] == "fail"
    assert "runtime error" in v_crash["reason"]
    assert "RuntimeError" in v_crash["reason"]

    wrong_dtype_src = (
        "def forward(x, residual, w):\n"
        "    y = x + residual\n"
        "    return (y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + 1e-6) * w).double()"
    )
    v_dtype = oa.verify_apple_pair(wrong_dtype_src, t, device="cpu", shapes_override=smoke)
    assert v_dtype["verdict"] == "fail"
    assert "dtype" in v_dtype["reason"]


def test_manifest_sha256_and_public_row_include_input_meta():
    from dataclasses import replace

    tasks = oa.load_tasks_apple()
    target = next(t for t in tasks if t.input_meta)
    row = target.to_public_row()
    assert "input_meta" in row
    assert row["input_meta"] == target.input_meta

    sha_orig = oa.manifest_sha256([target])
    mutated = replace(target, input_meta={"mutated_key": {"kind": "changed"}})
    sha_mut = oa.manifest_sha256([mutated])
    assert sha_mut != sha_orig


def _build_valid_private_manifest_dict() -> dict:
    """Create a synthetic 18-task private confirm manifest covering all 6 tiers
    with disjoint shapes from public_benchmark."""
    families_per_tier = []
    for tier in oa.TIERS:
        fams = sorted(f for f, m in oa.FAMILY_SPECS.items() if m["tier"] == tier)
        families_per_tier.extend(fams[:3])  # 3 families x 6 tiers = 18 confirm tasks
    rows = []
    for i, fam in enumerate(families_per_tier, start=1):
        # Use unique confirm smoke-like shapes guaranteed disjoint from public shapes
        base_smoke = oa.FAMILY_SPECS[fam]["smoke_shapes"]
        rows.append({
            "task_id": f"oa-cfm-{i:03d}",
            "family": fam,
            "regime": "confirm_heldout",
            "shapes": [list(s) for s in base_smoke],
        })
    return {
        "schema": "optbench-apple-private-confirm/1",
        "version": "OptBench-Apple-1.0-confirm-test",
        "tasks": rows,
    }


def test_private_confirm_manifest_valid_and_export_firewall(tmp_path):
    manifest_path = tmp_path / "private_confirm.json"
    raw = json.dumps(_build_valid_private_manifest_dict(), indent=2)
    manifest_path.write_text(raw)
    sha = hashlib.sha256(manifest_path.read_bytes()).hexdigest()

    cfm = oa.load_private_confirm_manifest(manifest_path, expected_sha256=sha)
    assert len(cfm.tasks) == 18
    assert set(cfm.tiers_covered) == set(oa.TIERS)
    assert all(t.split == oa.PRIVATE_CONFIRM_SPLIT for t in cfm.tasks)

    # Export firewall MUST refuse to write private confirm tasks to a public JSONL
    with pytest.raises(PermissionError, match="Refusing to serialize non-public"):
        oa.export_public_jsonl(cfm.tasks, tmp_path / "leak.jsonl")

    # Public export succeeds cleanly
    pub_rec = oa.export_public_jsonl(oa.load_tasks_apple()[:5], tmp_path / "pub.jsonl")
    assert pub_rec["rows"] == 5


def test_private_confirm_manifest_rejects_non_list_tasks(tmp_path):
    """A manifest whose `tasks` is not a list is named, not crashed on (audit 2026-12-24)."""
    data = _build_valid_private_manifest_dict()
    data["tasks"] = {"t0": data["tasks"][0]}
    p = tmp_path / "dict_tasks.json"
    p.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="'tasks' must be a list"):
        oa.load_private_confirm_manifest(p)


def test_private_confirm_manifest_rejects_public_shape_contamination(tmp_path):
    data = _build_valid_private_manifest_dict()
    # Inject a shape tuple copied directly from public_benchmark
    pub0 = oa.load_tasks_apple()[0]
    data["tasks"][0]["family"] = pub0.family
    data["tasks"][0]["shapes"] = [list(s) for s in pub0.shapes]

    p = tmp_path / "contaminated.json"
    p.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="Contamination detected"):
        oa.load_private_confirm_manifest(p)


def test_private_confirm_manifest_rejects_public_prefix_and_missing_tiers(tmp_path):
    data = _build_valid_private_manifest_dict()
    data["tasks"][0]["task_id"] = "oa-pub-999"
    p = tmp_path / "bad_prefix.json"
    p.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="must start with 'oa-cfm-'"):
        oa.load_private_confirm_manifest(p)

    # Missing tiers rejected
    data2 = _build_valid_private_manifest_dict()
    for idx, row in enumerate(data2["tasks"]):
        row["family"] = "apple_residual_rmsnorm_decode"
        row["shapes"] = [[idx + 10, 130], [idx + 10, 130], [130]]
    p2 = tmp_path / "missing_tiers.json"
    p2.write_text(json.dumps(data2))
    with pytest.raises(ValueError, match="missing tier coverage"):
        oa.load_private_confirm_manifest(p2)


def test_row_solved_and_summarize_ignores_a_string_solved_value():
    """A receipt row whose ``solved`` is not a real boolean (a hand-edited
    "false", a null) must not flip a failed task into a pass; the verdict
    decides, and verdict-only rows still score as before."""
    fail_row = {"task_id": "oa-pub-001", "tier": "decode_bandwidth",
                "solved": "false", "verdict": "fail"}
    assert oa.row_solved(fail_row) is False
    assert oa.summarize_apple_run([fail_row])["passed"] == 0
    assert oa.row_solved({"task_id": "t", "solved": None, "verdict": "fail"}) is False
    # a genuine bool is taken verbatim, both ways
    assert oa.row_solved({"solved": True, "verdict": "fail"}) is True
    assert oa.row_solved({"solved": False, "verdict": "pass"}) is False
    # legacy verdict-only rows keep working
    assert oa.row_solved({"verdict": "pass"}) is True
    assert oa.summarize_apple_run([{"task_id": "t", "tier": "decode_bandwidth",
                                    "verdict": "pass"}])["passed"] == 1


def test_summarize_apple_run_includes_tiers_and_tokens_to_solve():
    rows = [
        {"task_id": "oa-pub-001", "tier": "decode_bandwidth", "verdict": "pass",
         "prompt_tokens": 300, "completion_tokens": 120, "reasoning_tokens": 20, "wall_s": 1.1, "gen_s": 0.6},
        {"task_id": "oa-pub-040", "tier": "attention_mps_fused", "verdict": "pass",
         "prompt_tokens": 400, "completion_tokens": 180, "reasoning_tokens": 40, "wall_s": 1.9, "gen_s": 1.0},
        {"task_id": "oa-pub-080", "tier": "moe_routed_decode", "verdict": "fail",
         "prompt_tokens": 350, "completion_tokens": 250, "reasoning_tokens": 90, "wall_s": 2.5, "gen_s": 1.4},
    ]
    summary = oa.summarize_apple_run(rows)
    assert summary["tasks"] == 3
    assert summary["passed"] == 2
    assert summary["by_tier"]["decode_bandwidth"] == {"tasks": 1, "passed": 1}
    assert summary["by_tier"]["moe_routed_decode"] == {"tasks": 1, "passed": 0}
    tts = summary["total_tokens_to_solve"]
    assert tts["total_tokens"] == 1600
    assert tts["reasoning_tokens"] == 150
    assert tts["tokens_per_solved_task"] == 800.0
    assert tts["median_tokens_solved"] == 500.0
