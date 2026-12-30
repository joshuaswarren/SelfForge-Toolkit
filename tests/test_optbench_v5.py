"""Tests for OptBench-v5 (180-task production benchmark + split firewall, #15594)."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import optbench_v5 as v5  # noqa: E402


def test_public_registry_counts_and_frozen_manifest():
    tasks = v5.load_tasks_v5()
    assert len(tasks) == 180
    assert 150 <= len(tasks) <= 200
    assert len({t.task_id for t in tasks}) == 180
    assert len(v5.TIERS) == 5
    assert len(v5.FAMILY_SPECS) == 30
    assert v5.manifest_sha256(tasks) == v5.PUBLIC_MANIFEST_SHA256

    # Exactly 36 tasks per tier (6 families x 6 variants)
    for tier in v5.TIERS:
        tier_tasks = v5.load_tasks_v5(tier=tier)
        assert len(tier_tasks) == 36
        assert len({t.family for t in tier_tasks}) == 6

    # All public tasks strictly tagged and prefixed
    for t in tasks:
        assert t.split == v5.PUBLIC_SPLIT
        assert t.task_id.startswith("v5-pub-")
        assert t.min_speedup == v5.MIN_SPEEDUP_V5
        assert len(t.inputs) == len(t.dtypes) == len(t.shapes)
        prompt = v5.task_prompt_v5(t)
        assert "def forward(" in prompt
        # Prompt must never leak ref_impl or bench_impl
        assert t.ref_impl not in prompt
        assert t.bench_impl not in prompt


def test_manifest_drift_fails_closed():
    with pytest.raises(RuntimeError, match="manifest drift"):
        v5.load_tasks_v5(expected_sha256="0" * 64)


def test_shape_overrides_must_supply_exactly_one_shape_per_input():
    task = v5.load_tasks_v5(families=["fused_residual_rmsnorm"])[0]
    smoke = v5.FAMILY_SPECS[task.family]["smoke_shapes"]
    for shapes in ((), smoke[:-1], (*smoke, (1,))):
        with pytest.raises(ValueError, match="one shape per input"):
            v5.make_inputs_v5(task, shapes_override=shapes)


def test_all_30_families_bench_vs_ref_parity_cpu():
    """Every one of the 30 production operator families must compile and pass
    exact numerical parity between bench_impl and ref_impl across uniform,
    sparse, and unaligned strided distributions."""
    tasks = v5.load_tasks_v5()
    seen = set()
    for t in tasks:
        if t.family in seen:
            continue
        seen.add(t.family)
        smoke = v5.FAMILY_SPECS[t.family]["smoke_shapes"]
        verdict = v5.verify_v5_pair(
            t.bench_impl, t, device="cpu", shapes_override=smoke,
            dists=("uniform", "sparse", "unaligned"),
        )
        assert verdict["verdict"] == "pass", f"{t.family} failed parity: {verdict}"
    assert len(seen) == 30


def test_verify_v5_pair_rejects_broken_candidate():
    t = v5.load_tasks_v5(families=["fused_residual_rmsnorm"])[0]
    smoke = v5.FAMILY_SPECS[t.family]["smoke_shapes"]
    bad_src = "def forward(x, residual, w):\n    return torch.zeros_like(x)"
    v = v5.verify_v5_pair(bad_src, t, device="cpu", shapes_override=smoke)
    assert v["verdict"] == "fail"
    assert "max_abs_err" in v["reason"]


def test_verify_v5_pair_catches_runtime_exception_and_dtype_mismatch():
    t = v5.load_tasks_v5(families=["fused_residual_rmsnorm"])[0]
    smoke = v5.FAMILY_SPECS[t.family]["smoke_shapes"]

    crash_src = "def forward(x, residual, w):\n    raise RuntimeError('boom inside kernel')"
    v_crash = v5.verify_v5_pair(crash_src, t, device="cpu", shapes_override=smoke)
    assert v_crash["verdict"] == "fail"
    assert "runtime error" in v_crash["reason"]
    assert "RuntimeError" in v_crash["reason"]

    wrong_dtype_src = (
        "def forward(x, residual, w):\n"
        "    y = x + residual\n"
        "    return (y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + 1e-6) * w).double()"
    )
    v_dtype = v5.verify_v5_pair(wrong_dtype_src, t, device="cpu", shapes_override=smoke)
    assert v_dtype["verdict"] == "fail"
    assert "dtype" in v_dtype["reason"]


def test_manifest_sha256_and_public_row_include_input_meta():
    from dataclasses import replace

    tasks = v5.load_tasks_v5()
    target = next(t for t in tasks if t.input_meta)
    row = target.to_public_row()
    assert "input_meta" in row
    assert row["input_meta"] == target.input_meta

    sha_orig = v5.manifest_sha256([target])
    mutated = replace(target, input_meta={"mutated_key": {"kind": "changed"}})
    sha_mut = v5.manifest_sha256([mutated])
    assert sha_mut != sha_orig


def _build_valid_private_manifest_dict() -> dict:
    """Create a synthetic 15-task private confirm manifest covering all 5 tiers
    with disjoint shapes from public_benchmark."""
    families_per_tier = []
    for tier in v5.TIERS:
        fams = sorted(f for f, m in v5.FAMILY_SPECS.items() if m["tier"] == tier)
        families_per_tier.extend(fams[:3])  # 3 families x 5 tiers = 15 confirm tasks
    rows = []
    for i, fam in enumerate(families_per_tier, start=1):
        # Use unique confirm smoke-like shapes guaranteed disjoint from public shapes
        base_smoke = v5.FAMILY_SPECS[fam]["smoke_shapes"]
        rows.append({
            "task_id": f"v5-cfm-{i:03d}",
            "family": fam,
            "regime": "confirm_heldout",
            "shapes": [list(s) for s in base_smoke],
        })
    return {
        "schema": "optbench-v5-private-confirm/1",
        "version": "OptBench-v5.0-confirm-test",
        "tasks": rows,
    }


def test_private_confirm_manifest_valid_and_export_firewall(tmp_path):
    manifest_path = tmp_path / "private_confirm.json"
    raw = json.dumps(_build_valid_private_manifest_dict(), indent=2)
    manifest_path.write_text(raw)
    sha = hashlib.sha256(manifest_path.read_bytes()).hexdigest()

    cfm = v5.load_private_confirm_manifest(manifest_path, expected_sha256=sha)
    assert len(cfm.tasks) == 15
    assert set(cfm.tiers_covered) == set(v5.TIERS)
    assert all(t.split == v5.PRIVATE_CONFIRM_SPLIT for t in cfm.tasks)

    # Export firewall MUST refuse to write private confirm tasks to a public JSONL
    with pytest.raises(PermissionError, match="Refusing to serialize non-public"):
        v5.export_public_jsonl(cfm.tasks, tmp_path / "leak.jsonl")

    # Public export succeeds cleanly
    pub_rec = v5.export_public_jsonl(v5.load_tasks_v5()[:5], tmp_path / "pub.jsonl")
    assert pub_rec["rows"] == 5


def test_private_confirm_manifest_rejects_public_shape_contamination(tmp_path):
    data = _build_valid_private_manifest_dict()
    # Inject a shape tuple copied directly from public_benchmark
    pub0 = v5.load_tasks_v5()[0]
    data["tasks"][0]["family"] = pub0.family
    data["tasks"][0]["shapes"] = [list(s) for s in pub0.shapes]

    p = tmp_path / "contaminated.json"
    p.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="Contamination detected"):
        v5.load_private_confirm_manifest(p)


def test_private_confirm_manifest_rejects_public_prefix_and_missing_tiers(tmp_path):
    data = _build_valid_private_manifest_dict()
    data["tasks"][0]["task_id"] = "v5-pub-999"
    p = tmp_path / "bad_prefix.json"
    p.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="must start with 'v5-cfm-'"):
        v5.load_private_confirm_manifest(p)

    # Missing tiers rejected
    data2 = _build_valid_private_manifest_dict()
    for row in data2["tasks"]:
        row["family"] = "fused_residual_rmsnorm"
        row["shapes"] = [[i + 5, 130] for i in range(2)] + [[130]]
    # Ensure distinct shapes
    for idx, row in enumerate(data2["tasks"]):
        row["shapes"] = [[idx + 10, 130], [idx + 10, 130], [130]]
    p2 = tmp_path / "missing_tiers.json"
    p2.write_text(json.dumps(data2))
    with pytest.raises(ValueError, match="missing required tiers"):
        v5.load_private_confirm_manifest(p2)


def test_summarize_v5_run_includes_tiers_and_tokens_to_solve():
    rows = [
        {"task_id": "v5-pub-001", "tier": "multi_pass_fused", "verdict": "pass",
         "prompt_tokens": 300, "completion_tokens": 120, "reasoning_tokens": 20, "wall_s": 1.1, "gen_s": 0.6},
        {"task_id": "v5-pub-040", "tier": "attention_gqa_mla", "verdict": "pass",
         "prompt_tokens": 400, "completion_tokens": 180, "reasoning_tokens": 40, "wall_s": 1.9, "gen_s": 1.0},
        {"task_id": "v5-pub-110", "tier": "moe_routed_combine", "verdict": "fail",
         "prompt_tokens": 350, "completion_tokens": 250, "reasoning_tokens": 90, "wall_s": 2.5, "gen_s": 1.4},
    ]
    summary = v5.summarize_v5_run(rows)
    assert summary["tasks"] == 3
    assert summary["passed"] == 2
    assert summary["by_tier"]["multi_pass_fused"] == {"tasks": 1, "passed": 1}
    assert summary["by_tier"]["moe_routed_combine"] == {"tasks": 1, "passed": 0}
    tts = summary["total_tokens_to_solve"]
    assert tts["total_tokens"] == 1600
    assert tts["reasoning_tokens"] == 150
    assert tts["tokens_per_solved_task"] == 800.0
    assert tts["median_tokens_solved"] == 500.0
