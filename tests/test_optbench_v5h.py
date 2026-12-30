"""OptBench-v5 held-out expansion — 42 unseen tasks (#15848, WB #232)."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).absolute().parents[1] / "scripts"))
import optbench_v5 as v5  # noqa: E402
import optbench_v5h as v5h  # noqa: E402


def test_table_is_42_tasks_across_7_families_5_tiers():
    tasks = v5h.load_tasks_v5h()
    assert len(tasks) == 42
    assert len({t.family for t in tasks}) == 7
    assert {t.tier for t in tasks} == set(v5.TIERS)
    assert {t.family for t in tasks} == set(v5h.H_FAMILY_SPECS)
    assert len({t.task_id for t in tasks}) == 42
    assert all(t.task_id.startswith("v5-hld-") for t in tasks)
    assert all(t.split == v5h.HELDOUT_SPLIT for t in tasks)


def test_manifest_pin_is_the_computed_sha():
    assert v5h.HELDOUT_MANIFEST_SHA256 == v5h.heldout_manifest_sha256()
    # a wrong pin fails loudly, like the public manifest's
    with pytest.raises(RuntimeError, match="manifest drift"):
        v5h.load_tasks_v5h(expected_sha256="0" * 64)


def test_no_overlap_with_public_split():
    res = v5h.validate_heldout_disjointness()
    assert res["ok"] and res["heldout_tasks"] == 42
    pub = v5.load_tasks_v5()
    assert not ({t.task_id for t in v5h.load_tasks_v5h()}
                & {t.task_id for t in pub})
    assert not (set(v5h.H_FAMILY_SPECS) & set(v5.FAMILY_SPECS))


def test_no_overlap_with_confirm_namespace():
    for t in v5h.load_tasks_v5h():
        assert not t.task_id.startswith(("v5-pub-", "v5-cfm-"))


def test_disjointness_fails_on_family_shadowing():
    fake = [v5.TaskV5(**{**t.__dict__,
                       "family": ("fused_swiglu_proj" if i == 0 else t.family)})
            for i, t in enumerate(v5h.load_tasks_v5h())]
    with pytest.raises(ValueError, match="shadow"):
        v5h.validate_heldout_disjointness(h_tasks=fake)


def test_tier_and_family_filters():
    tasks = v5h.load_tasks_v5h(tier="attention_gqa_mla")
    assert len(tasks) == 12  # paged_kv_gather + rotary_partial_apply
    tasks = v5h.load_tasks_v5h(families=["silu_and_mul_gate"])
    assert len(tasks) == 6
    with pytest.raises(ValueError, match="Unknown held-out families"):
        v5h.load_tasks_v5h(families=["nope"])
    with pytest.raises(ValueError, match="Unknown OptBench-v5 tier"):
        v5h.load_tasks_v5h(tier="nope")


def test_cli_smoke_parity_honors_the_tier_filter(monkeypatch, capsys):
    checked = []

    def verify(_src, task, **_kwargs):
        checked.append(task.family)
        return {"verdict": "pass", "max_abs_err": 0.0}

    monkeypatch.setattr(v5, "verify_v5_pair", verify)
    assert v5h.main(["--tier", "attention_gqa_mla", "--smoke-parity"]) == 0
    assert checked == ["paged_kv_gather", "rotary_partial_apply"]
    assert "2/2 families" in capsys.readouterr().out


def test_cli_verify_manifest_reports_the_full_split_with_a_tier_filter(capsys):
    assert v5h.main(["--tier", "attention_gqa_mla", "--verify-manifest"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["tasks"] == report["disjointness"]["heldout_tasks"] == 42
    assert report["families"] == len(report["disjointness"]["families"]) == 7


def test_every_variant_regime_and_six_shapes():
    for fam, meta in v5h.H_FAMILY_SPECS.items():
        assert len(meta["shapes"]) == 6, fam
        assert "smoke_shapes" in meta, fam
        assert len(meta["smoke_shapes"]) == len(meta["inputs"]), fam
    tasks = v5h.load_tasks_v5h()
    assert {t.regime for t in tasks} == set(v5.REGIMES)


torch = pytest.importorskip("torch", reason="needs torch for real parity")


@pytest.mark.parametrize("family", sorted(v5h.H_FAMILY_SPECS))
def test_bench_impl_matches_ref_on_smoke_shapes(family):
    t = next(t for t in v5h.load_tasks_v5h() if t.family == family)
    verdict = v5.verify_v5_pair(t.bench_impl, t, device="cpu",
                              shapes_override=v5h.H_FAMILY_SPECS[family]["smoke_shapes"])
    assert verdict["verdict"] == "pass", verdict.get("reason")


@pytest.mark.parametrize("family", sorted(v5h.H_FAMILY_SPECS))
def test_a_wrong_candidate_fails_verification(family):
    t = next(t for t in v5h.load_tasks_v5h() if t.family == family)
    bad = "def forward(*a):\n    import torch\n    return torch.zeros_like(a[0])"
    verdict = v5.verify_v5_pair(bad, t, device="cpu",
                                shapes_override=v5h.H_FAMILY_SPECS[family]["smoke_shapes"])
    # zeros_like(a[0]) may coincidentally match expert_offsets (int64 of zeros
    # is wrong shape) — every family must fail for shape, dtype or error:
    assert verdict["verdict"] == "fail", (family, verdict)
