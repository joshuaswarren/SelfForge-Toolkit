"""Unrotated-RCO Pareto guard tests (workbook #188, Chiseled transfer).

Run: python3 -m pytest tests/test_rco_pareto_guard.py
"""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import rco_pareto_guard as g


def own_plan(**prov):
    return {"schema": "selfforge-rco-recipe/1", "model": "SelfForge-35B",
            "assignment": {"blk.0.attn_q.weight": "q3_k_m"},
            "provenance": prov}


def test_raw_rco_table_is_flagged_unrotated():
    # A plain RCO plan with no GSQ-rotation provenance — exactly the shape
    # Chiseled shipped ("we did not recompute the GSQ rotation").
    found = g.flags({"schema": "selfforge-rco-recipe/1", "model": "X",
                     "assignment": {}})
    assert g.UNROTATED in found
    ok, _ = g.check({"model": "X", "assignment": {}})
    assert not ok


def test_gsq_rotated_self_plan_passes():
    plan = own_plan(gsq_rotation=True, allocation_source="self",
                    rotation_model="SelfForge-35B", target_model="SelfForge-35B")
    assert g.flags(plan) == []
    ok, found = g.check(plan)
    assert ok and found == []


def test_donor_transplant_without_rotation_recompute_flagged():
    # Transplanted allocation + fresh imatrix but no re-rotated grid.
    plan = own_plan(gsq_rotation=False,
                    allocation_source="ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO")
    found = g.flags(plan)
    assert g.UNROTATED in found and g.DONOR_UNROTATED in found
    # A declared rotation for a DIFFERENT model does not rescue a transplant.
    plan2 = own_plan(gsq_rotation=True, rotation_model="Qwen4-35B-A3B",
                     allocation_source="ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO")
    assert g.DONOR_UNROTATED in g.flags(plan2)
    # Recomputed rotation for the target clears the transplant flag.
    plan3 = own_plan(gsq_rotation=True, allocation_source="ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO",
                     rotation_recomputed=True, rotation_model="SelfForge-35B",
                     target_model="SelfForge-35B")
    assert g.DONOR_UNROTATED not in g.flags(plan3)


def test_self_source_is_not_a_transplant():
    plan = own_plan(gsq_rotation=True, allocation_source="self",
                    target_model="SelfForge-35B", rotation_model="SelfForge-35B")
    assert g.flags(plan) == []


def test_missing_target_model_flagged_and_strict():
    plan = {"assignment": {}, "provenance": {"gsq_rotation": True}}
    found = g.flags(plan)
    assert g.MISSING_MODEL in found
    assert not g.check(plan)[0]


def test_cli_exit_codes(tmp_path, capsys):
    p = tmp_path / "plan.json"
    p.write_text(json.dumps({"model": "X", "assignment": {}}))
    assert g.main(["check", "--plan", str(p)]) == 1
    good = tmp_path / "good.json"
    good.write_text(json.dumps(own_plan(gsq_rotation=True, allocation_source="self",
                                        rotation_model="SelfForge-35B",
                                        target_model="SelfForge-35B")))
    assert g.main(["check", "--plan", str(good)]) == 0
    out = capsys.readouterr().out
    assert "pareto-guard: clean" in out


def test_garbage_input():
    with pytest.raises(ValueError):
        g.flags([1, 2])
    with pytest.raises(ValueError):
        g.flags({"provenance": "nope"})
