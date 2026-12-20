"""Tests for scripts/rco_recipe.py — the clean RCO 2-bit/3-bit recipe (workbook #124).

Run: python3 -m pytest tests/test_rco_recipe.py   (needs torch for the plan tests)
"""
import json
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import rco_recipe as r


def manifest(tmp: Path, tensors: list[dict]) -> Path:
    p = tmp / "manifest.json"
    p.write_text(json.dumps({"tensors": tensors}))
    return p


ATTN = {"name": "blk.0.attn_q.weight", "numel": 1024, "shape": [32, 32]}
EXPERT = {"name": "blk.0.mlp.experts.0.weight", "numel": 2048, "shape": [64, 32]}
DOWN = {"name": "blk.0.ffn_down.weight", "numel": 512, "shape": [16, 32]}
NORM = {"name": "output_norm.weight", "numel": 128, "shape": [128]}
EMBD = {"name": "token_embd.weight", "numel": 4096, "shape": [128, 32]}
ODD = {"name": "blk.0.short.weight", "numel": 100, "shape": [10, 10]}


def test_menu_costs_are_unique_sixteenth_bits():
    for menu in (r.TIER_2, r.TIER_3):
        assert len(set(menu.values())) == len(menu)
    # Exact table — every key a real ggml block type llama-quantize parses
    # (gen_ad_tensor_types.QT is id->ggml_type_name). File-level ftypes like
    # Q3_K_M are NOT block types and must never reach the menu.
    from gen_ad_tensor_types import QT
    ggml_names = set(QT.values())
    assert r.TIER_2 == {"IQ2_XXS": 33, "IQ2_XS": 37, "IQ2_S": 41, "Q2_K": 42}
    assert r.TIER_3 == {"IQ3_XXS": 49, "Q3_K": 55}
    assert all(t in ggml_names for t in r.MENUS[0])
    assert set(r.MENUS[0]) == set(r.TIER_2) | set(r.TIER_3)


def test_sensitivity_prior_ordering():
    assert r.sensitivity("token_embd.weight") > r.sensitivity("blk.0.attn_q.weight")
    assert r.sensitivity("blk.0.attn_q.weight") > r.sensitivity("blk.0.mlp.experts.0.weight")
    assert r.sensitivity("blk.0.output_norm.weight") > r.sensitivity("blk.0.ffn_gate.weight")
    assert r.sensitivity("blk.0.mystery.weight") == r.DEFAULT_SENSITIVITY


def test_quantizable_rules():
    assert not r.quantizable("token_embd.weight", [128, 32], 4096)
    assert not r.quantizable("output_norm.weight", [128], 128)
    assert not r.quantizable("blk.0.short.weight", [10, 10], 100)
    assert r.quantizable("blk.0.attn_q.weight", [32, 32], 1024)


def test_manifest_parsing(tmp_path):
    p = manifest(tmp_path, [ATTN, ODD])
    rows = r.load_manifest(p)
    assert [t["name"] for t in rows] == [ATTN["name"], ODD["name"]]
    # bare {name: numel} mapping works too
    p2 = tmp_path / "map.json"
    p2.write_text(json.dumps({"a.weight": 256}))
    assert r.load_manifest(p2)[0]["numel"] == 256
    # numel derived from shape
    p3 = tmp_path / "shaped.json"
    p3.write_text(json.dumps([{"name": "w", "shape": [4, 64]}]))
    assert r.load_manifest(p3)[0]["numel"] == 256
    for bad in ([], [{"numel": 5}], [{"name": "x"}], [{"name": "x", "numel": -3}],
                [{"name": "x", "numel": 256}, {"name": "x", "numel": 256}]):
        p4 = tmp_path / "bad.json"
        p4.write_text(json.dumps(bad))
        with pytest.raises(ValueError):
            r.load_manifest(p4)


def test_plan_hits_the_exact_budget():
    pytest.importorskip("torch")
    rows = [ATTN, EXPERT, DOWN, NORM, EMBD, ODD]
    plan = r.make_plan(rows, 3.0)
    spent = sum(t["numel"] * r.MENUS[0][plan["assignment"][t["name"]]]
                for t in (ATTN, EXPERT, DOWN))
    q = ATTN["numel"] + EXPERT["numel"] + DOWN["numel"]
    assert spent == r.budget_units([ATTN, EXPERT, DOWN], 3.0)
    assert plan["bpw_actual"] == round(spent / 16 / q, 4)
    # every assigned type comes from the union menu; pinned ones are F16
    assert set(plan["assignment"].values()) <= set(r.MENUS[0])
    assert plan["pinned"] == {NORM["name"]: "F16", EMBD["name"]: "F16", ODD["name"]: "F16"}


def test_plan_prefers_sensitive_tensors_at_tight_budgets():
    pytest.importorskip("torch")
    # Just enough budget for the high-sensitivity attention tensor to reach 3-bit
    # while the expert floor-sits — the prior's whole point.
    plan = r.make_plan([ATTN, EXPERT], 2.4)
    att = r.MENUS[0][plan["assignment"][ATTN["name"]]]
    exp = r.MENUS[0][plan["assignment"][EXPERT["name"]]]
    assert att > exp


def test_plan_tier_restriction_and_scores_override():
    pytest.importorskip("torch")
    plan2 = r.make_plan([ATTN, EXPERT, DOWN], 2.5, tier=2)
    assert set(plan2["assignment"].values()) <= set(r.TIER_2)
    plan3 = r.make_plan([ATTN, EXPERT, DOWN], 3.28, tier=3)
    assert set(plan3["assignment"].values()) <= set(r.TIER_3)
    # A measured score beats the prior: push the expert to the priciest 2-bit type.
    scored = r.make_plan([ATTN, EXPERT], 2.52,
                         scores={EXPERT["name"]: {t: 100.0 * b for t, b in r.TIER_2.items()},
                                 ATTN["name"]: {t: 0.0 for t in r.TIER_2}})
    assert r.MENUS[0][scored["assignment"][EXPERT["name"]]] >= \
        r.MENUS[0][scored["assignment"][ATTN["name"]]]


def test_plan_rejects_impossible_budgets():
    pytest.importorskip("torch")
    with pytest.raises(ValueError):
        r.make_plan([ATTN, EXPERT], 1.0)     # below the cheapest type
    with pytest.raises(ValueError):
        r.make_plan([ATTN, EXPERT], 5.0)     # above the priciest type
    with pytest.raises(ValueError):
        r.make_plan([NORM, EMBD], 3.0)       # nothing quantizable


def test_imatrix_required_flags_iq_types():
    pytest.importorskip("torch")
    plan = r.make_plan([ATTN, EXPERT, DOWN], 2.3)
    iq = {n for n, t in plan["assignment"].items() if t in r.IMATRIX_TYPES}
    assert set(plan["imatrix_required"]) == iq


def test_tensor_type_lines_match_llama_quantize_format():
    pytest.importorskip("torch")
    plan = r.make_plan([ATTN, ODD], 2.56)
    lines = r.tensor_type_lines(plan)
    assert f"^{re.escape(ATTN['name'])}$={plan['assignment'][ATTN['name']].lower()}" in lines
    assert f"^{re.escape(ODD['name'])}$=f16" in lines
    assert all(line.startswith("^") and "$=" in line for line in lines)
    # every emitted type token is a ggml block type llama-quantize accepts
    from gen_ad_tensor_types import QT
    assert all(line.split("=")[-1].upper() in set(QT.values()) for line in lines)


def test_cli_plan_writes_plan_and_type_file(tmp_path):
    pytest.importorskip("torch")
    m = manifest(tmp_path, [ATTN, EXPERT, NORM])
    plan_json = tmp_path / "plan.json"
    tt = tmp_path / "tt.txt"
    rc = r.main(["plan", "--manifest", str(m), "--bpw", "2.52",
                 "--plan-json", str(plan_json), "--tensor-type-file", str(tt)])
    assert rc == 0
    plan = json.loads(plan_json.read_text())
    assert plan["schema"] == r.SCHEMA and plan["quantizable_tensors"] == 2
    assert tt.read_text().strip() != ""


def test_determinism():
    pytest.importorskip("torch")
    rows = [ATTN, EXPERT, DOWN]
    assert r.make_plan(rows, 2.9)["assignment"] == r.make_plan(rows, 2.9)["assignment"]
