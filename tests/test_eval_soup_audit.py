"""Audit-coverage tests: evaluator redaction/disjointness, soup anchor guards,
LoRA re-factorization round-trip, heldout manifest, and reply parsing.

Pins behavior that had no direct unit tests:
- anchor_idx validation on merge_linear / merge_swudi / merge_aswudi (the
  same contract merge_ties got in #320)
- effective_deltas_to_lora SVD round-trip and refusals
- optbench_v5._redact_reason / agent_visible_reason value-stripping
- optbench_v5.validate_split_disjointness contamination firewall
- optbench_apple_heldout twin_signature / oracle_cases
- optbench_apple_heldout._unfenced_json_object
- optbench_v5h._canonical_h_table / heldout_manifest_sha256 pins
"""
import dataclasses
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import adapter_soup_lab as soup  # noqa: E402
import optbench_v5 as v5  # noqa: E402
import optbench_v5h as v5h  # noqa: E402
import optbench_apple_heldout as holdout  # noqa: E402


# ---------------------------------------------------------------------------
# anchor_idx guards (merge_linear / merge_swudi / merge_aswudi)
# ---------------------------------------------------------------------------

def _two_sds():
    key = "model.layers.0.self_attn.q_proj.weight"
    a = {key: torch.ones(4, 4)}
    b = {key: torch.ones(4, 4) * 2.0}
    return [a, b]


@pytest.mark.parametrize("anchor_idx", [-1, 2, True, 0.5])
def test_merge_linear_rejects_an_invalid_anchor(anchor_idx):
    with pytest.raises(ValueError, match="anchor_idx"):
        soup.merge_linear(_two_sds(), [0.8, 0.2], anchor_idx=anchor_idx)


def test_merge_linear_uses_the_named_anchor_for_copied_keys():
    key = "model.layers.0.self_attn.q_proj.weight"
    sds = [{key: torch.ones(4, 4)}, {key: torch.ones(4, 4) * 2.0}]
    # layer 0 out of scope -> copied verbatim from the anchor, not averaged
    merged, _ = soup.merge_linear(sds, [0.8, 0.2], anchor_idx=1, layer_indices=frozenset({1}))
    assert torch.equal(merged[key], sds[1][key])


@pytest.mark.parametrize("merge", [soup.merge_swudi, soup.merge_aswudi])
@pytest.mark.parametrize("anchor_idx", [-1, 2, True, 0.5])
def test_swudi_merges_reject_an_invalid_anchor(merge, anchor_idx):
    with pytest.raises(ValueError, match="anchor_idx"):
        merge(_two_sds(), anchor_idx=anchor_idx)


# ---------------------------------------------------------------------------
# effective_deltas_to_lora
# ---------------------------------------------------------------------------

def _lora_sd(rank=2, out_dim=6, in_dim=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {
        "m.lora_A.weight": torch.randn(rank, in_dim, generator=g),
        "m.lora_B.weight": torch.randn(out_dim, rank, generator=g),
    }


def test_effective_deltas_to_lora_round_trip_is_exact_at_native_rank():
    sd = _lora_sd(rank=2)
    deltas, meta = soup.lora_to_effective_deltas(sd, lora_alpha=4.0)
    out, err = soup.effective_deltas_to_lora(deltas, meta, target_rank=2, lora_alpha=4.0)
    recon = (out["m.lora_B.weight"].double() @ out["m.lora_A.weight"].double()) * (4.0 / 2)
    assert torch.allclose(recon, deltas["m"], atol=1e-9)
    assert err["m"] == 0.0


def test_effective_deltas_to_lora_pads_when_target_rank_exceeds_dims():
    sd = _lora_sd(rank=2)
    deltas, meta = soup.lora_to_effective_deltas(sd, lora_alpha=4.0)
    out, err = soup.effective_deltas_to_lora(deltas, meta, target_rank=4, lora_alpha=4.0)
    assert out["m.lora_A.weight"].shape == (4, 8)
    assert out["m.lora_B.weight"].shape == (6, 4)
    assert err["m"] == 0.0  # zero-padded singulars cost nothing


def test_effective_deltas_to_lora_reports_truncation_error():
    sd = _lora_sd(rank=4)
    deltas, meta = soup.lora_to_effective_deltas(sd, lora_alpha=4.0)
    _, err = soup.effective_deltas_to_lora(deltas, meta, target_rank=1, lora_alpha=4.0)
    assert err["m"] > 0.0


@pytest.mark.parametrize(("rank", "alpha", "match"),
                         [(0, 4.0, "target_rank"), (-1, 4.0, "target_rank"),
                          (2, 0.0, "lora_alpha"), (2, -1.0, "lora_alpha")])
def test_effective_deltas_to_lora_refuses_bad_hyperparameters(rank, alpha, match):
    deltas, meta = soup.lora_to_effective_deltas(_lora_sd(), lora_alpha=4.0)
    with pytest.raises(ValueError, match=match):
        soup.effective_deltas_to_lora(deltas, meta, target_rank=rank, lora_alpha=alpha)


# ---------------------------------------------------------------------------
# optbench_v5 reason redaction
# ---------------------------------------------------------------------------

def test_redact_reason_strips_measured_values():
    assert v5._redact_reason("max_abs_err 0.9123 > 0.01") == "output values differ beyond tolerance"
    out = v5._redact_reason("sparse: max_abs_err 0.9123 > 0.01")
    assert out == "sparse: output values differ beyond tolerance"
    assert "0.9123" not in out


def test_redact_reason_keeps_the_category_and_strips_operands():
    assert v5._redact_reason("got shape [2, 3] != want [4, 5]") == "shape mismatch"
    assert v5._redact_reason("got dtype fp16 != want fp32") == "dtype mismatch"
    assert v5._redact_reason("runtime error: ValueError: x has dim 3") == "runtime error (ValueError)"
    assert "dim 3" not in v5._redact_reason("runtime error: ValueError: x has dim 3")


def test_redact_reason_keeps_the_public_floor_but_not_the_measurement():
    out = v5._redact_reason("speedup 0.9x < required 1.5x")
    assert out == "speedup below required 1.5x"
    assert "0.9" not in out


def test_agent_visible_reason_honors_the_debug_escape_and_cap():
    verdict = {"reason": "max_abs_err 0.9123 > 0.01"}
    assert v5.agent_visible_reason(verdict, environ={v5.VERIFIER_DEBUG_ENV: "1"}) == "max_abs_err 0.9123 > 0.01"
    assert v5.agent_visible_reason(verdict, environ={}) == "output values differ beyond tolerance"
    long_reason = {"reason": "x" * (v5.AGENT_REASON_CAP + 50)}
    assert len(v5.agent_visible_reason(long_reason, environ={v5.VERIFIER_DEBUG_ENV: "1"})) == v5.AGENT_REASON_CAP


# ---------------------------------------------------------------------------
# optbench_v5 split disjointness firewall
# ---------------------------------------------------------------------------

def _private_task(idx: int, tier: str, base: v5.TaskV5) -> v5.TaskV5:
    return dataclasses.replace(
        base, task_id=f"v5-cfm-{idx:03d}", tier=tier,
        split=v5.PRIVATE_CONFIRM_SPLIT,
        shapes=tuple(tuple(d * 7 + idx for d in s) for s in base.shapes))


def _private_split(n_per_tier: int = 3) -> list[v5.TaskV5]:
    base = v5.load_tasks_v5()[0]
    idx = 0
    out = []
    for tier in v5.TIERS:
        for _ in range(n_per_tier):
            idx += 1
            out.append(_private_task(idx, tier, base))
    return out


def test_validate_split_disjointness_accepts_a_clean_split():
    report = v5.validate_split_disjointness(v5.load_tasks_v5(), _private_split())
    assert isinstance(report, dict)


def test_validate_split_disjointness_requires_a_minimum_size():
    with pytest.raises(ValueError, match="minimum required"):
        v5.validate_split_disjointness(v5.load_tasks_v5(), _private_split()[:10])


def test_validate_split_disjointness_refuses_wrong_split_and_prefix():
    pub = v5.load_tasks_v5()
    bad_split = dataclasses.replace(_private_split()[0], split="public")
    with pytest.raises(ValueError, match="wrong split"):
        v5.validate_split_disjointness(pub, [bad_split] + _private_split()[1:])
    bad_id = dataclasses.replace(_private_split()[0], task_id="v5-pub-999")
    with pytest.raises(ValueError, match="v5-cfm-"):
        v5.validate_split_disjointness(pub, [bad_id] + _private_split()[1:])


def test_validate_split_disjointness_catches_public_contamination():
    pub = v5.load_tasks_v5()
    # same (family, shapes) as a public task under a private id
    twin = dataclasses.replace(pub[0], task_id="v5-cfm-900", split=v5.PRIVATE_CONFIRM_SPLIT)
    priv = _private_split()
    priv[0] = twin
    with pytest.raises(ValueError, match="Contamination"):
        v5.validate_split_disjointness(pub, priv)
    # public task_id reused inside the private split
    id_twin = dataclasses.replace(_private_split()[0], task_id=pub[0].task_id)
    priv = _private_split()
    priv[0] = id_twin
    with pytest.raises(ValueError, match="task_id"):
        v5.validate_split_disjointness(pub, priv)


def test_validate_split_disjointness_catches_internal_duplicates_and_tier_gaps():
    pub = v5.load_tasks_v5()
    priv = _private_split()
    priv[1] = dataclasses.replace(priv[1], task_id=priv[0].task_id)
    with pytest.raises(ValueError, match="Duplicate"):
        v5.validate_split_disjointness(pub, priv)
    priv = _private_split()
    priv[2] = dataclasses.replace(priv[2], shapes=priv[0].shapes, family=priv[0].family)
    with pytest.raises(ValueError, match="Duplicate"):
        v5.validate_split_disjointness(pub, priv)
    base = v5.load_tasks_v5()[0]
    one_tier = [_private_task(100 + i, v5.TIERS[0], base) for i in range(15)]
    with pytest.raises(ValueError, match="missing required tiers"):
        v5.validate_split_disjointness(pub, one_tier)


def test_validate_split_disjointness_refuses_an_unknown_family():
    priv = _private_split()
    priv[0] = dataclasses.replace(priv[0], family="not_a_family")
    with pytest.raises(ValueError, match="unknown family"):
        v5.validate_split_disjointness(v5.load_tasks_v5(), priv)


# ---------------------------------------------------------------------------
# optbench_apple_heldout: twin_signature / oracle_cases
# ---------------------------------------------------------------------------

def test_twin_signature_reads_a_top_level_forward():
    assert holdout.twin_signature("def forward(x, w):\n    return x") == {"x", "w"}
    assert holdout.twin_signature("def other(x):\n    return x") is None
    assert holdout.twin_signature("def forward(:") is None
    # only a top-level def counts: a method named forward does not sign
    assert holdout.twin_signature("class M:\n    def forward(self, x):\n        return x") is None


def _tiny_heldout_task() -> holdout.AppleTask:
    return holdout.AppleTask(
        task_id="aa-0", domain="x", backend="mlx", family="f", op="o", spec="s",
        io=(), constants={"alpha": 1.0}, target_shape="()", tolerance=1e-6,
        constraints={}, rules=(), ref_impl="", ref_python="",
        vectors=(
            {"inputs": {"x": 1.0}, "expect": 2.0},
            {"inputs": {"x": 2.0}, "constants": {"alpha": 5.0}, "expect": 10.0},
        ))


def test_oracle_cases_merge_constants_with_vector_overrides():
    cases = holdout.oracle_cases(_tiny_heldout_task())
    assert [label for label, _, _ in cases] == ["seeded", "vector0", "vector1"]
    assert cases[0][1]["alpha"] == 1.0
    assert cases[1][1]["alpha"] == 1.0 and cases[1][1]["x"] == 1.0
    # a vector-local constant wins over the task constant
    assert cases[2][1]["alpha"] == 5.0 and cases[2][2] == 10.0


# ---------------------------------------------------------------------------
# optbench_apple_heldout._unfenced_json_object
# ---------------------------------------------------------------------------

def test_unfenced_json_object_reads_whole_body_and_embedded_objects():
    assert holdout._unfenced_json_object('{"source": "k"}') == {"source": "k"}
    # a whole-body JSON object is returned verbatim even without a source key
    assert holdout._unfenced_json_object('{"other": 1}') == {"other": 1}
    body = 'notes first {"source": "kernel()", "extra": 2} trailing'
    assert holdout._unfenced_json_object(body) == {"source": "kernel()", "extra": 2}


def test_unfenced_json_object_refuses_non_objects_and_sourceless_blobs():
    assert holdout._unfenced_json_object("garbage") is None
    assert holdout._unfenced_json_object('text {"notsource": 1} more') is None
    # "source" beyond the 80-char lookahead window does not anchor
    far = "text {" + "x" * 100 + '"source": 1} tail'
    assert holdout._unfenced_json_object(far) is None


# ---------------------------------------------------------------------------
# optbench_v5h canonical table + manifest pin
# ---------------------------------------------------------------------------

def test_canonical_h_table_is_pinned_complete_and_disjoint():
    tasks = v5h._canonical_h_table()
    assert len(tasks) == 42
    assert {t.split for t in tasks} == {v5h.HELDOUT_SPLIT}
    ids = [t.task_id for t in tasks]
    assert ids == [f"{v5h.TASK_ID_PREFIX}{i:03d}" for i in range(1, 43)]
    assert len(set(ids)) == 42
    for t in tasks:
        meta = v5h.H_FAMILY_SPECS[t.family]
        assert t.tier == meta["tier"]
        assert t.variant < len(meta["shapes"])
        assert t.shapes == tuple(tuple(int(d) for d in s) for s in meta["shapes"][t.variant])


def test_heldout_manifest_sha256_is_deterministic_and_pinned():
    assert v5h.heldout_manifest_sha256() == v5h.heldout_manifest_sha256()
    assert v5h.heldout_manifest_sha256() == v5h.HELDOUT_MANIFEST_SHA256
