"""Unit tests for scripts/litetree_speculator_recipe.py (Workbook #97, #15060)."""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
import litetree_speculator_recipe as lt


# --- dual-context mask ------------------------------------------------------


def test_dual_context_mask_sees_prefix_and_own_block_only():
    m = lt.dual_context_block_mask(num_blocks=3, block_size=4, prefix_len=2)
    assert m.shape == (3, 4, 2 + 12)
    # block 0 queries: prefix(2) + own block(4) only
    assert m[0, 0].sum().item() == 6
    assert not m[0, :, 6:].any()
    # block 1 queries: prefix + block0 (6) + own block
    assert m[1, 0].sum().item() == 10
    assert not m[1, :, 10:].any()
    # within-block is bidirectional — anchor row and draft row see the same set
    assert torch.equal(m[1, 0], m[1, 3])
    # last block sees everything
    assert m[2].all()


def test_dual_context_mask_rejects_bad_args():
    with pytest.raises(ValueError):
        lt.dual_context_block_mask(0, 4)
    with pytest.raises(ValueError):
        lt.dual_context_block_mask(2, 4, prefix_len=-1)


def test_cached_context_layout_tiling():
    lay = lt.cached_context_layout(total_seq_len=100, block_size=8)
    assert lay["draft_slots_per_block"] == 7
    assert lay["num_blocks"] == 15  # ceil(100/7)
    assert lay["padded_rows"] == 15 * 7 - 100
    with pytest.raises(ValueError):
        lt.cached_context_layout(10, block_size=1)


# --- T=1.0 acceptance loss ---------------------------------------------------


def test_slot_acceptance_identical_dists_accept_everything():
    logits = torch.randn(2, 7, 50)
    a = lt.slot_acceptance_probs(logits, logits.clone())
    assert torch.allclose(a, torch.ones_like(a), atol=1e-5)


def test_slot_acceptance_orthogonal_dists_accept_nothing():
    # draft puts all mass on token 0, target on token 1
    dl = torch.zeros(1, 4, 8)
    tl = torch.zeros(1, 4, 8)
    dl[..., 0] = 20.0
    tl[..., 1] = 20.0
    a = lt.slot_acceptance_probs(dl, tl)
    assert (a < 1e-4).all()


def test_t1_loss_perfect_draft_gives_full_slot_count():
    b, blocks, drafts, vocab = 2, 2, 7, 40
    seq = blocks * drafts
    logits = torch.randn(b, seq, vocab)
    loss, stats = lt.t1_acceptance_loss(
        logits, logits.clone(), torch.ones(b, seq), block_size=8
    )
    # identical distributions: a_s=1, cumprod=1, expected=drafts per block
    assert torch.isclose(loss, torch.tensor(-float(drafts)), atol=1e-4)
    assert stats["expected_accept_per_block"] == pytest.approx(float(drafts))


def test_t1_loss_first_rejection_stops_walk():
    # slot 0 draft is orthogonal (a_0≈0): later slots cannot rescue acceptance
    b, drafts, vocab = 1, 7, 16
    dl = torch.zeros(b, drafts, vocab)
    tl = torch.zeros(b, drafts, vocab)
    dl[:, 0, 0] = 20.0
    tl[:, 0, 1] = 20.0
    # slots 1..6: identical perfect drafts — but cumprod through slot 0 stays ~0
    loss, _ = lt.t1_acceptance_loss(dl, tl, torch.ones(b, drafts), block_size=8)
    assert loss.item() > -0.5  # far from -7


def test_t1_loss_masked_slots_neutral_in_cumprod():
    logits = torch.randn(1, 14, 32)
    mask = torch.ones(1, 14)
    mask[:, 7:] = 0  # second block unsupervised
    loss, stats = lt.t1_acceptance_loss(logits, logits.clone(), mask, block_size=8)
    # only first block supervised → normalizer counts its 7 slots
    assert stats["supervised_slots"] == 7.0
    assert loss.item() < 0


def test_t1_loss_requires_slot_divisibility():
    with pytest.raises(ValueError, match="divisible"):
        lt.t1_acceptance_loss(
            torch.randn(1, 8, 16), torch.randn(1, 8, 16), torch.ones(1, 8),
            block_size=8,
        )


def test_decay_weights_monotone():
    w = lt.dflash_decay_weights(7, beta=2.0)
    assert w[0] == pytest.approx(1.0)
    assert (w[:-1] > w[1:]).all()


def test_combined_loss_masks_padding_and_returns_terms():
    torch.manual_seed(0)
    b, seq, vocab = 2, 14, 48
    dl = torch.randn(b, seq, vocab)
    tl = torch.randn(b, seq, vocab)
    tgt = torch.randint(0, vocab, (b, seq))
    tgt[0, :3] = -1  # padding garbage
    mask = torch.ones(b, seq)
    mask[0, :3] = 0
    loss, stats = lt.combined_distill_loss(dl, tl, tgt, mask, block_size=8)
    assert torch.isfinite(loss)
    assert stats["ce"] > 0 and stats["tv_neg_accept"] < 0
    assert stats["supervised_slots"] == 25.0


# --- SWA / EMA ---------------------------------------------------------------


def test_ema_update_initializes_and_decays():
    params = [("w", torch.tensor([2.0])), ("b", torch.tensor([0.0]))]
    ema = lt.ema_update({}, params, decay=0.9)
    assert ema["w"].item() == pytest.approx(2.0)
    ema2 = lt.ema_update(ema, [("w", torch.tensor([4.0]))], decay=0.9)
    assert ema2["w"].item() == pytest.approx(0.9 * 2.0 + 0.1 * 4.0)
    assert "b" in ema2  # untouched keys carried
    with pytest.raises(ValueError):
        lt.ema_update({}, params, decay=1.0)


def test_swa_average_uniform():
    sds = [{"w": torch.tensor([1.0, 3.0])}, {"w": torch.tensor([3.0, 5.0])}]
    out = lt.swa_average(sds)
    assert torch.equal(out["w"], torch.tensor([2.0, 4.0]))


def test_swa_average_rejects_mismatched_keys_and_nonfinite():
    with pytest.raises(ValueError, match="identical keys"):
        lt.swa_average([{"a": torch.zeros(1)}, {"b": torch.zeros(1)}])
    with pytest.raises(ValueError, match="non-finite"):
        lt.swa_average([
            {"a": torch.tensor([0.0])},
            {"a": torch.tensor([float("inf")])},
        ])
    with pytest.raises(ValueError):
        lt.swa_average([])


# WB #335 audit: edges the averaging finish used to accept ------------------


def test_ema_update_refuses_nonfinite_param_and_keeps_shadow():
    ema = {"w": torch.tensor([1.0, 2.0])}
    for bad in (float("nan"), float("inf")):
        with pytest.raises(ValueError, match="non-finite"):
            lt.ema_update(ema, [("w", torch.tensor([bad, 0.0]))], decay=0.9)
        with pytest.raises(ValueError, match="non-finite"):
            lt.ema_update({}, [("w", torch.tensor([bad, 0.0]))], decay=0.9)
    assert torch.equal(ema["w"], torch.tensor([1.0, 2.0]))


def test_ema_update_refuses_shape_change_instead_of_broadcasting():
    ema = {"w": torch.zeros(2, 3)}
    with pytest.raises(ValueError, match="shape"):
        lt.ema_update(ema, [("w", torch.ones(3))], decay=0.9)
    with pytest.raises(ValueError, match="shape"):
        lt.ema_update(ema, [("w", torch.ones(1))], decay=0.9)


def test_ema_update_copies_integer_state_without_changing_dtype():
    ema = lt.ema_update({}, [("steps", torch.tensor(3))], decay=0.9)
    ema = lt.ema_update(ema, [("steps", torch.tensor(7))], decay=0.9)
    assert ema["steps"].dtype == torch.int64
    assert ema["steps"].item() == 7


def test_ema_update_does_not_mutate_the_input_shadow():
    start = {"w": torch.tensor([2.0])}
    lt.ema_update(start, [("w", torch.tensor([4.0]))], decay=0.5)
    assert start["w"].item() == 2.0


def test_swa_average_key_order_follows_first_state_dict():
    names = [f"layer.{i}.weight" for i in range(40)]
    sds = [{n: torch.full((1,), float(j)) for n in names} for j in range(3)]
    assert list(lt.swa_average(sds)) == names


def test_swa_average_refuses_shape_and_dtype_mismatch():
    with pytest.raises(ValueError, match="shape"):
        lt.swa_average([{"w": torch.zeros(2, 3)}, {"w": torch.zeros(3)}])
    with pytest.raises(ValueError, match="shape"):
        lt.swa_average([{"w": torch.zeros(2)}, {"w": torch.zeros(1)}])
    with pytest.raises(ValueError, match="dtype"):
        lt.swa_average([
            {"w": torch.zeros(2, dtype=torch.float32)},
            {"w": torch.zeros(2, dtype=torch.bfloat16)},
        ])


def test_swa_average_takes_newest_integer_state_instead_of_truncating_a_mean():
    sds = [
        {"w": torch.tensor([0.0]), "steps": torch.tensor(100), "on": torch.tensor(False)},
        {"w": torch.tensor([2.0]), "steps": torch.tensor(201), "on": torch.tensor(True)},
    ]
    out = lt.swa_average(sds)
    assert out["w"].item() == 1.0
    assert out["steps"].dtype == torch.int64 and out["steps"].item() == 201
    assert out["on"].dtype == torch.bool and out["on"].item() is True
    out["steps"] += 1
    assert sds[1]["steps"].item() == 201  # a copy, not the caller's tensor


def test_swa_average_keeps_float64_precision():
    a, b = 1.0, 1.0 + 2.0**-40  # the gap is below float32 resolution
    out = lt.swa_average([
        {"w": torch.tensor([a], dtype=torch.float64)},
        {"w": torch.tensor([b], dtype=torch.float64)},
    ])
    assert out["w"].dtype == torch.float64
    assert out["w"].item() == (a + b) / 2


def test_swa_average_low_precision_dtypes_average_in_float32():
    for dtype in (torch.float16, torch.bfloat16):
        big = torch.tensor([60000.0], dtype=dtype)  # 2 * big overflows float16
        out = lt.swa_average([{"w": big}, {"w": big}])
        assert out["w"].dtype == dtype
        assert torch.equal(out["w"], big)


def test_swa_average_refuses_complex():
    z = torch.zeros(1, dtype=torch.complex64)
    with pytest.raises(ValueError, match="complex"):
        lt.swa_average([{"w": z}, {"w": z}])


@pytest.mark.parametrize("steps", [2.5, True, "5", 0, -1])
def test_recipe_refuses_non_integer_swa_tail(steps):
    r = lt._recipe_for_target("gen7-35b-spark")
    r.swa_tail_steps = steps
    with pytest.raises(ValueError, match="swa_tail_steps"):
        r.validate()


# --- LiteTree ----------------------------------------------------------------


def test_correlator_child_scores_is_log_softmax():
    logits = torch.randn(7, 8)
    s = lt.correlator_child_scores(logits)
    assert torch.allclose(s.exp().sum(-1), torch.ones(7), atol=1e-5)


def _toy_cands(num_rows=7, k=4):
    return torch.arange(num_rows * k).reshape(num_rows, k) + 1


def test_build_litetree_best_first_order():
    cands = _toy_cands(7, 4)
    # row0 candidate 3 strongest; its children (row1 scores) all weak except j=0
    scores = torch.full((7, 4), -10.0)
    scores[0, 3] = 0.0
    scores[1, 0] = -1.0
    scores[2, 0] = -0.5  # belongs under a row-1 parent, not root
    tree = lt.build_litetree(0, cands, scores, num_nodes=4)
    toks, parents = tree["tokens"].tolist(), tree["parents"].tolist()
    assert toks[0] == 0 and parents[0] == -1
    # second node must be row-0's best candidate
    assert toks[1] == int(cands[0, 3]) and parents[1] == 0
    # every non-root parent is a valid earlier node
    for i in range(1, 4):
        assert 0 <= parents[i] < i
    # depth of node under node-1 must be 1
    assert tree["depth"][1].item() == 1


def test_build_litetree_rejects_impossible_size():
    with pytest.raises(ValueError):
        lt.build_litetree(0, _toy_cands(2, 2), torch.zeros(2, 2), num_nodes=99)
    with pytest.raises(ValueError):
        lt.build_litetree(0, _toy_cands(2, 2), torch.zeros(3, 2), num_nodes=3)


def test_tree_ancestry_mask():
    parents = torch.tensor([-1, 0, 0, 1])
    m = lt.tree_ancestry_mask(parents)
    # node 3 (child of 1, child of 0) sees {0,1,3} not sibling 2
    assert m[3].tolist() == [True, True, False, True]
    assert m[2].tolist() == [True, False, True, False]


def test_litetree_walk_descends_matching_children_and_bonuses():
    # root=0; children: tok5 (node1) -> child tok7 (node2); sibling tok9 (node3)
    tokens = torch.tensor([0, 5, 7, 9])
    parents = torch.tensor([-1, 0, 1, 0])
    # verifier samples 5 then 7 then 4: descend twice, then no child 4 → bonus 4
    got = lt.litetree_accepted_tokens(tokens, parents, torch.tensor([5, 7, 4]))
    assert got == [5, 7, 4]
    # immediate mismatch on first sample → only the bonus
    got2 = lt.litetree_accepted_tokens(tokens, parents, torch.tensor([9, 1]))
    assert got2 == [9, 1]
    # full descent commits all samples without bonus
    got3 = lt.litetree_accepted_tokens(tokens, parents, torch.tensor([5, 7]))
    assert got3 == [5, 7]


# --- memory budget -----------------------------------------------------------


def test_memory_receipt_cached_vs_resident():
    r_cached = lt.estimate_train_memory_gib(
        draft_params=450_000_000, vocab=151936, batch_anchors=64,
        block_size=8, taps=3, hidden=4096, capture_mode="cached",
    )
    assert r_cached["resident_target_gib"] == 0.0
    r_res = lt.estimate_train_memory_gib(
        draft_params=450_000_000, vocab=151936, batch_anchors=64,
        block_size=8, taps=3, hidden=4096, capture_mode="resident",
        target_weight_gib=20.0,
    )
    assert r_res["resident_target_gib"] == 20.0
    assert r_res["total_gib"] - r_cached["total_gib"] == pytest.approx(20.0)
    # optimizer trio dominates; cached capture is what makes 17 GiB feasible
    assert r_cached["optimizer_states_gib"] > r_cached["cached_hidden_states_gib"]
    assert r_cached["total_gib"] < 17.0
    with pytest.raises(ValueError):
        lt.estimate_train_memory_gib(
            draft_params=1, vocab=1, batch_anchors=1, block_size=2, taps=1,
            hidden=1, capture_mode="bogus",
        )


# --- recipe card --------------------------------------------------------------


def test_presets_validate_and_fit_budget():
    for name in ("gen7-35b-spark", "gen7-35b-m5", "gen7-9b"):
        r = lt._recipe_for_target(name)
        r.validate()
        assert r.memory_receipt()["total_gib"] <= 17.0
        assert r.temperature == 1.0


@pytest.mark.parametrize(
    ("preset", "layers", "hidden"),
    [("gen7-35b-spark", 40, 2048), ("gen7-35b-m5", 40, 2048), ("gen7-9b", 32, 4096)],
)
def test_presets_match_the_verifier_config(preset, layers, hidden):
    # config.json of Qwen4-35B-A3B and Qwen3.5-9B, the SelfForge base models
    r = lt._recipe_for_target(preset)
    assert (r.verifier_num_hidden_layers, r.verifier_hidden_size) == (layers, hidden)
    assert r.vocab_size == 248320


def test_validate_enforces_t1_and_tree_bounds():
    r = lt._recipe_for_target("gen7-35b-spark")
    r.temperature = 0.7
    with pytest.raises(ValueError, match="T=1.0"):
        r.validate()
    r = lt._recipe_for_target("gen7-35b-spark")
    r.tree_nodes = r.block_size + 1
    with pytest.raises(ValueError, match="tree_nodes"):
        r.validate()
    r = lt._recipe_for_target("gen7-35b-spark")
    r.litetree_scorer = "bogus"
    with pytest.raises(ValueError, match="litetree_scorer"):
        r.validate()


def test_validate_fails_closed_over_budget():
    r = lt._recipe_for_target("gen7-35b-spark")
    r.batch_anchors = 100_000
    with pytest.raises(ValueError, match="budget"):
        r.validate()


def test_yaml_dict_carries_upstream_keys():
    r = lt._recipe_for_target("gen7-35b-spark")
    y = r.to_modelopt_yaml_dict()
    assert y["dflash"]["dflash_lilicorr_w_tv"] == 0.9
    assert y["dflash"]["dflash_self_logit_distillation"] is True
    assert y["litetree"]["litetree_scorer"] == "correlator"
    assert y["litetree"]["litetree_num_drafts"] == 7
    assert y["data"]["online"] is True and y["data"]["capture_mode"] == "cached"
    assert y["averaging"]["ema_decay"] == pytest.approx(0.999)
    assert y["budget"]["memory_gib_per_gpu"] == 17.0


def test_cli_argv_shape():
    r = lt._recipe_for_target("gen7-35b-m5")
    argv = r.train_cli_argv(data_path="./out", save_path="./ckpt")
    assert "--litetree-enabled" in argv
    assert "--temperature" in argv and "1.0" in argv
    assert argv[argv.index("--capture-mode") + 1] == "cached"
    taps = argv[argv.index("--target-layer-ids") + 1 : -2]
    assert taps == ["4", "20", "36"]


def test_main_emits_json_and_yaml(tmp_path, capsys):
    j, y = tmp_path / "r.json", tmp_path / "r.yaml"
    rc = lt.main(["--preset", "gen7-35b-spark", "--emit-json", str(j),
                  "--emit-yaml", str(y)])
    assert rc == 0 and j.exists() and y.exists()
    import json
    receipt = json.loads(j.read_text())
    assert receipt["schema"] == "litetree-speculator-recipe/1"
    assert receipt["memory_receipt"]["total_gib"] <= 17.0
    assert "litetree" in y.read_text()


def test_demo_flags_run(capsys):
    assert lt.main(["--demo-loss", "--demo-tree"]) == 0
    out = capsys.readouterr().out
    assert "demo_loss" in out and "demo_tree" in out


# --- FuseSpec (Workbook #328) -------------------------------------------------


def _fusespec_recipe(**kw):
    r = lt._recipe_for_target("gen7-35b-spark")
    r.fusespec = lt.fusespec_lib.FuseSpecOptions(**kw)
    return r


def test_fusespec_replaces_the_old_loss_knobs_and_fits_the_budget():
    r = _fusespec_recipe()
    r.validate()
    y = r.to_modelopt_yaml_dict()
    assert y["fusespec"]["loss"]["w_tv"] == 2.7
    old = {"dflash_ce_loss_alpha", "dflash_lilicorr_w_tv", "dflash_loss_decay_factor"}
    assert not old & set(y["dflash"])
    argv = r.train_cli_argv(data_path="d", save_path="s")
    assert "--fusespec-tv-weight" in argv
    assert not {"--ce-loss-alpha", "--lilicorr-tv-alpha", "--loss-decay-beta"} & set(argv)


@pytest.mark.parametrize("preset", ["gen7-35b-spark", "gen7-35b-m5", "gen7-9b"])
def test_every_preset_fits_the_budget_with_fusespec(preset):
    r = lt._recipe_for_target(preset)
    r.fusespec = lt.fusespec_lib.FuseSpecOptions()
    r.validate()


def test_fusespec_memory_counts_both_rounds_and_the_head():
    plain = lt._recipe_for_target("gen7-35b-spark").memory_receipt()
    fused = _fusespec_recipe().memory_receipt()
    assert fused["logits_buffers_gib"] == pytest.approx(2 * plain["logits_buffers_gib"], abs=2e-3)
    parts = sum(v for k, v in fused.items() if k != "total_gib")
    assert fused["total_gib"] == pytest.approx(parts, abs=5e-3)
    assert fused["fusespec_aux_gib"] > 0
    assert fused["total_gib"] <= 17.0


def test_draft_lora_needs_the_verifier_resident_and_budgeted():
    r = _fusespec_recipe(draft_lora_rank=64)
    with pytest.raises(ValueError, match="trains through the verifier"):
        r.validate()
    r.capture_mode = "resident"
    with pytest.raises(ValueError, match="resident_target_gib"):
        r.validate()
    r.resident_target_gib = 65.0  # 35B in BF16
    with pytest.raises(ValueError, match="exceeds"):
        r.validate()  # not on a 17 GiB card
    r.memory_budget_gib = 110.0  # DGX Spark / M5 Max class
    r.validate()


def test_fusespec_demo_uses_the_recipe_block_layout(capsys):
    assert lt.main(["--fusespec", "--demo-loss"]) == 0
    assert "'supervised_slots': 56.0" in capsys.readouterr().out  # 2 rounds * 4 blocks * 7
