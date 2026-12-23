"""Tests for scripts/qwen4_rl_stability.py (Workbook #317): freeze guard, IPO loss, recipe.

Run: python3 -m pytest tests/test_qwen4_rl_stability.py   (torch; the real-model tests need transformers)
"""
import math
import sys
from decimal import Decimal, localcontext
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from qwen4_rl_stability import (FreezeGuard, Qwen4RLRecipe, clipped_ratio,
                                frozen_group, ipo_loss, probability_change)


def tiny_qwen4():
    """A real Qwen4 MoE with an engram table, small enough for a CPU."""
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(317)
    return transformers.Qwen4MoeForCausalLM(transformers.Qwen4MoeTextConfig(
        hidden_size=64, intermediate_size=128, moe_intermediate_size=32,
        shared_expert_intermediate_size=64, num_hidden_layers=2, num_attention_heads=2,
        num_key_value_heads=1, head_dim=32, num_experts=4, num_experts_per_tok=2,
        vocab_size=128, max_position_embeddings=128, linear_num_key_heads=2,
        linear_num_value_heads=2, linear_key_head_dim=32, linear_value_head_dim=32,
        layer_types=["linear_attention", "full_attention"], pad_token_id=0, eos_token_id=127,
        ple_layer_ids=[1], ple_embed_dim=64, ngram_size=3, heads_per_ngram=2,
        ngram_vocab_size_base=50, make_ngram_vocab_size_divisible_by=8, split_ngram_parts=2,
    ))


class TestFrozenNames:
    @pytest.mark.parametrize("name, group", [
        # Published Qwen4-35B-A3B checkpoint
        ("model.language_model.layers.7.mlp.gate.weight", "router"),
        ("mtp.layers.0.mlp.gate.weight", "router"),
        ("model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_127.weight", "engram"),
        # Merged table, wrappers, LoRA
        ("model.layers.1.ple.ple_embedding.ngram_embedding.weight", "engram"),
        ("module._orig_mod.model.layers.7.mlp._fsdp_wrapped_module.gate.weight", "router"),
        ("model.layers.7.mlp.gate._orig_mod.weight", "router"),
        ("base_model.model.model.layers.7.mlp.gate.lora_A.default.weight", "router"),
        # Must stay trainable
        ("model.language_model.layers.7.mlp.shared_expert_gate.weight", None),
        ("model.language_model.layers.7.mlp.shared_expert.gate_proj.weight", None),
        ("model.language_model.layers.7.mlp.experts.gate_up_proj", None),
        ("model.language_model.layers.1.ple.key_proj.weight", None),
        ("model.language_model.layers.1.ple.conv1d.weight", None),
        ("model.language_model.embed_tokens.weight", None),
    ])
    def test_group(self, name, group):
        assert frozen_group(name) == group


class TestFreezeGuardOnRealQwen4:
    def test_mask_is_exactly_routers_and_engram(self):
        model = tiny_qwen4()
        guard = FreezeGuard(model)
        frozen = {name for name, trains in guard.mask().items() if not trains}
        assert frozen == {"model.layers.0.mlp.gate.weight", "model.layers.1.mlp.gate.weight",
                          next(n for n in guard.mask() if n.endswith("ple_embedding.ngram_embedding.weight"))}
        assert set(guard.names["router"]) | set(guard.names["engram"]) == frozen
        assert len(guard.trainable()) == len(guard.mask()) - 3

    def test_a_training_step_moves_the_rest_and_not_the_frozen(self):
        model = tiny_qwen4()
        guard = FreezeGuard(model)
        before = {n: p.detach().clone() for n, p in model.named_parameters()}
        optimizer = torch.optim.AdamW(guard.trainable(), lr=1e-2, weight_decay=0.1)
        tokens = torch.randint(1, 128, (2, 12))
        logprobs = model(input_ids=tokens).logits[:, :-1].log_softmax(-1).gather(-1, tokens[:, 1:, None]).squeeze(-1)
        sampler = logprobs.detach() + 0.05 * torch.randn_like(logprobs)
        loss, metrics = ipo_loss(logprobs, sampler, torch.randn_like(sampler), torch.ones_like(sampler, dtype=torch.bool))
        loss.backward()
        assert metrics["is_masked"] == 0
        grads = [p.grad for p in guard.trainable() if p.grad is not None]
        assert grads and all(bool(torch.isfinite(g).all()) for g in grads) and any(bool(g.any()) for g in grads)
        optimizer.step()
        guard.verify(optimizer)
        after = dict(model.named_parameters())
        assert all(torch.equal(before[n], after[n]) for n, trains in guard.mask().items() if not trains)
        for part in ("mlp.shared_expert_gate.weight", "mlp.experts.gate_up_proj", "ple.key_proj.weight", "embed_tokens.weight"):
            name = next(n for n in after if n.endswith(part))
            assert not torch.equal(before[name], after[name]), name


class Block(torch.nn.Module):
    """The module names of Qwen4 without transformers."""

    def __init__(self, engram=True):
        super().__init__()
        self.mlp = torch.nn.ModuleDict({"gate": torch.nn.Linear(4, 4, bias=False), "up_proj": torch.nn.Linear(4, 4)})
        if engram:
            self.ple_embedding = torch.nn.ModuleDict({"ngram_embedding": torch.nn.Embedding(100, 4)})


class TestFreezeGuardFailures:
    def test_clean_model_passes(self):
        model = Block()
        guard = FreezeGuard(model)
        guard.verify(torch.optim.AdamW(guard.trainable()))

    def test_missing_group_is_an_error_unless_declared(self):
        with pytest.raises(ValueError, match="engram"):
            FreezeGuard(Block(engram=False))
        FreezeGuard(Block(engram=False), require=("router",)).verify()

    def test_optimizer_over_all_parameters_is_caught(self):
        model = Block()
        guard = FreezeGuard(model)
        with pytest.raises(RuntimeError, match="is in the optimizer"):
            guard.verify(torch.optim.AdamW(model.parameters()))

    def test_unfreezing_is_caught(self):
        model = Block()
        guard = FreezeGuard(model)
        model.requires_grad_(True)
        with pytest.raises(RuntimeError, match="mlp.gate.weight: requires_grad is on"):
            guard.verify()

    def test_stale_gradient_is_dropped_and_a_new_one_caught(self):
        model = Block()
        gate = model.mlp["gate"]
        gate.weight.grad = torch.ones(4, 4)
        guard = FreezeGuard(model)
        assert gate.weight.grad is None
        gate.weight.grad = torch.ones(4, 4)
        with pytest.raises(RuntimeError, match="has a gradient"):
            guard.verify()

    def test_changed_value_is_caught(self):
        model = Block()
        guard = FreezeGuard(model)
        with torch.no_grad():
            model.mlp["gate"].weight[1, 2] += 1e-3
        with pytest.raises(RuntimeError, match="values changed"):
            guard.verify()

    def test_large_tensor_is_sampled_to_its_ends(self):
        model = Block()
        guard = FreezeGuard(model, sample=16)
        guard.verify()
        with torch.no_grad():
            model.ple_embedding["ngram_embedding"].weight[-1, -1] += 1
        with pytest.raises(RuntimeError, match="values changed"):
            guard.verify()

    def test_lora_added_to_a_router_later_is_caught(self):
        model = Block()
        guard = FreezeGuard(model)
        model.mlp["gate"].lora_A = torch.nn.Linear(4, 2, bias=False)
        with pytest.raises(RuntimeError, match="added after the guard"):
            guard.verify()

    def test_tied_router_is_frozen_under_both_names(self):
        model = Block()
        model.mlp["up_proj"].weight = model.mlp["gate"].weight
        guard = FreezeGuard(model)
        assert all(p is not model.mlp["gate"].weight for p in guard.trainable())
        guard.verify(torch.optim.AdamW(guard.trainable()))


class TestProbabilityChange:
    def test_is_exact_where_subtraction_fails(self):
        p = torch.tensor([-1.0, -0.5, -3.0, -1e-6], dtype=torch.float32)
        s = torch.nextafter(p, torch.tensor(-math.inf))
        with localcontext() as context:
            context.prec = 50  # float64 is not enough here: it is off by 0.1% for the last pair
            exact = torch.tensor([float(Decimal(a).exp() - Decimal(b).exp()) for a, b in zip(p.tolist(), s.tolist())],
                                 dtype=torch.float64)
        ours = (probability_change(p, s).double() - exact).abs() / exact
        naive = ((p.exp() - s.exp()).abs().double() - exact).abs() / exact
        assert ours.max() < 1e-5 < 0.05 < naive.max()

    def test_symmetric_and_bounded(self):
        p = torch.tensor([0.0, -1e-3, -2.0, -1e4, -50.0])
        s = torch.tensor([-1e4, -5.0, -2.0, 0.0, -60.0])
        change = probability_change(p, s)
        assert torch.equal(change, probability_change(s, p))
        assert bool(((change >= 0) & (change <= 1)).all()) and change[2] == 0 and change[0] == 1


class TestClippedRatio:
    def test_value_and_gradient_inside_and_outside_the_band(self):
        log_ratio = torch.tensor([0.0, 0.5, 50.0, -50.0], requires_grad=True)
        ratio = clipped_ratio(log_ratio, 0.1, 10.0)
        want = torch.tensor([1.0, math.exp(0.5), 10.0, 0.1])
        assert torch.allclose(ratio, want)
        ratio.sum().backward()
        assert torch.allclose(log_ratio.grad, want), "a clipped token still learns"

    def test_huge_log_ratio_keeps_its_clipped_value(self):
        assert torch.allclose(clipped_ratio(torch.tensor([-1e9, 1e9]), 0.1, 10.0), torch.tensor([0.1, 10.0]))


def run_loss(p, s, adv=None, mask=None, dtype=torch.float32, **kw):
    p = torch.tensor(p, dtype=dtype, requires_grad=True)
    s = torch.tensor(s, dtype=dtype)
    adv = torch.ones_like(s) if adv is None else torch.tensor(adv, dtype=dtype)
    mask = torch.ones(p.shape, dtype=torch.bool) if mask is None else torch.tensor(mask)
    loss, metrics = ipo_loss(p, s, adv, mask, **kw)
    loss.backward()
    return loss, p.grad, metrics


class TestIPOLoss:
    def test_mask_follows_probability_not_ratio(self):
        """0.01 to 0.06 is a 6x ratio but a small move; 0.9 to 0.2 is the reverse."""
        p, s = [math.log(0.06), math.log(0.2)], [math.log(0.01), math.log(0.9)]
        _, grad, metrics = run_loss(p, s, kl_tau=0.0)
        assert grad[0] == pytest.approx(-6.0, rel=1e-5) and grad[1] == 0
        assert metrics["is_masked"] == 0.5
        assert metrics["max_probability_change"] == pytest.approx(0.7, rel=1e-5)

    @pytest.mark.parametrize("p, masked", [(0.699, 0), (0.701, 1), (0.301, 0), (0.299, 1)])
    def test_eps_works_in_both_directions(self, p, masked):
        assert run_loss([math.log(p)], [math.log(0.5)])[2]["is_masked"] == masked

    @pytest.mark.parametrize("advantage", [1.0, -1.0])
    def test_mask_ignores_the_sign_of_the_advantage(self, advantage):
        assert run_loss([math.log(0.9)], [math.log(0.5)], [advantage], kl_tau=0.0)[1] == 0

    def test_loss_value(self):
        p, s, adv = -1.0, -1.1, 2.0
        loss, grad, _ = run_loss([p], [s], [adv])
        assert loss.item() == pytest.approx(-adv * math.exp(0.1) + 1e-3 * 0.1**2, rel=1e-5)
        assert grad.item() == pytest.approx(-adv * math.exp(0.1) + 2e-3 * 0.1, rel=1e-5)

    def test_masked_token_is_still_pulled_to_the_sampler(self):
        _, grad, _ = run_loss([math.log(0.9), math.log(0.1)], [math.log(0.1), math.log(0.9)])
        assert grad[0] == pytest.approx(2e-3 * math.log(9), rel=1e-4) and grad[1] == pytest.approx(-grad[0].item())

    def test_ratio_is_clipped_for_rare_tokens(self):
        _, grad, metrics = run_loss([math.log(0.1), -30.0], [-20.0, -10.0], kl_tau=0.0)
        assert torch.allclose(grad, torch.tensor([-10.0, -0.1])) and metrics["is_clipped"] == 1

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
    def test_gradients_are_finite_at_the_extremes(self, dtype):
        values = [0.0, -1e-7, -1e-3, -1.0, -20.0, -100.0, -1e4]
        p, s = zip(*[(a, b) for a in values for b in values])
        for advantage in (-5.0, 0.0, 5.0):
            loss, grad, metrics = run_loss(p, s, [advantage] * len(p), dtype=dtype)
            assert torch.isfinite(loss) and bool(torch.isfinite(grad).all())
            assert all(bool(torch.isfinite(m)) for m in metrics.values())

    def test_gradient_through_a_saturated_softmax_is_finite(self):
        logits = torch.tensor([[1e4, 0.0, -1e4], [0.0, 0.0, 0.0]], requires_grad=True)
        logprobs = logits.log_softmax(-1)[torch.arange(2), torch.tensor([2, 1])]
        ipo_loss(logprobs, torch.tensor([-0.1, -1.1]), torch.ones(2), torch.ones(2, dtype=torch.bool))[0].backward()
        assert bool(torch.isfinite(logits.grad).all()) and bool(logits.grad[1].any())

    def test_tokens_outside_the_mask_do_nothing_even_if_not_finite(self):
        loss, grad, _ = run_loss([-1.0, -math.inf], [-1.0, math.nan], mask=[True, False])
        assert loss == -1 and grad.tolist() == [-1.0, 0.0]

    @pytest.mark.parametrize("bad", [math.nan, -math.inf])
    def test_non_finite_loss_token_stops_the_run(self, bad):
        with pytest.raises(ValueError, match="non-finite"):
            run_loss([bad], [-1.0])
        with pytest.raises(ValueError, match="non-finite"):
            run_loss([-1.0], [bad])

    def test_empty_mask(self):
        loss, grad, metrics = run_loss([-1.0], [-1.0], mask=[False])
        assert loss == 0 and grad == 0 and metrics["is_masked"] == 0

    def test_weights_scale_both_terms(self):
        weights = torch.tensor([0.5])
        half, _, _ = run_loss([-1.0], [-1.2], loss_weights=weights)
        assert half.item() == pytest.approx(run_loss([-1.0], [-1.2])[0].item() / 2)

    def test_sampler_and_advantage_get_no_gradient(self):
        p, s, adv = (torch.tensor([-1.0], requires_grad=True) for _ in range(3))
        ipo_loss(p, s, adv, torch.tensor([True]))[0].backward()
        assert p.grad is not None and s.grad is None and adv.grad is None

    @pytest.mark.parametrize("kw", [{"ratio_low": 0.0}, {"ratio_low": 2.0}, {"ratio_high": 0.5},
                                    {"ratio_high": math.inf}, {"eps": -0.1}, {"kl_tau": -1.0}])
    def test_bad_settings(self, kw):
        with pytest.raises(ValueError):
            run_loss([-1.0], [-1.0], **kw)


def test_recipe_warms_up_from_a_tenth_and_then_stays_flat():
    recipe = Qwen4RLRecipe()
    assert recipe.lr(0) == pytest.approx(1e-6)
    assert recipe.lr(5) == pytest.approx(5.5e-6)
    assert recipe.lr(10) == recipe.lr(599) == pytest.approx(1e-5)
