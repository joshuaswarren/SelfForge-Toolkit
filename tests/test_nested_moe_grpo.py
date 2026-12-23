"""Multi-effort GRPO (WB #331) on the budgets of a nested MoE (WB #333), on a tiny real Qwen4-MoE.

Each module has its own tests. These ask whether one can be the input of the other: the multi-effort loss inside a
budget, the "All" mask under that loss, and the expert order of a policy that carries the recipe's adapters.
"""
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import gen7_qwen4 as qwen  # noqa: E402
import nested_moe as nm  # noqa: E402
from gen7_dryrun import load_config  # noqa: E402

CFG = load_config(ROOT / "configs/gen7-selfforge-35b.yaml")["qwen4_lora"]
EXPERTS, LENGTH, END = 6, 12, 63
SMALL, LARGE = [[0, 2, 4]] * 4, [[0, 1, 2, 4, 5]] * 4


@pytest.fixture(autouse=True)
def one_thread():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


@pytest.fixture
def model():
    torch.manual_seed(0)
    return transformers.Qwen4MoeForCausalLM(transformers.Qwen4MoeTextConfig(
        hidden_size=32, intermediate_size=64, moe_intermediate_size=16, shared_expert_intermediate_size=32,
        num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2, num_experts=EXPERTS, num_experts_per_tok=2,
        vocab_size=64, max_position_embeddings=64, linear_num_key_heads=2, linear_num_value_heads=2,
        linear_key_head_dim=8, linear_value_head_dim=8)).eval()


RNG = torch.Generator().manual_seed(1)
IDS = torch.randint(1, END, (24, LENGTH), generator=RNG)
MASK = (torch.arange(LENGTH - 1) < torch.randint(4, LENGTH, (24, 1), generator=RNG)).view(3, 8, LENGTH - 1)


def loss_fn(model, rollout_logp=None):
    """The multi-effort loss on one step of 3 efforts x 8 rollouts."""
    logp = model(input_ids=IDS).logits[:, :-1].log_softmax(-1).gather(-1, IDS[:, 1:, None]).view(3, 8, LENGTH - 1)
    old = logp.detach().clone()
    if rollout_logp is not None:
        old[0, 0, 0] = rollout_logp
    return qwen.grpo_loss(CFG, "compression", logp, old, MASK, (torch.arange(8) < 3).expand(3, 8), torch.zeros(3, 8))


def gradients(model):
    return {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}


def fails_on_the_large_budget():
    """A rollout server that reports -9999 for one token of the second pass; grpo_loss refuses it."""
    passes = iter((None, -9999.0))
    return lambda model: loss_fn(model, next(passes))


def test_the_all_mask_holds_under_the_multi_effort_loss(model):
    alone = []
    for pools in (SMALL, LARGE):
        with nm.restrict_routing(model, pools):
            (loss_fn(model) / 2).backward()
        alone.append(gradients(model))
        model.zero_grad(set_to_none=True)
    nm.paired_backward(model, SMALL, LARGE, loss_fn)
    paired, masked = gradients(model), 0
    for name, got in paired.items():
        small, large = (g.get(name, torch.zeros_like(got)) for g in alone)
        if ".experts." in name:
            large = large.clone()
            masked += int(large[SMALL[0]].count_nonzero())
            large[SMALL[0]] = 0
        torch.testing.assert_close(got, small + large)
    assert masked  # the mask had something to drop


@pytest.mark.parametrize("accumulated", [False, True])
def test_a_refused_step_leaves_the_gradients_as_they_were(model, accumulated):
    # grpo_loss tells the trainer to catch the error and skip the step. Half a step must not stay behind.
    if accumulated:
        loss_fn(model).backward()
    before = gradients(model)
    with pytest.raises(ValueError, match="non-finite probability ratio"):
        nm.paired_backward(model, SMALL, LARGE, fails_on_the_large_budget())
    after = gradients(model)
    assert after.keys() == before.keys() and all(torch.equal(after[n], before[n]) for n in before)


def test_a_pair_adds_to_the_gradients_that_are_already_there(model):
    nm.paired_backward(model, SMALL, LARGE, loss_fn)
    once, held = gradients(model), {n: p.grad for n, p in model.named_parameters()}
    nm.paired_backward(model, SMALL, LARGE, loss_fn)
    for name, p in model.named_parameters():
        assert p.grad is held[name]  # the same tensor: optimizers and DDP may hold on to it
        if p.grad is not None:
            torch.testing.assert_close(p.grad, 2 * once[name])


def test_the_adapter_policy_trains_inside_a_budget_and_leaves_the_routers_alone(model):
    pytest.importorskip("peft")
    full = model(input_ids=IDS).logits
    policy = qwen.attach(model, CFG)
    with nm.restrict_routing(policy, SMALL):
        assert not torch.allclose(policy(input_ids=IDS).logits, full)
        loss_fn(policy).backward()
    moved = {name for name, g in gradients(policy).items() if g.count_nonzero()}
    assert moved and all(".self_attn." in name and ".lora_B." in name for name in moved)  # lora_A waits for B
    assert torch.equal(policy(input_ids=IDS).logits, full)


def test_the_all_mask_refuses_the_adapter_policy_and_leaves_no_gradient(model):
    # The Gen-7 recipe freezes the experts, so the mask has nothing to act on.
    pytest.importorskip("peft")
    policy = qwen.attach(model, CFG)
    with pytest.raises(ValueError, match="no expert parameter is trainable"):
        nm.paired_backward(policy, SMALL, LARGE, loss_fn)
    assert not gradients(policy)


def test_adapters_do_not_change_how_the_experts_are_found_or_ordered(model):
    pytest.importorskip("peft")
    ids = IDS.clone()
    ids[:, 9] = END
    batches = [({"input_ids": ids}, nm.calibration_masks(ids, torch.ones_like(ids), [END]))]
    bare = nm.order_model(model, batches, [EXPERTS, 4, 2])
    policy = qwen.attach(model, CFG).eval()  # PEFT hands the model back in training mode
    assert nm.order_model(policy, batches, [EXPERTS, 4, 2]) == bare  # lora_B starts at zero
    for layer in bare.removals:
        assert all(r.fallback or r.r_ending >= r.r_response for r in layer)
    # Rollouts that were cut off never end, so they cannot support the floor.
    cut = [({"input_ids": IDS}, nm.calibration_masks(IDS, torch.ones_like(IDS), [END]))]
    with pytest.raises(ValueError, match="traces that end"):
        nm.order_model(policy, cut, [EXPERTS, 4, 2])
