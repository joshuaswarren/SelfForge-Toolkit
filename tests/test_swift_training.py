import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import swift_training as swift

TASK = {"task_id": "sum", "split": "train", "prompt_ids": [11, 12], "gold": [13, 14]}
BLOCK = [1, 2, 3, 4]
SHORT = {"task_id": "sum", "thinking_ids": BLOCK, "answer_ids": [13, 14]}
LONG = dict(SHORT, thinking_ids=BLOCK * 3)
WRONG = dict(SHORT, thinking_ids=[1], answer_ids=[8], verified=True)


def verify(task, answer_ids):
    return answer_ids == task["gold"]


def test_only_verified_solutions_set_the_efficient_prefix():
    group = swift.verified_group(TASK, [WRONG, LONG, SHORT], verify)
    assert group == [(LONG, [4, 8]), (SHORT, [])]
    assert swift.verified_group(TASK, [WRONG, LONG], verify) == [(LONG, [])]
    assert swift.verified_group(TASK, [WRONG], verify) == []
    novel = dict(SHORT, thinking_ids=list(range(16)))
    assert swift.verified_group(TASK, [SHORT, novel], verify)[1] == (novel, [])


def test_repeat_after_a_gap_but_not_overlapping_or_inside_protected_prefix():
    prefix = dict(SHORT, thinking_ids=[0] * 8)
    repeat = dict(LONG, thinking_ids=BLOCK * 2 + [9, 10] + BLOCK)
    assert swift.verified_group(TASK, [prefix, repeat], verify)[1][1] == [10]
    overlap = dict(LONG, thinking_ids=[7, 8, 9, 9, 9, 9, 9])
    assert swift.verified_group(TASK, [SHORT, overlap], verify)[1][1] == []


def test_entropy_filter_spares_confident_repetitions():
    logits = torch.tensor([[20., 0., 0.], [0., 0., 0.]], requires_grad=True)
    assert swift.loop_mask(logits).tolist() == [False, True]
    with pytest.raises(ValueError, match="finite"):
        swift.loop_mask(torch.tensor([[0., float('nan')]]))


@pytest.mark.parametrize("task,rows,grader", [
    (dict(TASK, split="heldout"), [SHORT], verify),
    (TASK, [dict(SHORT, task_id="other")], verify),
    (TASK, [dict(SHORT, truncated=True)], verify),
    (dict(TASK, prompt_ids=[]), [SHORT], verify),
    (TASK, [dict(SHORT, answer_ids=[])], verify),
    (TASK, [dict(SHORT, thinking_ids=[True])], verify),
    (TASK, [SHORT], lambda *_: "false"),
])
def test_mining_refuses_bad_evidence(task, rows, grader):
    with pytest.raises(ValueError):
        swift.verified_group(task, rows, grader)


def test_disjoint_gradients_on_shared_logits_and_frozen_reference():
    # Both branches affect every logit: detaching a loss or using one combined
    # loss would not give these two different gradients.
    mlp = torch.nn.Parameter(torch.zeros(3, 3))
    attn = torch.nn.Parameter(torch.zeros_like(mlp))
    parent = torch.tensor([[1., 0., 0.], [0., 0., 0.], [2., 0., 0.]], requires_grad=True)
    logits = mlp + attn + torch.tensor([[0., 0., 0.], [20., 0., 0.], [0., 0., 0.]])
    mask, kl = swift.backward(logits, parent, torch.tensor([1, 2, 0]), 2,
                              [mlp], [attn], anchor=2., group_size=1)
    assert mask.tolist() == [True, False]
    assert parent.grad is None
    # Unlikelihood suppresses the actual sampled restart and spares the confident one.
    assert mlp.grad[0, 1] > 0
    assert mlp.grad[1].count_nonzero() == 0
    ce = torch.zeros_like(logits)
    ce[-1] = logits[-1].softmax(0).detach()
    ce[-1, 0] -= 1
    torch.testing.assert_close(mlp.grad[-1], ce[-1])
    delta = logits.detach().softmax(-1) - parent.detach().softmax(-1)
    torch.testing.assert_close(attn.grad, ce + 2 * delta / 3)
    assert kl > 0


def test_invalid_logit_rows_do_not_backpropagate():
    x = torch.zeros(1, 4, requires_grad=True)
    y = torch.zeros_like(x, requires_grad=True)
    args = dict(labels=torch.tensor([1]), n_restarts=0, mlp=[x], attention=[y], anchor=1., group_size=1)
    with pytest.raises(ValueError, match="misaligned"):
        swift.backward(x + y, torch.zeros(2, 4), **args)
    with pytest.raises(ValueError, match="non-finite"):
        swift.backward(x + y, torch.full_like(x, torch.nan), **args)
    assert x.grad is None and y.grad is None
    with pytest.raises(ValueError, match="both MLP and attention"):
        swift.SwiftTrainer(torch.nn.Linear(2, 3).requires_grad_(False))


def tiny_model():
    pytest.importorskip("peft")
    from transformers import Qwen4MoeForCausalLM, Qwen4MoeTextConfig

    return Qwen4MoeForCausalLM(Qwen4MoeTextConfig(
        hidden_size=64, intermediate_size=128, moe_intermediate_size=32,
        shared_expert_intermediate_size=64, num_hidden_layers=2, num_attention_heads=2,
        num_key_value_heads=1, head_dim=32, num_experts=4, num_experts_per_tok=2,
        vocab_size=128, max_position_embeddings=128, linear_num_key_heads=2,
        linear_num_value_heads=2, linear_key_head_dim=32, linear_value_head_dim=32,
        layer_types=["linear_attention", "full_attention"],
    ))


def test_real_qwen4_step_updates_only_experts_and_attention_adapters():
    torch.manual_seed(266)
    model = tiny_model()
    policy = swift.attach_qwen4(model, rank=4)
    # One step at the default rates (2e-5, 5e-6) moves the logits by less than float32
    # resolves, so the base_kl read below is rounding noise there (CI saw about -1e-8).
    # AdamW's first step moves each adapter weight by about the learning rate, so 1000x
    # the rates lift that KL about 1e6x, clear of the floor: the read below is then drift,
    # not rounding.
    trainer = swift.SwiftTrainer(policy, mlp_lr=2e-2, attention_lr=5e-3)
    assert trainer.optimizer.param_groups[0]["lr"] > trainer.optimizer.param_groups[1]["lr"] > 0
    before = {name: p.detach().clone() for name, p in policy.named_parameters()}
    assert not trainer.step(TASK, [WRONG], verify)["updated"]
    assert not trainer.optimizer.state
    policy.train()
    with pytest.raises(ValueError, match="vocabulary"):
        trainer.step(TASK, [dict(SHORT, thinking_ids=[128])], verify)
    assert policy.training and not trainer.optimizer.state
    first = trainer.step(TASK, [WRONG, SHORT, LONG], verify)
    assert first["updated"] and first["loop_positions"] == [[], [4, 8]]
    assert policy.training
    assert first["base_kl"] == pytest.approx(0, abs=1e-6)
    second = trainer.step(TASK, [SHORT, LONG], verify)
    # The float32 readout moves about +-1e-7 with no drift at all, so 1e-6 is above
    # rounding and below what one of these steps produces.
    assert second["base_kl"] > 1e-6
    changed = {n for n, p in policy.named_parameters() if not torch.equal(p, before[n])}
    assert all(".lora_" in n and ".gate." not in n for n in changed)
    for kind in (".mlp.experts.", ".mlp.shared_expert.", ".self_attn.", ".linear_attn."):
        assert any(kind in n for n in changed), kind
    with policy.disable_adapter(), torch.no_grad():
        base = policy(torch.tensor([[11, 12, 1]]), use_cache=False).logits
    assert torch.isfinite(base).all()
    with pytest.raises(ValueError, match="learning rates"):
        swift.SwiftTrainer(policy, attention_lr=1.)
    policy.get_input_embeddings().weight.requires_grad_(True)
    with pytest.raises(ValueError, match="unexpected trainable"):
        swift.SwiftTrainer(policy)
