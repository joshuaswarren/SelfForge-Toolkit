"""The LoRA policy for the sample-efficiency ablation: a tiny random model on CPU, no downloads."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
pytest.importorskip("peft")

import ablation_lora_policy as policy_mod  # noqa: E402
import optbench_v5  # noqa: E402
import optbench_v5h  # noqa: E402
from sample_efficiency_ablation import Step, heldout_tasks  # noqa: E402

# --- grading ----------------------------------------------------------------


def test_heldout_grading_covers_every_task_and_runs_the_real_verifiers():
    answers = {optbench_v5.task_prompt_v5(t): t.ref_impl for t in optbench_v5h.load_tasks_v5h()}
    asked = []

    def reply(messages, max_tokens):
        asked.append(max_tokens)
        return answers.get(messages[0]["content"], "no idea")

    solved = policy_mod.solve_heldout(reply, max_tokens=7)
    assert set(solved) == set(heldout_tasks())
    assert {task for task, ok in solved.items() if ok} == {t for t in solved if t.startswith("v5-hld-")}
    assert len(asked) == 62 and set(asked) == {7}  # one attempt each


def test_generated_code_that_hangs_or_crashes_counts_as_unsolved():
    start = time.monotonic()
    assert policy_mod.graded(lambda: time.sleep(30) or True, seconds=1) is False
    assert time.monotonic() - start < 10
    assert policy_mod.graded(lambda: 1 / 0, seconds=5) is False
    assert policy_mod.graded(lambda: True, seconds=5) is True


# --- training ---------------------------------------------------------------


@pytest.fixture(autouse=True)
def _one_thread():
    """Splitting a model this small over many cores takes minutes on a busy host."""
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


class Tokenizer:
    """Bytes modulo the tiny vocabulary; enough to exercise masking and order."""

    eos_token_id = 1

    def encode(self, text, add_special_tokens=True):
        assert add_special_tokens is False
        return [2 + ord(c) % 30 for c in text]

    def apply_chat_template(self, messages, **kwargs):
        assert kwargs["add_generation_prompt"] and not kwargs["return_dict"]
        return self.encode("".join(m["content"] for m in messages), add_special_tokens=False)

    def decode(self, ids, skip_special_tokens):
        return " ".join(map(str, ids))


def _base():
    torch.manual_seed(99)  # the same base model every time
    return transformers.Qwen3ForCausalLM(transformers.Qwen3Config(
        vocab_size=32, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2,
        num_key_value_heads=2, head_dim=16, max_position_embeddings=256,
    )).eval()


def _policy(seed=0, base=None, **kwargs):
    return policy_mod.LoraPolicy(base or _base(), Tokenizer(), seed, **{"lr": 1e-2, "batch": 2, "rank": 4, **kwargs})


def _step(prompt, action):
    return Step([{"role": "user", "content": prompt}], action, True)


def _logp(policy, step):
    with torch.no_grad():
        return policy.logp(*policy.tokens(step)).mean().item()


@pytest.mark.parametrize("credit", [1.0, -1.0])
def test_credit_moves_an_action_its_own_way(credit):
    policy, step = _policy(), _step("task", "return x")
    before = _logp(policy, step)
    policy.train([step] * 6, [credit] * 6)
    assert (_logp(policy, step) - before) * credit > 0.1


def test_zero_credit_teaches_nothing():
    policy, step = _policy(), _step("task", "return x")
    before = _logp(policy, step)
    policy.train([step] * 4, [0.0] * 4)
    assert _logp(policy, step) == before


def test_sft_masks_zero_weights_and_does_not_clip_likelihood():
    # With clip=0 PPO stops rewarding an action after the first update.
    step = _step("task", "answer")
    policy = _policy(clip=0.0)
    before = _logp(policy, step)
    policy.train([step] * 4, [0.0] * 4, sft=True)
    assert _logp(policy, step) == before
    policy.train([step] * 8, [1.0] * 8, sft=True)
    after = _logp(policy, step)
    control = _policy(clip=0.0)
    control.train([step] * 8, [1.0] * 8)
    assert after > _logp(control, step) > before


def test_clipping_puts_a_floor_under_a_blamed_action():
    step = _step("task", "return x")

    def after(n, clip):
        policy = _policy(clip=clip)
        policy.train([step] * n, [-1.0] * n)
        return _logp(policy, step)

    floor = after(100, 0.2)
    assert floor < _logp(_policy(), step) - 0.1  # it is pushed down
    assert after(400, 0.2) == pytest.approx(floor, abs=0.1)  # and then left alone
    assert after(400, 1e9) < floor - 0.2  # without the clip it falls further


def test_one_base_model_serves_every_cell_unchanged():
    """The base loads once per run, so a cell must hand it back exactly as it was."""
    base = _base()
    original = {k: v.clone() for k, v in base.state_dict().items()}
    steps, credit = [_step("a", "return x"), _step("b", "crash")] * 3, [1.0, -1.0] * 3
    results = []
    for _ in range(2):
        policy = _policy(seed=5, base=base)
        assert all("lora_" in name for name, p in policy.model.named_parameters() if p.requires_grad)
        policy.train(steps, credit)
        results.append(_logp(policy, steps[0]))
        policy.close()
        state = base.state_dict()
        assert state.keys() == original.keys()
        assert all(torch.equal(v, state[k]) for k, v in original.items())
    assert results[0] == results[1]


def test_only_the_action_is_scored_and_replies_are_greedy():
    policy = _policy()
    ids, start = policy.tokens(_step("prompt", "act"))
    assert ids[start:] == [*Tokenizer().encode("act", add_special_tokens=False), Tokenizer.eos_token_id]
    assert policy.logp(ids, start).shape == (4,)
    message = [{"role": "user", "content": "prompt"}]
    first = policy.reply(message, 5)
    assert first == policy.reply(message, 5) and 1 <= len(first.split()) <= 5


def test_sampling_proposals_does_not_change_greedy_eval(monkeypatch):
    policy = _policy()
    generate = policy.model.generate
    modes = []

    def record(**kwargs):
        modes.append(kwargs["do_sample"])
        return generate(**kwargs)

    monkeypatch.setattr(policy.model, "generate", record)
    message = [{"role": "user", "content": "prompt"}]
    policy.reply(message, 5, sample=True)
    policy.reply(message, 5)
    assert modes == [True, False]
