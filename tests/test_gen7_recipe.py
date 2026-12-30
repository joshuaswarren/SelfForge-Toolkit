"""Gen-7 gated ERL recipe smoke."""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import fineenvs  # noqa: E402  # pyright: ignore[reportMissingImports]
import gen5_recipe as g5  # noqa: E402  # pyright: ignore[reportMissingImports]
import gen7_recipe as g7  # noqa: E402  # pyright: ignore[reportMissingImports]

FIXTURE_ROOT = Path(__file__).parent / "fixtures" / "fineenvs"


def _train_task():
    tasks = fineenvs.load_tasks(
        "FineEnvs/SmolDataEnvs-harbor-train", FIXTURE_ROOT / "SmolDataEnvs-harbor-train",
    )
    return next(t for t in tasks if t.get("split") != "heldout")


def test_rlvr_reflect_only_on_failures():
    task = _train_task()
    answer = task["verifier"]["answer"]
    calls = []

    def reflect(x, y1, stderr):
        assert isinstance(x, str) and isinstance(stderr, str)
        assert answer not in x and answer not in stderr
        calls.append(y1)
        return ("d", answer)

    V, T = 24, 8
    g = torch.Generator().manual_seed(1)
    rollouts = []
    for i in range(3):
        logits = torch.randn(T, V, generator=g)
        rollouts.append(
            g5.PolicyRollout(
                harness=f"h{i}",
                response=answer if i == 0 else "nope",
                logits=logits,
                labels=torch.randint(0, V, (T,), generator=g),
                train_logits=logits.clone().requires_grad_(True),
                prompt_ids=[1, 2, 3],
                gen_ids=[4, 5],
            ),
        )
    cfg = g7.Gen7Config(g5=g5.RecipeConfig(opd_weight=0.0, invariant_check=False), distill_weight=0)
    rec = g7.rlvr_erl_step(task, rollouts, cfg, reflect=reflect)
    assert rec["ok"]
    assert rec["rewards"] == [1.0, 0.0, 0.0]
    assert rec["erl"]["reflection_count"] == 2
    assert not rec["strong_rsi"]["ok"]
    assert rec["strong_rsi"]["factors"]["broad_accuracy"] is None
    assert len(calls) == 2
    assert all(c == "nope" for c in calls)


def test_rlvr_distill_leg_when_y2_passes():
    task = _train_task()
    answer = task["verifier"]["answer"]

    def reflect(x, y1, stderr):
        assert isinstance(x, str) and isinstance(y1, str) and isinstance(stderr, str)
        return ("fix", answer)

    V, T = 24, 8
    logits = torch.randn(T, V)
    rollouts = [
        g5.PolicyRollout(
            harness="h0",
            response="wrong",
            logits=logits,
            labels=torch.randint(0, V, (T,)),
            train_logits=logits.clone().requires_grad_(True),
            prompt_ids=[1, 2, 3],
            gen_ids=[4, 5],
        ),
    ]
    cfg = g7.Gen7Config(g5=g5.RecipeConfig(opd_weight=0.0, invariant_check=False))
    with pytest.raises(ValueError, match="replay"):
        g7.rlvr_erl_step(task, rollouts, cfg, reflect=reflect)

    policy = torch.nn.Embedding(256, 256)

    def replay(prompt, text):
        assert text == answer and prompt == [1, 2, 3]
        ids = list(text.encode())
        return ids, policy(torch.tensor(prompt + ids))

    rec = g7.rlvr_erl_step(task, rollouts, cfg, reflect=reflect, replay=replay)
    assert rec["ok"]
    assert rec["erl"]["n_experiences"] == 1
    assert rec["losses"]["distill"]["n"] == 1
    assert rec["loss"] is not None
    rec["loss"].backward()
    grad = policy.weight.grad
    assert grad is not None and torch.isfinite(grad).all()
    assert grad[3, ord(answer[0])] < 0
    assert torch.count_nonzero(grad[:3]) == 0

# ---- parser and contract refusals (WB #330) ---------------------------------


def test_generation_receipt_refuses_an_empty_history():
    with pytest.raises(ValueError, match="at least one completed generation"):
        g7.generation_receipt([])


def test_read_tasks_names_the_corrupt_line_and_skips_blank_ones(tmp_path):
    f = tmp_path / "tasks.jsonl"
    f.write_text('{"a": 1}\n\n{"a": 2}\nnot json at all\n')
    with pytest.raises(ValueError, match=f"{f}: line 4 is not JSON"):
        g7._read_tasks(f)
    ok = tmp_path / "ok.jsonl"
    ok.write_text('{"a": 1}\n\n{"a": 2}\n')
    assert [r["a"] for r in g7._read_tasks(ok)] == [1, 2]


def test_distill_leg_requires_prompt_ids_on_the_rollout():
    task = _train_task()
    answer = task["verifier"]["answer"]

    def reflect(x, y1, stderr):
        return ("fix", answer)

    V, T = 24, 8
    logits = torch.randn(T, V)
    rollouts = [
        g5.PolicyRollout(
            harness="h0",
            response="wrong",
            logits=logits,
            labels=torch.randint(0, V, (T,)),
            train_logits=logits.clone().requires_grad_(True),
            prompt_ids=[],  # the rollout kept no prompt: nothing to replay against
            gen_ids=[4, 5],
        ),
    ]
    cfg = g7.Gen7Config(g5=g5.RecipeConfig(opd_weight=0.0, invariant_check=False))

    def replay(prompt, text):
        return [1], torch.randn(2, V, requires_grad=True)

    with pytest.raises(ValueError, match="requires replay and prompt_ids"):
        g7.rlvr_erl_step(task, rollouts, cfg, reflect=reflect, replay=replay)


def test_distill_leg_refuses_a_non_differentiable_replay():
    task = _train_task()
    answer = task["verifier"]["answer"]

    def reflect(x, y1, stderr):
        return ("fix", answer)

    V, T = 24, 8
    logits = torch.randn(T, V)
    rollouts = [
        g5.PolicyRollout(
            harness="h0",
            response="wrong",
            logits=logits,
            labels=torch.randint(0, V, (T,)),
            train_logits=logits.clone().requires_grad_(True),
            prompt_ids=[1, 2, 3],
            gen_ids=[4, 5],
        ),
    ]
    cfg = g7.Gen7Config(g5=g5.RecipeConfig(opd_weight=0.0, invariant_check=False))

    def detached_replay(prompt, text):
        ids = list(text.encode())
        return ids, torch.randn(len(prompt) + len(ids), V)  # no requires_grad

    with pytest.raises(ValueError, match="repair tokens and differentiable logits"):
        g7.rlvr_erl_step(task, rollouts, cfg, reflect=reflect, replay=detached_replay)

    def empty_tokens_replay(prompt, text):
        return [], torch.randn(len(prompt), V, requires_grad=True)

    with pytest.raises(ValueError, match="repair tokens and differentiable logits"):
        g7.rlvr_erl_step(task, rollouts, cfg, reflect=reflect, replay=empty_tokens_replay)
