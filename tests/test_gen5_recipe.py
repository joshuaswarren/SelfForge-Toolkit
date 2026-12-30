"""Tests for scripts/gen5_recipe.py: the Gen-5 RL orchestration recipe.

The recipe must wire the existing Gen-5 pieces (FineEnvs records,
Delightful PG, the invariant logp kernel, Full-Vocab OPD, ArtRL) into one
step that runs on CPU tensors from the committed fixtures, and must
refuse held-out tasks at every entry point.
"""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
import delight  # noqa: E402
import fineenvs  # noqa: E402
import gen5_recipe as gr  # noqa: E402
import sid1_rlvr_guards as sid1  # noqa: E402


FIXTURE_ROOT = Path(__file__).parent / "fixtures" / "fineenvs"


def _corpus():
    tasks = fineenvs.load_tasks(
        "FineEnvs/SmolDataEnvs-harbor-train",
        FIXTURE_ROOT / "SmolDataEnvs-harbor-test")
    trajs = fineenvs.load_trajectories(
        FIXTURE_ROOT / "qwen38-27b-harbor-rollouts")
    return tasks, trajs


def _with_heldout(tasks, trajs):
    """Fixture tasks are all train; clone one as a held-out record plus a
    trajectory on it so the isolation paths have real records to drop."""
    import copy
    held_task = copy.deepcopy(tasks[0])
    held_task["task_id"] = "multiharness/heldout-fixture"
    held_task["split"] = "heldout"
    held_traj = copy.deepcopy(trajs[0])
    held_traj["task_id"] = held_task["task_id"]
    return tasks + [held_task], trajs + [held_traj]


def _rollout(task, harness="codex", seed=0, with_teacher=True):
    g = torch.Generator().manual_seed(seed)
    V, T, d = 24, 8, 12
    logits = torch.randn(T, V, generator=g)
    r = gr.PolicyRollout(
        harness=harness,
        response=task["verifier"].get("answer", "x"),
        logits=logits,
        labels=torch.randint(0, V, (T,), generator=g),
        train_logits=logits.clone(),
        hidden=torch.randn(T, d, generator=g),
        teacher_hidden=torch.randn(T, d, generator=g),
        teacher_weight=torch.randn(V, d, generator=g))
    return r


def _group(task, n=4, with_teacher=True):
    return [_rollout(task, f"h{i}", seed=i) for i in range(n)]


# ---------------- records + grouping ----------------

def test_loads_fixture_tasks_and_trajectories():
    tasks, trajs = _corpus()
    assert len(tasks) >= 2 and len(trajs) >= 1
    for t in tasks:
        fineenvs.check_task(t)
    for t in trajs:
        fineenvs.check_traj(t)


def test_group_trajectories_drops_heldout_and_counts():
    tasks, trajs = _with_heldout(*_corpus())
    held = {t["task_id"] for t in tasks if t["split"] == "heldout"}
    groups, dropped = gr.group_trajectories(tasks, trajs)
    assert held, "fixture must contain a held-out task"
    assert dropped == sum(1 for t in trajs if t["task_id"] in held)
    assert dropped > 0
    for g in groups.values():
        assert g["task"]["task_id"] not in held


def test_teacher_demo_groups_keep_harness_split():
    tasks, trajs = _with_heldout(*_corpus())
    groups, _ = gr.group_trajectories(tasks, trajs)
    demos = gr.teacher_demo_groups(groups)
    for tid, by_harness in demos.items():
        assert tid in groups
        for h, rows in by_harness.items():
            assert rows and all(r["harness"] == h for r in rows)


def test_load_records_reads_fineenvs_jsonl(tmp_path):
    tasks, trajs = _corpus()
    import json
    (tmp_path / "tasks.jsonl").write_text(
        "".join(json.dumps(t) + "\n" for t in tasks))
    (tmp_path / "trajectories.jsonl").write_text(
        "".join(json.dumps(t) + "\n" for t in trajs))
    rt, rr = gr.load_records(tmp_path)
    assert rt == tasks and rr == trajs


# ---------------- rewards ----------------

def test_reward_fn_exact_short_matches_dryrun_contract():
    tasks, _ = _corpus()
    task = next(t for t in tasks if "answer" in t["verifier"])
    fn = gr.reward_fn_for(task)
    assert fn(task["verifier"]["answer"].upper()) == 1.0
    assert fn("definitely wrong") == 0.0


def test_reward_fn_requires_verify_for_external_graders():
    tasks, _ = _corpus()
    task = {"task_id": "x/y", "verifier": {"kind": "harbor",
                                          "reward_kinds": ["lean-comparator"]}}
    with pytest.raises(ValueError, match="external grader"):
        gr.reward_fn_for(task)
    fn = gr.reward_fn_for(task, verify=lambda t, r: 0.5)
    assert fn("anything") == 0.5


# ---------------- rl_step ----------------

def _train_task():
    tasks, _ = _corpus()
    return next(t for t in tasks if t["split"] != "heldout")


def test_rl_step_runs_all_legs_and_is_bitwise():
    task = _train_task()
    torch.manual_seed(0)
    cfg = gr.RecipeConfig()
    teacher = {"student_weight": torch.randn(24, 12)}
    rec = gr.rl_step(task, _group(task), cfg, teacher=teacher)
    assert rec["ok"] is True
    assert rec["schema"] == "gen5-recipe/1"
    assert rec["invariant_kernel"]["bitwise"] is True
    assert rec["invariant_kernel"]["max_gap"] == 0.0
    assert rec["losses"]["pg"]["rollouts_with_logits"] == 4
    assert rec["losses"]["opd"]["n"] == 4
    assert rec["losses"]["total"] is not None


def test_rl_step_refuses_heldout_task():
    tasks, _ = _with_heldout(*_corpus())
    held = next(t for t in tasks if t["split"] == "heldout")
    cfg = gr.RecipeConfig(held_out_ids=frozenset({held["task_id"]}))
    with pytest.raises(ValueError, match="held-out"):
        gr.rl_step(held, _group(held), cfg)


def test_invariant_gap_fails_step_when_train_logits_diverge():
    task = _train_task()
    rollouts = _group(task)
    rollouts[0].train_logits = torch.randn(8, 24) * 5  # different logits
    rec = gr.rl_step(task, rollouts, gr.RecipeConfig())
    assert rec["ok"] is False
    assert "logp gap" in rec["error"]


PROMPT_IDS, GEN_IDS = [1, 2, 3], [10, 11, 12, 13]
ALIGNED = [-100, -100, -100, 10, 11, 12, 13]


def _sampled_group(task, labels):
    """A right and a wrong rollout over the same ids, each with a live trainer tensor."""
    g = torch.Generator().manual_seed(0)
    rollouts = []
    for response in (task["verifier"].get("answer", "x"), "definitely wrong"):
        logits = torch.randn(len(labels), 24, generator=g)
        rollouts.append(gr.PolicyRollout(
            harness="h", response=response, logits=logits, labels=torch.tensor(labels),
            train_logits=logits.clone().requires_grad_(),
            prompt_ids=PROMPT_IDS, gen_ids=GEN_IDS))
    return rollouts


def _trained_targets(rollout):
    """{position: token} the update makes more likely. The gradient of -logp on a row of logits
    is negative at the trained token alone, and a row that is not trained has none."""
    return {t: int(row.argmin()) for t, row in enumerate(rollout.train_logits.grad) if row.any()}


def test_tito_strict_trains_each_sampled_token_at_the_position_before_it():
    rollouts = _sampled_group(
        _train_task(), sid1.labels_for_continuation_training(PROMPT_IDS, GEN_IDS))
    rec = gr.rl_step(_train_task(), rollouts, gr.RecipeConfig(tito_strict=True, opd_weight=0.0))
    assert rec["ok"] is True
    rec["loss"].backward()
    # The logits at position 2, the end of the prompt, sampled the first token.
    assert _trained_targets(rollouts[0]) == {2: 10, 3: 11, 4: 12, 5: 13}


def test_tito_strict_checks_the_labels_and_does_not_change_the_loss():
    losses = [gr.rl_step(_train_task(), _sampled_group(_train_task(), ALIGNED),
                         gr.RecipeConfig(tito_strict=strict, opd_weight=0.0))["loss"].item()
              for strict in (False, True)]
    assert losses[0] == losses[1] != 0.0


def test_tito_strict_refuses_labels_that_are_already_shifted():
    shifted = [-100, -100, 10, 11, 12, 13, -100]
    with pytest.raises(sid1.TitoIntegrityError, match="labels disagree"):
        gr.rl_step(_train_task(), _sampled_group(_train_task(), shifted),
                   gr.RecipeConfig(tito_strict=True, opd_weight=0.0))


def _masked_group(task, n_prompt, n_pad=0):
    """A right and a wrong rollout. The logits that sampled GEN_IDS are the same for every
    prompt length and padding; only the number of masked positions around them changes."""
    g = torch.Generator().manual_seed(0)
    labels = torch.tensor([-100] * n_prompt + GEN_IDS + [-100] * n_pad)
    first = n_prompt - 1  # the logits here sampled GEN_IDS[0]
    rollouts = []
    for response in (task["verifier"].get("answer", "x"), "definitely wrong"):
        logits = torch.zeros(len(labels), 24)
        logits[first:first + len(GEN_IDS)] = torch.randn(len(GEN_IDS), 24, generator=g)
        rollouts.append(gr.PolicyRollout(
            harness="h", response=response, logits=logits, labels=labels,
            train_logits=logits.clone().requires_grad_()))
    return rollouts


@pytest.mark.parametrize("n_prompt, n_pad", [(1, 0), (3, 0), (300, 0), (1, 200)])
def test_pg_loss_averages_logp_over_the_sampled_tokens_only(n_prompt, n_pad):
    """Same average as delight.per_example_logp, which divides by the labeled tokens. With
    n_prompt=1 and no padding nothing masked is scored, so any average gives this value."""
    rollouts = _masked_group(_train_task(), n_prompt, n_pad)
    rec = gr.rl_step(_train_task(), rollouts, gr.RecipeConfig(opd_weight=0.0))
    assert rec["ok"] is True and rec["rewards"] == [1.0, 0.0]
    logp = torch.cat([delight.per_example_logp(r.logits[None], r.labels[None]) for r in rollouts])
    adv, _ = delight.group_advantages(torch.tensor(rec["rewards"]))
    assert rec["loss"].item() == pytest.approx(delight.dg_pg_loss(logp, adv).item(), rel=1e-5)


def test_pg_update_does_not_depend_on_the_prompt_length():
    grads = []
    for n_prompt in (3, 300):
        rollouts = _masked_group(_train_task(), n_prompt)
        gr.rl_step(_train_task(), rollouts, gr.RecipeConfig(opd_weight=0.0))["loss"].backward()
        sampled = slice(n_prompt - 1, n_prompt - 1 + len(GEN_IDS))
        grads.append(torch.stack([r.train_logits.grad[sampled] for r in rollouts]))
    assert grads[0].abs().max() > 0.01
    torch.testing.assert_close(grads[1], grads[0])


def test_rl_step_sid1_tito_strict_and_dr_grpo_watchdog():
    task = _train_task()
    rollouts = _group(task)
    prompt_ids, gen_ids = [1, 2, 3], [10, 11, 12, 13]
    for r in rollouts:
        r.prompt_ids = prompt_ids
        r.gen_ids = gen_ids
        r.labels = torch.tensor(
            sid1.labels_for_continuation_training(prompt_ids, gen_ids))
    cfg = gr.RecipeConfig(
        tito_strict=True,
        advantage_norm="dr_grpo",
        sid1_watchdog=True,
        valid_vocab_size=23,
        opd_weight=0.0,
    )
    rec = gr.rl_step(task, rollouts, cfg)
    assert rec["ok"] is True
    assert len(rec["tito"]) == len(rollouts)
    assert "corr_advantage_length" in rec["sid1_watchdog"]


def test_rl_step_sid1_watchdog_infers_valid_vocab_size_default_zero():
    """Default valid_vocab_size=0 must not crash on tensor ``or`` truthiness."""
    task = _train_task()
    rollouts = _group(task)
    for r in rollouts:
        r.gen_ids = [1, 2, 3]
    cfg = gr.RecipeConfig(
        advantage_norm="dr_grpo",
        sid1_watchdog=True,
        valid_vocab_size=0,
        opd_weight=0.0,
        invariant_check=False,
    )
    rec = gr.rl_step(task, rollouts, cfg)
    assert rec["ok"] is True
    assert "corr_advantage_length" in rec["sid1_watchdog"]


def test_zero_variance_group_flagged_and_masked():
    task = _train_task()
    rollouts = _group(task)
    # identical rewards -> zero variance
    for r in rollouts:
        r.response = "same"
    cfg = gr.RecipeConfig()
    rec = gr.rl_step(task, rollouts, cfg)
    # all responses identical -> all rewards equal -> flat group
    assert rec["zero_variance"] is True


def test_pg_loss_none_without_logits():
    task = _train_task()
    rollouts = [gr.PolicyRollout(harness="h", response="x") for _ in range(3)]
    rec = gr.rl_step(task, rollouts,
                     gr.RecipeConfig(opd_weight=0.0, invariant_check=False))
    assert rec["ok"] is True
    assert rec["losses"]["pg"]["rollouts_with_logits"] == 0
    assert rec["loss"] is None


def test_invariant_check_refuses_text_only_step():
    """checked == 0 is not bitwise: a step with nothing to audit fails the
    invariant gate rather than passing vacuously."""
    task = _train_task()
    rollouts = [gr.PolicyRollout(harness="h", response="x") for _ in range(3)]
    rec = gr.rl_step(task, rollouts, gr.RecipeConfig(opd_weight=0.0))
    assert rec["ok"] is False
    assert rec["invariant_kernel"]["checked"] == 0
    assert rec["invariant_kernel"]["bitwise"] is False


def test_invariant_check_refuses_missing_train_logits():
    """Logits without a trainer tensor is unaudited, not bitwise."""
    task = _train_task()
    rollouts = _group(task)
    for r in rollouts:
        r.train_logits = None
    rec = gr.rl_step(task, rollouts, gr.RecipeConfig(opd_weight=0.0))
    assert rec["ok"] is False
    assert rec["invariant_kernel"]["missing_train"] == 4
    assert rec["invariant_kernel"]["bitwise"] is False


def test_pg_gradient_flows_through_train_logits():
    """The PG loss must differentiate the trainer-recomputed logits, not the
    detached rollout-engine logits."""
    task = _train_task()
    torch.manual_seed(0)
    V, T = 24, 8
    answer = task["verifier"].get("answer", "x")
    rollouts = []
    for i in range(4):
        logits = torch.randn(T, V)
        tl = torch.randn(T, V, requires_grad=True)
        tl.data = logits  # same values: audit gap stays 0, grad path live
        rollouts.append(gr.PolicyRollout(
            harness=f"h{i}",
            response=answer if i < 2 else "definitely wrong",
            logits=logits, labels=torch.randint(0, V, (T,)),
            train_logits=tl))
    rec = gr.rl_step(task, rollouts,
                     gr.RecipeConfig(opd_weight=0.0, dpg_weight=1.0))
    assert rec["ok"] is True
    assert rec["loss"] is not None and rec["loss"].requires_grad
    rec["loss"].backward()
    assert all(r.train_logits.grad is not None
               and r.train_logits.grad.abs().sum() > 0 for r in rollouts)


def test_rl_step_refuses_task_marked_heldout_even_without_config():
    tasks, _ = _with_heldout(*_corpus())
    held = next(t for t in tasks if t["split"] == "heldout")
    with pytest.raises(ValueError, match="held-out"):
        gr.rl_step(held, _group(held), gr.RecipeConfig())


def test_opd_disabled_by_weight():
    task = _train_task()
    rec = gr.rl_step(task, _group(task),
                     gr.RecipeConfig(opd_weight=0.0),
                     teacher={"student_weight": torch.randn(24, 12)})
    assert rec["losses"]["opd"]["opd"] == "disabled"


# ---------------- held-out audit ----------------

def test_assert_training_ids_flags_leaks():
    held = {"a/1", "b/2"}
    assert gr.assert_training_ids(["a/1", "c/3"], held) == ["a/1"]
    assert gr.assert_training_ids(["c/3"], held) == []


def test_rl_step_records_valid_hybrid_swa_and_refuses_an_invalid_one():
    """WB #335: the receipt must not echo a hybrid SWA plan nothing can apply."""
    task = _train_task()
    good = gr.RecipeConfig(hybrid_swa={"pattern": "3L2G", "swa_window": 512})
    rec = gr.rl_step(task, _group(task), good)
    assert rec["hybrid_swa"] == {
        "pattern": "3L2G", "swa_window": 512, "pin_terminal_global_layer": True}
    for bad in ({"pattern": "2L3G"}, {"swa_window": 0}, {"swa_windw": 512}):
        with pytest.raises(ValueError):
            gr.rl_step(task, _group(task), gr.RecipeConfig(hybrid_swa=bad))
