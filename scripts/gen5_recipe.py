#!/usr/bin/env python3
"""Gen-5 RL recipe: multi-harness trajectories -> bitwise RL step -> ArtRL -> held-out gate.

This is the orchestration layer the Gen-5 pieces were built for. One
``rl_step`` takes a task plus one rollout group per harness (the published
FineEnvs teacher rollouts, or fresh samples from the policy), and runs the
whole Gen-5 update on CPU-testable tensors:

  1. score   -- per-rollout reward from the task's verifier (harbor
                exact_short wired; verifier kinds that need an external
                grader take a ``verify`` callable, never a guess);
  2. advantage -- Delightful Policy Gradient group advantages
                (``delight.group_advantages``): zero-variance groups get
                advantage 0 and are flagged for ArtRL, not trained;
  3. invariant kernel -- ``invariant_kernel.invariant_logp`` is the ONE
                fixed-order logp op both rollout and train sides call.
                ``train_inference_logp_gap`` audits that the logits the
                rollout engine produced and the logits the trainer
                recomputes give bitwise-identical logp (gap == 0.0, IS
                ratio == 1.0). With ``invariant_check`` on, a rollout that
                carries logits but no ``train_logits`` — or a step with
                nothing audited at all — fails the receipt; the PG/DPG
                gradient path differentiates ``train_logits`` only.
                ``parity_check`` adds the stage upstream of that op:
                ``invariant_parity.audit_rollouts`` re-scores each rollout
                by prefill and by prefill+decode on ``parity_engine`` and
                requires bit-identical rows (the Invariant-kernel claim).
  4. losses  -- DPG policy gradient on the student logp, plus the
                Full-Vocab OPD + DPG fused loss
                (``full_vocab_opd.opd_delight_combined_loss``) when a
                teacher hidden-state packet is supplied;
  5. ArtRL   -- zero-variance OptBench groups route through
                ``artrl_rewriter.route_zero_variance_groups``; held-out
                task ids are never rewritten (the rewriter itself
                refuses them, and the recipe audits the same set).

Stage 0 (``ttsp.py``, test-time self-pretraining) sits before all of this: with
``RecipeConfig(require_ttsp_gate=True, ttsp_gate=...)`` ``rl_step`` refuses to run unless the
held-out-perplexity gate receipt is PASS.

Held-out isolation is enforced twice: trajectories whose task is held
out are dropped at group time with a count, and ``assert_training_ids``
refuses any training input that names a held-out task.

Usage (CPU smoke over the committed fixtures):
    python3 scripts/gen5_recipe.py --demo
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import artrl_rewriter as artrl  # noqa: E402
import delight  # noqa: E402
import fineenvs  # noqa: E402
import invariant_kernel as ik  # noqa: E402
import invariant_parity as ip  # noqa: E402
import rollout_parity_gate as rpg  # noqa: E402
import sid1_rlvr_guards as sid1  # noqa: E402
import ttsp  # noqa: E402

SCHEMA = "gen5-recipe/1"
REWARD_EPS = 1e-6


# ---------------------------------------------------------------- records

@dataclass
class RecipeConfig:
    """Knobs for one Gen-5 RL recipe run."""
    group_size: int = 4            # policy rollouts sampled per task per step
    dpg_weight: float = 1.0        # Delightful-PG term inside the fused loss
    opd_weight: float = 0.5        # Full-Vocab OPD term (0 disables the teacher leg)
    invariant_check: bool = True   # hard-audit rollout-vs-train logp gap == 0
    # Prefill==decode gate (scripts/invariant_parity.py): re-score every
    # rollout's generated tokens by one prefill and by prefill+decode on
    # ``parity_engine`` and require bit-identical rows. Off by default; with
    # it on, a rollout without prompt_ids/gen_ids or a missing engine fails
    # the step instead of passing unaudited.
    parity_check: bool = False
    parity_engine: object = None
    # Stage-0 TTSP pre-RL gate (scripts/ttsp.py): a ttsp-gate/1 receipt comparing held-out
    # document perplexity before/after self-pretraining. With require_ttsp_gate on, a missing or
    # non-PASS receipt fails the step; with it off a supplied receipt is only recorded.
    ttsp_gate: dict | None = None
    require_ttsp_gate: bool = False
    artrl: bool = True             # rewrite zero-variance OptBench groups
    held_out_ids: frozenset = frozenset()
    seed: int = 10815
    # SID-1 / workbook #81: strict TI/TO on prompt_ids+gen_ids; Dr. GRPO watchdog.
    tito_strict: bool = False
    advantage_norm: str = "grpo"   # grpo | dr_grpo (mean-only, no std)
    sid1_watchdog: bool = False
    valid_vocab_size: int = 0      # in-vocab size for OOV tail mass; 0 = infer - 1
    dr_grpo_length_penalty_coef: float = 0.05
    hybrid_swa: dict | None = None   # optional 3L2G + pin_terminal_global_layer (G*)


@dataclass
class PolicyRollout:
    """One sampled trajectory plus whatever tensors the losses need.

    ``logits``/``labels`` feed the invariant-kernel audit (rollout side);
    ``train_logits`` is what the trainer recomputes from the hidden state —
    the tensor the PG/DPG gradient actually flows through, and required for
    the audit to count a rollout as checked. ``hidden``/``teacher_hidden``/
    ``teacher_weight``/``teacher_bias`` feed the Full-Vocab OPD leg when a
    teacher packet is present. Any tensor may be None; the recipe only runs
    the legs whose inputs exist and reports which ran.
    """
    harness: str = "policy"
    response: str = ""
    logits: torch.Tensor | None = None      # [T, V] rollout-engine logits
    labels: torch.Tensor | None = None      # [T] aligned with the ids, -100 = masked; the losses shift
    train_logits: torch.Tensor | None = None  # [T, V] trainer-recomputed
    hidden: torch.Tensor | None = None      # [T, d] student backbone out
    teacher_hidden: torch.Tensor | None = None
    teacher_weight: torch.Tensor | None = None   # [V, d]
    teacher_bias: torch.Tensor | None = None
    teacher_logp: torch.Tensor | None = None     # [T] MOPD teacher logp
    prompt_ids: list | None = None   # token ids fed to prefill (parity gate)
    gen_ids: list | None = None      # sampled token ids (parity gate)


def load_records(records_dir: Path) -> tuple[list[dict], list[dict]]:
    """gen5-task/1 + gen5-traj/1 JSONL, schema-gated by the FineEnvs loader."""
    records_dir = Path(records_dir)
    tasks = [json.loads(line) for line in
             (records_dir / "tasks.jsonl").read_text().splitlines() if line.strip()]
    trajs = [json.loads(line) for line in
             (records_dir / "trajectories.jsonl").read_text().splitlines()
             if line.strip()]
    for t in tasks:
        fineenvs.check_task(t)
    for t in trajs:
        fineenvs.check_traj(t)
    return tasks, trajs


def group_trajectories(tasks: list[dict], trajs: list[dict],
                       held_out_ids: frozenset | set = frozenset()
                       ) -> tuple[dict, int]:
    """task_id -> {"task", "harnesses": {harness: [traj]}}.

    Trajectories on held-out tasks are dropped and counted — published
    success-only rollouts are teacher demonstrations (MOPD/OPD), and a
    held-out trajectory may not reach any training input.
    """
    held = set(held_out_ids) | {t["task_id"] for t in tasks
                                if t.get("split") == "heldout"}
    by_id = {t["task_id"]: t for t in tasks}
    groups: dict[str, dict] = {}
    dropped = 0
    for trj in trajs:
        tid = trj["task_id"]
        if tid in held:
            dropped += 1
            continue
        if tid not in by_id:
            continue  # trajectory for a task we did not load: not ours
        g = groups.setdefault(tid, {"task": by_id[tid], "harnesses": {}})
        g["harnesses"].setdefault(trj["harness"], []).append(trj)
    return groups, dropped


def teacher_demo_groups(groups: dict) -> dict:
    """Published rollouts -> per-task harness demos for the OPD/MOPD leg.

    Every published rollout is success-only, so these groups are
    zero-variance by construction: they teach, they do not supply GRPO
    gradient. Fresh policy groups come from ``rl_step``.
    """
    return {tid: {h: list(v) for h, v in g["harnesses"].items()}
            for tid, g in groups.items()}


# ---------------------------------------------------------------- rewards

def reward_fn_for(task: dict, verify=None):
    """response -> reward in [0, 1] from the task's verifier.

    harbor + ``answer``: case-insensitive short-answer match (the only
    verifier the dry-run wires, kept identical here). harbor with
    ``reward_kinds``/``grader`` (lean-comparator, repo2rlenv suites):
    needs ``verify(task, response)`` from the caller — the recipe never
    fakes a grader. Unknown shapes raise.
    """
    v = task["verifier"]
    if v.get("kind") != "harbor":
        raise ValueError(f"no recipe reward for verifier kind {v.get('kind')!r}")
    if "answer" in v:
        answer = v["answer"]

        def reward(response: str) -> float:
            return 1.0 if answer.lower() in (response or "").lower() else 0.0

        return reward
    if verify is None:
        raise ValueError(
            f"task {task['task_id']!r} verifier needs an external grader "
            f"({sorted(v)}); pass verify= to score_responses")

    def reward(response: str) -> float:
        return float(verify(task, response))

    return reward


def score_responses(task: dict, responses: list[str], verify=None
                    ) -> list[float]:
    fn = reward_fn_for(task, verify)
    return [fn(r) for r in responses]


# ------------------------------------------------------------- RL step

def _rollout_logp(r: PolicyRollout):
    """Per-token logp [1, T-1] under the shared fixed-order op, rollout side."""
    logits = r.logits
    if logits is None or r.labels is None:
        return None
    if logits.dim() == 2:
        logits = logits.unsqueeze(0)
    labels = r.labels.view(1, -1)
    return ik.invariant_logp(logits, labels)


def _train_logp(r: PolicyRollout):
    """Per-token logp [1, T-1] on the trainer-recomputed logits — the tensor
    that carries grad. Strict: returns None when no ``train_logits`` exists,
    so the audit can never compare a rollout against itself."""
    logits = r.train_logits
    if logits is None or r.labels is None:
        return None
    if logits.dim() == 2:
        logits = logits.unsqueeze(0)
    labels = r.labels.view(1, -1)
    return ik.invariant_logp(logits, labels)


def _pg_logp(r: PolicyRollout):
    """Logp for the gradient path: trainer logits when present (they carry
    grad), else the rollout logits. The invariant check is what keeps the
    fallback honest — with it on, a missing ``train_logits`` fails the step."""
    logits = r.train_logits if r.train_logits is not None else r.logits
    if logits is None or r.labels is None:
        return None
    if logits.dim() == 2:
        logits = logits.unsqueeze(0)
    labels = r.labels.view(1, -1)
    return ik.invariant_logp(logits, labels)


def _invariant_audit(rollouts: list[PolicyRollout]) -> dict:
    """Rollout-vs-trainer logp audit (``rollout_parity_gate``): bit-identical
    or the step fails.

    A rollout is audited only when it carries BOTH ``logits`` and
    ``train_logits``; one with logits but no trainer tensor is counted in
    ``missing_train`` and fails the claim. ``checked == 0`` is not a pass, a
    non-finite or differently shaped/typed pair fails, and equality is by bit
    pattern (see ``rollout_parity_gate``).
    """
    return rpg.audit((_rollout_logp(r), _train_logp(r)) for r in rollouts)


def _mean_sampled_logp(logp: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Mean of ``invariant_logp`` output over the labeled tokens, as ``delight.per_example_logp``.

    ``logp`` is 0 at a masked position. A plain mean counts those zeros, so a longer prompt or
    more padding would shrink both the update and the surprisal that sets the delight gate.
    """
    return logp.sum() / (labels.reshape(-1)[1:] != -100).sum().clamp(min=1)


def _pg_loss(rollouts: list[PolicyRollout], advantages: torch.Tensor):
    """Delightful-PG on per-rollout mean student logp over the sampled tokens,
    differentiated through ``train_logits`` (the trainer forward) whenever it
    exists. Zero-variance groups carry advantage 0 from group_advantages, so
    their gradient is already exactly zero — no separate mask needed."""
    logps = []
    keep = []
    for i, r in enumerate(rollouts):
        lp = _pg_logp(r)
        if lp is None:
            continue
        logps.append(_mean_sampled_logp(lp, r.labels))
        keep.append(i)
    if not logps:
        return None, {"rollouts_with_logits": 0}
    stacked = torch.stack(logps)
    loss = delight.dg_pg_loss(stacked, advantages[keep])
    return loss, {"rollouts_with_logits": len(logps),
                  "pg_loss": float(loss.detach().item())}


def _opd_loss(rollouts: list[PolicyRollout], teacher, advantages,
              flat, config: RecipeConfig):
    """Full-Vocab OPD + DPG fused leg; needs a teacher packet per rollout."""
    if config.opd_weight == 0.0 or teacher is None:
        return None, {"opd": "disabled"}
    losses, metrics = [], []
    for i, r in enumerate(rollouts):
        if (r.hidden is None or r.teacher_hidden is None
                or r.teacher_weight is None):
            continue
        loss, met = _opd_one(r, teacher, advantages, flat, config, i)
        if loss is not None:
            losses.append(loss)
            metrics.append(met)
    if not losses:
        return None, {"opd": "no rollout carried teacher tensors"}
    return torch.stack(losses).mean(), {"opd": "ran", "n": len(losses),
                                        "metrics": metrics}


def _opd_one(r: PolicyRollout, teacher, advantages, flat, config, i: int):
    from full_vocab_opd import OPDConfig, opd_delight_combined_loss

    if r.labels is None:
        return None, {}
    adv = advantages[i].reshape(1, -1)
    cfg = OPDConfig(opd_weight=config.opd_weight)
    loss, met = opd_delight_combined_loss(
        r.hidden.unsqueeze(0), r.teacher_hidden.unsqueeze(0),
        teacher["student_weight"], r.teacher_weight,
        labels=r.labels.view(1, -1),
        advantages=adv,
        student_bias=teacher.get("student_bias"),
        teacher_bias=r.teacher_bias,
        opd_config=cfg,
        dpg_weight=config.dpg_weight,
    )
    return loss, met


def rl_step(task: dict, rollouts: list[PolicyRollout], config: RecipeConfig,
            *, teacher: dict | None = None, verify=None,
            artrl_ctx: dict | None = None) -> dict:
    """One Gen-5 RL update receipt for a single task's rollout group.

    ``rollouts`` is the policy group for this task (len == group_size in a
    real run; the recipe does not require it — group_advantages handles
    any G >= 1, though G < 2 is always zero-variance). ``teacher`` is the
    optional OPD packet dict {"student_weight", "student_bias"}.
    ``artrl_ctx`` = {"opt_tasks", "rollouts_by_task", "rewards_matrix",
    "memory", "verify"} routes zero-variance OptBench groups through
    ArtRL; it is audited against config.held_out_ids.
    """
    if not rollouts:
        raise ValueError("rl_step needs at least one rollout")
    tid = task["task_id"]
    if tid in config.held_out_ids or task.get("split") == "heldout":
        raise ValueError(f"rl_step refused held-out task {tid!r}")

    rewards = score_responses(task, [r.response for r in rollouts], verify)
    r = torch.tensor(rewards, dtype=torch.float32).view(1, -1)
    if config.advantage_norm == "dr_grpo":
        advantages, flat = sid1.dr_grpo_advantages(r)
    elif config.advantage_norm == "grpo":
        advantages, flat = delight.group_advantages(r)
    else:
        raise ValueError(f"unknown advantage_norm {config.advantage_norm!r}")
    advantages = advantages.reshape(-1)
    flat = flat.reshape(-1)

    receipt = {"schema": SCHEMA, "task_id": tid, "step_kind": "rl",
               "n_rollouts": len(rollouts), "harnesses": sorted(
                   {x.harness for x in rollouts}),
               "rewards": rewards,
               "zero_variance": bool(flat.any().item()),
               "held_out": tid in config.held_out_ids,
               "advantage_norm": config.advantage_norm}

    if config.tito_strict:
        receipt["tito"] = [
            sid1.validate_policy_rollout_tito(ro, labels=ro.labels)
            for ro in rollouts
        ]

    if config.hybrid_swa is not None:
        hcfg = sid1.hybrid_swa_from_dict(config.hybrid_swa)
        if hcfg is not None:
            receipt["hybrid_swa"] = {
                "pattern": hcfg.pattern,
                "swa_window": hcfg.swa_window,
                "pin_terminal_global_layer": hcfg.pin_terminal_global_layer,
            }

    if config.sid1_watchdog and config.advantage_norm == "dr_grpo":
        lengths = torch.tensor(
            [len(ro.gen_ids or []) for ro in rollouts], dtype=torch.float32)
        vsize = config.valid_vocab_size
        if vsize <= 0:
            lg0 = sid1.rollout_logits_tensor(rollouts[0])
            if lg0 is not None:
                vsize = int(lg0.shape[-1]) - 1
            else:
                vsize = 0
        last_lg = sid1.stack_rollout_last_logits(rollouts, max(vsize, 1))
        wd = sid1.dr_grpo_step_watchdog(
            advantages,
            lengths,
            last_lg if vsize > 0 else None,
            valid_vocab_size=max(vsize, 1),
            length_penalty_coef=config.dr_grpo_length_penalty_coef,
        )
        receipt["sid1_watchdog"] = {
            "corr_advantage_length": wd["corr_advantage_length"],
            "oov_logit_mass_mean": wd["oov_logit_mass_mean"],
            "alerts": wd["alerts"],
        }
        if wd["alerts"]:
            advantages = wd["advantages_adjusted"]

    if config.require_ttsp_gate or config.ttsp_gate is not None:
        gate_ok, gate_why = ttsp.check_gate_receipt(config.ttsp_gate)
        receipt["ttsp_gate"] = {
            "ok": gate_ok, "reason": gate_why,
            "tuned_ppl": (config.ttsp_gate or {}).get("tuned_ppl"),
            "base_ppl": (config.ttsp_gate or {}).get("base_ppl"),
            "heldout_doc_set_hash": (config.ttsp_gate or {}).get("heldout_doc_set_hash")}
        if config.require_ttsp_gate and not gate_ok:
            receipt["ok"] = False
            receipt["error"] = f"TTSP pre-RL gate not passed: {gate_why}"
            return receipt

    inv = _invariant_audit(rollouts)
    receipt["invariant_kernel"] = inv
    if config.invariant_check and not inv["bitwise"]:
        receipt["ok"] = False
        receipt["error"] = rpg.failure_message(inv)
        return receipt

    if config.parity_check:
        if config.parity_engine is None:
            receipt["ok"] = False
            receipt["error"] = "parity_check on but no parity_engine given"
            return receipt
        par = ip.audit_rollouts(
            config.parity_engine, [(r.prompt_ids, r.gen_ids) for r in rollouts])
        receipt["prefill_decode_parity"] = par
        if not par["bitwise"]:
            receipt["ok"] = False
            receipt["error"] = (
                f"prefill/decode parity failed: {par['n_mismatch']} mismatched "
                f"element(s), max_ulp={par['max_ulp']}, "
                f"{par['missing_ids']} rollout(s) without ids, "
                f"{par['checked']} audited")
            return receipt

    pg, pg_met = _pg_loss(rollouts, advantages)
    opd, opd_met = _opd_loss(rollouts, teacher, advantages, flat, config)
    losses = [loss for loss in (pg, opd) if loss is not None]
    total = torch.stack(losses).sum() if losses else None
    receipt["losses"] = {"pg": pg_met, "opd": opd_met,
                         "total": float(total.detach().item())
                         if total is not None else None}
    # The differentiable loss for the caller to backward() + optimizer.step().
    # "losses.total" is its detached float for receipts; this tensor is the
    # update. None when no leg produced a loss (e.g. text-only rollouts).
    # NOTE: a torch.Tensor — pop it before json.dumps(receipt).
    receipt["loss"] = total

    if config.artrl and bool(flat.any().item()) and artrl_ctx is not None:
        receipt["artrl"] = _artrl_stage(artrl_ctx, config)

    receipt["ok"] = True
    return receipt


def _artrl_stage(ctx: dict, config: RecipeConfig) -> dict:
    """Route this step's zero-variance OptBench groups through ArtRL."""
    adv, flat, outcomes = artrl.route_zero_variance_groups(
        ctx["opt_tasks"], ctx["rollouts_by_task"], ctx["rewards_matrix"],
        ctx["memory"], ctx["verify"],
        held_out_ids=config.held_out_ids)
    return {"routed": int(flat.sum().item()),
            "rewritten": sum(1 for _, rev, _ in outcomes if rev is not None),
            "audit_failures": sum(1 for _, _, a in outcomes
                                  if a is not None and not a.ok),
            "outcomes": [(t.task_id, None if rev is None else rev.direction,
                          None if aud is None else aud.ok)
                         for t, rev, aud in outcomes]}


def assert_training_ids(train_ids, held_out_ids) -> list[str]:
    """Held-out task ids that leaked into a training input -> violations."""
    held = set(held_out_ids)
    return sorted(set(train_ids) & held)


# ------------------------------------------------------------- CLI smoke

def _fixture_smoke(fixture_root: Path) -> int:
    """CPU smoke over the committed FineEnvs fixtures: load -> group ->
    teacher demos -> one rl_step per task with synthetic policy rollouts."""
    torch.manual_seed(0)
    tasks = fineenvs.load_tasks(
        "FineEnvs/SmolDataEnvs-harbor-train",
        fixture_root / "SmolDataEnvs-harbor-test")
    trajs = fineenvs.load_trajectories(
        fixture_root / "qwen38-27b-harbor-rollouts")
    for t in tasks:
        fineenvs.check_task(t)
    for t in trajs:
        fineenvs.check_traj(t)

    groups, dropped = group_trajectories(tasks, trajs)
    print(f"[recipe] {len(tasks)} tasks, {len(trajs)} trajectories, "
          f"{len(groups)} train groups, {dropped} held-out trajectories dropped")
    demos = teacher_demo_groups(groups)
    assert demos, "no teacher demo groups"

    cfg = RecipeConfig()
    ok = 0
    for tid, g in list(groups.items())[:4]:
        task = g["task"]
        V, T, d = 32, 8, 16
        rollouts = []
        for h in ("codex", "claude-code", "opencode", "mini-swe-agent"):
            logits = torch.randn(T, V)
            labels = torch.randint(0, V, (T,))
            rollouts.append(PolicyRollout(
                harness=h, response=task["verifier"].get("answer", "x"),
                logits=logits, labels=labels, train_logits=logits.clone(),
                hidden=torch.randn(T, d),
                teacher_hidden=torch.randn(T, d),
                teacher_weight=torch.randn(V, d)))
        teacher = {"student_weight": torch.randn(V, d)}
        rec = rl_step(task, rollouts, cfg, teacher=teacher)
        print(f"[recipe] {tid}: ok={rec['ok']} "
              f"gap={rec['invariant_kernel']['max_gap']} "
              f"loss={rec['losses']['total']}")
        assert rec["ok"] and rec["invariant_kernel"]["bitwise"]
        ok += 1
    print(f"[recipe] PASS: {ok} rl_steps clean "
          f"({len(demos)} teacher-demo groups held for OPD/MOPD)")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--records", type=Path,
                    help="dir with tasks.jsonl + trajectories.jsonl "
                         "(fineenvs.py output)")
    ap.add_argument("--fixture-root", type=Path,
                    help="tests/fixtures/fineenvs for the CPU smoke")
    ap.add_argument("--demo", action="store_true",
                    help="run the CPU fixture smoke and exit")
    args = ap.parse_args(argv)
    if args.demo:
        root = args.fixture_root or (Path(__file__).resolve().parent.parent
                                     / "tests" / "fixtures" / "fineenvs")
        return _fixture_smoke(root)
    if args.records:
        tasks, trajs = load_records(args.records)
        groups, dropped = group_trajectories(tasks, trajs)
        print(json.dumps({"tasks": len(tasks), "trajectories": len(trajs),
                          "train_groups": len(groups),
                          "heldout_trajectories_dropped": dropped},
                         indent=2))
        return 0
    print("gen5_recipe: pass --demo or --records DIR", file=sys.stderr)
    return 44


if __name__ == "__main__":
    sys.exit(main())
