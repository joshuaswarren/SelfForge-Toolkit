#!/usr/bin/env python3
"""Gen-7 RLVR: Gated ERL on Gen-5 rl_step (workbook #87, arXiv:2602.13949)."""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import gated_erl as erl  # noqa: E402
import gen5_recipe as g5  # noqa: E402
import sid1_rlvr_guards as sid1  # noqa: E402

SCHEMA = "gen7-recipe/1"


@dataclass
class Gen7Config:
    g5: g5.RecipeConfig
    distill_weight: float = 1.0
    pass_threshold: float = erl.DEFAULT_PASS_THRESHOLD
    erl_enabled: bool = True


def task_prompt_x(task: dict) -> str:
    vid = task.get("verifier") or {}
    return f"{task['task_id']}|{vid.get('kind', '')}|{vid.get('answer', '')}"


def stderr_for_fail(task: dict, response: str, r1: float) -> str:
    if r1 >= 1.0:
        return ""
    vid = task.get("verifier") or {}
    fb = vid.get("feedback") or vid.get("stderr")
    if fb:
        return str(fb)
    ans = vid.get("answer", "?")
    return f"expected answer containing {ans!r}; got {response[:200]!r}"


def _y2_token_ids(text: str, length: int, vocab: int) -> list[int]:
    v = max(2, int(vocab))
    ids = [ord(c) % v for c in text]
    while len(ids) < 2:
        ids.append(1)
    return ids[:length] if length > 2 else ids[:2]


def rlvr_erl_step(
    task: dict,
    first_rollouts: list[g5.PolicyRollout],
    config: Gen7Config,
    *,
    reflect: erl.ReflectFn,
    verify=None,
    teacher: dict | None = None,
) -> dict:
    if not first_rollouts:
        raise ValueError("rlvr_erl_step needs at least one rollout")
    tid = task["task_id"]
    if tid in config.g5.held_out_ids or task.get("split") == "heldout":
        raise ValueError(f"rlvr_erl_step refused held-out task {tid!r}")

    x = task_prompt_x(task)
    reward_fn = g5.reward_fn_for(task, verify=verify)
    r1_list = [float(reward_fn(r.response)) for r in first_rollouts]

    experiences: list[erl.ErlExperience] = []
    reflect_count = 0
    train_rollouts = list(first_rollouts)
    distill_terms: list[torch.Tensor] = []

    if config.erl_enabled:
        for i, (ro, r1) in enumerate(zip(first_rollouts, r1_list)):
            stderr = stderr_for_fail(task, ro.response, r1)

            def _reward_y2(resp: str, _fn=reward_fn) -> float:
                return float(_fn(resp))

            exp, _meta = erl.run_gated_experience(
                x,
                ro.response,
                r1,
                stderr=stderr,
                reward_y2=_reward_y2,
                reflect=reflect,
                pass_threshold=config.pass_threshold,
            )
            if exp is None:
                continue
            reflect_count += 1
            experiences.append(exp)
            if exp.r2 < config.pass_threshold or ro.train_logits is None:
                continue
            prompt_ids = list(ro.prompt_ids or [0, 1, 2])
            vocab = ro.train_logits.shape[-1]
            y2_ids = _y2_token_ids(
                exp.y2,
                max(2, ro.train_logits.shape[0] - len(prompt_ids)),
                vocab,
            )
            full_labels = sid1.labels_for_continuation_training(prompt_ids, y2_ids)
            t = ro.train_logits.shape[0]
            if len(full_labels) < t:
                full_labels = full_labels + [-100] * (t - len(full_labels))
            else:
                full_labels = full_labels[:t]
            labels = torch.tensor(full_labels)
            tl = ro.train_logits.detach().clone().requires_grad_(True)
            distill_terms.append(erl.distill_internalization_loss(tl, labels))
            train_rollouts[i] = g5.PolicyRollout(
                harness=ro.harness,
                response=exp.y2,
                logits=ro.logits,
                labels=labels,
                train_logits=tl,
                hidden=ro.hidden,
                teacher_hidden=ro.teacher_hidden,
                teacher_weight=ro.teacher_weight,
                teacher_bias=ro.teacher_bias,
                prompt_ids=prompt_ids,
                gen_ids=y2_ids,
            )

    base = g5.rl_step(task, train_rollouts, config.g5, teacher=teacher, verify=verify)
    receipt = dict(base)
    receipt["schema"] = SCHEMA
    receipt["step_kind"] = "gen7-rlvr-erl"
    receipt["erl"] = {
        "enabled": config.erl_enabled,
        "pass_threshold": config.pass_threshold,
        "r1": r1_list,
        "reflection_count": reflect_count,
        "n_experiences": len(experiences),
        "experiences": [e.to_dict() for e in experiences],
    }

    if distill_terms and base.get("ok"):
        dloss = torch.stack(distill_terms).mean()
        total = base["loss"]
        if total is not None:
            total = total + config.distill_weight * dloss
        else:
            total = config.distill_weight * dloss
        receipt["loss"] = total
        receipt["losses"] = dict(base.get("losses") or {})
        receipt["losses"]["distill"] = {
            "n": len(distill_terms),
            "weight": config.distill_weight,
            "loss": float(dloss.detach().item()),
        }
        receipt["losses"]["total"] = float(total.detach().item())

    return receipt


def _demo() -> int:
    fix = Path(__file__).resolve().parent.parent / "tests/fixtures/fineenvs"
    tasks, _ = g5.load_records(fix)
    task = next(t for t in tasks if t.get("split") != "heldout")
    answer = task["verifier"]["answer"]

    def reflect(_x: str, _y1: str, stderr: str) -> tuple[str, str]:
        return (f"reflect: {stderr[:32]}", answer)

    V, T = 32, 8
    g = torch.Generator().manual_seed(7)
    rollouts = []
    for i in range(4):
        logits = torch.randn(T, V, generator=g)
        rollouts.append(
            g5.PolicyRollout(
                harness=f"h{i}",
                response="wrong" if i else answer,
                logits=logits,
                labels=torch.randint(0, V, (T,), generator=g),
                train_logits=logits.clone().requires_grad_(True),
                prompt_ids=[1, 2, 3],
                gen_ids=[4, 5, 6],
            ),
        )
    cfg = Gen7Config(g5=g5.RecipeConfig(opd_weight=0.0, invariant_check=False))
    rec = rlvr_erl_step(task, rollouts, cfg, reflect=reflect)
    print(json.dumps({k: v for k, v in rec.items() if k != "loss"}, indent=2))
    return 0 if rec.get("ok") else 1


def main() -> int:
    p = argparse.ArgumentParser(description="Gen-7 gated ERL RLVR smoke")
    p.add_argument("--demo", action="store_true")
    args = p.parse_args()
    if args.demo:
        return _demo()
    p.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())