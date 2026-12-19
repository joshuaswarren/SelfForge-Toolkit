#!/usr/bin/env python3
"""Gen-7 RLVR: Gated ERL on Gen-5 rl_step (workbook #87, arXiv:2602.13949)."""
from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import fineenvs  # noqa: E402
import gated_erl as erl  # noqa: E402
import gen5_recipe as g5  # noqa: E402
from strong_rsi import scorecard  # noqa: E402

SCHEMA = "gen7-recipe/1"


@dataclass
class Gen7Config:
    g5: g5.RecipeConfig
    distill_weight: float = 1.0
    pass_threshold: float = erl.DEFAULT_PASS_THRESHOLD
    erl_enabled: bool = True
    generation_history: tuple[dict, ...] = ()


def task_prompt_x(task: dict) -> str:
    return task["prompt"][0]["content"] if task.get("prompt") else task["task_id"]


def stderr_for_fail(task: dict, response: str, r1: float) -> str:
    if r1 >= 1.0:
        return ""
    vid = task.get("verifier") or {}
    fb = vid.get("feedback") or vid.get("stderr")
    if fb:
        return str(fb)
    return f"verifier rejected {response[:200]!r}"


ReplayFn = Callable[[list[int], str], tuple[list[int], torch.Tensor]]


def rlvr_erl_step(
    task: dict,
    first_rollouts: list[g5.PolicyRollout],
    config: Gen7Config,
    *,
    reflect: erl.ReflectFn,
    replay: ReplayFn | None = None,
    verify=None,
    teacher: dict | None = None,
) -> dict:
    """Keep PG on sampled responses. Distill repairs from a fresh policy forward.

    replay(prompt_ids, repair) returns the exact repair ids and differentiable
    [prompt_len + repair_len, vocab] logits, with no reflection tokens.
    """
    receipt = g5.rl_step(task, first_rollouts, config.g5, teacher=teacher, verify=verify)
    receipt["schema"] = SCHEMA
    receipt["step_kind"] = "gen7-rlvr-erl"
    receipt["strong_rsi"] = scorecard(config.generation_history)
    experiences = []
    distill_terms = []
    if config.erl_enabled and receipt["ok"]:
        x = task_prompt_x(task)
        reward = g5.reward_fn_for(task, verify=verify)
        for ro, r1 in zip(first_rollouts, receipt["rewards"]):
            exp, _ = erl.run_gated_experience(
                x, ro.response, r1, stderr=stderr_for_fail(task, ro.response, r1),
                reward_y2=reward, reflect=reflect, pass_threshold=config.pass_threshold,
            )
            if exp is None:
                continue
            experiences.append(exp.to_dict())
            if exp.r2 < config.pass_threshold or not config.distill_weight or ro.train_logits is None:
                continue
            if replay is None or not ro.prompt_ids:
                raise ValueError("distilling a verified repair requires replay and prompt_ids")
            ids, logits = replay(ro.prompt_ids, exp.y2)
            if not ids or not logits.requires_grad:
                raise ValueError("replay must return repair tokens and differentiable logits")
            labels = torch.tensor(erl.labels_distill_xy2(ro.prompt_ids, ids), device=logits.device)
            distill_terms.append(erl.distill_internalization_loss(logits, labels))

    receipt["erl"] = {
        "enabled": config.erl_enabled,
        "pass_threshold": config.pass_threshold,
        "r1": receipt["rewards"],
        "reflection_count": len(experiences),
        "n_experiences": len(experiences),
        "experiences": experiences,
    }

    if distill_terms:
        dloss = torch.stack(distill_terms).mean()
        total = receipt["loss"]
        if total is not None:
            total = total + config.distill_weight * dloss
        else:
            total = config.distill_weight * dloss
        receipt["loss"] = total
        receipt["losses"]["distill"] = {
            "n": len(distill_terms),
            "weight": config.distill_weight,
            "loss": float(dloss.detach().item()),
        }
        receipt["losses"]["total"] = float(total.detach().item())

    return receipt


def _demo() -> int:
    fix = Path(__file__).resolve().parent.parent / "tests/fixtures/fineenvs"
    tasks = fineenvs.load_tasks("FineEnvs/SmolDataEnvs-harbor-train", fix / "SmolDataEnvs-harbor-train")
    task = next(t for t in tasks if t.get("split") != "heldout")
    answer = task["verifier"]["answer"]

    def reflect(_x: str, _y1: str, stderr: str) -> tuple[str, str]:
        return (f"reflect: {stderr[:32]}", answer)

    g = torch.Generator().manual_seed(7)
    policy = torch.randn(256, 256, generator=g, requires_grad=True)

    def replay(prompt: list[int], text: str) -> tuple[list[int], torch.Tensor]:
        ids = list(text.encode())
        return ids, policy[prompt + ids]

    prompt = list(task_prompt_x(task).encode())
    rollouts = []
    for response in (answer, "wrong"):
        ids, logits = replay(prompt, response)
        rollouts.append(g5.PolicyRollout(
            response=response, logits=logits.detach(), train_logits=logits,
            labels=torch.tensor([-100] * len(prompt) + ids), prompt_ids=prompt, gen_ids=ids,
        ))
    cfg = Gen7Config(g5=g5.RecipeConfig(opd_weight=0.0))
    rec = rlvr_erl_step(task, rollouts, cfg, reflect=reflect, replay=replay)
    print(json.dumps({k: v for k, v in rec.items() if k != "loss"}, indent=2))
    return 0 if rec.get("ok") else 1


def generation_receipt(history: list[dict]) -> dict:
    """Report completed runs, never a rollout reward or dry-run timing."""
    if not history:
        raise ValueError("at least one completed generation is required")
    card = scorecard(history)
    return {"schema": "gen7-generation/1", "generation": history[-1]["generation"],
            "history": history, "strong_rsi": card, "ok": card["ok"]}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Gen-7 RLVR smoke or Strong-RSI generation report")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--demo", action="store_true")
    mode.add_argument("--generation-history", type=Path, help="JSON array of completed runs, oldest first")
    args = p.parse_args(argv)
    if args.demo:
        return _demo()
    try:
        report = generation_receipt(json.loads(args.generation_history.read_text()))
        print(json.dumps(report, indent=2, allow_nan=False))
    except (OSError, ValueError) as exc:
        p.error(str(exc))
    return 0 if report["ok"] else 44


if __name__ == "__main__":
    raise SystemExit(main())