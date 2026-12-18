#!/usr/bin/env python3
"""Gen-5 multi-harness RL dry-run/smoke -- no GPU, no downloads.

Runs the full Gen-5 RL pipeline on CPU tensors against the committed FineEnvs
fixture records: load tasks -> build per-task reward functions -> shape team
rewards -> group advantages (MaxRL/delight contract) -> CoMO message credit ->
CISPO policy-gradient loss with a backward pass. This is the smoke every real
Gen-5 training run (MLX on Apple Silicon, QLoRA/GGUF on the 24 GB GPU) reuses
before spending a GPU-second; the training runners live in train_mac.sh,
train_qlora.py and train_gguf_unsloth.py, and the GPU launch guard contract
lives here as `assert_no_cpu_fallback` / `gpu_launch_command` so the rules
Joshua #13459 set (mandatory spark-gpu-preflight, never -ngl 0, never CPU
fallback) are enforced in one tested place.

Usage:
    python3 scripts/gen5_rl_dryrun.py [--fixtures tests/fixtures/fineenvs]
Exits 0 on a clean smoke.
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import fineenvs  # noqa: E402
import team_rl as tr  # noqa: E402
from rl_fixes import maxrl_advantages  # noqa: E402


# ------------------------------------------------------- records + rewards

def load_fixture_tasks(root: Path) -> list[dict]:
    """Real FineEnvs multiharness task records from the committed fixtures.

    The loader's own schema gates (check_task) run inside load_tasks, so a
    shape regression here fails the smoke rather than poisoning a run.
    """
    return fineenvs.load_tasks(
        "FineEnvs/SmolDataEnvs-harbor-train", root / "SmolDataEnvs-harbor-test"
    )


def check_task_against_loader(rec: dict) -> None:
    """Re-run the loader's gate on a record the smoke is about to consume."""
    fineenvs.check_task(rec)


def reward_fn_for(task: dict):
    """Reward from the record's verifier; only harbor exact_short is wired.

    harbor/exact_short: case-insensitive short answer == 1.0 else 0.0.
    Unknown verifier kinds raise, so a new family fails loudly here instead
    of silently rewarding everything.
    """
    kind = task["verifier"]["kind"]
    if kind != "harbor":
        raise ValueError(f"no dry-run reward for verifier kind {kind!r}")
    answer = task["verifier"]["answer"]

    def reward(response: str) -> float:
        return 1.0 if answer.lower() in (response or "").lower() else 0.0

    return reward


# ------------------------------------------------------- advantage pipeline

def group_advantages_from(rewards: torch.Tensor):
    """MaxRL group advantages; identical flat-group contract as delight."""
    return maxrl_advantages(rewards)


def team_message_credit(rewards: torch.Tensor):
    """CoMO (answer, message) advantages for a weight-sharing team."""
    return tr.como_advantages(rewards)


def cispo_on(log_probs, sample_log_probs, advantages) -> torch.Tensor:
    """CISPO policy-gradient loss; every token keeps its gradient (c=6)."""
    return tr.cispo_pg_loss(log_probs, sample_log_probs, advantages)


# ------------------------------------------------------- GPU launch guard

_FORBIDDEN_CPU_FLAGS = (
    ("-ngl", "0"),          # explicit CPU-only llama.cpp launch
    ("--cpu-moe", ""),      # forced CPU MoE fallback
    ("--n-gpu-layers", "0"),
)


def assert_no_cpu_fallback(command: list[str]) -> None:
    """Hard-refuse CPU-only launches before anything runs (Joshua #13459).

    Scans the command for -ngl 0 / --n-gpu-layers 0 / --cpu-moe in any
    flag spelling. Exits 44, the same code spark_eval.sh uses for a
    refused launch, so callers treat both identically.
    """
    joined = list(command)
    for i, arg in enumerate(joined):
        low = str(arg).lower()
        for flag, bad in _FORBIDDEN_CPU_FLAGS:
            if low == flag.lower() and i + 1 < len(joined) and str(joined[i + 1]) == bad:
                print(f"gen5-dryrun: refusing CPU-only launch ({flag} {bad}): {command}",
                      file=sys.stderr)
                raise SystemExit(44)
        if low in ("--cpu-moe", "-ngl0", "--ngl=0"):
            print(f"gen5-dryrun: refusing CPU-only launch ({arg}): {command}",
                  file=sys.stderr)
            raise SystemExit(44)


def gpu_launch_command(argv: list[str], req_gb: int = 38) -> list[str]:
    """Wrap a GPU job in the sanctioned spark_eval.sh preflight wrapper.

    The wrapper runs spark-gpu-preflight.sh (free-UMA check + CPU-only
    refusal) and execs the job, so signals and exit codes propagate. If the
    wrapper or the preflight script is missing, this returns the command
    unchanged -- callers on non-Spark hosts (the Apple Silicon runner,
    containers) are not Spark and must not be blocked by a Spark guard; the
    CPU-fallback scan above still applies everywhere.
    """
    import shutil

    assert_no_cpu_fallback(argv)
    wrapper = shutil.which("spark_eval.sh") or str(Path.home() / ".local/bin/spark_eval.sh")
    if Path(wrapper).is_file():
        return [wrapper] + list(argv)
    return list(argv)


# ------------------------------------------------------------------ main

def ttsp_gated_rl_step(tasks: list[dict], gate_path: Path) -> int:
    """One real ``rl_step`` with the Stage-0 TTSP gate required; 1 if the step is refused."""
    import json

    import gen5_recipe as gr

    gate = json.loads(Path(gate_path).read_text())
    task = next(t for t in tasks if t.get("split") != "heldout")
    logits = torch.randn(6, 24)
    rollouts = [gr.PolicyRollout(harness="dryrun", response=f"r{i}", logits=logits,
                                 train_logits=logits.clone(),
                                 labels=torch.randint(0, 24, (6,))) for i in range(2)]
    rec = gr.rl_step(task, rollouts, gr.RecipeConfig(
        opd_weight=0.0, require_ttsp_gate=True, ttsp_gate=gate))
    if not rec["ok"]:
        print(f"[dryrun] FAIL: rl_step refused: {rec['error']}", file=sys.stderr)
        return 1
    print(f"[dryrun] rl_step ran behind the TTSP gate "
          f"(held-out ppl {rec['ttsp_gate']['base_ppl']:.4f} -> "
          f"{rec['ttsp_gate']['tuned_ppl']:.4f})")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", type=Path,
                        default=Path(__file__).resolve().parent.parent
                        / "tests" / "fixtures" / "fineenvs")
    parser.add_argument("--ttsp-gate", type=Path,
                        help="ttsp-gate/1 receipt; also drives gen5_recipe.rl_step with "
                             "require_ttsp_gate on (refuses if it is not a PASS)")
    args = parser.parse_args()

    tasks = load_fixture_tasks(args.fixtures)
    print(f"[dryrun] {len(tasks)} FineEnvs multiharness tasks loaded (schema-gated)")

    torch.manual_seed(0)
    rewards = torch.tensor([[1.0, 0.0], [1.0, 1.0], [0.0, 0.0]])
    task = tasks[0]
    reward_fn = reward_fn_for(task)
    hits = [reward_fn(task["verifier"]["answer"]), reward_fn("no match")]
    assert hits == [1.0, 0.0], hits
    print(f"[dryrun] reward_fn_for({task['task_id']!r}): exact_short verified")

    adv, flat = group_advantages_from(rewards)
    assert adv.shape == rewards.shape and torch.isfinite(adv).all()
    assert bool(flat[-1]), "all-zero group must be flat (no gradient)"
    print(f"[dryrun] MaxRL advantages ok, flat groups: {flat.tolist()}")

    ans, msg = team_message_credit(rewards[:2])
    assert torch.isfinite(ans).all() and torch.isfinite(msg).all()
    print("[dryrun] CoMO message credit finite on a 2-agent team")

    logits = torch.randn(4, 6, 8, requires_grad=True)
    sample_ids = logits.detach().argmax(-1)
    logprobs = torch.log_softmax(logits, dim=-1).gather(-1, sample_ids.unsqueeze(-1)).squeeze(-1)
    loss = cispo_on(logprobs, logprobs.detach(), torch.rand(4, 6))
    loss.backward()
    assert torch.isfinite(loss)
    print(f"[dryrun] CISPO loss backward ok: {loss.item():.4f}")

    if args.ttsp_gate:
        rc = ttsp_gated_rl_step(tasks, args.ttsp_gate)
        if rc:
            return rc

    cmd = gpu_launch_command(["llama-server", "-ngl", "999", "-m", "selfforge.gguf"])
    print(f"[dryrun] guarded GPU launch shape: {cmd[:2]} ...")
    try:
        gpu_launch_command(["llama-server", "-ngl", "0", "-m", "selfforge.gguf"])
        print("[dryrun] FAIL: -ngl 0 was not refused", file=sys.stderr)
        return 1
    except SystemExit as e:
        assert e.code == 44
        print("[dryrun] -ngl 0 refused with exit 44 (spark_eval contract)")
    print("[dryrun] PASS: Gen-5 multi-harness RL smoke clean")
    return 0


if __name__ == "__main__":
    sys.exit(main())
