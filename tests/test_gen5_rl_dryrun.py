"""Tests for scripts/gen5_rl_dryrun.py: the Gen-5 multi-harness RL smoke.

The dry-run must exercise the full Gen-5 RL record -> reward -> advantage ->
loss pipeline on CPU tensors, from real FineEnvs fixture records, with no GPU
and no model downloads -- the piece every real Gen-5 training run reuses.
"""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
import gen5_rl_dryrun as dr


FIXTURE_ROOT = Path(__file__).parent / "fixtures" / "fineenvs"


# ---------------- record loading ----------------

def test_loads_real_fixture_tasks():
    tasks = dr.load_fixture_tasks(FIXTURE_ROOT)
    assert len(tasks) >= 2
    assert tasks[0]["schema"] == "gen5-task/1"
    assert tasks[0]["verifier"]["kind"] == "harbor"
    assert tasks[0]["prompt"][0]["role"] == "user"
    assert tasks[0]["prompt"][0]["content"]  # instruction.md non-empty


def test_fixture_records_pass_the_loader_schema_gates():
    # load_tasks itself runs check_task; this asserts the dry-run surfaces the
    # same validated records rather than a hand-rolled shape.
    tasks = dr.load_fixture_tasks(FIXTURE_ROOT)
    for rec in tasks:
        dr.check_task_against_loader(rec)


# ---------------- reward / advantage pipeline ----------------

def test_reward_is_exact_short_on_fixture_answer():
    tasks = dr.load_fixture_tasks(FIXTURE_ROOT)
    answer = tasks[0]["verifier"]["answer"]
    reward_fn = dr.reward_fn_for(tasks[0])
    assert reward_fn(answer) == 1.0
    assert reward_fn(answer.lower()) == 1.0          # case-insensitive short
    assert reward_fn("something else entirely") == 0.0


def test_group_pipeline_produces_finite_advantages():
    tasks = dr.load_fixture_tasks(FIXTURE_ROOT)
    rewards = torch.tensor([[1.0, 0.0], [1.0, 1.0], [0.0, 0.0]])
    adv, flat = dr.group_advantages_from(rewards)
    assert adv.shape == rewards.shape
    assert torch.isfinite(adv).all()
    assert flat[2].item() is True or bool(flat[2])   # all-zero group is flat
    assert adv[2].abs().sum() == 0.0                 # no gradient from flat


def test_coMO_shape_survives_team_pipeline():
    # A two-agent team over the same reward matrix keeps CoMO message credit
    # finite and its CISPO loss finite with plausible log-probs.
    rewards = torch.tensor([[1.0, 0.0], [1.0, 1.0]])
    ans, msg = dr.team_message_credit(rewards)
    assert torch.isfinite(ans).all() and torch.isfinite(msg).all()
    # Token-level log-probs, one scalar per token, with the policy side carrying
    # grad exactly as a trainer's forward pass does (logits require grad).
    logits = torch.randn(4, 6, 8, requires_grad=True)
    sample_ids = logits.detach().argmax(-1)
    logprobs = torch.log_softmax(logits, dim=-1).gather(-1, sample_ids.unsqueeze(-1)).squeeze(-1)
    sample = logprobs.detach()
    adv = torch.rand(4, 6)
    loss = dr.cispo_on(logprobs, sample, adv)
    assert torch.isfinite(loss)
    assert loss.requires_grad
    loss.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()


def test_gpu_command_unwrapped_off_spark(monkeypatch, tmp_path):
    # Off a Spark host (no wrapper script anywhere) the command passes through
    # unchanged -- the CPU-fallback scan is the guard that applies everywhere.
    monkeypatch.setattr(dr.shutil, "which", lambda name: None)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    cmd = dr.gpu_launch_command(["llama-server", "-ngl", "999", "-m", "x.gguf"])
    assert cmd == ["llama-server", "-ngl", "999", "-m", "x.gguf"]


def test_gpu_command_wrapped_on_spark(monkeypatch, tmp_path):
    # On a Spark host the sanctioned wrapper fronts every GPU launch.
    wrapper = tmp_path / "spark_eval.sh"
    wrapper.write_text("#!/bin/sh\nexec \"$@\"\n")
    wrapper.chmod(0o755)
    monkeypatch.setattr(dr.shutil, "which", lambda name: str(wrapper) if name == "spark_eval.sh" else None)
    cmd = dr.gpu_launch_command(["llama-server", "-ngl", "999", "-m", "x.gguf"])
    assert cmd[0].endswith("spark_eval.sh")
    assert "llama-server" in cmd
    ngl = [cmd[i + 1] for i, a in enumerate(cmd) if a == "-ngl"]
    assert ngl == ["999"]


# ---------------- guard contract ----------------

def test_gpu_command_refuses_ngl_zero():
    # The runner's GPU path must hard-refuse -ngl 0 before anything launches.
    with pytest.raises(SystemExit):
        dr.assert_no_cpu_fallback(["llama-server", "-ngl", "0", "-m", "x.gguf"])
    with pytest.raises(SystemExit):
        dr.assert_no_cpu_fallback(["llama-bench", "-ngl", "99", "--cpu-moe"])
    # A real GPU launch passes.
    dr.assert_no_cpu_fallback(["llama-server", "-ngl", "999", "-m", "x.gguf"])


