#!/usr/bin/env python3
"""LoRA policy that runs ``sample_efficiency_ablation.py`` on a real model (CUDA).

Each (seed, budget, arm) cell adds a fresh LoRA to one shared base model and makes
a single pass over the traces with the clipped PPO objective. Clipping matters
here: about half the traces are failures, and plain policy gradient keeps driving
a blamed action's probability down without limit. The reference probabilities are
the untrained base model's, not those of the model that wrote the traces, so this
is an offline update.

The trained model gets one greedy attempt at each of the 62 held-out tasks.
"Solved" means correct output. Speed is not graded: timing on a shared machine
would add noise to the comparison. Generated code runs in this process, as in the
other OptBench evals, so run it only on a machine where that is acceptable.

Finished cells are appended to ``<output>.cells.jsonl``. Running the same command
again skips them, so a lost session costs at most one cell.

Usage:
    python3 scripts/ablation_lora_policy.py --model Qwen/Qwen3-4B \
        --pool all-attempts.jsonl --budgets 100 500 --output report.json
"""

from __future__ import annotations

import argparse
import json
import signal
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from sample_efficiency_ablation import BUDGETS, Step, load_pool, run_ablation  # noqa: E402

Messages = Sequence[Mapping[str, str]]


def graded(check: Callable[[], bool], seconds: int = 60) -> bool:
    """Run a verifier on generated code; a hang or a crash is a failed task."""

    def stop(*_: Any) -> None:
        raise TimeoutError(f"no verdict after {seconds} s")

    signal.signal(signal.SIGALRM, stop)
    signal.alarm(seconds)
    try:
        return bool(check())
    except Exception as exc:  # noqa: BLE001 - whatever the candidate raised
        print(f"grading failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return False
    finally:
        signal.alarm(0)


def solve_heldout(reply: Callable[[Messages, int], str], max_tokens: int) -> dict[str, bool]:
    """One attempt at every held-out task, graded by the benchmarks' own verifiers."""
    import optbench_apple_heldout as apple
    import optbench_v5
    import optbench_v5_eval
    import optbench_v5h

    def ask(prompt: str) -> str:
        return reply([{"role": "user", "content": prompt}], max_tokens)

    def v5h_ok(task: Any, text: str) -> bool:
        source = optbench_v5_eval.extract_candidate_source(text)
        return optbench_v5.verify_v5_pair(source, task)["verdict"] == "pass"

    def apple_ok(task: Any, text: str) -> bool:
        source, twin, _note = apple.parse_apple_reply(text, task.backend)
        return apple.verify_apple_candidate(task, source, twin=twin)["pass"]

    solved = {}
    for task in optbench_v5h.load_tasks_v5h():
        text = ask(optbench_v5.task_prompt_v5(task))
        solved[task.task_id] = graded(lambda: v5h_ok(task, text))
    for task in apple.load_tasks_apple():
        text = ask(apple.task_prompt(task))
        solved[task.task_id] = graded(lambda: apple_ok(task, text))
    return solved


class LoraPolicy:
    def __init__(
        self, base: Any, tokenizer: Any, seed: int, *,
        lr: float = 1e-4, batch: int = 8, clip: float = 0.2, rank: int = 16,
    ) -> None:
        from peft import LoraConfig, get_peft_model

        torch.manual_seed(seed)
        self.model = get_peft_model(base, LoraConfig(
            r=rank, lora_alpha=2 * rank, lora_dropout=0.0, target_modules="all-linear", task_type="CAUSAL_LM"))
        self.tokenizer, self.lr, self.batch, self.clip = tokenizer, lr, batch, clip

    def close(self) -> None:
        """Take the LoRA off again, so the next cell starts from the same base."""
        self.model.unload()

    def _prompt(self, messages: Messages) -> list[int]:
        return list(self.tokenizer.apply_chat_template(
            list(messages), add_generation_prompt=True, return_dict=False, enable_thinking=False))

    def tokens(self, step: Step) -> tuple[list[int], int]:
        """Token ids of prompt + action, and where the action starts."""
        prompt = self._prompt(step.context)
        action = self.tokenizer.encode(step.action, add_special_tokens=False)
        return [*prompt, *action, self.tokenizer.eos_token_id], len(prompt)

    def logp(self, ids: Sequence[int], start: int) -> torch.Tensor:
        """Log-probability of each action token."""
        tokens = torch.tensor([ids], device=self.model.device)
        # Logits for the whole prompt would dominate time and memory, and are never used.
        logits = self.model(input_ids=tokens[:, :-1], logits_to_keep=len(ids) - start).logits[0].float()
        return logits.log_softmax(-1).gather(-1, tokens[0, start:, None])[:, 0]

    def train(self, steps: Sequence[Step], credit: Sequence[float], *, sft: bool = False) -> None:
        """Gen-8.2 uses weighted action NLL, not a clipped policy update."""
        examples: list[Any] = []
        for step, advantage in zip(steps, credit, strict=True):
            if advantage:
                ids, start = self.tokens(step)
                with torch.no_grad():
                    reference = None if sft else self.logp(ids, start)
                    examples.append((ids, start, reference, advantage))
            else:
                examples.append(None)  # keeps the update schedule the same for every arm
        optimizer = torch.optim.AdamW(
            [p for p in self.model.parameters() if p.requires_grad], lr=self.lr, weight_decay=0.0)
        for i in range(0, len(examples), self.batch):
            for ids, start, reference, advantage in filter(None, examples[i: i + self.batch]):
                logp = self.logp(ids, start)
                if reference is None:
                    loss = -advantage * logp.mean()
                else:
                    ratio = (logp - reference).exp()
                    clipped = ratio.clamp(1 - self.clip, 1 + self.clip)
                    loss = -torch.minimum(advantage * ratio, advantage * clipped).mean()
                (loss / self.batch).backward()
            optimizer.step()
            optimizer.zero_grad()

    def sensitivity(self, traces: Sequence[Any]) -> list[float]:
        """Empirical Fisher engagement per trace, on the fresh, untrained LoRA:
        the squared gradient norm of the trace's summed action log-probability
        over the LoRA parameters. One backward per trace, before any training —
        the fisher_catalyzed arm's declared extra cost (reported per cell as
        fisher_backward_used by the runner)."""
        params = [p for p in self.model.parameters() if p.requires_grad]
        out = []
        for trace in traces:
            for p in params:
                p.grad = None
            loss = None
            for step in trace.steps:
                ids, start = self.tokens(step)
                # logp is per action token; the trace's total log-probability
                # is their sum, so steps of different lengths add cleanly
                step_logp = self.logp(ids, start).sum()
                loss = step_logp if loss is None else loss + step_logp
            loss.backward()
            out.append(sum(float(p.grad.pow(2).sum()) for p in params if p.grad is not None))
        for p in params:
            p.grad = None
        return out

    @torch.no_grad()
    def reply(self, messages: Messages, max_tokens: int, *, sample: bool = False) -> str:
        """Sample training proposals only when requested; held-out replies stay greedy."""
        prompt = torch.tensor([self._prompt(messages)], device=self.model.device)
        out = self.model.generate(
            input_ids=prompt, attention_mask=torch.ones_like(prompt), max_new_tokens=max_tokens,
            do_sample=sample, pad_token_id=self.tokenizer.eos_token_id)
        return self.tokenizer.decode(out[0, prompt.shape[1]:].tolist(), skip_special_tokens=True)


def load_model(model: str, device: str) -> tuple[Any, Any]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model)
    base = AutoModelForCausalLM.from_pretrained(model, dtype=torch.bfloat16, device_map=device).eval()
    return base, tokenizer


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="Hugging Face id or local path")
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument("--budgets", type=int, nargs="+", default=BUDGETS)
    parser.add_argument("--seeds", type=int, default=3, help="number of seeds (odd)")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--max-tokens", type=int, default=1024, help="reply limit per held-out task")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    pool = load_pool(args.pool)  # refuse a bad pool before loading a model
    base, tokenizer = load_model(args.model, args.device)

    def evaluate(policy: LoraPolicy) -> dict[str, bool]:
        solved = solve_heldout(policy.reply, args.max_tokens)
        policy.close()
        print(f"cell done: solved {sum(solved.values())} of {len(solved)}", file=sys.stderr, flush=True)
        return solved

    report = run_ablation(
        pool,
        lambda seed: LoraPolicy(base, tokenizer, seed, lr=args.lr),
        evaluate,
        budgets=args.budgets,
        seeds=range(args.seeds),
        policy_name=f"{args.model} lr={args.lr} max_tokens={args.max_tokens}",
        checkpoint=args.output.with_name(args.output.name + ".cells.jsonl"),
    )
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
