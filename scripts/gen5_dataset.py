#!/usr/bin/env python3
"""FineEnvs records -> the SelfForge Gen-5 training dataset.

Reads what ``scripts/fineenvs.py`` writes (``tasks.jsonl`` and ``trajectories.jsonl``) and writes the
``prepare_corpus.py`` layout that ``gen5_train.sh --corpus`` takes, plus the RL prompt set:

    out/train.jsonl, out/mlx/train.jsonl   {"messages": [...]}   SFT warm start (QLoRA / GGUF / MLX)
    out/mlx/valid.jsonl                    {"messages": [...]}   held-out tasks for the SFT loss
    out/rl_prompts.jsonl                   gen5-task/1 + "rollouts"   GRPO / Delightful-PG prompts
    out/report.json                        counts, drops, lengths, sha256 of every file

Target base: the abliterated Heretic Qwen3.5 hybrid (``HERETIC_BASE``). Rows are plain chat messages, so
the base's own chat template renders them in the trainer; nothing here is template-specific.

What each Gen-5 ingredient does at the data layer, and what it does not:

* FineEnvs multi-harness: the teacher rollouts (codex, claude-code, opencode, mini-swe-agent) become SFT
  episodes. Four harnesses of one task share a split (see below). Held-out tasks never reach any output.
* Delightful Policy Gradient (``scripts/delight.py``): needs the policy's token log-probs, so the gate runs in
  the trainer. The data layer supplies what it needs: per-task rollout counts and a zero-variance flag (a
  group with no reward spread carries advantage 0, so the published success-only rollouts are demos for
  SFT, and fresh groups have to be sampled for RL).
* Invariant-kernel (``scripts/invariant_kernel.py``): a property of the rollout engine and trainer sharing
  kernels. Data cannot carry it, and the report says so rather than implying otherwise.

Split: by task, not by row. A task's rollouts from four harnesses are near-copies of each other, so a random
row split would put one in train and its twin in valid and make the validation loss meaningless.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from delight import DelightConfig  # torch-free at import

SCHEMA = "gen5-dataset/1"
HERETIC_BASE = "xtools-at/DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic"
ROLES = {"system", "user", "assistant", "tool"}
# What a chat template reads. The harnesses add null OpenAI fields (refusal, audio, annotations, function_call)
# and vendor ones (provider_specific_fields); reasoning_content is the teacher's chain of thought, off by default.
MESSAGE_KEYS = {"role", "content", "tool_calls", "tool_call_id", "name"}
LENGTH_BUCKETS = (4096, 8192, 16384)  # chars, roughly 1k / 2k / 4k tokens
ZERO_VARIANCE_EPS = 1e-6  # same threshold as delight.group_advantages


def zero_variance(rewards) -> bool:
    """True when a rollout group has no reward spread (std <= eps): advantage 0, no gradient. Mirrors
    ``delight.group_advantages`` (a test pins the two together) so this stays torch-free."""
    n = len(rewards)
    mean = sum(rewards) / n
    std = math.sqrt(sum((r - mean) ** 2 for r in rewards) / n)
    return std <= ZERO_VARIANCE_EPS


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def episode_problem(messages) -> str | None:
    """Why an episode cannot train, or None. SFT needs a prompt and a final non-empty assistant answer."""
    if not isinstance(messages, list) or len(messages) < 2:
        return "fewer than two messages"
    for m in messages:
        if not isinstance(m, dict) or m.get("role") not in ROLES:
            return "unknown role"
        content = m.get("content")
        calls = m.get("tool_calls")
        # An assistant turn that only calls tools has content null; every real harness emits these.
        tool_turn = m["role"] == "assistant" and content is None and isinstance(calls, list) and bool(calls)
        if not isinstance(content, str) and not tool_turn:
            return "non-string content"
    if messages[-1]["role"] != "assistant" or not (messages[-1].get("content") or "").strip():
        return "does not end with a non-empty assistant turn"
    if not any(m["role"] == "user" for m in messages):
        return "no user message"
    return None


def normalize_message(m: dict, keep_reasoning: bool, notes: dict) -> dict:
    """The message a chat template should see: null and vendor fields removed, a tool-call turn's null content
    made "" (a null renders as the text "None"), and tool-call arguments as a mapping, not a JSON string, which
    templates would encode a second time."""
    if "reasoning_content" in m and m["reasoning_content"] is not None and not keep_reasoning:
        notes["reasoning_dropped"] += 1
    keep = MESSAGE_KEYS | ({"reasoning_content"} if keep_reasoning else set())
    out = {k: v for k, v in m.items() if k in keep and v is not None}
    out.setdefault("content", "")
    if "tool_calls" in out:
        calls = json.loads(json.dumps(out["tool_calls"]))
        for call in calls:
            fn = call.get("function", {})
            args = fn.get("arguments")
            if isinstance(args, str):
                try:
                    parsed = json.loads(args)
                except ValueError:
                    parsed = None
                if isinstance(parsed, dict):
                    fn["arguments"] = parsed
                    notes["tool_call_args_parsed"] += 1
                else:
                    notes["tool_call_args_kept_as_string"] += 1
        out["tool_calls"] = calls
    return out


def sft_rows(tasks: list[dict], trajs: list[dict], min_reward: float,
             keep_reasoning: bool = False) -> tuple[list[dict], dict, dict]:
    """One SFT row per distinct good episode of a train-split task, in a fixed order."""
    split = {t["task_id"]: t["split"] for t in tasks}
    dropped = {"heldout": 0, "unknown_task": 0, "below_min_reward": 0, "malformed": 0, "duplicate": 0}
    notes = {"tool_call_args_parsed": 0, "tool_call_args_kept_as_string": 0, "reasoning_dropped": 0}
    rows, seen = [], set()
    for t in sorted(trajs, key=lambda t: (t["task_id"], t["harness"], t["source"].get("rollout_id", ""))):
        task_split = split.get(t["task_id"])
        if task_split is None:
            dropped["unknown_task"] += 1  # cannot prove it is not held out
        elif task_split == "heldout":
            dropped["heldout"] += 1
        elif t["reward"] < min_reward:
            dropped["below_min_reward"] += 1
        elif episode_problem(t["messages"]):
            dropped["malformed"] += 1
        else:
            messages = [normalize_message(m, keep_reasoning, notes) for m in t["messages"]]
            key = hashlib.sha256(json.dumps(messages, sort_keys=True).encode()).hexdigest()
            if key in seen:
                dropped["duplicate"] += 1
                continue
            seen.add(key)
            rows.append({"task_id": t["task_id"], "family": t["family"], "harness": t["harness"],
                         "messages": messages})
    return rows, dropped, notes


def split_by_task(rows: list[dict], valid_frac: float, seed: int) -> tuple[list[dict], list[dict]]:
    task_ids = sorted({r["task_id"] for r in rows})
    if len(task_ids) < 2:
        raise SystemExit(f"gen5_dataset: need at least 2 tasks for a task-grouped split, got {len(task_ids)}")
    random.Random(seed).shuffle(task_ids)
    n_valid = min(len(task_ids) - 1, max(1, round(valid_frac * len(task_ids))))
    valid_ids = set(task_ids[:n_valid])
    return ([r for r in rows if r["task_id"] not in valid_ids],
            [r for r in rows if r["task_id"] in valid_ids])


def rl_prompts(tasks: list[dict], trajs: list[dict]) -> tuple[list[dict], dict]:
    """Train-split tasks the source does not mark invalid, each with its published-rollout summary."""
    rewards: dict[str, list[float]] = {}
    for t in trajs:
        rewards.setdefault(t["task_id"], []).append(t["reward"])
    dropped = {"heldout": 0, "invalid": 0}
    out = []
    for t in sorted(tasks, key=lambda t: t["task_id"]):
        if t["split"] == "heldout":
            dropped["heldout"] += 1
        elif t["validated"] is False:
            dropped["invalid"] += 1
        else:
            rs = rewards.get(t["task_id"], [])
            out.append({**t, "rollouts": {"n": len(rs), "zero_variance": bool(rs) and zero_variance(rs)}})
    return out, dropped


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))


def _lengths(rows: list[dict]) -> dict:
    sizes = sorted(sum(len(m["content"]) + (len(json.dumps(m["tool_calls"])) if "tool_calls" in m else 0)
                       for m in r["messages"]) for r in rows)
    def pick(q):
        return sizes[min(len(sizes) - 1, int(q * len(sizes)))]
    return {"chars": {"p50": pick(0.5), "p90": pick(0.9), "max": sizes[-1]},
            "rows_within_chars": {str(b): sum(s <= b for s in sizes) for b in LENGTH_BUCKETS}}


def _counts(rows: list[dict], key: str) -> dict:
    out: dict = {}
    for r in rows:
        out[r[key]] = out.get(r[key], 0) + 1
    return dict(sorted(out.items()))


def build(fineenvs_dir: Path, out: Path, *, min_reward: float = 1.0, valid_frac: float = 0.02,
          seed: int = 10815, base: str = HERETIC_BASE, keep_reasoning: bool = False) -> dict:
    fineenvs_dir, out = Path(fineenvs_dir), Path(out)
    tasks = read_jsonl(fineenvs_dir / "tasks.jsonl")
    trajs = read_jsonl(fineenvs_dir / "trajectories.jsonl")
    rows, sft_dropped, sft_notes = sft_rows(tasks, trajs, min_reward, keep_reasoning)
    train, valid = split_by_task(rows, valid_frac, seed)
    prompts, rl_dropped = rl_prompts(tasks, trajs)

    def plain(rs):
        return [{"messages": r["messages"]} for r in rs]
    _write_jsonl(out / "train.jsonl", plain(train))
    _write_jsonl(out / "mlx" / "train.jsonl", plain(train))
    _write_jsonl(out / "mlx" / "valid.jsonl", plain(valid))
    _write_jsonl(out / "rl_prompts.jsonl", prompts)
    files = {rel: hashlib.sha256((out / rel).read_bytes()).hexdigest()
             for rel in ("train.jsonl", "mlx/train.jsonl", "mlx/valid.jsonl", "rl_prompts.jsonl")}
    report = {
        "schema": SCHEMA, "target_base": base, "source": str(fineenvs_dir),
        "min_reward": min_reward, "valid_frac": valid_frac, "seed": seed,
        "keep_reasoning": keep_reasoning,
        "sft": {"kept": len(rows), "dropped": sft_dropped, "notes": sft_notes,
                "by_harness": _counts(rows, "harness"), "by_family": _counts(rows, "family")},
        "split": {"train_tasks": len({r["task_id"] for r in train}), "valid_tasks": len({r["task_id"] for r in valid}),
                  "train_rows": len(train), "valid_rows": len(valid)},
        "lengths": _lengths(rows),
        "rl": {"prompts": len(prompts), "dropped": rl_dropped,
               "zero_variance_groups": sum(p["rollouts"]["zero_variance"] for p in prompts),
               "delight": asdict(DelightConfig()),
               "invariant_kernel": {
                   "dataset_effect": "none",
                   "trainer_side": "RL needs rollout and trainer log-probs from shared kernels: "
                                   "scripts/invariant_kernel.py (CUDA plugin audit in PLUGIN_AUDIT)"}},
        "files": files,
    }
    (out / "report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="FineEnvs records -> Gen-5 training dataset")
    ap.add_argument("--fineenvs", type=Path, required=True, help="dir written by scripts/fineenvs.py")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--min-reward", type=float, default=1.0, help="drop rollouts below this (default: success only)")
    ap.add_argument("--valid-frac", type=float, default=0.02, help="fraction of TASKS held for validation")
    ap.add_argument("--seed", type=int, default=10815)
    ap.add_argument("--base", default=HERETIC_BASE, help="recorded in the report; rows are template-agnostic")
    ap.add_argument("--keep-reasoning", action="store_true",
                    help="keep the teacher's reasoning_content (dropped by default: longer rows, and a template choice)")
    a = ap.parse_args(argv)
    print(json.dumps(build(a.fineenvs, a.out, min_reward=a.min_reward, valid_frac=a.valid_frac,
                           seed=a.seed, base=a.base, keep_reasoning=a.keep_reasoning), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
