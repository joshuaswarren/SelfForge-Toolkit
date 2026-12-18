#!/usr/bin/env python3
"""FineEnvs records + a replay pool -> the SelfForge Gen-6 Stage-1 SFT corpus.

Reads what ``scripts/fineenvs.py`` writes (``tasks.jsonl`` and
``trajectories.jsonl``, the multi-harness teacher rollouts) plus a replay
pool — a .jsonl file or a dir of them carrying ``{"messages": [...]}`` rows
(general coding / canary data) — and writes the corpus layout
``gen5_train.sh --corpus`` takes:

    out/train.jsonl, out/mlx/train.jsonl   {"messages": [...], "replay": bool,
                                          "reasoning_effort": str}
    out/mlx/valid.jsonl                    held-out TASKS only — replay rows
                                           are never task-bound
    out/rl_prompts.jsonl                   gen5-task/1 + "rollouts" (unchanged)
    out/report.json                        counts, replay_frac (declared for
                                           the guard), by_effort/by_harness,
                                           the self-gate verdict, sha256s

Two Gen-6 contracts this builder makes structural:

* Replay floor (RCA in docs/gen5-overfit-rca.md): Gen-5 run 5 trained on
  0.0 replay and forgot general coding (canary 13/50, OptBench 0/240).
  Every replay row is tagged ``{"replay": true}`` (the marker
  ``sft_overfit_guard.is_replay`` and ``prepare_corpus.py`` agree on), the
  mix is computed over the WHOLE top-level corpus the guard scans —
  ``train.jsonl`` + ``rl_prompts.jsonl`` — and the build refuses (44)
  when the pool cannot reach the floor. No silent under-floor corpora.
* reasoning_effort tags, the Matilda Quokka 1 convention: every SFT row
  carries ``"reasoning_effort"`` in {xhigh, medium, low} and the level's
  Quokka steering text is merged into the leading system block for
  xhigh/low (medium emits no steering text, exactly like Quokka's
  template). Fresh FineEnvs rows default to ``--effort xhigh`` (long
  agentic trajectories), replay rows to ``--replay-effort medium`` (leave
  the general distribution unsteered); ``--effort-mix`` spreads the fresh
  rows across levels so all three tags are taught.

After writing, the build self-gates with the same
``sft_overfit_guard.check_corpus`` the launch runs (replay floor =
``--replay-frac``, banned-op ceiling = ``--max-banned-frac``, strict) and
refuses with 44 on a fail — the corpus on disk is always a gated corpus.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import gen5_dataset as g5          # torch-free
import sft_overfit_guard as guard  # torch-free

SCHEMA = "gen6-dataset/1"
REFUSE = 44
# The Stage-1 floor (docs/gen6-recipe.md) — mirrors
# gen6_recipe.MIN_REPLAY_FRAC, which this file cannot import (torch-free).
MIN_REPLAY_FRAC = 0.30
EFFORTS = ("xhigh", "medium", "low")
# Matilda Quokka 1 chat_template.jinja, verbatim: xhigh and low emit a
# steering block, medium emits none.
EFFORT_INSTRUCTIONS = {
    "xhigh": ("Reasoning effort is set to xhigh. Please think carefully "
              "through the task, validate key assumptions, consider "
              "plausible alternatives, and prioritize correctness, "
              "consistency, and clarity in the final answer."),
    "low": ("Reasoning effort is set to low. Keep your thinking brief and "
            "focused, moving directly to the conclusion without "
            "unnecessary elaboration."),
}


def parse_effort_mix(spec: str) -> dict:
    """--effort-mix "xhigh=0.6,medium=0.2,low=0.2" -> fractions summing ~1."""
    mix = {}
    for part in spec.split(","):
        k, _, v = part.partition("=")
        k, v = k.strip(), v.strip()
        if k not in EFFORTS or not v:
            raise SystemExit(f"gen6_dataset: bad --effort-mix entry {part!r} "
                             f"(levels: {', '.join(EFFORTS)})")
        try:
            mix[k] = float(v)
        except ValueError:
            raise SystemExit(f"gen6_dataset: bad --effort-mix fraction in {part!r}")
    total = sum(mix.values())
    if total <= 0 or not all(v >= 0 for v in mix.values()):
        raise SystemExit(f"gen6_dataset: --effort-mix fractions must be >= 0 and sum > 0")
    return {k: v / total for k, v in mix.items()}


def assign_efforts(n: int, mix: dict, seed: int) -> list[str]:
    """n effort labels in the mix proportions, seeded-shuffled (deterministic)."""
    labels = []
    for lvl, frac in sorted(mix.items()):
        labels += [lvl] * round(frac * n)
    while len(labels) < n:  # rounding shortfall goes to the dominant level
        labels.append(max(mix, key=mix.get))
    labels = labels[:n]
    random.Random(seed).shuffle(labels)
    return labels


def tag_effort(messages: list[dict], level: str) -> list[dict]:
    """Prepend the level's Quokka steering text to the leading system block —
    merged into an existing system message, the way the template does it."""
    instr = EFFORT_INSTRUCTIONS.get(level)
    tagged = [dict(m) for m in messages]
    if not instr:
        return tagged
    if tagged and tagged[0].get("role") == "system":
        tagged[0] = {**tagged[0],
                     "content": instr + "\n\n" + (tagged[0].get("content") or "")}
    else:
        tagged.insert(0, {"role": "system", "content": instr})
    return tagged


def replay_pool(path: Path, keep_reasoning: bool) -> tuple[list[dict], dict]:
    """Read the replay pool (a .jsonl file or a dir of them), validate rows
    with the same episode standard as fresh data, normalize, dedup. The
    caller tags the kept rows {"replay": true}."""
    files = [path] if path.is_file() else sorted(path.glob("*.jsonl"))
    rows, dropped, seen = [], {"malformed": 0, "duplicate": 0}, set()
    notes = {"tool_call_args_parsed": 0, "tool_call_args_kept_as_string": 0,
             "reasoning_dropped": 0}
    for f in files:
        for line in f.read_text().splitlines():
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except ValueError:
                dropped["malformed"] += 1
                continue
            msgs = r.get("messages")
            if g5.episode_problem(msgs):
                dropped["malformed"] += 1
                continue
            msgs = [g5.normalize_message(m, keep_reasoning, notes) for m in msgs]
            key = hashlib.sha256(
                json.dumps(msgs, sort_keys=True).encode()).hexdigest()
            if key in seen:
                dropped["duplicate"] += 1
                continue
            seen.add(key)
            rows.append({"messages": msgs})
    return rows, {"dropped": dropped, "notes": notes}


def build(fineenvs_dir: Path, out: Path, *, replay: Path | None = None,
          replay_frac: float = MIN_REPLAY_FRAC, effort: str = "xhigh",
          effort_mix: dict | None = None, replay_effort: str = "medium",
          max_banned_frac: float = 0.05, min_reward: float = 1.0,
          valid_frac: float = 0.02, seed: int = 10815,
          base: str = g5.HERETIC_BASE, keep_reasoning: bool = False) -> dict:
    fineenvs_dir, out = Path(fineenvs_dir), Path(out)
    if not 0 <= replay_frac < 1:
        raise SystemExit(f"gen6_dataset: --replay-frac must be in [0,1), got {replay_frac}")
    for lvl in {effort, replay_effort} | set(effort_mix or {}):
        if lvl not in EFFORTS:
            raise SystemExit(f"gen6_dataset: unknown effort {lvl!r} "
                             f"(levels: {', '.join(EFFORTS)})")
    mix = effort_mix or {effort: 1.0}

    tasks = g5.read_jsonl(fineenvs_dir / "tasks.jsonl")
    trajs = g5.read_jsonl(fineenvs_dir / "trajectories.jsonl")
    rows, sft_dropped, sft_notes = g5.sft_rows(tasks, trajs, min_reward,
                                             keep_reasoning)
    train, valid = g5.split_by_task(rows, valid_frac, seed)
    prompts, rl_dropped = g5.rl_prompts(tasks, trajs)

    # Replay rows sized against the WHOLE top-level corpus the guard scans:
    # train.jsonl + rl_prompts.jsonl. R/(F+R+P) >= frac -> R >= frac*(F+P)/(1-frac)
    needed = math.ceil(replay_frac * (len(train) + len(prompts))
                       / (1 - replay_frac)) if replay_frac > 0 else 0
    pool, pool_notes, pool_size = [], None, 0
    if needed:
        if replay is None:
            raise SystemExit(
                f"gen6_dataset: --replay-frac {replay_frac} needs {needed} replay "
                f"rows but no --replay pool was given")
        pool, pool_notes = replay_pool(Path(replay), keep_reasoning)
        pool_size = len(pool)
        if pool_size < needed:
            raise SystemExit(
                f"gen6_dataset: replay pool too small — {pool_size} usable rows "
                f"< {needed} needed for --replay-frac {replay_frac} over "
                f"{len(train)} train rows + {len(prompts)} rl prompts")
        pool = random.Random(seed).sample(pool, needed)

    fresh_labels = assign_efforts(len(train), mix, seed)
    replay_labels = [replay_effort] * len(pool)
    train_rows = ([{"messages": tag_effort(r["messages"], lvl), "replay": False,
                    "reasoning_effort": lvl}
                   for r, lvl in zip(train, fresh_labels)] +
                  [{"messages": tag_effort(r["messages"], lvl), "replay": True,
                    "reasoning_effort": lvl}
                   for r, lvl in zip(pool, replay_labels)])
    random.Random(seed + 1).shuffle(train_rows)  # replay is not a suffix block
    valid_labels = assign_efforts(len(valid), mix, seed + 2)
    valid_rows = [{"messages": tag_effort(r["messages"], lvl),
                   "replay": False, "reasoning_effort": lvl}
                  for r, lvl in zip(valid, valid_labels)]

    g5._write_jsonl(out / "train.jsonl", train_rows)
    g5._write_jsonl(out / "mlx" / "train.jsonl", train_rows)
    g5._write_jsonl(out / "mlx" / "valid.jsonl", valid_rows)
    g5._write_jsonl(out / "rl_prompts.jsonl", prompts)

    # Self-gate: the same check the launch runs — corpus on disk is gated.
    verdict = guard.check_corpus(out, replay_frac, max_banned_frac, strict=True)

    files = {rel: hashlib.sha256((out / rel).read_bytes()).hexdigest()
             for rel in ("train.jsonl", "mlx/train.jsonl", "mlx/valid.jsonl",
                         "rl_prompts.jsonl")}
    all_sft = train_rows + valid_rows
    report = {
        "schema": SCHEMA, "target_base": base, "source": str(fineenvs_dir),
        "replay_source": str(replay) if replay else None,
        "min_reward": min_reward, "valid_frac": valid_frac, "seed": seed,
        "keep_reasoning": keep_reasoning,
        # top-level name sft_overfit_guard.check_corpus reads as `declared`
        "replay_frac": verdict["replay_frac"],
        "replay": {"target_frac": replay_frac, "pool": pool_size,
                   "needed": needed, "kept": len(pool),
                   "pool_dropped": (pool_notes or {}).get("dropped")},
        "reasoning_effort": {
            "effort": effort, "effort_mix": mix, "replay_effort": replay_effort,
            "instructions": EFFORT_INSTRUCTIONS,
            "by_effort": g5._counts(all_sft, "reasoning_effort")},
        "sft": {"kept": len(rows) + len(pool),
                "fresh": len(rows), "replay": len(pool),
                "dropped": sft_dropped, "notes": sft_notes,
                "pool_notes": pool_notes,
                "by_harness": g5._counts(rows, "harness"),
                "by_family": g5._counts(rows, "family")},
        "split": {"train_tasks": len({r["task_id"] for r in train}),
                  "valid_tasks": len({r["task_id"] for r in valid}),
                  "train_rows": len(train), "valid_rows": len(valid),
                  "replay_rows": len(pool)},
        "lengths": g5._lengths(all_sft),
        "rl": {"prompts": len(prompts), "dropped": rl_dropped,
               "zero_variance_groups": sum(
                   p["rollouts"]["zero_variance"] for p in prompts)},
        "guard": verdict,
        "files": files,
        "ok": verdict["ok"],
    }
    (out / "report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n")
    if not verdict["ok"]:
        print("gen6_dataset: self-gate REFUSED the corpus — "
              + "; ".join(
                  x for x, bad in (
                      (f"replay_frac {verdict['replay_frac']:.3f} < floor "
                       f"{replay_frac}", not verdict["replay_ok"]),
                      (f"banned-op rows {verdict['banned_frac']:.3f} > ceiling "
                       f"{max_banned_frac}", not verdict["banned_ok"]),
                  ) if bad), file=sys.stderr)
        raise SystemExit(REFUSE)
    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="FineEnvs records + replay pool -> Gen-6 Stage-1 SFT corpus")
    ap.add_argument("--fineenvs", type=Path, required=True,
                    help="dir written by scripts/fineenvs.py")
    ap.add_argument("--replay", type=Path,
                    help=".jsonl file or dir of {'messages': [...]} replay rows "
                         "(general coding / canary pool)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--replay-frac", type=float, default=MIN_REPLAY_FRAC,
                    help="target replay share of the corpus (default 0.30, the "
                         "Gen-6 floor; the launch gate enforces the same)")
    ap.add_argument("--effort", default="xhigh", choices=EFFORTS,
                    help="reasoning_effort for fresh FineEnvs rows")
    ap.add_argument("--effort-mix",
                    help="'xhigh=0.6,medium=0.2,low=0.2' spread for fresh rows "
                         "(overrides --effort so every level is taught)")
    ap.add_argument("--replay-effort", default="medium", choices=EFFORTS,
                    help="reasoning_effort for replay rows")
    ap.add_argument("--max-banned-frac", type=float, default=0.05,
                    help="banned-op share the self-gate tolerates")
    ap.add_argument("--min-reward", type=float, default=1.0)
    ap.add_argument("--valid-frac", type=float, default=0.02)
    ap.add_argument("--seed", type=int, default=10815)
    ap.add_argument("--base", default=g5.HERETIC_BASE)
    ap.add_argument("--keep-reasoning", action="store_true",
                    help="keep teacher reasoning_content (dropped by default: "
                         "a template choice — pass when the target template "
                         "renders it)")
    a = ap.parse_args(argv)
    mix = parse_effort_mix(a.effort_mix) if a.effort_mix else None
    print(json.dumps(build(a.fineenvs, a.out, replay=a.replay,
                           replay_frac=a.replay_frac, effort=a.effort,
                           effort_mix=mix, replay_effort=a.replay_effort,
                           max_banned_frac=a.max_banned_frac,
                           min_reward=a.min_reward, valid_frac=a.valid_frac,
                           seed=a.seed, base=a.base,
                           keep_reasoning=a.keep_reasoning),
                     indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
