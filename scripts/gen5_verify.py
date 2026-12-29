#!/usr/bin/env python3
"""Gen-5 held-out verification harness.

Scores a candidate on the held-out slice of a Gen-5 dataset
(``gen5-task/1`` records with ``split == "heldout"``) and emits a
``gen5-verify/1`` receipt. Two guarantees, both tested:

  * isolation -- ``audit_isolation`` proves no held-out task id appears in
    any training input the caller names (train tasks, RL prompts,
    trajectories). A single leak aborts the run before a single
    generation is spent;
  * honest grading -- ``grade_task`` uses the task's own verifier.
    harbor ``answer`` tasks grade exact_short for free; verifier kinds
    that need a real grader (lean-comparator, repo2rlenv suites) require
    a ``verify`` callable and are recorded as errors when none is given,
    never silently scored.

Generation is pluggable: ``run_heldout`` takes ``generate(task) -> str``
so tests and offline replays need no endpoint. The CLI wraps
``eval_heldout.chat`` for a live OpenAI-compatible endpoint, or reads a
recorded ``--responses`` JSONL for offline runs.

Usage:
    python3 scripts/gen5_verify.py --tasks heldout_tasks.jsonl \\
        --endpoint http://127.0.0.1:8115/v1 --model selfforge-gen5 \\
        --min-score 0.8 --out verify.json
    python3 scripts/gen5_verify.py --tasks heldout_tasks.jsonl \\
        --responses recorded.jsonl --min-score 0.8
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

SCHEMA = "gen5-verify/1"


def read_tasks(path: Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines()
            if line.strip()]


def heldout_tasks(tasks: list[dict]) -> list[dict]:
    return [t for t in tasks if t.get("split") == "heldout"]


def audit_isolation(train_ids, rl_prompt_ids, traj_task_ids,
                    heldout_ids) -> list[str]:
    """Held-out ids found in any training input -> violation strings."""
    held = set(heldout_ids)
    violations = []
    for name, ids in (("train_tasks", train_ids),
                      ("rl_prompts", rl_prompt_ids),
                      ("trajectories", traj_task_ids)):
        leaked = sorted(set(ids) & held)
        for tid in leaked:
            violations.append(f"{name} contains held-out task {tid!r}")
    return violations


def grade_task(task: dict, response: str, verify=None):
    """reward in [0, 1] for one response, or raise when ungradable.

    harbor ``answer``: exact_short (case-insensitive substring), the same
    contract the RL reward uses. Anything else needs ``verify(task,
    response)``; without it the task is ungradable and run_heldout
    records an error rather than a score.
    """
    v = task["verifier"]
    if v.get("kind") == "harbor" and "answer" in v:
        return 1.0 if v["answer"].lower() in (response or "").lower() else 0.0
    if verify is None:
        raise ValueError(
            f"task {task['task_id']!r} verifier {sorted(v)} needs an "
            "external grader; pass verify=")
    reward = float(verify(task, response))
    # A grader outside [0, 1] is broken, not a pass: inf or 2.0 cleared the
    # reward >= 1.0 bar and counted as a solved task.
    if not math.isfinite(reward) or not 0.0 <= reward <= 1.0:
        raise ValueError(
            f"task {task['task_id']!r}: grader reward must be finite in "
            f"[0, 1], got {reward!r}")
    return reward


def run_heldout(tasks: list[dict], generate, verify=None,
                min_score: float = 0.8, parity_receipt=None) -> dict:
    """Grade every held-out task; return the gen5-verify/1 receipt.

    ``generate(task) -> str`` produces the candidate response.
    ``verify(task, response) -> float|bool`` grades verifier kinds the
    harness cannot score itself. Tasks that error are counted in
    ``n_errors`` and excluded from the score denominator; the verdict is
    PASS only when score >= min_score AND n_errors == 0.

    ``parity_receipt`` (an ``invariant-parity/1`` dict from
    ``invariant_parity``) makes bit-identical prefill/decode logits part of
    the verdict: a missing-schema, non-bitwise or zero-row receipt fails the
    run, and the receipt is embedded as ``prefill_decode_parity``. ``None``
    leaves the verdict as before.
    """
    tasks = heldout_tasks(tasks)
    if not tasks:
        raise ValueError("run_heldout got no split=='heldout' tasks")
    # The pass bar: score >= min_score is vacuous at <= 0 (every run passes)
    # and unreachable above 1 (every run fails). Refuse before spending a
    # single generation.
    if not isinstance(min_score, (int, float)) or isinstance(min_score, bool) \
            or not math.isfinite(min_score) or not 0.0 < min_score <= 1.0:
        raise ValueError(f"min_score must be finite in (0, 1], got {min_score!r}")

    per_task, passed, graded = [], 0, 0
    for t in sorted(tasks, key=lambda x: x["task_id"]):
        tid = t["task_id"]
        try:
            response = generate(t)
        except Exception as e:  # noqa: BLE001 - a failed generation is data
            per_task.append({"task_id": tid, "family": t.get("family"),
                             "error": f"generate: {e}"})
            continue
        try:
            reward = grade_task(t, response, verify)
        except Exception as e:  # noqa: BLE001
            per_task.append({"task_id": tid, "family": t.get("family"),
                             "response": response[:400],
                             "error": f"grade: {e}"})
            continue
        ok = reward >= 1.0
        passed += ok
        graded += 1
        per_task.append({"task_id": tid, "family": t.get("family"),
                         "reward": reward, "pass": ok,
                         "response": response[:400]})

    score = passed / graded if graded else 0.0
    n_errors = sum(1 for r in per_task if "error" in r)
    verdict = bool(graded and score >= min_score and n_errors == 0)
    out = {"schema": SCHEMA,
           "n_tasks": len(tasks), "n_graded": graded, "n_errors": n_errors,
           "passed": passed, "score": score, "min_score": min_score,
           "per_task": per_task}
    if parity_receipt is not None:
        import invariant_parity  # local, same dir

        par_ok, why = invariant_parity.check_parity_receipt(parity_receipt)
        out["prefill_decode_parity"] = {"ok": par_ok, "reason": why,
                                        "receipt": parity_receipt}
        verdict = verdict and par_ok
    out["verdict"] = "PASS" if verdict else "FAIL"
    return out


def _endpoint_generate(endpoint: str, model: str, key: str = ""):
    import eval_heldout  # local, same dir

    def generate(task: dict) -> str:
        prompt = "\n\n".join(m.get("content", "")
                              for m in task.get("prompt", []))
        return eval_heldout.chat(endpoint, model, prompt, max_tokens=1024,
                                 key=key)

    return generate


def _endpoint_verify(judge_ep: str, judge_model: str, key: str = ""):
    import eval_heldout

    def verify(task: dict, response: str):
        prompt = "\n\n".join(m.get("content", "")
                              for m in task.get("prompt", []))
        expect = json.dumps(task.get("verifier", {}), sort_keys=True)
        return eval_heldout.judge(judge_ep, judge_model, prompt, expect,
                                  response, key=key)

    return verify


def _responses_generate(path: Path):
    rows = {}
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        rows[r["task_id"]] = r.get("response", r.get("answer", ""))

    def generate(task: dict) -> str:
        if task["task_id"] not in rows:
            raise KeyError(f"no recorded response for {task['task_id']}")
        return rows[task["task_id"]]

    return generate


def _ids_from(path: Path, key: str) -> list[str]:
    out = []
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        out.append(r.get(key) or r.get("task_id"))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tasks", type=Path, required=True,
                    help="JSONL of gen5-task/1 records (held-out slice used)")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--endpoint", help="OpenAI-compatible base URL")
    src.add_argument("--responses", type=Path,
                     help="recorded {task_id, response|answer} JSONL")
    ap.add_argument("--model", help="model id for --endpoint")
    ap.add_argument("--gen-key", default="")
    ap.add_argument("--judge-endpoint")
    ap.add_argument("--judge-model")
    ap.add_argument("--judge-key", default="")
    ap.add_argument("--min-score", type=float, default=0.8)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--parity-receipt", type=Path,
                    help="invariant-parity/1 JSON (scripts/invariant_parity.py "
                         "or gen5_recipe); the run FAILS unless it is bitwise")
    ap.add_argument("--audit", type=Path, action="append", default=[],
                    help="JSONL of training inputs to isolation-audit "
                         "(repeatable); run aborts on any held-out leak")
    args = ap.parse_args(argv)

    tasks = read_tasks(args.tasks)
    held = heldout_tasks(tasks)
    held_ids = {t["task_id"] for t in held}
    print(f"[verify] {len(held)} held-out tasks "
          f"({len(tasks) - len(held)} non-heldout skipped)")

    for audit_path in args.audit:
        violations = audit_isolation(
            _ids_from(audit_path, "task_id"), [], [], held_ids)
        if violations:
            for v in violations:
                print(f"[verify] ISOLATION VIOLATION: {v}", file=sys.stderr)
            return 44
        print(f"[verify] isolation audit clean: {audit_path}")

    if args.responses:
        generate = _responses_generate(args.responses)
    else:
        if not args.model:
            ap.error("--model is required with --endpoint")
        generate = _endpoint_generate(args.endpoint, args.model, args.gen_key)

    verify = None
    if args.judge_endpoint and args.judge_model:
        verify = _endpoint_verify(args.judge_endpoint, args.judge_model,
                                  args.judge_key or args.gen_key)

    parity = (json.loads(args.parity_receipt.read_text())
              if args.parity_receipt else None)
    receipt = run_heldout(tasks, generate, verify=verify,
                          min_score=args.min_score, parity_receipt=parity)
    text = json.dumps(receipt, indent=2, sort_keys=True)
    if args.out:
        args.out.write_text(text + "\n")
    print(f"[verify] score={receipt['score']:.4f} "
          f"({receipt['passed']}/{receipt['n_graded']}) "
          f"errors={receipt['n_errors']} verdict={receipt['verdict']}")
    return 0 if receipt["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
