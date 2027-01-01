#!/usr/bin/env python3
"""Frozen-suite Lean math evaluation harness (``selfforge-math-eval/1``).

Evaluates a frozen task suite (``selfforge-math-suite/1`` manifest) against
``lean_proof_gate.grade``, sampling ``n`` rollouts per task and reporting the
unbiased pass@k estimator with an honest three-way verdict.

Guarantees, all tested:

  * frozen integrity -- ``check_suite`` refuses (collecting *every*
    refusal, not just the first) on a wrong/missing schema, an empty task
    list, duplicate task ids, unknown splits, missing/blank instructions,
    missing challenge files, challenge sha256 mismatches, a challenge
    digest or task id shared between train and heldout (leak), and a
    ``heldout`` run with zero heldout tasks -- all before a single
    generation is spent;
  * isolation -- ``audit_train_inputs`` reuses
    ``gen5_verify.audit_isolation``: any heldout task id appearing in the
    train tasks, RL prompts or trajectories named on the CLI aborts with
    exit 44 before generation;
  * honest classification -- every rollout is classified exactly once:
    ``verified`` (reward 1.0), ``failed`` (reward 0.0, including
    ``no-submission`` refusals and unparseable answers, which keep their
    own ``verdict`` value in the report), or ``unknown`` (the grader
    raised, e.g. ``LeanUnavailable``, the receipt is ``inconclusive``, or
    generation itself failed -- recorded with its error text, never a
    silent zero);
  * two-sided pass@k -- ``pass_at_k_lower`` counts unknowns as failures
    (the conservative bound), ``pass_at_k_upper`` counts them as
    verified;
  * honest verdict -- ``PASS`` needs zero unknowns *and*
    ``mean_lower >= min_score``; ``FAIL`` when even the upper bound
    misses ``min_score``; otherwise ``INCONCLUSIVE``. Receipts are
    deterministic: sorted keys, ``allow_nan=False``, no timestamps, no
    absolute temp paths;
  * formal tasks -- a task with ``"verification": "formal_lan"`` needs a
    valid Lean 4 kernel receipt from at least one rollout, whatever
    ``min_score`` says. Without one the verdict is never ``PASS``. The
    receipt is embedded in the report. ``formal_lean`` is accepted as the
    same mark; any other value is refused.

Exit codes follow the repo convention: 0 pass, 44 refuse/fail,
3 inconclusive, 2 bad usage.

Usage:
    python3 scripts/math_eval.py --suite suite.json --split heldout \\
        --responses recorded.jsonl --k 2 --min-score 0.5 --out eval.json
    python3 scripts/math_eval.py --suite suite.json --split heldout \\
        --endpoint http://127.0.0.1:8000/v1 --model qwen-math \\
        --samples 4 --temperature 0.7 --workspace /opt/lean-ws \\
        --k 2 --min-score 0.5 --train-tasks train.jsonl --out eval.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

SCHEMA = "selfforge-math-eval/1"
SUITE_SCHEMA = "selfforge-math-suite/1"
REFUSE = 44
INCONCLUSIVE = 3

SPLITS = ("train", "heldout")

# ``formal_lan`` is the mark's name in goal G45; the other spelling must not
# be a way to skip the gate.
FORMAL_MARKS = ("formal_lan", "formal_lean")

DEFAULT_MAX_TOKENS = 8192

NOT_ESTABLISHED = (
    "this report does not establish open-ended frontier autoresearch "
    "capability of any model",
    "this report does not establish prize-winning capability in any "
    "competition or benchmark",
    "this report does not establish anything about the refusal behaviour "
    "of third-party models",
)


# ----------------------------------------------------------- suite manifest --

def load_suite(path) -> dict:
    """Parse a ``selfforge-math-suite/1`` manifest from ``path``.

    Paths inside the manifest resolve relative to the manifest's own
    directory; ``check_suite`` enforces that resolution against ``root``.
    """
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _refuse_rel_field(where: str, field: str, value) -> list[str]:
    if not isinstance(value, str) or not value.strip():
        return [f"{where}: {field} is missing or blank"]
    p = Path(value)
    if p.is_absolute() or ".." in p.parts:
        return [f"{where}: {field} must be a relative path inside the "
                f"suite directory, got {value!r}"]
    return []


def resolve_in_root(root, rel: str) -> Path:
    """``root / rel``, refusing anything that resolves outside ``root``.

    Lexical checks are not enough: a symlink inside the suite directory can
    point anywhere, and a frozen suite whose challenge lives outside its own
    tree is not frozen.
    """
    root = Path(root)
    path = root / rel
    base = root.resolve()
    resolved = path.resolve()
    if resolved != base and base not in resolved.parents:
        raise ValueError(f"{rel} resolves outside the suite directory "
                         f"({resolved})")
    return path


def check_suite(suite, root, split=None) -> list[str]:
    """Every refusal for ``suite`` against files under ``root``; [] is ok.

    Validates the whole frozen manifest (both splits) regardless of
    ``split``; ``split`` only adds the requirement that the selected
    slice is non-empty (always for ``heldout`` -- a heldout gate with no
    heldout tasks proves nothing).
    """
    root = Path(root)
    if not isinstance(suite, dict):
        return ["suite manifest is not a JSON object"]
    refusals: list[str] = []
    if suite.get("schema") != SUITE_SCHEMA:
        refusals.append(f"schema must be {SUITE_SCHEMA!r}, "
                        f"got {suite.get('schema')!r}")
    name = suite.get("suite")
    if not isinstance(name, str) or not name.strip():
        refusals.append("suite name is missing or blank")
    tasks = suite.get("tasks")
    if not isinstance(tasks, list) or not tasks:
        refusals.append(f"tasks must be a non-empty list, got {tasks!r}")
        return refusals  # nothing else is checkable without a task list

    seen_ids: dict[str, int] = {}
    ids_by_split: dict[str, set] = {"train": set(), "heldout": set()}
    digests_by_split: dict[str, set] = {"train": set(), "heldout": set()}
    n_split = {"train": 0, "heldout": 0}

    for i, t in enumerate(tasks):
        where = f"tasks[{i}]"
        if not isinstance(t, dict):
            refusals.append(f"{where}: task is not a JSON object")
            continue
        tid = t.get("task_id")
        if not isinstance(tid, str) or not tid.strip():
            refusals.append(f"{where}: task_id is missing or blank")
            tid = None
        sp = t.get("split")
        if sp not in SPLITS:
            refusals.append(f"{where}: unknown split {sp!r} "
                            f"(expected 'train' or 'heldout')")
            sp = None
        if tid is not None:
            if tid in seen_ids:
                refusals.append(f"{where}: duplicate task_id {tid!r} "
                                f"(first seen at tasks[{seen_ids[tid]}])")
            else:
                seen_ids[tid] = i

        if "verification" in t and t["verification"] not in FORMAL_MARKS:
            refusals.append(f"{where}: unknown verification "
                            f"{t['verification']!r} (expected "
                            f"{FORMAL_MARKS[0]!r})")
        for msg in _refuse_rel_field(where, "instruction", t.get("instruction")):
            refusals.append(msg)
        instruction = t.get("instruction")
        if isinstance(instruction, str) and instruction.strip():
            try:
                ipath = resolve_in_root(root, instruction)
            except (ValueError, OSError) as e:
                refusals.append(f"{where}: instruction {e}")
            else:
                if not ipath.is_file():
                    refusals.append(f"{where}: instruction file not found: "
                                    f"{instruction}")
                else:
                    try:
                        itext = ipath.read_text(encoding="utf-8")
                    except OSError as e:
                        refusals.append(f"{where}: instruction unreadable: {e}")
                    else:
                        if not itext.strip():
                            refusals.append(f"{where}: instruction file is "
                                            f"blank: {instruction}")

        for msg in _refuse_rel_field(where, "challenge", t.get("challenge")):
            refusals.append(msg)
        challenge = t.get("challenge")
        digest = t.get("challenge_sha256")
        if isinstance(challenge, str) and challenge.strip():
            try:
                cpath = resolve_in_root(root, challenge)
            except (ValueError, OSError) as e:
                refusals.append(f"{where}: challenge {e}")
            else:
                if not cpath.is_file():
                    refusals.append(f"{where}: challenge file not found: "
                                    f"{challenge}")
                else:
                    try:
                        actual = hashlib.sha256(cpath.read_bytes()).hexdigest()
                    except OSError as e:
                        refusals.append(f"{where}: challenge unreadable: {e}")
                    else:
                        if (not isinstance(digest, str)
                                or not re.fullmatch(r"[0-9a-f]{64}", digest)):
                            refusals.append(
                                f"{where}: challenge_sha256 must be 64 "
                                f"lowercase hex chars, got {digest!r}")
                        elif digest != actual:
                            refusals.append(
                                f"{where}: challenge sha256 mismatch for "
                                f"{challenge}: manifest {digest} != actual "
                                f"{actual}")

        if sp is not None:
            n_split[sp] += 1
            if tid is not None:
                ids_by_split[sp].add(tid)
            if isinstance(digest, str) and digest:
                digests_by_split[sp].add(digest)

    # Frozen-split leak checks: the same identity or the same challenge
    # content on both sides of the train/heldout wall.
    for tid in sorted(ids_by_split["train"] & ids_by_split["heldout"]):
        refusals.append(f"task_id {tid!r} appears in both train and heldout "
                        f"(leak)")
    for d in sorted(digests_by_split["train"] & digests_by_split["heldout"]):
        refusals.append(f"challenge digest {d} appears in both train and "
                        f"heldout (leak)")
    if split == "heldout" and n_split["heldout"] == 0:
        refusals.append("split='heldout' but the suite has zero heldout "
                        "tasks")
    if split == "train" and n_split["train"] == 0:
        refusals.append("split='train' but the suite has zero train tasks")
    return refusals


def audit_train_inputs(suite, train_task_ids=(), rl_prompt_ids=(),
                       traj_task_ids=()) -> list[str]:
    """Heldout ids of ``suite`` found in any named training input.

    Delegates to ``gen5_verify.audit_isolation`` so the suite harness and
    the gen5 harness share one isolation definition.
    """
    import gen5_verify  # sibling in scripts/, same-dir import like gen5 does

    held = [t.get("task_id") for t in suite.get("tasks") or []
            if isinstance(t, dict) and t.get("split") == "heldout"
            and isinstance(t.get("task_id"), str)]
    return gen5_verify.audit_isolation(list(train_task_ids),
                                       list(rl_prompt_ids),
                                       list(traj_task_ids), held)


def load_tasks(suite, root, split=None) -> list[dict]:
    """Read challenge + instruction text for the selected split.

    Returns the task dicts ``evaluate`` consumes: ``task_id``,
    ``challenge_text``, ``instruction_text``, ``challenge_sha256``. Call
    only after ``check_suite`` is clean.
    """
    root = Path(root)
    tasks = []
    for t in suite.get("tasks") or []:
        if split is not None and t.get("split") != split:
            continue
        challenge = resolve_in_root(root, t["challenge"]).read_text(
            encoding="utf-8")
        instruction = resolve_in_root(root, t["instruction"]).read_text(
            encoding="utf-8")
        digest = t.get("challenge_sha256")
        if not digest:
            digest = hashlib.sha256(challenge.encode("utf-8")).hexdigest()
        tasks.append({"task_id": t["task_id"], "split": t.get("split"),
                      "challenge_sha256": digest,
                      "challenge_text": challenge,
                      "instruction_text": instruction,
                      "formal": t.get("verification") in FORMAL_MARKS})
    return tasks


# ------------------------------------------------------------------ pass@k --

def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k: ``1 - C(n-c, k)/C(n, k)`` via exact ``math.comb``.

    Raises ``ValueError`` (whose message is the refusal string) when
    ``k > n`` -- pass@k is undefined for more draws than rollouts.
    """
    if n < 1:
        raise ValueError(f"pass@k needs n >= 1, got n={n}")
    if not 0 <= c <= n:
        raise ValueError(f"pass@k needs 0 <= c <= n, got c={c}, n={n}")
    if k < 1:
        raise ValueError(f"pass@k needs k >= 1, got k={k}")
    if k > n:
        raise ValueError(f"pass@{k} is undefined for n={n} rollouts: k must "
                         f"be <= n")
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def sample_seed(task_id, sample_index) -> int:
    """Deterministic request seed: SHA-256 over the canonical tuple."""
    payload = "\x00".join((SCHEMA, str(task_id), str(int(sample_index))))
    return int.from_bytes(
        hashlib.sha256(payload.encode("utf-8")).digest()[:8], "big")


# ------------------------------------------------------------- evaluation --

def _run_rollout(task, sample_index, generate, grade_fn) -> dict:
    """One rollout, classified exactly once: verified/failed/unknown."""
    tid = task["task_id"]
    row = {"sample_index": sample_index, "seed": sample_seed(tid, sample_index),
           "class": "unknown", "verdict": "generation-error", "reward": None,
           "reasons": []}
    try:
        response = generate(task, sample_index)
    except Exception as e:  # noqa: BLE001 - a failed generation is data
        row["error"] = f"{type(e).__name__}: {e}"
        return row
    if not isinstance(response, str):
        # A generator that hands back a non-string is a broken endpoint, not
        # a wrong answer: unknown, never a zero.
        row["error"] = (f"generator returned {type(response).__name__}, "
                        f"not str")
        return row
    row["response_sha256"] = hashlib.sha256(
        response.encode("utf-8")).hexdigest()
    try:
        receipt = grade_fn(task.get("challenge_text", ""), response)
    except Exception as e:  # noqa: BLE001 - incl. lean_proof_gate.LeanUnavailable
        row["verdict"] = "grade-error"
        row["error"] = f"{type(e).__name__}: {e}"
        return row
    if not isinstance(receipt, dict):
        row["verdict"] = "grade-error"
        row["error"] = f"grade receipt is {type(receipt).__name__}, not a dict"
        return row
    reasons = receipt.get("reasons")
    row["reasons"] = ([str(r) for r in reasons]
                      if isinstance(reasons, list) else [])
    if receipt.get("inconclusive"):
        row["verdict"] = receipt.get("verdict") or "inconclusive"
        return row
    reward = receipt.get("reward")
    if reward == 1.0 and task.get("formal"):
        import lean_proof_gate  # sibling in scripts/, same-dir import

        problems = lean_proof_gate.kernel_receipt_problems(
            receipt, task.get("challenge_sha256"))
        if problems:
            row["verdict"] = "invalid-kernel-receipt"
            row["error"] = "; ".join(problems)
            return row
        row["kernel_receipt"] = receipt
    if reward == 1.0:
        row["class"] = "verified"
    elif reward == 0.0:
        row["class"] = "failed"
    else:
        # A receipt without a clean 0.0/1.0 reward is a broken grader:
        # ungradable, never silently scored.
        row["verdict"] = receipt.get("verdict") or "inconclusive"
        row["error"] = (f"grade receipt reward is {reward!r}, "
                        f"not 0.0 or 1.0")
        return row
    row["verdict"] = receipt.get("verdict")
    row["reward"] = float(reward)
    return row


def evaluate(suite_tasks, generate, grade_fn, *, samples, k, split,
             model=None, temperature=None) -> dict:
    """Sample ``samples`` rollouts per task and build the eval report.

    ``generate(task, sample_index) -> str`` produces a rollout;
    ``grade_fn(challenge_text, response) -> dict`` returns a
    ``lean_proof_gate.grade`` receipt.
    """
    if not suite_tasks:
        raise ValueError("no suite tasks to evaluate")
    if samples < 1:
        raise ValueError(f"samples must be >= 1, got {samples}")
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    if k > samples:
        raise ValueError(f"pass@{k} is undefined for samples={samples}: "
                         f"k must be <= samples")
    rows = []
    totals = {"verified": 0, "failed": 0, "unknown": 0}
    for task in suite_tasks:
        per = {"verified": 0, "failed": 0, "unknown": 0}
        sample_rows = []
        for i in range(samples):
            r = _run_rollout(task, i, generate, grade_fn)
            per[r["class"]] += 1
            sample_rows.append(r)
        for key in totals:
            totals[key] += per[key]
        challenge_text = task.get("challenge_text", "")
        digest = (task.get("challenge_sha256")
                  or hashlib.sha256(challenge_text.encode("utf-8")).hexdigest())
        formal = ({"formal_lan": True,
                   "has_kernel_receipt": any("kernel_receipt" in r
                                             for r in sample_rows)}
                  if task.get("formal") else {})
        rows.append({
            **formal,
            "task_id": task["task_id"], "challenge_sha256": digest,
            "n_samples": samples, "n_verified": per["verified"],
            "n_failed": per["failed"], "n_unknown": per["unknown"],
            "pass_at_k_lower": pass_at_k(samples, per["verified"], k),
            "pass_at_k_upper": pass_at_k(
                samples, per["verified"] + per["unknown"], k),
            "samples": sample_rows})
    n_rollouts = samples * len(suite_tasks)
    return {
        "split": split, "samples": samples, "k": k, "model": model,
        "temperature": temperature, "n_tasks": len(suite_tasks),
        "n_rollouts": n_rollouts,
        "n_verified": totals["verified"], "n_failed": totals["failed"],
        "n_unknown": totals["unknown"],
        "unknown_rate": totals["unknown"] / n_rollouts,
        "mean_pass_at_k_lower": sum(r["pass_at_k_lower"]
                                    for r in rows) / len(rows),
        "mean_pass_at_k_upper": sum(r["pass_at_k_upper"]
                                    for r in rows) / len(rows),
        "tasks": rows}


def missing_kernel_receipts(report) -> list[str]:
    """Ids of formal tasks with no valid Lean 4 kernel receipt."""
    return [r["task_id"] for r in report["tasks"]
            if r.get("formal_lan") and not r["has_kernel_receipt"]]


def verdict_for(report, min_score) -> str:
    """PASS iff no unknowns and the conservative bound clears min_score.

    With unknowns in the mix PASS is unreachable: the run is FAIL when
    even the upper bound misses min_score, INCONCLUSIVE otherwise. A formal
    task whose every rollout was graded and none verified is a FAIL at any
    min_score.
    """
    missing = set(missing_kernel_receipts(report))
    if any(r["task_id"] in missing and r["n_unknown"] == 0
           for r in report["tasks"]):
        return "FAIL"
    if report["n_unknown"] == 0 and report["mean_pass_at_k_lower"] >= min_score:
        return "PASS"
    if report["mean_pass_at_k_upper"] < min_score:
        return "FAIL"
    return "INCONCLUSIVE"


def build_receipt(report, *, suite, manifest_sha256, min_score) -> dict:
    """The ``selfforge-math-eval/1`` receipt for an evaluated report."""
    return {
        "schema": SCHEMA, "suite": suite,
        "suite_manifest_sha256": manifest_sha256,
        "split": report["split"], "model": report["model"],
        "temperature": report["temperature"], "samples": report["samples"],
        "k": report["k"], "min_score": min_score,
        "n_tasks": report["n_tasks"], "n_rollouts": report["n_rollouts"],
        "n_verified": report["n_verified"], "n_failed": report["n_failed"],
        "n_unknown": report["n_unknown"],
        "unknown_rate": report["unknown_rate"],
        "mean_pass_at_k_lower": report["mean_pass_at_k_lower"],
        "mean_pass_at_k_upper": report["mean_pass_at_k_upper"],
        "tasks": report["tasks"],
        "verdict": verdict_for(report, min_score),
        "not_established": list(NOT_ESTABLISHED)}


def dump_receipt(receipt: dict) -> str:
    """Deterministic JSON: sorted keys, no NaN, no timestamps, no paths."""
    return json.dumps(receipt, indent=2, sort_keys=True,
                      allow_nan=False) + "\n"


# ----------------------------------------------------------------- sources --

def _ids_from(path: Path) -> list[str]:
    """``task_id`` values from an isolation-input JSONL file."""
    out = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        tid = r.get("task_id") if isinstance(r, dict) else None
        if isinstance(tid, str):
            out.append(tid)
    return out


def _read_responses(path, suite_task_ids: set) -> tuple[list[str], dict]:
    """Recorded ``{"task_id", "response"}`` JSONL -> (refusals, rows)."""
    path = Path(path)
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as e:
        return [f"cannot read --responses file {path}: {e}"], {}
    refusals: list[str] = []
    rows: dict[str, str] = {}
    for ln, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError as e:
            refusals.append(f"{path}: line {ln} is not valid JSON: {e}")
            continue
        if not isinstance(r, dict) or not isinstance(r.get("task_id"), str):
            refusals.append(f"{path}: line {ln} has no task_id")
            continue
        tid = r["task_id"]
        if tid not in suite_task_ids:
            refusals.append(f"{path}: line {ln} names unknown task_id "
                            f"{tid!r}")
            continue
        if not isinstance(r.get("response"), str):
            refusals.append(f"{path}: line {ln} ({tid!r}) has no string "
                            f"response")
            continue
        if r.get("error") is not None:
            refusals.append(f"{path}: line {ln} ({tid!r}) records a generation error")
            continue
        if tid in rows:
            refusals.append(f"{path}: line {ln} duplicates task_id {tid!r}")
            continue
        rows[tid] = r["response"]
    for tid in sorted(suite_task_ids - rows.keys()):
        refusals.append(f"no recorded response for suite task {tid!r}")
    return refusals, rows


def _endpoint_generate(endpoint: str, model: str, *, temperature=None,
                       max_tokens: int = DEFAULT_MAX_TOKENS, key: str = "",
                       timeout: int = 1800):
    """``generate(task, sample_index)`` against an OpenAI-compatible
    ``/chat/completions`` endpoint; prompt is the task's instruction text,
    request seed is ``sample_seed(task_id, sample_index)``. Transport and
    reply errors propagate -- ``evaluate`` records them as unknowns."""
    def generate(task: dict, sample_index: int) -> str:
        body: dict = {
            "model": model,
            "messages": [{"role": "user",
                          "content": task["instruction_text"]}],
            "max_tokens": max_tokens,
            "seed": sample_seed(task["task_id"], sample_index)}
        if temperature is not None:
            body["temperature"] = temperature
        headers = {"Content-Type": "application/json"}
        if key:
            headers["Authorization"] = f"Bearer {key}"
        req = urllib.request.Request(
            endpoint.rstrip("/") + "/chat/completions",
            data=json.dumps(body).encode("utf-8"), headers=headers)
        with urllib.request.urlopen(req, timeout=timeout) as r:
            payload = json.loads(r.read().decode("utf-8"))
        return payload["choices"][0]["message"]["content"]
    return generate


# -------------------------------------------------------------------- CLI --

def main(argv=None, *, grade_fn=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--suite", type=Path, required=True,
                    help="selfforge-math-suite/1 manifest JSON")
    ap.add_argument("--split", choices=SPLITS, required=True)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--responses", type=Path,
                     help="recorded {task_id, response} JSONL (offline)")
    src.add_argument("--endpoint",
                     help="OpenAI-compatible base URL for /chat/completions")
    ap.add_argument("--model", help="model id for --endpoint")
    ap.add_argument("--samples", type=int, default=1,
                    help="rollouts per task (default 1)")
    ap.add_argument("--temperature", type=float, default=None,
                    help="sampling temperature (provider default if unset)")
    ap.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    ap.add_argument("--k", type=int, default=1,
                    help="k for the unbiased pass@k estimator (default 1)")
    ap.add_argument("--min-score", type=float, default=0.0)
    ap.add_argument("--workspace", type=Path,
                    help="Lean workspace passed to lean_proof_gate.grade")
    ap.add_argument("--train-tasks", type=Path, action="append", default=[],
                    help="training-input JSONL for the isolation audit "
                         "(repeatable; task_id fields are audited)")
    ap.add_argument("--rl-prompts", type=Path, action="append", default=[])
    ap.add_argument("--trajectories", type=Path, action="append", default=[])
    ap.add_argument("--out", type=Path,
                    help="receipt path (default: stdout)")
    args = ap.parse_args(argv)

    def refuse(refusals: list[str]) -> int:
        for m in refusals:
            print(f"[math-eval] REFUSAL: {m}", file=sys.stderr)
        return REFUSE

    if args.samples < 1:
        return refuse([f"--samples must be >= 1, got {args.samples}"])
    if args.k < 1:
        return refuse([f"--k must be >= 1, got {args.k}"])
    if args.k > args.samples:
        return refuse([f"pass@{args.k} is undefined for "
                       f"--samples {args.samples}: k must be <= samples"])
    if args.responses and args.samples != 1:
        # Replaying one recorded rollout `samples` times would report a
        # pass@k computed from copies of a single draw -- a number, but not
        # the estimator. Fresh sampling needs --endpoint.
        return refuse(["--responses replays exactly one recorded rollout per "
                       "task, so --samples must be 1; pass@k above 1 needs "
                       "--endpoint sampling"])
    if not math.isfinite(args.min_score) or not 0.0 <= args.min_score <= 1.0:
        return refuse([f"--min-score must be finite in [0, 1], "
                       f"got {args.min_score!r}"])
    if args.endpoint and not args.model:
        ap.error("--model is required with --endpoint")

    try:
        raw = args.suite.read_bytes()
        suite = json.loads(raw.decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as e:
        return refuse([f"cannot load suite manifest {args.suite}: {e}"])
    manifest_sha256 = hashlib.sha256(raw).hexdigest()

    refusals = check_suite(suite, args.suite.parent, split=args.split)
    if refusals:
        return refuse(refusals)

    # Isolation audit before any generation: a heldout id in any named
    # training input aborts the run.
    audit_refusals: list[str] = []

    def ids(paths, label) -> list[str]:
        out: list[str] = []
        for p in paths:
            try:
                out.extend(_ids_from(p))
            except (OSError, ValueError) as e:
                audit_refusals.append(f"cannot read {label} {p}: {e}")
        return out

    violations = audit_train_inputs(
        suite,
        train_task_ids=ids(args.train_tasks, "--train-tasks"),
        rl_prompt_ids=ids(args.rl_prompts, "--rl-prompts"),
        traj_task_ids=ids(args.trajectories, "--trajectories"))
    if audit_refusals:
        return refuse(audit_refusals)
    if violations:
        return refuse([f"isolation violation: {v}" for v in violations])

    try:
        tasks = load_tasks(suite, args.suite.parent, split=args.split)
    except (OSError, ValueError) as e:
        return refuse([f"cannot read suite task files: {e}"])

    if args.responses:
        refusals, rows = _read_responses(args.responses,
                                         {t["task_id"] for t in tasks})
        if refusals:
            return refuse(refusals)

        def generate(task, sample_index, _rows=rows):
            return _rows[task["task_id"]]
    else:
        generate = _endpoint_generate(
            args.endpoint, args.model, temperature=args.temperature,
            max_tokens=args.max_tokens,
            key=os.environ.get("OPENAI_API_KEY", ""))

    if grade_fn is None:
        import lean_proof_gate  # sibling in scripts/, same-dir import

        workspace = args.workspace

        def default_grade(challenge_text, response):
            return lean_proof_gate.grade(challenge_text, response,
                                         workspace=workspace)
        grade_fn = default_grade

    report = evaluate(tasks, generate, grade_fn, samples=args.samples,
                      k=args.k, split=args.split, model=args.model,
                      temperature=args.temperature)
    for tid in missing_kernel_receipts(report):
        print(f"[math-eval] formal_lan task {tid!r} has no valid Lean 4 "
              f"kernel receipt", file=sys.stderr)
    receipt = build_receipt(report, suite=suite.get("suite"),
                            manifest_sha256=manifest_sha256,
                            min_score=args.min_score)
    text = dump_receipt(receipt)
    if args.out:
        args.out.write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)
    print(f"[math-eval] suite={receipt['suite']} split={receipt['split']} "
          f"tasks={receipt['n_tasks']} verified={receipt['n_verified']} "
          f"failed={receipt['n_failed']} unknown={receipt['n_unknown']} "
          f"mean_lower={receipt['mean_pass_at_k_lower']:.4f} "
          f"mean_upper={receipt['mean_pass_at_k_upper']:.4f} "
          f"verdict={receipt['verdict']}", file=sys.stderr)
    return {"PASS": 0, "FAIL": REFUSE,
            "INCONCLUSIVE": INCONCLUSIVE}[receipt["verdict"]]


if __name__ == "__main__":
    sys.exit(main())
