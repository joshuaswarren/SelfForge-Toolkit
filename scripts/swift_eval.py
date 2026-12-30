"""Paired Swift gate: python scripts/swift_eval.py --tasks heldout.jsonl --raw runs.jsonl

Tasks: task_id, split='heldout', prompt, verifier={kind:'harbor', answer:'...'}.
Raw JSONL: task_id, prompt, arm ('base' or 'candidate'), model (checkpoint ID),
protocol (fixed sampler/template ID), seed (0..4), thinking_ids (raw token IDs),
response (final answer only), finish_reason='stop'. No aggregate scores as input.
For executable graders pass verify(task, response) -> bool to evaluate instead.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean, median

ARMS = ("base", "candidate")
SEEDS = range(5)


def _text(row, key):
    value = row.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"missing or invalid {key}")
    return value


def _exact(task, response):
    verifier = task.get("verifier")
    if not isinstance(verifier, dict) or verifier.get("kind") != "harbor":
        raise ValueError("expected a held-out short answer or an external verifier")
    return response.strip() == _text(verifier, "answer").strip()


def _manifest(tasks):
    by_id = {}
    for task in tasks:
        if not isinstance(task, dict) or task.get("split") != "heldout" or not task.get("prompt"):
            raise ValueError("expected held-out tasks with prompts")
        key = _text(task, "task_id")
        if key in by_id:
            raise ValueError(f"duplicate task {key}")
        by_id[key] = task
    if not by_id:
        raise ValueError("empty held-out task set")
    return by_id


def collect(tasks, generate, path, *, base, candidate, protocol):
    """Log every generate(model, prompt, seed) result, including wrong answers."""
    manifest = _manifest(tasks)
    with Path(path).open("x", encoding="utf-8") as out:
        for arm, model in (("base", base), ("candidate", candidate)):
            for seed in SEEDS:
                for key, task in manifest.items():
                    sample = generate(model, task["prompt"], seed)
                    row = dict(sample, task_id=key, prompt=task["prompt"], model=model,
                               arm=arm, seed=seed, protocol=protocol)
                    print(json.dumps(row, allow_nan=False), file=out, flush=True)


def _sample_key(row, tasks):
    if not isinstance(row, dict):
        raise ValueError("expected one JSON object per sample")
    arm, key, seed = _text(row, "arm"), _text(row, "task_id"), row.get("seed")
    if arm not in ARMS or key not in tasks or type(seed) is not int or seed not in SEEDS:
        raise ValueError("unexpected arm, task or seed")
    if row.get("prompt") != tasks[key]["prompt"]:
        raise ValueError("mismatched prompt")
    return arm, seed, key


def _grade(task, row, verify):
    if row.get("finish_reason") != "stop" or row.get("truncated", False) is not False or row.get("error"):
        raise ValueError("incomplete response")
    tokens = row.get("thinking_ids")
    if not isinstance(tokens, list) or not tokens or any(type(i) is not int or i < 0 for i in tokens):
        raise ValueError("expected raw thinking token IDs")
    ok = verify(task, _text(row, "response"))
    if type(ok) is not bool:
        raise ValueError("verifier must return a boolean")
    return ok, len(tokens)


def _scores(tasks, rows, verify):
    scores, models = {}, {}
    protocol = None
    for row in rows:
        arm, seed, key = _sample_key(row, tasks)
        if (arm, seed, key) in scores:
            raise ValueError(f"duplicate {arm}/{seed}/{key}")
        protocol = protocol or _text(row, "protocol")
        model = _text(row, "model")
        if row.get("protocol") != protocol or models.setdefault(arm, model) != model:
            raise ValueError("changed protocol or checkpoint")
        scores[arm, seed, key] = _grade(tasks[key], row, verify)
    if len(scores) != len(ARMS) * len(SEEDS) * len(tasks) or len(set(models.values())) != 2:
        raise ValueError("need two distinct checkpoints and every task at seeds 0..4 on both arms")
    return scores, models, protocol


def _metrics(samples):
    correct, lengths = zip(*samples, strict=True)
    return {"accuracy": mean(correct), "mean_thinking_tokens": mean(lengths),
            "median_thinking_tokens": median(lengths)}


def evaluate(tasks, rows, verify=_exact):
    """No seed may lose accuracy. Count savings only on the same solved problems."""
    tasks = _manifest(tasks)
    scores, models, protocol = _scores(tasks, rows, verify)
    per_seed = [{"seed": seed, **{
        arm: _metrics([scores[arm, seed, key] for key in tasks]) for arm in ARMS
    }} for seed in SEEDS]
    regressed = [s["seed"] for s in per_seed if s["candidate"]["accuracy"] < s["base"]["accuracy"]]
    overall = {arm: _metrics([scores[arm, s, k] for s in SEEDS for k in tasks]) for arm in ARMS}
    paired = [(s, k) for s in SEEDS for k in tasks if all(scores[a, s, k][0] for a in ARMS)]
    matched = {arm: _metrics([scores[arm, s, k] for s, k in paired]) for arm in ARMS} if paired else {}
    passed = not regressed and len({s for s, _ in paired}) == len(SEEDS) and all(
        stats["candidate"][metric] < stats["base"][metric]
        for stats in (overall, matched) for metric in ("mean_thinking_tokens", "median_thinking_tokens")
    )
    return {"schema": "swift-eval/1", "verdict": "PASS" if passed else "FAIL",
            "protocol": protocol, "models": models, "tasks": len(tasks), "per_seed": per_seed,
            "regressed_seeds": regressed, "paired_correct": len(paired), "matched": matched, **overall}


def _jsonl(path, digest):
    with path.open("rb") as f:
        for line in f:
            digest.update(line)
            if line.strip():
                yield json.loads(line)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--raw", type=Path, required=True)
    args = parser.parse_args(argv)
    tasks, raw = hashlib.sha256(), hashlib.sha256()
    try:
        report = evaluate(_jsonl(args.tasks, tasks), _jsonl(args.raw, raw))
    except (OSError, ValueError) as exc:
        print(json.dumps({"verdict": "FAIL", "error": str(exc)}))
        return 2
    report.update(tasks_sha256=tasks.hexdigest(), raw_sha256=raw.hexdigest())
    print(json.dumps(report, sort_keys=True))
    return 0 if report["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
