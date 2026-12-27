"""Generate exact-answer RLVR tasks and worked SFT traces; gate a mixed training JSONL.

    python scripts/five_domain_corpus.py generate --out seed
    cat seed/traces.jsonl base-general-replay.jsonl > train.jsonl
    python scripts/five_domain_corpus.py check --corpus train.jsonl

Only use replay from the base being trained. Tasks are for online_rlvr, not replay.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import gen8_data_template_hygiene as template
from gen81_recipe_gate import MIN_ROWS, REFUSE, check_hygiene, parse_rows, row_problem


def inference_engineering(i):
    tokens, layers = 512 + 17 * i, 24 + 4 * (i % 7)
    if i % 2:
        page = 16 if i % 4 == 1 else 32
        return (
            f"A paged KV cache holds {tokens} tokens in {page}-token blocks. How many slots are wasted?",
            f"Tail padding is the distance to the next block boundary: (-{tokens}) mod {page}",
            -tokens % page,
        )
    return (
        f"Size a BF16 KV cache in bytes for one {tokens}-token sequence, {layers} layers, 8 KV heads of width 128.",
        f"Count K and V, not query heads: 2 × {tokens} × {layers} × 8 × 128 × 2",
        2 * tokens * layers * 8 * 128 * 2,
    )


def rl(i):
    reward, baseline = 7 * i + 3, 5 * i + 8
    if i % 2:
        return (
            f"For a terminal transition with reward {reward} and V(s)={baseline}, what is the TD error?",
            f"No bootstrap at termination: {reward} - {baseline}",
            reward - baseline,
        )
    return (
        f"PPO ratio 1.5, clip 0.2, positive advantage {reward * 5}. What is the clipped surrogate objective?",
        f"The smaller term uses ratio 1.2: 1.2 × {reward * 5}",
        reward * 6,
    )


def sft(i):
    prompt, answer = 128 + 3 * i, 32 + i
    if i % 2:
        return (
            f"A {prompt + answer}-token chat includes {prompt} prompt tokens. With prompt masking how many labels contribute?",
            f"Supervise only the completion: {prompt + answer} - {prompt}",
            answer,
        )
    return (
        f"A chat has {prompt} prompt and {answer} assistant tokens. To fit {prompt + answer - 17 - i} tokens, how many prompt tokens must be removed?",
        f"Preserve the answer: {prompt} + {answer} - {prompt + answer - 17 - i}",
        17 + i,
    )


def pre_training(i):
    budget, share = 100 + i, 10 + i % 80
    if i % 2:
        return (
            f"A pretraining mix samples {share}% code over {budget * 100} million tokens. How many million code tokens are expected?",
            f"Multiply budget by sampling probability: {budget * 100} × {share}/100",
            budget * share,
        )
    return (
        f"Using the 6ND dense pretraining estimate, how many FLOPs for {budget} million parameters and {budget * 20} million tokens?",
        f"Convert both counts to units: 6 × {budget} × {budget * 20} × 10^12",
        120 * budget**2 * 10**12,
    )


def training_post_training(i):
    if i % 2:
        return (
            f"DPO: policy chosen/rejected log probabilities are -{i} and -{3 * i}, reference -{i + 2} and -{i + 4}. What is the logit at beta=0.5?",
            f"Subtract the reference margin before scaling: 0.5 × ({2 * i} - 2)",
            i - 1,
        )
    ranks, accum = 2 ** (1 + i % 5), 2 + i
    return (
        f"With {ranks} data-parallel workers, microbatch 4 and {accum} accumulation steps, how many examples per optimizer update?",
        f"Count all microbatches across ranks: {ranks} × 4 × {accum}",
        ranks * 4 * accum,
    )


DOMAINS = {fn.__name__: fn for fn in (inference_engineering, rl, sft, pre_training, training_post_training)}
MIN_PER_DOMAIN = 100


def task_and_trace(domain, index):
    prompt, work, answer = DOMAINS[domain](index)
    identity = {"domain": domain, "index": index, "task_id": f"{domain}/{index}"}
    task = {
        **identity,
        "schema": "selfforge-domain-task/1",
        "prompt": prompt + " Reply with the integer only.",
        "answer": str(answer),
    }
    trace = {
        **identity,
        "schema": "selfforge-domain-trace/1",
        "verified": True,
        "messages": [{"role": "user", "content": prompt}, {"role": "assistant", "content": f"{work} = {answer}"}],
    }
    return task, trace


def verify_trace(row, n):
    domain, index = row.get("domain"), row.get("index")
    if not isinstance(domain, str) or domain not in DOMAINS or type(index) is not int or index < 0:
        raise ValueError(f"trace {n}: invalid domain or index")
    if row.get("verified") is not True or row != task_and_trace(domain, index)[1]:
        raise ValueError(f"trace {n}: verification failed for {domain}/{index}")


def coverage(rows):
    """Only unique, reproducible specialist traces contribute to the 15–25% band."""
    counts, seen = Counter(), set()
    for n, row in enumerate(rows, 1):
        verify_trace(row, n)
        if row["task_id"] in seen:
            raise ValueError(f"duplicate task {row['task_id']}")
        seen.add(row["task_id"])
        counts[row["domain"]] += 1
    for domain in DOMAINS:
        if not seen or not 0.15 <= counts[domain] / len(seen) <= 0.25:
            raise ValueError(f"{domain}: {counts[domain]}/{len(seen)} clean tasks, need 15–25% per domain")
    return dict(counts)


def specialists(rows):
    for row in rows:
        if not template.is_replay_row(row):
            yield row
        elif row_problem(row, "replay") or "domain" in row:
            raise ValueError("invalid general replay or replay tagged as a specialist")


def preflight(path):
    """Train exactly the rows checked here, never reopen the corpus after the gate."""
    data = path.read_bytes()
    rows = parse_rows(path, data.decode())
    replay = template.replay_invariant(rows)
    if not replay["ok"]:
        raise ValueError("; ".join(replay["failures"]))
    if len(rows) < MIN_ROWS:
        raise ValueError(f"need at least {MIN_ROWS} rows")
    counts = coverage(specialists(rows))
    if min(counts.values()) < MIN_PER_DOMAIN:
        raise ValueError(f"need at least {MIN_PER_DOMAIN} clean tasks per domain")
    checked, banned = check_hygiene(rows)
    if checked["quarantine"]:
        raise ValueError(f"corpus hygiene failed: {checked['counts']}")
    if not banned["banned_ok"]:
        raise ValueError("too many banned operations")
    return rows, {
        "rows": len(rows),
        "domains": counts,
        "replay_rows": replay["replay_rows"],
        "corpus_sha256": hashlib.sha256(data).hexdigest(),
    }


def generate(out, per_domain):
    pairs = [task_and_trace(domain, i) for i in range(per_domain) for domain in DOMAINS]
    counts = coverage(row for _, row in pairs)
    out.mkdir(parents=True)
    with (out / "tasks.jsonl").open("w") as tasks, (out / "traces.jsonl").open("w") as traces:
        for task, row in pairs:
            tasks.write(json.dumps(task) + "\n")
            traces.write(json.dumps(row) + "\n")
    return {"domains": counts}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    gen = sub.add_parser("generate")
    gen.add_argument("--out", type=Path, required=True)
    gen.add_argument("--per-domain", type=int, default=180)
    check = sub.add_parser("check")
    check.add_argument("--corpus", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        report = generate(args.out, args.per_domain) if args.command == "generate" else preflight(args.corpus)[1]
    except (OSError, ValueError) as exc:
        print(json.dumps({"refused": str(exc)}))
        return REFUSE
    print(json.dumps(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
