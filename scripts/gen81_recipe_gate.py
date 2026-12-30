#!/usr/bin/env python3
"""Gen-8.1 recipe gate: full corpus, lower learning rate, and a merge only after a sound run.

Gen-8 trained the 30B Dense model on 280 rows at lr 1e-4. Token accuracy hit the 0.95 cap at
step 80 of 140, and none of its 92 Apple rows had the reply format OptBench-Apple asks for.
Each step here refuses what allowed that:

  assemble   join general replay, verified CUDA wins and Apple fenced-twin wins. Bad rows,
             duplicates and benchmark leaks are dropped before the 1,200-row floor is applied.
  preflight  check the recipe: an unchanged corpus, the lr ceiling and an armed accuracy cap.
  check-run  check the training receipt: same corpus, lr, and at least 70% of the steps done.
  merge      check-run, then catalyst_merge on the lowest Fisher entries of the retained skills.

Exit 0 pass, 44 refuse, with one JSON object on stdout. Only `merge` needs torch.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gen8_data_template_hygiene as template  # noqa: E402
import gen8_dataset_hygiene as hygiene  # noqa: E402
import optbench_apple_heldout as apple  # noqa: E402
import sft_overfit_guard as guard  # noqa: E402

SCHEMA = "selfforge-gen81-gate/1"
REFUSE = 44
MIN_ROWS = 1200
MIN_STEPS_DONE = 0.70
MAX_BANNED_FRAC = 0.05
# By the last part of model_family. Dense is the 30B model. No ceiling was measured for the MoE.
LR_CEILING = {"dense": 3e-5, "moe": None}
BACKENDS = {"cuda": ("cuda",), "apple": ("vulkan", "metal", "mlx", "ane_mil")}
GROUPS = ("replay", *BACKENDS)  # replay first: the first copy of a duplicate wins, so a new row must be new
TAG = "gen81_group"


class Refused(ValueError):
    """The corpus, the recipe or the run does not meet the Gen-8.1 rules."""


# ---- corpus -------------------------------------------------------------------------------

def row_problem(row: dict[str, Any], group: str) -> str | None:
    """Why this row cannot be trained on, or None."""
    messages = row.get("messages")
    if not isinstance(messages, list) or not all(isinstance(m, dict) and isinstance(m.get("content"), str) for m in messages):
        return "messages is not a chat"
    if len(messages) < 2 or messages[-1].get("role") != "assistant" or not messages[-1]["content"].strip():
        return "does not end with an assistant answer"
    if group == "replay":
        return None if template.is_base_generated_general_replay(row) else "replay provenance is missing"
    if template.is_replay_row(row):
        return "replay row in the new data"
    if row.get("grade") != "win":
        return "not a verified win"
    if row.get("backend") not in BACKENDS[group]:
        return "wrong backend"
    if group == "apple":
        source, twin, _ = apple.parse_apple_reply(messages[-1]["content"], row["backend"])
        if not source or not twin or apple.twin_signature(twin) is None:
            return "no fenced kernel with a Python twin"
    return None


def read_rows(path: Path) -> list[dict[str, Any]]:
    return parse_rows(path, path.read_text())


def parse_rows(path: Path, text: str) -> list[dict[str, Any]]:
    rows = []
    for number, line in enumerate(text.splitlines(), 1):
        if line.strip():
            try:
                row = json.loads(line)
            except ValueError as error:
                raise Refused(f"{path}:{number}: {error}") from error
            if not isinstance(row, dict):
                raise Refused(f"{path}:{number}: not a JSON object")
            rows.append(row)
    return rows


def _jsonl(rows: Iterable[Mapping[str, Any]]) -> str:
    return "".join(json.dumps(row) + "\n" for row in rows)


def check_hygiene(rows):
    """Run the shared dedup, held-out and banned-op gates on one in-memory snapshot."""
    benches = {"optbench-v5": hygiene.bench_v5(), "optbench-v5h": hygiene.bench_v5h(),
               "optbench-apple-heldout": hygiene.bench_apple_heldout()}
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "rows.jsonl"
        path.write_text(_jsonl(rows))
        checked = hygiene.run_hygiene([path], benches)
        path.write_text(_jsonl(checked["clean"]))
        return checked, guard.check_corpus(path, 0.0, MAX_BANNED_FRAC, strict=True)


def audit(rows: Sequence[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """The usable rows, and a report whose ``problems`` say why they are not a Gen-8.1 corpus."""
    dropped: Counter[str] = Counter()
    kept = []
    for row in rows:
        problem = row_problem(row, row[TAG])
        if problem:
            dropped[f"{row[TAG]}: {problem}"] += 1
        else:
            kept.append(row)
    checked, banned = check_hygiene(kept)
    clean = checked["clean"]
    dropped.update(f"{q['row'][TAG]}: {q['reason']}" for q in checked["quarantine"])
    groups = {}
    for group in GROUPS:
        members = [row for row in clean if row[TAG] == group]
        groups[group] = {"rows": len(members), "distinct_prompts": len({json.dumps(r["messages"][:-1]) for r in members})}
    replay = template.replay_invariant(clean)
    problems = [f"{len(clean)} rows, need {MIN_ROWS}"] if len(clean) < MIN_ROWS else []
    problems += [f"no usable {group} rows" for group in GROUPS if not groups[group]["rows"]]
    problems += replay["failures"]
    if not banned["banned_ok"]:
        problems.append(f"{banned['banned_rows']} rows delegate to banned ops, above {MAX_BANNED_FRAC:.0%}")
    return clean, {"schema": SCHEMA, "rows": len(clean), "groups": groups, "replay_frac": replay["replay_frac"],
                   "dropped": dict(dropped), "problems": problems}


def read_object(path: Path) -> dict[str, Any]:
    doc = json.loads(path.read_text())
    if not isinstance(doc, dict):
        raise Refused(f"{path}: not a JSON object")
    return doc


def assemble(files: Mapping[str, Sequence[Path]], out: Path) -> dict[str, Any]:
    """Write ``out/train.jsonl`` and ``out/report.json``, or nothing."""
    if out.exists():
        raise Refused(f"{out} exists already")
    rows = [{**row, TAG: group} for group in GROUPS for path in files[group] for row in read_rows(path)]
    clean, report = audit(rows)
    if report["problems"]:
        dropped = "; ".join(f"{count} x {reason}" for reason, count in report["dropped"].items())
        raise Refused("; ".join(report["problems"]) + (f". Dropped: {dropped}" if dropped else ""))
    data = _jsonl(clean).encode()
    report["corpus_sha256"] = hashlib.sha256(data).hexdigest()
    report["inputs"] = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for group in GROUPS for p in files[group]}
    out.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=f".{out.name}-", dir=out.parent))
    try:
        (work / "train.jsonl").write_bytes(data)
        (work / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        os.chmod(work, 0o755)  # mkdtemp makes it private
        os.rename(work, out)
    except BaseException:
        shutil.rmtree(work, ignore_errors=True)
        raise
    return report


def check_corpus(corpus: Path) -> dict[str, Any]:
    """The report of a corpus that ``assemble`` passed and nobody changed since."""
    report = read_object(corpus / "report.json")
    if report.get("schema") != SCHEMA:
        raise Refused(f"{corpus} was not written by assemble")
    if hashlib.sha256((corpus / "train.jsonl").read_bytes()).hexdigest() != report["corpus_sha256"]:
        raise Refused("train.jsonl changed after assembly")
    return report


# ---- recipe and run -----------------------------------------------------------------------

def _number(doc: Mapping[str, Any], key: str, low: float, high: float) -> float:
    """``doc[key]`` as a number in (low, high]."""
    value = doc.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not low < value <= high:
        raise Refused(f"{key} must be a number above {low:g} and at most {high:g}, got {value!r}")
    return value


def _count(doc: Mapping[str, Any], key: str, minimum: int, maximum: int | None = None) -> int:
    value = doc.get(key)
    if type(value) is not int or value < minimum or (maximum is not None and value > maximum):
        upper = f" and at most {maximum}" if maximum is not None else ""
        raise Refused(f"{key} must be an integer of at least {minimum}{upper}, got {value!r}")
    return value


def check_lr(doc: Mapping[str, Any]) -> tuple[list[str], list[str]]:
    """(problems, warnings) of the learning rate for this model family."""
    family = str(doc.get("model_family")).rsplit("_", 1)[-1]
    if family not in LR_CEILING:
        raise Refused(f"model_family must end in _{' or _'.join(LR_CEILING)}, got {doc.get('model_family')!r}")
    lr, ceiling = _number(doc, "lr", 0, 1), LR_CEILING[family]
    if ceiling is None:
        return [], [f"no LR ceiling is set for {family} models; lr is {lr:g}"]
    return ([f"lr {lr:g} is above the {family} ceiling {ceiling:g}"] if lr > ceiling else []), []


def preflight(corpus: Path, recipe: Mapping[str, Any]) -> dict[str, Any]:
    report = check_corpus(corpus)
    problems, warnings = check_lr(recipe)
    _number(recipe, "token_acc_cap", 0, 1)
    _count(recipe, "acc_cap_window", 1)
    steps, accum = _count(recipe, "steps_target", 1), _count(recipe, "accum", 1)
    if problems:
        raise Refused("; ".join(problems))
    return {**report, "epochs": round(steps * accum / report["rows"], 2), "warnings": warnings}


def check_run(corpus: Path, receipt: Mapping[str, Any]) -> dict[str, Any]:
    report = check_corpus(corpus)
    problems, warnings = check_lr(receipt)
    target = _count(receipt, "steps_target", 1)
    done = _count(receipt, "steps_completed", 0, target)
    if receipt.get("corpus_sha256") != report["corpus_sha256"]:
        problems.append("the run trained on another corpus")
    stop = f"{done} of {target} steps done, stopped by {receipt.get('early_stop_reason') or 'nothing on record'}"
    if done < MIN_STEPS_DONE * target:
        problems.append(f"{stop}; need {MIN_STEPS_DONE:.0%}")
    elif done < target:
        warnings.append(stop)
    if problems:
        raise Refused("; ".join(problems))
    return {**report, "steps_done": done / target, "warnings": warnings}


def merge(corpus: Path, receipt: Mapping[str, Any], *, post: Path, sim: Path, sim_ft: Path, fisher: Path, out: Path,
          rho: float, lambdas: Sequence[float] | None = None) -> dict[str, Any]:
    """The catalyst merge of WB #304, only for a run that passes ``check_run``."""
    run = check_run(corpus, receipt)
    # Trained on theta_post instead, sim_ft - sim would subtract the catalyst from the result.
    trained_on = Path(str(receipt.get("base_model"))).name
    if trained_on != sim.resolve().name:
        raise Refused(f"the run trained on {trained_on}, but --sim is {sim}")
    import catalyst_merge

    try:
        merged = catalyst_merge.merge_dirs(post, sim, sim_ft, fisher, out, rho=rho, fisher_on="retained",
                                           lambdas=lambdas or catalyst_merge.LAMBDAS)
    except catalyst_merge.Refused as error:
        raise Refused(str(error)) from error
    return {**run, "merge": merged}


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Gen-8.1 recipe gate: corpus, recipe, training run, catalyst merge")
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("assemble", help=f"write a corpus of {MIN_ROWS} or more clean rows")
    p.add_argument("--replay", type=Path, nargs="+", required=True, help="general replay generated by the base model")
    p.add_argument("--cuda", type=Path, nargs="+", required=True, help="verified CUDA wins from gen8_shard_packager")
    p.add_argument("--apple", type=Path, nargs="+", required=True, help="verified Apple wins, each with a fenced Python twin")
    p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("preflight", help="check the corpus and the recipe before training")
    p.add_argument("--recipe", type=Path, required=True,
                   help="JSON: model_family, lr, steps_target, accum, token_acc_cap, acc_cap_window")
    q = sub.add_parser("check-run", help="check the training receipt")
    m = sub.add_parser("merge", help="check-run, then the retained-skill catalyst merge")
    for flag in ("--post", "--sim", "--sim-ft", "--fisher", "--out"):
        m.add_argument(flag, type=Path, required=True)
    m.add_argument("--rho", type=float, required=True, help="share of each tensor that is written")
    m.add_argument("--lambdas", type=float, nargs="+")
    for command in (p, q, m):
        command.add_argument("--corpus", type=Path, required=True, help="directory written by assemble")
    for command in (q, m):
        command.add_argument("--train-receipt", type=Path, required=True)
    args = ap.parse_args(argv)
    try:
        if args.command == "assemble":
            result = assemble({group: getattr(args, group) for group in GROUPS}, args.out)
        elif args.command == "preflight":
            result = preflight(args.corpus, read_object(args.recipe))
        elif args.command == "check-run":
            result = check_run(args.corpus, read_object(args.train_receipt))
        else:
            result = merge(args.corpus, read_object(args.train_receipt), post=args.post, sim=args.sim,
                           sim_ft=args.sim_ft, fisher=args.fisher, out=args.out, rho=args.rho, lambdas=args.lambdas)
    except (OSError, ValueError) as error:
        print(json.dumps({"refused": str(error)}))
        return REFUSE
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
