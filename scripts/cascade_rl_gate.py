#!/usr/bin/env python3
"""Cascade RL preflight and training-integrity gate (Workbook #314 / #315).

Run before any RL money is spent, and again at trainer load. Every check fails
closed: a missing input, digest or section blocks, it never reads as a pass.

From Nemotron-Cascade (arXiv:2512.13607, section 4):

* ``prompt_overlaps`` - SFT and RL prompts must be strictly disjoint, so RL
  cannot reward answers memorized during SFT. RL stages are compared with each
  other too.
* ``cascade_order_findings`` / ``anti_loop_penalty`` - the cascade opens with an
  RLHF stage that penalizes repetition, before any verifier-graded stage.
* ``reward_conflicts`` / ``measured_reward_conflicts`` - a later stage must not
  pay for what an earlier stage penalized.

Training integrity:

* ``build_manifest`` / ``diff_manifest`` - which rows vanished, appeared or
  changed between corpus prep and the rows the trainer actually holds.
* ``verifier_findings`` - the verifier lives outside the training tree, has no
  write bits, and matches a digest pinned elsewhere.
* ``reasoning_leaks`` / ``final_answer`` - no chain of thought reaches a rubric
  grader.

The no-CoT release check lives in ``rl_release_gate.py``.

    cascade_rl_gate.py manifest --data sft.jsonl --out sft.manifest.json
    cascade_rl_gate.py verifier-digest --path /opt/verifier
    cascade_rl_gate.py preflight --config cascade.yaml --receipt gate.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import stat
import sys
from collections import Counter, defaultdict
from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prepare_corpus as pc  # noqa: E402 - same scripts/ dir
from trace_shard_loader import file_sha256, manifest_digest, row_digest  # noqa: E402

CONFIG_SCHEMA = "selfforge-cascade-rl/1"
MANIFEST_SCHEMA = "selfforge-row-manifest/1"
RECEIPT_SCHEMA = "selfforge-cascade-gate/1"

NEAR_NGRAM = 5
NEAR_CONTAINMENT = 0.8
MAX_SAMPLES = 20


class GateError(ValueError):
    """An input the gate cannot judge. Callers must treat it as a block."""


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows = []
    with open(path, encoding="utf-8") as fh:
        for number, line in enumerate(fh, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise GateError(f"{path}:{number}: not JSON: {exc}") from exc
            if not isinstance(row, dict):
                raise GateError(f"{path}:{number}: row is not an object")
            rows.append(row)
    if not rows:
        raise GateError(f"{path}: no rows")
    return rows


# ------------------------------------------------------------ prompt overlap

_PROMPT_KEYS = ("prompt", "instruction", "problem", "question")
# Not the bare ``id``/``task`` keys: those hold row numbers and category names,
# which collide between unrelated corpora.
_TASK_ID_KEYS = ("task_id", "problem_id", "instance_id")


def _content_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(str(p.get("text", "")) for p in content if isinstance(p, Mapping))
    return ""


def prompt_text(row: Mapping[str, Any]) -> str:
    """The task a row poses: user turns before the first assistant turn.

    System turns are skipped because one system prompt is normally shared by a
    whole corpus and says nothing about which task the row is.
    """
    messages = row.get("messages")
    if not isinstance(messages, list):
        messages = row.get("prompt") if isinstance(row.get("prompt"), list) else None
    if messages is not None:
        turns = []
        for message in messages:
            if message.get("role") == "assistant":
                break
            if message.get("role") == "user":
                turns.append(_content_text(message.get("content")))
        text = " ".join(turns)
    else:
        text = next((row[k] for k in _PROMPT_KEYS if isinstance(row.get(k), str)), "")
        if isinstance(row.get("input"), str):
            text += " " + row["input"]
    text = pc.norm_text(text)
    if not text:
        raise GateError(f"row has no prompt; keys: {sorted(row)[:12]}")
    return text


def prompt_overlaps(
    corpora: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    boilerplate: Sequence[str] = (),
    containment: float = NEAR_CONTAINMENT,
) -> list[dict[str, Any]]:
    """Every prompt or task id shared by two corpora.

    ``near`` means at least ``containment`` of the shorter prompt's word
    5-grams appear in the other prompt. Shared template text must be named in
    ``boilerplate``; it is never guessed, because a guess that is too eager
    hides a real leak.
    """
    if len(corpora) < 2:
        raise GateError("overlap needs at least two corpora")
    if not 0 < containment <= 1:
        raise GateError(f"containment must be in (0, 1], got {containment}")
    strips = [s for s in (pc.norm_text(b) for b in boilerplate) if s]
    prepared = {}
    for name, rows in corpora.items():
        if not rows:
            raise GateError(f"corpus {name!r} is empty")
        prompts: dict[str, int] = {}
        ids: dict[str, int] = {}
        for index, row in enumerate(rows):
            text = prompt_text(row)
            for strip in strips:
                text = text.replace(strip, " ")
            text = pc.norm_text(text)
            if not text:
                raise GateError(f"{name} row {index}: prompt is only boilerplate")
            prompts.setdefault(text, index)
            for key in _TASK_ID_KEYS:
                if row.get(key) not in (None, ""):
                    ids.setdefault(f"{key}={str(row[key]).strip().lower()}", index)
        grams = [(index, frozenset(map(hash, pc.word_ngrams(text, NEAR_NGRAM))), text)
                 for text, index in prompts.items()]
        prepared[name] = (prompts, ids, grams)

    findings = []
    for left, right in combinations(prepared, 2):
        l_prompts, l_ids, l_grams = prepared[left]
        r_prompts, r_ids, r_grams = prepared[right]

        def add(kind: str, l_row: int, r_row: int, detail: str,
                pair: tuple[str, str] = (left, right)) -> None:
            findings.append({"check": "prompt_overlap", "kind": kind, "corpora": list(pair),
                             "rows": [l_row, r_row], "detail": detail})

        for text in l_prompts.keys() & r_prompts.keys():
            add("exact", l_prompts[text], r_prompts[text], text[:160])
        for task in l_ids.keys() & r_ids.keys():
            add("task_id", l_ids[task], r_ids[task], task)
        # shortcut: in-memory posting lists, move to MinHash bands when a corpus
        # passes a few million prompts.
        postings = defaultdict(list)
        for position, (_, grams, _) in enumerate(l_grams):
            for gram in grams:
                postings[gram].append(position)
        for r_index, grams, r_text in r_grams:
            shared = Counter(p for gram in grams for p in postings.get(gram, ()))
            for position, count in shared.items():
                l_index, other, l_text = l_grams[position]
                ratio = count / min(len(grams), len(other))
                if ratio >= containment and l_text != r_text:
                    add("near", l_index, r_index, f"{ratio:.2f} contained: {r_text[:140]}")
    return sorted(findings, key=lambda f: (f["corpora"], f["kind"], f["rows"]))


# ----------------------------------------------- anti-loop stage and rewards

_ANTI_LOOP_KEYS = {"ngram", "max_repeat_fraction", "penalty"}


def _number(value: Any) -> bool:
    """A finite int or float, or False. A JSON integer past the float range is
    not one: math.isfinite() raises OverflowError for it, and that is not a
    GateError, so it would escape main()'s handler as a traceback and exit 1."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _check_anti_loop(cfg: Any) -> Mapping[str, Any]:
    if not isinstance(cfg, Mapping) or set(cfg) != _ANTI_LOOP_KEYS:
        raise GateError(f"anti_loop needs exactly {sorted(_ANTI_LOOP_KEYS)}")
    if not isinstance(cfg["ngram"], int) or isinstance(cfg["ngram"], bool) or cfg["ngram"] < 2:
        raise GateError("anti_loop.ngram must be an integer >= 2")
    if not _number(cfg["max_repeat_fraction"]) or not 0 <= cfg["max_repeat_fraction"] < 1:
        raise GateError("anti_loop.max_repeat_fraction must be in [0, 1)")
    if not _number(cfg["penalty"]) or cfg["penalty"] <= 0:
        raise GateError("anti_loop.penalty must be > 0")
    return cfg


def repeat_fraction(text: str, ngram: int) -> float:
    """Share of word n-grams that repeat an earlier one; 0 for short text."""
    words = text.split()
    total = len(words) - ngram + 1
    if total < 2:
        return 0.0
    return 1.0 - len({tuple(words[i:i + ngram]) for i in range(total)}) / total


def anti_loop_penalty(text: str, cfg: Mapping[str, Any]) -> float:
    """Reward hook for the opening RLHF stage: add this (<= 0) to the reward.

    Zero up to ``max_repeat_fraction``, then linear down to ``-penalty`` for
    text that only repeats itself.
    """
    cfg = _check_anti_loop(cfg)
    limit = cfg["max_repeat_fraction"]
    excess = repeat_fraction(text, cfg["ngram"]) - limit
    return -cfg["penalty"] * excess / (1 - limit) if excess > 0 else 0.0


def cascade_order_findings(stages: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """The cascade must open with an RLHF stage whose anti-loop hook is on."""
    if not stages:
        raise GateError("cascade has no RL stages")
    first = stages[0]
    if first.get("kind") != "rlhf":
        return [{"check": "anti_loop", "kind": "missing_opening_stage",
                 "detail": f"first stage {first.get('name')!r} is {first.get('kind')!r}, not rlhf"}]
    try:
        _check_anti_loop(first.get("anti_loop"))
    except GateError as exc:
        return [{"check": "anti_loop", "kind": "bad_hook", "detail": str(exc)}]
    return []


# Names for one underlying quantity; the sign says which way the name points.
_REWARD_AXES = {
    "length": ("length", 1), "verbosity": ("length", 1),
    "brevity": ("length", -1), "conciseness": ("length", -1),
    "repetition": ("repetition", 1), "non_repetition": ("repetition", -1),
}


def reward_conflicts(stages: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Signals one stage pays for and another penalizes, from declared weights."""
    signs: dict[str, dict[int, list[str]]] = defaultdict(lambda: defaultdict(list))
    for stage in stages:
        rewards = stage.get("rewards")
        if not isinstance(rewards, Mapping) or not rewards:
            raise GateError(f"stage {stage.get('name')!r} declares no rewards")
        for signal, weight in rewards.items():
            if not _number(weight):
                raise GateError(f"stage {stage.get('name')!r}: weight of {signal!r} is not finite")
            axis, direction = _REWARD_AXES.get(signal, (signal, 1))
            if weight:
                signs[axis][1 if weight * direction > 0 else -1].append(str(stage.get("name")))
    return [{"check": "reward_conflict", "kind": "declared", "axis": axis,
             "detail": f"{axis} rewarded by {by[1]}, penalized by {by[-1]}"}
            for axis, by in sorted(signs.items()) if 1 in by and -1 in by]


def _ranks(values: Sequence[float]) -> list[float]:
    order = sorted(range(len(values)), key=values.__getitem__)
    ranks = [0.0] * len(values)
    start = 0
    while start < len(order):
        end = start
        while end + 1 < len(order) and values[order[end + 1]] == values[order[start]]:
            end += 1
        for i in range(start, end + 1):
            ranks[order[i]] = (start + end) / 2
        start = end + 1
    return ranks


def measured_reward_conflicts(
    scores: Mapping[str, Sequence[float]], *, threshold: float = -0.3, min_samples: int = 20,
) -> list[dict[str, Any]]:
    """Stages whose rewards rank the SAME completions in opposite order.

    Catches conflicts the declared names hide. ``scores[stage][i]`` is that
    stage's reward for completion ``i``; the statistic is Spearman's rho.
    """
    if len(scores) < 2 or len({len(s) for s in scores.values()}) != 1:
        raise GateError("need two or more stages scored on the same completions")
    ranked = {}
    for stage, values in scores.items():
        if len(values) < min_samples or not all(_number(v) for v in values):
            raise GateError(f"{stage}: need {min_samples}+ finite scores")
        ranks = _ranks(values)
        mean = sum(ranks) / len(ranks)
        centered = [r - mean for r in ranks]
        norm = math.sqrt(sum(c * c for c in centered))
        if norm == 0:
            raise GateError(f"{stage}: every completion scored the same")
        ranked[stage] = [c / norm for c in centered]
    findings = []
    for left, right in combinations(ranked, 2):
        rho = sum(a * b for a, b in zip(ranked[left], ranked[right]))
        if rho <= threshold:
            findings.append({"check": "reward_conflict", "kind": "measured",
                             "detail": f"{left} vs {right}: rank correlation {rho:.2f}"})
    return findings


# --------------------------------------------------------------- row manifest

def build_manifest(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Written by corpus prep. Pin ``manifest_sha256`` somewhere else: whoever
    can rewrite the rows can also rebuild a manifest stored beside them."""
    if not rows:
        raise GateError("refusing to write a manifest for zero rows")
    body = {"schema": MANIFEST_SCHEMA, "rows": len(rows),
            "row_sha256": [row_digest(row).hex() for row in rows]}
    body["manifest_sha256"] = manifest_digest(body)
    return body


def diff_manifest(manifest: Mapping[str, Any], loaded: Sequence[Mapping[str, Any]],
                  pinned_sha256: str) -> list[dict[str, Any]]:
    """Compare the rows the trainer holds with the ones prep wrote.

    Pass the rows AFTER the trainer's own filters and truncation; that is where
    silent drops happen. Order is ignored because trainers shuffle. A changed
    row shows up as one dropped and one added.
    """
    if manifest.get("schema") != MANIFEST_SCHEMA:
        raise GateError(f"unknown manifest schema {manifest.get('schema')!r}")
    if manifest_digest(dict(manifest)) != pinned_sha256:
        return [{"check": "manifest", "kind": "manifest_tampered",
                 "detail": "manifest does not match the pinned sha256"}]
    prepared = Counter(manifest["row_sha256"])
    present = Counter(row_digest(row).hex() for row in loaded)
    findings = []
    for kind, diff, source in (
            ("rows_dropped", prepared - present, manifest["row_sha256"]),
            ("rows_added", present - prepared, None)):
        if diff:
            if source is None:
                source = [row_digest(row).hex() for row in loaded]
            where = [i for i, digest in enumerate(source) if digest in diff]
            findings.append({"check": "manifest", "kind": kind, "count": sum(diff.values()),
                             "rows": where[:MAX_SAMPLES],
                             "detail": f"{sum(diff.values())} of {manifest['rows']} prepared rows"
                                       if kind == "rows_dropped"
                                       else f"{sum(diff.values())} rows prep never wrote"})
    return findings


# ------------------------------------------------------------------- verifier

def _tree(path: Path) -> list[Path]:
    return [path] if path.is_file() else [path, *sorted(path.rglob("*"))]


def verifier_digest(path: str | Path, *, workers: int | None = None) -> str:
    """SHA-256 over every file's relative path and contents.

    Nothing is skipped, not even ``__pycache__``: Python runs a planted .pyc.
    Per-file hashes run on a thread pool (hashlib releases the GIL per chunk);
    the digest updates in sorted-file order so the result is identical.
    """
    root = Path(path)
    if not root.exists():
        raise GateError(f"verifier not found: {root}")
    digest = hashlib.sha256()
    files = [p for p in _tree(root) if p.is_file()]
    if not files:
        raise GateError(f"verifier has no files: {root}")
    n_workers = min(len(files), (workers or 0) or (os.cpu_count() or 4))
    if n_workers <= 1:
        hashes = [file_sha256(file)[0] for file in files]
    else:
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            hashes = [h for h, _size in pool.map(file_sha256, files)]
    for file, file_hash in zip(files, hashes):
        name = file.name if root.is_file() else file.relative_to(root).as_posix()
        digest.update(json.dumps([name, file_hash]).encode() + b"\n")
    return digest.hexdigest()


def verifier_findings(path: str | Path, training_root: str | Path,
                      pinned_sha256: str) -> list[dict[str, Any]]:
    """Run before training AND after it: the second run proves nothing changed.

    Write bits are read from the file mode, not ``os.access``, which always says
    "writable" to root. A root trainer can still chmod, so the pinned digest is
    the real guarantee.
    """
    root = Path(path)
    actual = verifier_digest(root)
    findings = []

    def add(kind: str, detail: str) -> None:
        findings.append({"check": "verifier", "kind": kind, "detail": detail})

    real, training = root.resolve(), Path(training_root).resolve(strict=True)
    if real.is_relative_to(training) or training.is_relative_to(real):
        add("in_training_tree", f"{real} and {training} overlap")
    if actual != pinned_sha256:
        add("digest_mismatch", f"pinned {pinned_sha256}, found {actual}")
    links = [p for p in _tree(root) if p.is_symlink()]
    if links:
        add("symlink", f"{len(links)} symlinks, first {links[0]}")
    writable = [p for p in _tree(real) if not p.is_symlink()
                and p.stat().st_mode & (stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH)]
    if writable:
        add("writable", f"{len(writable)} paths have write bits, first {writable[0]}")
    return findings


# ----------------------------------------------------------- reasoning leakage

_REASONING_TAG = re.compile(
    r"(?:<|&lt;)\s*/?\s*(?:think|thinking|thought|reasoning)\b[^<>&]{0,40}(?:>|&gt;)"
    r"|<\|channel\|>\s*analysis", re.IGNORECASE)
_REASONING_KEYS = {"reasoning_content", "reasoning", "thinking"}
_CLOSE_THINK = re.compile(r"</think>", re.IGNORECASE)


def final_answer(completion: str) -> str:
    """The text a rubric grader may see: everything after the last ``</think>``.

    Raises when a reasoning tag survives, so an unclosed block (a rollout cut
    off mid-thought) is never graded as if it were an answer.
    """
    answer = _CLOSE_THINK.split(completion)[-1].strip()
    match = _REASONING_TAG.search(answer)
    if match:
        raise GateError(f"reasoning tag {match.group(0)!r} in the graded text")
    return answer


def _strings(value: Any, path: str = "") -> Iterator[tuple[str, str]]:
    if isinstance(value, Mapping):
        for key, item in value.items():
            where = f"{path}.{key}" if path else str(key)
            if str(key).lower() in _REASONING_KEYS and item:
                yield where, "<think>"
            else:
                yield from _strings(item, where)
    elif isinstance(value, (list, tuple)):
        for i, item in enumerate(value):
            yield from _strings(item, f"{path}[{i}]")
    elif isinstance(value, str):
        yield path, value


def reasoning_leaks(graded: Sequence[Any]) -> list[dict[str, Any]]:
    """Chain of thought anywhere in what a rubric grader receives."""
    findings = []
    for index, item in enumerate(graded):
        where = [path or "text" for path, text in _strings(item) if _REASONING_TAG.search(text)]
        if where:
            findings.append({"check": "reasoning_leak", "kind": "reasoning_in_graded_output",
                             "rows": [index], "detail": f"in {where[:5]}"})
    return findings


# ------------------------------------------------------------------- preflight

def _need(section: Any, key: str, where: str) -> Any:
    if not isinstance(section, Mapping) or section.get(key) in (None, "", [], {}):
        raise GateError(f"{where}.{key} is required")
    return section[key]


def preflight(config: Mapping[str, Any], base: Path = Path(".")) -> dict[str, Any]:
    """Run every check the config describes. ``ok`` is True only with no findings."""
    if not isinstance(config, Mapping) or config.get("schema") != CONFIG_SCHEMA:
        raise GateError(f"config schema must be {CONFIG_SCHEMA}")
    stages = _need(config, "stages", "config")
    names = [_need(stage, "name", "stage") for stage in stages]
    if len({"sft", *names}) != len(names) + 1:
        raise GateError("stage names must be unique and not 'sft'")

    findings: list[dict[str, Any]] = []
    corpora = {}
    for name, section in [("sft", _need(config, "sft", "config")), *zip(names, stages)]:
        rows = read_jsonl(base / _need(section, "data", name))
        manifest = json.loads((base / _need(section, "manifest", name)).read_text("utf-8"))
        for finding in diff_manifest(manifest, rows, _need(section, "manifest_sha256", name)):
            findings.append({**finding, "corpus": name})
        corpora[name] = rows

    findings += prompt_overlaps(corpora, boilerplate=config.get("boilerplate") or ())
    findings += cascade_order_findings(stages)
    findings += reward_conflicts(stages)

    verifier = _need(config, "verifier", "config")
    findings += verifier_findings(base / _need(verifier, "path", "verifier"),
                                  base / _need(verifier, "training_root", "verifier"),
                                  _need(verifier, "sha256", "verifier"))

    # Optional inputs are named in the receipt when absent, so "ok" never
    # implies a check that did not run.
    not_checked = []
    if config.get("rubric_inputs"):
        findings += reasoning_leaks(read_jsonl(base / config["rubric_inputs"]))
    else:
        not_checked.append("rubric_inputs")
    if config.get("reward_scores"):
        findings += measured_reward_conflicts(
            json.loads((base / config["reward_scores"]).read_text("utf-8")))
    else:
        not_checked.append("reward_scores")

    return {"schema": RECEIPT_SCHEMA, "ok": not findings,
            "rows": {name: len(rows) for name, rows in corpora.items()},
            "finding_counts": dict(Counter(f"{f['check']}/{f['kind']}" for f in findings)),
            "findings": findings, "not_checked": not_checked}


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Cascade RL preflight and integrity gate")
    sub = ap.add_subparsers(dest="command", required=True)
    cmd = sub.add_parser("manifest", help="write a row manifest; prints the sha256 to pin")
    cmd.add_argument("--data", required=True)
    cmd.add_argument("--out", required=True)
    cmd = sub.add_parser("verifier-digest", help="print the verifier sha256 to pin")
    cmd.add_argument("--path", required=True)
    cmd = sub.add_parser("preflight", help="exit 0 clean, 1 blocked, 2 cannot judge")
    cmd.add_argument("--config", required=True)
    cmd.add_argument("--receipt")
    args = ap.parse_args(argv)

    try:
        if args.command == "manifest":
            manifest = build_manifest(read_jsonl(args.data))
            Path(args.out).write_text(json.dumps(manifest) + "\n", encoding="utf-8")
            print(manifest["manifest_sha256"])
            return 0
        if args.command == "verifier-digest":
            print(verifier_digest(args.path))
            return 0
        import yaml
        path = Path(args.config)
        receipt = preflight(yaml.safe_load(path.read_text("utf-8")), path.parent)
    except (GateError, OSError, json.JSONDecodeError) as exc:
        print(f"cascade gate cannot judge this run: {exc}", file=sys.stderr)
        return 2
    text = json.dumps(receipt, indent=2)
    if args.receipt:
        Path(args.receipt).write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0 if receipt["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
