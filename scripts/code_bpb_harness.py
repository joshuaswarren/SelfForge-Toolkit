#!/usr/bin/env python3
"""Code BPB harness: private files + recent diffs, 50/50, repo-level CIs.

Measures a model's loss on code in the shape Prime Intellect uses for its
internal benchmark: equal weight to predicting complete files from private
repositories and predicting very recent changes to public repositories given
the surrounding code (https://www.primeintellect.ai/pretraining). The combined
score is w * BPB(private files) + (1 - w) * BPB(recent diffs), w = 0.5, with
each side's BPB byte-weighted (sum nats over sum bytes).

Bootstrap confidence intervals resample whole repositories, not items: two
repos of the same codebase share style and history, so items are not
independent. A side with fewer than two repos is refused; a one-repo bootstrap
would redraw the same repo forever and report a zero-width interval.

Subcommands
    build   Assemble eval items from private trees and/or git history.
    score   Teacher-forced NLL of a local HF causal LM over the target bytes.
    report  BPB, bootstrap CIs and the per-repo table (stdlib only).

Item JSONL:   {"item_id", "repo", "side": "private_file" | "recent_diff",
               "context", "target"}
Record JSONL: {"item_id", "repo", "side", "nats", "bytes"}

Not shown: no real SelfForge model has been scored yet; the scorer has only
run against a stub model in tests.
"""
from __future__ import annotations

import argparse
import difflib
import json
import math
import random
import subprocess
from collections.abc import Collection, Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any, NamedTuple, TypedDict

SCHEMA = "code-bpb-harness/1"
SIDES = ("private_file", "recent_diff")
DEFAULT_BOOTSTRAPS = 2000
DEFAULT_SEED = 10815  # prepare_corpus's default seed
LN2 = math.log(2.0)
DEFAULT_MAX_FILE_BYTES = 100_000
DEFAULT_MIN_FILE_BYTES = 200
DEFAULT_SINCE_DAYS = 30
DEFAULT_MAX_COMMITS = 100

# ---------------------------------------------------------------------------
# JSONL


def read_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        for number, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"{path}:{number}: {e}") from e
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{number}: expected a JSON object")
            yield row


def _is_text(data: bytes) -> bool:
    return b"\0" not in data[:8192]


# ---------------------------------------------------------------------------
# build


def build_private(roots: Sequence[Path], *, max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
                  min_file_bytes: int = DEFAULT_MIN_FILE_BYTES) -> list[dict[str, str]]:
    """One item per text file under each root; the root is the repo."""
    items: list[dict[str, str]] = []
    for root in roots:
        repo = root.name
        for path in sorted(p for p in root.rglob("*") if p.is_file()):
            if any(part.startswith(".") for part in path.relative_to(root).parts):
                continue
            data = path.read_bytes()
            if not min_file_bytes <= len(data) <= max_file_bytes or not _is_text(data):
                continue
            items.append({"item_id": f"priv:{repo}:{path.relative_to(root)}", "repo": repo,
                          "side": "private_file", "context": "", "target": data.decode("utf-8")})
    return items


def _git(repo: Path, *args: str, text: bool = True) -> str:
    out = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, check=True)
    return out.stdout.decode("utf-8", errors="replace" if text else "surrogateescape")


def _changed_region(old: str, new: str) -> str:
    """The lines of `new` inside replace/insert opcodes, the change itself."""
    lines: list[str] = []
    for tag, _, _, j1, j2 in difflib.SequenceMatcher(None, old.splitlines(), new.splitlines()).get_opcodes():
        if tag in ("replace", "insert"):
            lines.extend(new.splitlines()[j1:j2])
    return "\n".join(lines) + "\n" if lines else ""


def build_git(roots: Sequence[Path], *, since_days: int = DEFAULT_SINCE_DAYS,
              max_commits: int = DEFAULT_MAX_COMMITS,
              max_file_bytes: int = DEFAULT_MAX_FILE_BYTES) -> list[dict[str, str]]:
    """One item per changed file in recent non-merge commits of each repo."""
    items: list[dict[str, str]] = []
    for root in roots:
        repo = root.name
        hashes = _git(root, "log", "--since", f"{since_days}.days", "--no-merges",
                      "--format=%H", f"--max-count={max_commits}").split()
        for ref in hashes:
            for line in _git(root, "diff-tree", "-r", "--no-commit-id", ref).splitlines():
                parts = line.split("\t", 1)
                if len(parts) != 2:
                    continue
                meta, path = parts
                status = meta.split()[4]
                if status not in ("M", "A"):
                    continue  # deletions, renames and type changes are skipped
                try:
                    old = _git(root, "show", f"{ref}^:{path}") if status == "M" else ""
                    new = _git(root, "show", f"{ref}:{path}")
                except subprocess.CalledProcessError:
                    continue
                if not old or len(new) > max_file_bytes or not _is_text(new.encode()):
                    continue
                target = _changed_region(old, new)
                if not target.strip():
                    continue
                items.append({"item_id": f"{repo}:{ref[:8]}:{path}", "repo": repo,
                              "side": "recent_diff", "context": old, "target": target})
    return items


# ---------------------------------------------------------------------------
# score


def _nats_of(model: Any, tokenizer: Any, item: Mapping[str, str], *, max_len: int) -> float:
    """Teacher-forced NLL in nats of `target` given `context` (or BOS)."""
    import torch
    from torch.nn import functional as F

    def encode(text: str) -> list[int]:
        ids = tokenizer(text, add_special_tokens=False)["input_ids"]
        if isinstance(ids, list) and ids and isinstance(ids[0], list):  # batched shape
            ids = ids[0]
        return list(map(int, ids))

    ctx, tgt = encode(item["context"]), encode(item["target"])
    if not tgt:
        raise ValueError(f"{item['item_id']}: target tokenizes to nothing")
    if ctx and len(ctx) + len(tgt) > max_len:
        ctx = ctx[-(max_len - len(tgt)):]
    if len(tgt) > max_len:
        raise ValueError(f"{item['item_id']}: target exceeds max_len={max_len}")
    if not ctx and getattr(tokenizer, "bos_token_id", None) is not None:
        ctx = [int(tokenizer.bos_token_id)]
    ids = torch.tensor([ctx + tgt], dtype=torch.long)
    ctx_len = len(ctx)
    with torch.no_grad():
        logits = model(ids).logits.float()
    # Position p predicts ids[p+1]; score the positions that land in the target.
    start = max(ctx_len - 1, 0)
    predictions, labels = logits[0, start:-1], ids[0, start + 1:]
    return float(F.cross_entropy(predictions, labels, reduction="sum"))


def score_items(model: Any, tokenizer: Any, items: Iterable[Mapping[str, Any]],
                *, max_len: int = 4096, log_every: int = 0) -> Iterator[dict[str, Any]]:
    model.eval()
    for index, item in enumerate(items, 1):
        nats = _nats_of(model, tokenizer, item, max_len=max_len)
        record = {"item_id": item["item_id"], "repo": item["repo"], "side": item["side"],
                  "nats": nats, "bytes": len(item["target"].encode("utf-8"))}
        yield record
        if log_every and index % log_every == 0:
            print(f"scored {index} items", flush=True)


# ---------------------------------------------------------------------------
# report


class _LossRecord(TypedDict):
    nats: float
    bytes: int


def load_records(rows: Iterable[Mapping[str, Any]]) -> dict[str, dict[str, dict[str, _LossRecord]]]:
    """Records -> {side: {repo: {item_id: record}}}, validated."""
    sides: dict[str, dict[str, dict[str, _LossRecord]]] = {s: {} for s in SIDES}
    for row in rows:
        side = row.get("side")
        if side not in SIDES:
            raise ValueError(f"side must be one of {SIDES}, got {side!r}")
        repo, item_id = row.get("repo"), row.get("item_id")
        if not isinstance(repo, str) or not repo or not isinstance(item_id, str) or not item_id:
            raise ValueError(f"record needs a repo and an item_id: {dict(row)}")
        nats, n_bytes = row.get("nats"), row.get("bytes")
        if not (isinstance(nats, (int, float)) and not isinstance(nats, bool) and math.isfinite(nats) and nats >= 0):
            raise ValueError(f"{item_id}: nats must be finite and >= 0, got {nats!r}")
        if type(n_bytes) is not int or n_bytes <= 0:
            raise ValueError(f"{item_id}: bytes must be a positive integer, got {n_bytes!r}")
        if item_id in sides[side].setdefault(repo, {}):
            raise ValueError(f"duplicate item_id {item_id!r}")
        sides[side][repo][item_id] = {"nats": float(nats), "bytes": n_bytes}
    for side, repos in sides.items():
        if len(repos) < 2:
            raise ValueError(f"{side} has {len(repos)} repo(s); bootstrap needs at least 2")
    return sides


class _RepoTotals(NamedTuple):
    nats: float
    n_bytes: int
    n_items: int


def _side_bpb(totals: Collection[_RepoTotals]) -> float:
    return sum(r.nats for r in totals) / (sum(r.n_bytes for r in totals) * LN2)


def _sample_bpb(repos: Mapping[str, _RepoTotals], names: Sequence[str], rng: random.Random) -> float:
    # Preserve the report's existing seeded draw order and one contribution
    # per sampled name, even when the RNG draws that name more than once.
    sampled = dict.fromkeys(rng.choice(names) for _ in names)
    return _side_bpb([repos[name] for name in sampled])


def bpb_report(sides: Mapping[str, Mapping[str, Mapping[str, _LossRecord]]], *,
               private_weight: float = 0.5, bootstraps: int = DEFAULT_BOOTSTRAPS,
               seed: int = DEFAULT_SEED) -> dict[str, Any]:
    """Point BPBs and repo-level bootstrap 95% CIs for each side and combined."""
    if not 0 < private_weight < 1:
        raise ValueError(f"private_weight must be in (0, 1), got {private_weight}")
    if bootstraps < 1:
        raise ValueError(f"bootstraps must be >= 1, got {bootstraps}")
    rng = random.Random(seed)
    # BPB is a ratio of totals, so rescanning individual records for every
    # draw isn't needed. Reduce once, then bootstrap only the repo totals.
    totals = {
        side: {name: _RepoTotals(sum(r["nats"] for r in items.values()),
                                 sum(r["bytes"] for r in items.values()), len(items))
               for name, items in repos.items()}
        for side, repos in sides.items()
    }
    names = {side: sorted(repos) for side, repos in totals.items()}
    stats = {
        side: {"bpb": _side_bpb(repos.values()), "n_repos": len(repos),
               "n_items": sum(r.n_items for r in repos.values()),
               "n_bytes": sum(r.n_bytes for r in repos.values())}
        for side, repos in totals.items()
    }
    combined_point = private_weight * stats["private_file"]["bpb"] + (1 - private_weight) * stats["recent_diff"]["bpb"]

    def one_draw() -> tuple[float, float]:
        left = _sample_bpb(totals["private_file"], names["private_file"], rng)
        right = _sample_bpb(totals["recent_diff"], names["recent_diff"], rng)
        return private_weight * left + (1 - private_weight) * right, left, right

    samples = [one_draw() for _ in range(bootstraps)]
    combined = sorted(s[0] for s in samples)
    left = sorted(s[1] for s in samples)
    right = sorted(s[2] for s in samples)

    def ci(values: list[float]) -> list[float]:
        return [values[math.floor(0.025 * bootstraps)], values[math.ceil(0.975 * bootstraps) - 1]]

    repos_rows = []
    for side in SIDES:
        for repo in names[side]:
            row = totals[side][repo]
            repos_rows.append({"side": side, "repo": repo, "items": row.n_items,
                               "bytes": row.n_bytes, "bpb": row.nats / (row.n_bytes * LN2)})
    return {
        "schema": SCHEMA,
        "settings": {"private_weight": private_weight, "bootstraps": bootstraps,
                     "seed": seed, "ci": "percentile bootstrap over repositories, 95%"},
        "sides": {side: {**stats[side], "ci95": ci(left if side == "private_file" else right)}
                  for side in SIDES},
        "combined": {"bpb": combined_point, "ci95": ci(combined)},
        "repos": repos_rows,
    }


# ---------------------------------------------------------------------------
# CLI


def cmd_build(args: argparse.Namespace) -> int:
    items = (build_private([Path(p) for p in args.private], max_file_bytes=args.max_file_bytes,
                           min_file_bytes=args.min_file_bytes) if args.private else [])
    items += (build_git([Path(p) for p in args.git], since_days=args.since_days,
                        max_commits=args.max_commits, max_file_bytes=args.max_file_bytes)
              if args.git else [])
    if not args.private and not args.git:
        args.parser.error("give at least one --private or --git repo")
    args.out.write_text("".join(json.dumps(i) + "\n" for i in items), encoding="utf-8")
    for side in SIDES:
        n = sum(i["side"] == side for i in items)
        print(f"{n} {side} items")
    return 0


def cmd_score(args: argparse.Namespace) -> int:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    kwargs: dict[str, Any] = {}
    if args.dtype:
        try:
            kwargs["torch_dtype"] = getattr(torch, args.dtype)
            model = AutoModelForCausalLM.from_pretrained(args.model, **kwargs)
        except TypeError:  # newer transformers renamed torch_dtype to dtype
            model = AutoModelForCausalLM.from_pretrained(args.model, dtype=getattr(torch, args.dtype))
    else:
        model = AutoModelForCausalLM.from_pretrained(args.model)
    model.to(device)
    items = [row for row in read_jsonl(args.items)
             if row.get("side") in SIDES and all(isinstance(row.get(k), str) for k in ("item_id", "repo", "context", "target"))]
    with args.out.open("w", encoding="utf-8") as out:
        for record in score_items(model, tokenizer, items, max_len=args.max_len, log_every=args.log_every):
            out.write(json.dumps(record) + "\n")
    print(f"wrote {len(items)} records -> {args.out}")
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    try:
        sides = load_records(read_jsonl(args.losses))
        report = bpb_report(sides, private_weight=args.private_weight,
                            bootstraps=args.bootstraps, seed=args.seed)
    except (OSError, ValueError) as e:
        args.parser.error(str(e))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    c = report["combined"]
    for side in SIDES:
        s = report["sides"][side]
        print(f"{side:14s} BPB {s['bpb']:8.4f}  95% CI [{s['ci95'][0]:8.4f}, {s['ci95'][1]:8.4f}]"
              f"  ({s['n_repos']} repos, {s['n_items']} items)")
    print(f"combined 50/50 BPB {c['bpb']:8.4f}  95% CI [{c['ci95'][0]:8.4f}, {c['ci95'][1]:8.4f}]")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Private-repo + recent-diff code BPB with repo-level CIs")
    sub = ap.add_subparsers(dest="command", required=True)

    b = sub.add_parser("build", help="assemble eval items")
    b.add_argument("--private", nargs="+", help="private repo trees (each root is one repo)")
    b.add_argument("--git", nargs="+", help="git repos whose recent diffs become items")
    b.add_argument("--since-days", type=int, default=DEFAULT_SINCE_DAYS)
    b.add_argument("--max-commits", type=int, default=DEFAULT_MAX_COMMITS)
    b.add_argument("--max-file-bytes", type=int, default=DEFAULT_MAX_FILE_BYTES)
    b.add_argument("--min-file-bytes", type=int, default=DEFAULT_MIN_FILE_BYTES)
    b.add_argument("--out", type=Path, required=True)
    b.set_defaults(func=cmd_build, parser=ap)

    s = sub.add_parser("score", help="teacher-forced NLL with a local HF model")
    s.add_argument("--model", required=True)
    s.add_argument("--items", type=Path, required=True)
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--device", help="default: cuda when available, else cpu")
    s.add_argument("--dtype", help="float32, bfloat16, ... (default: whatever from_pretrained picks)")
    s.add_argument("--max-len", type=int, default=4096)
    s.add_argument("--log-every", type=int, default=0)
    s.set_defaults(func=cmd_score, parser=ap)

    r = sub.add_parser("report", help="BPB + bootstrap CIs from score records")
    r.add_argument("--losses", type=Path, required=True)
    r.add_argument("--private-weight", type=float, default=0.5)
    r.add_argument("--bootstraps", type=int, default=DEFAULT_BOOTSTRAPS)
    r.add_argument("--seed", type=int, default=DEFAULT_SEED)
    r.add_argument("--out-dir", type=Path, required=True)
    r.set_defaults(func=cmd_report, parser=ap)

    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
