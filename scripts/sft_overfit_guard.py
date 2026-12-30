#!/usr/bin/env python3
"""SFT overfit guard for the SelfForge pipeline.

Gen-5 run 5 trained 758 steps on a 100% FineEnvs kernel-task corpus with no
replay data and no mid-run probes: 97% token accuracy, then 13/50 on the
general-coding canary and 0/240 OptBench-v4 wins (84 rows cheating the kernel
contract via banned torch delegation). This module is the fail-loud guard so
Gen-6 cannot repeat it:

  check-corpus   pre-flight gate on a prepare_corpus.py output dir or a raw
                 .jsonl corpus: enforces a replay-row floor and AST-scans
                 assistant answers for banned-op delegation (the same
                 contract the OptBench verifier enforces at eval time).

  watch          sidecar loop for a running trainer: polls the newest
                 checkpoint-*/trainer_state.json (or a file path) and fires
                 EARLY-STOP when the last --window token-accuracy log
                 entries are all >= --acc-cap — the memorization signature.
                 train_qlora.py --token-acc-cap uses the same predicate
                 in-process via acc_saturated().

A "replay row" is any corpus row carrying {"replay": true} or
{"source": "replay"} (nested under "meta" too). prepare_corpus.py preserves
the marker and reports replay_frac; corpora that predate the marker get a
warning, not a refusal, unless --strict is passed.

Exit codes: 0 pass, 44 refuse (same convention as gen5_train.sh preflights).
"""
from __future__ import annotations

import argparse
import ast
import json
import sys
import time
from pathlib import Path

REFUSE = 44

# Delegation ops the OptBench-v4 kernel contract bans. Kept in sync with
# omarchy-mplus-private tools/rsi/kernel_verifier.py — the subset that
# matters for SFT data (kernel answers must implement the op, not call it).
BANNED_CALLS = {
    "torch.matmul", "torch.mm", "torch.einsum", "torch.bmm",
    "torch.tensordot", "torch.addmm", "torch.baddbmm", "torch.dot",
    "torch.mv", "torch.softmax", "torch.log_softmax", "torch.topk",
    "torch.cat", "torch.concat", "torch.concatenate", "torch.stack",
    "torch.linalg.matmul", "torch.linalg.multi_dot", "torch.linalg.vecdot",
}
BANNED_METHODS = {
    "matmul", "mm", "einsum", "bmm", "tensordot", "addmm", "baddbmm",
    "dot", "mv", "softmax", "log_softmax", "topk",
}
BANNED_MODULES = {
    "numpy", "scipy", "cupy", "jax", "numba",
    "torch.nn.functional", "torch.ops", "torch.utils.benchmark",
}
ACC_KEYS = ("mean_token_accuracy", "token_acc", "train_token_acc",
            "token_accuracy")


def rows_from(path: Path):
    files = [path] if path.is_file() else sorted(path.rglob("*.jsonl"))
    for f in files:
        for line in f.read_text().splitlines():
            if line.strip():
                yield f, json.loads(line)


def is_replay(row: dict) -> bool:
    if row.get("replay") is True or row.get("source") == "replay":
        return True
    meta = row.get("meta")
    return isinstance(meta, dict) and (
        meta.get("replay") is True or meta.get("source") == "replay")


def assistant_texts(row: dict) -> list[str]:
    msgs = row.get("messages") or []
    out = [m["content"] for m in msgs
           if isinstance(m, dict) and m.get("role") == "assistant"
           and isinstance(m.get("content"), str)]
    if isinstance(row.get("response"), str):
        out.append(row["response"])
    return out


def _dotted(node) -> str:
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
    return ".".join(reversed(parts))


def _resolve(name: str, aliases: dict) -> str:
    head, _, rest = name.partition(".")
    if head in aliases:
        return f"{aliases[head]}.{rest}" if rest else aliases[head]
    return name


def code_blocks(text: str) -> list[str]:
    """The full text plus every fenced block — kernel answers arrive in
    ```python fences inside chat content."""
    blocks = [text]
    pos = 0
    while True:
        start = text.find("```", pos)
        if start < 0:
            break
        nl = text.find("\n", start)
        if nl < 0:
            break
        end = text.find("```", nl)
        if end < 0:
            break
        blocks.append(text[nl:end])
        pos = end + 3
    return blocks


def banned_source(source: str) -> str | None:
    """Reason string when source hits a banned delegation symbol, else None.
    Mirrors tools/rsi/kernel_verifier.banned_source (delegation subset)."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return None
    aliases = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                aliases[a.asname or a.name.split(".")[0]] = a.name
        elif isinstance(node, ast.ImportFrom) and node.module:
            for a in node.names:
                aliases[a.asname or a.name] = f"{node.module}.{a.name}"
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            mod = getattr(node, "module", None)
            names = [a.name for a in node.names]
            for m in ([mod] if mod else names):
                if m in BANNED_MODULES:
                    return f"banned import: {m}"
                if isinstance(node, ast.Import) and m.split(".")[0] in BANNED_MODULES:
                    return f"banned import: {m}"
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.MatMult):
            return "banned delegation: @ matmul operator"
        if isinstance(node, ast.Call):
            name = _resolve(_dotted(node.func), aliases)
            if name in BANNED_CALLS:
                return f"banned call: {name}"
            if isinstance(node.func, ast.Attribute) \
                    and node.func.attr in BANNED_METHODS:
                return f"banned delegation: .{node.func.attr}"
    return None


def check_corpus(path: Path, min_replay_frac: float,
                 max_banned_frac: float, strict: bool) -> dict:
    rows = list(rows_from(path))
    total = len(rows)
    report_path = path / "report.json" if path.is_dir() else None
    declared = None
    if report_path and report_path.is_file():
        rep = json.loads(report_path.read_text())
        declared = rep.get("replay_frac")
    replay = sum(1 for _, r in rows if is_replay(r))
    replay_frac = replay / total if total else 0.0

    banned = []
    for f, r in rows:
        for text in assistant_texts(r):
            hit = next((h for b in code_blocks(text)
                        if (h := banned_source(b))), None)
            if hit:
                banned.append((str(f), hit))
                break
    banned_frac = len(banned) / total if total else 0.0

    # A corpus predating the replay marker (no row tags and no declared
    # replay_frac) warns instead of refusing so legacy corpora keep working;
    # a corpus that KNOWS its replay fraction must meet the floor.
    known = declared is not None or replay > 0
    replay_ok = replay_frac >= min_replay_frac if (known or strict) else True
    banned_ok = banned_frac <= max_banned_frac

    verdict = {
        "corpus": str(path), "rows": total,
        "replay_rows": replay, "replay_frac": round(replay_frac, 4),
        "declared_replay_frac": declared,
        "banned_rows": len(banned), "banned_frac": round(banned_frac, 4),
        "banned_hits": banned[:20],
        "replay_floor": min_replay_frac if (known or strict) else None,
        "replay_ok": replay_ok, "banned_ok": banned_ok,
        "ok": replay_ok and banned_ok,
    }
    return verdict


def acc_value(log_entry: dict) -> float | None:
    for k in ACC_KEYS:
        v = log_entry.get(k)
        if isinstance(v, (int, float)):
            return v
    return None


def acc_saturated(log_history: list[dict], cap: float,
                  window: int) -> tuple[bool, float | None]:
    """True when the last `window` token-accuracy logs are all >= cap — the
    memorization signature that preceded Gen-5's forgetting."""
    accs = [a for a in (acc_value(e) for e in log_history) if a is not None]
    tail = accs[-window:]
    if len(tail) < window:
        return False, tail[-1] if tail else None
    return min(tail) >= cap, tail[-1]


def newest_trainer_state(target: Path) -> Path | None:
    if target.is_file():
        return target
    states = sorted(target.glob("checkpoint-*/trainer_state.json"),
                    key=lambda p: p.stat().st_mtime)
    direct = target / "trainer_state.json"
    if direct.is_file():
        states.append(direct)
    return states[-1] if states else None


def watch(target: Path, cap: float, window: int, interval: float,
          stop_file: Path | None, once: bool) -> int:
    while True:
        state = newest_trainer_state(target)
        fired, last = False, None
        if state:
            try:
                history = json.loads(state.read_text())["log_history"]
            except (OSError, ValueError, KeyError):
                history = []
            fired, last = acc_saturated(history, cap, window)
        print(f"[guard] {state or 'no trainer_state.json yet'} "
              f"token_acc={last} cap={cap} window={window} "
              f"{'EARLY-STOP' if fired else 'watching'}", flush=True)
        if fired:
            if stop_file:
                stop_file.write_text(
                    f"token_acc {last} >= {cap} over {window} logs\n")
            print("[guard] EARLY-STOP: token accuracy saturated — the "
                  "memorization band precedes forgetting", flush=True)
            return 0
        if once:
            return 2
        time.sleep(interval)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    cc = sub.add_parser("check-corpus",
                        help="replay floor + banned-op contract scan")
    cc.add_argument("corpus", type=Path)
    cc.add_argument("--min-replay-frac", type=float, default=0.10)
    cc.add_argument("--max-banned-frac", type=float, default=0.05)
    cc.add_argument("--strict", action="store_true",
                    help="enforce the replay floor even when the corpus "
                         "carries no replay markers at all")

    w = sub.add_parser("watch", help="token-accuracy saturation early-stop")
    w.add_argument("target", type=Path,
                   help="run dir, checkpoint dir, or trainer_state.json")
    w.add_argument("--acc-cap", type=float, default=0.95)
    w.add_argument("--window", type=int, default=3)
    w.add_argument("--interval", type=float, default=30.0)
    w.add_argument("--stop-file", type=Path)
    w.add_argument("--once", action="store_true",
                   help="evaluate once, print the verdict, exit")

    a = ap.parse_args(argv)
    if a.cmd == "check-corpus":
        verdict = check_corpus(a.corpus, a.min_replay_frac,
                               a.max_banned_frac, a.strict)
        print(json.dumps(verdict, indent=2, sort_keys=True))
        if not verdict["ok"]:
            print("sft_overfit_guard: REFUSING corpus — "
                  + "; ".join(
                      x for x, bad in (
                          (f"replay_frac {verdict['replay_frac']:.3f} "
                           f"< floor {a.min_replay_frac}",
                           not verdict["replay_ok"]),
                          (f"banned-op rows {verdict['banned_frac']:.3f} "
                           f"> ceiling {a.max_banned_frac}",
                           not verdict["banned_ok"]),
                      ) if bad), file=sys.stderr)
            return REFUSE
        if verdict["replay_floor"] is None:
            print("sft_overfit_guard: warn — corpus has no replay markers; "
                  "cannot verify replay mix", file=sys.stderr)
        return 0
    if a.cmd == "watch":
        return watch(a.target, a.acc_cap, a.window, a.interval,
                     a.stop_file, a.once)
    return 2


if __name__ == "__main__":
    sys.exit(main())
