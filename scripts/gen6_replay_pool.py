#!/usr/bin/env python3
"""fp-data session dumps -> a {"messages": [...]} replay pool for gen6_dataset.py.

The fleet-trace SFT exports (fp-data sft-*.jsonl) carry messages in the
harness-native shape the strict ``gen6_dataset.replay_pool`` validator
refuses: ``content`` is a list of typed blocks (``text`` / ``thinking`` /
``toolCall`` / ``toolResult``) and tool output lives on a nonstandard
``toolResult`` role. This script flattens them into the plain
``{"role", "content"}`` message shape, windows each session into
episodes that end on an assistant answer, and writes one .jsonl pool
file — the file ``gen6_dataset.py --replay`` consumes.

Semantics:

* ``toolResult`` role -> ``tool`` role; its text blocks join into content.
* Assistant ``toolCall`` blocks -> a ``tool_calls`` list ONLY when the
  call carries a name; the exports stub name/arguments, so unnamed calls
  are dropped rather than taught as empty invocations.
* ``thinking`` blocks -> ``reasoning_content`` (kept or dropped later by
  the builder's --keep-reasoning, same as fresh data).
* A window closes at every assistant message with non-empty text —
  replay episodes must end on the answer. Windows are capped at
  ``--max-messages`` so a 960-turn session yields bounded rows the
  trainer's max_len survives; the final window is a tail slice, not a
  mid-session cut.

Rows that still fail ``gen5_dataset.episode_problem`` after conversion
are counted and dropped — the pool on disk is already valid.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import gen5_dataset as g5  # torch-free

SCHEMA = "gen6-replay-pool/1"
ROLE_MAP = {"toolResult": "tool"}


def _blocks_text(blocks: list) -> tuple[str, str]:
    """text parts joined, thinking parts joined — (text, reasoning)."""
    text, thinking = [], []
    for b in blocks:
        if not isinstance(b, dict):
            continue
        t = b.get("type")
        if t == "text" and isinstance(b.get("text"), str):
            text.append(b["text"])
        elif t == "thinking" and isinstance(b.get("text"), str):
            thinking.append(b["text"])
    return "\n".join(text), "\n".join(thinking)


def convert_message(m: dict) -> dict | None:
    """fp-data harness message -> {"role","content"} (+tool_calls), or None."""
    if not isinstance(m, dict):
        return None
    role = ROLE_MAP.get(m.get("role"), m.get("role"))
    if role not in g5.ROLES:
        return None
    content = m.get("content")
    reasoning = ""
    calls = []
    if isinstance(content, str):
        text = content
    elif isinstance(content, list):
        text, reasoning = _blocks_text(content)
        for b in content:
            if isinstance(b, dict) and b.get("type") == "toolCall" \
                    and b.get("name"):
                calls.append({"name": b["name"],
                              "arguments": b.get("arguments")})
    elif content is None and role == "tool":
        return None
    else:
        return None
    out = {"role": role, "content": text}
    if calls:
        out["tool_calls"] = calls
    if reasoning:
        out["reasoning_content"] = reasoning
    return out


def window_session(messages: list[dict], max_messages: int) -> list[list[dict]]:
    """Emit one episode per assistant answer — the full prefix up to it
    (multi-turn context is what replay teaches), tail-sliced to
    ``max_messages`` and opened on a user/system turn."""
    rows = []
    for i, m in enumerate(messages):
        if m["role"] == "assistant" and (m.get("content") or "").strip():
            window = messages[:i + 1]
            if len(window) > max_messages:
                window = window[-max_messages:]
                if window[0]["role"] not in ("user", "system"):
                    # a window must still open on a prompt — drop leading
                    # tool turns orphaned by the tail slice
                    j = next((k for k, x in enumerate(window)
                              if x["role"] in ("user", "system")), None)
                    if j is None:
                        continue
                    window = window[j:]
            rows.append(window)
    return rows


def build_pool(sources: list[Path], out: Path, *,
               max_messages: int = 40,
               max_rows_per_session: int = 5) -> dict:
    rows, seen = [], set()
    dropped = {"malformed_row": 0, "bad_episode": 0, "duplicate": 0}
    for src in sources:
        files = [src] if src.is_file() else sorted(src.glob("*.jsonl"))
        for f in files:
            for line in f.read_text().splitlines():
                if not line.strip():
                    continue
                try:
                    r = json.loads(line)
                except ValueError:
                    dropped["malformed_row"] += 1
                    continue
                if not isinstance(r.get("messages"), list):
                    dropped["malformed_row"] += 1
                    continue
                msgs = [convert_message(m) for m in r["messages"]]
                msgs = [m for m in msgs if m is not None]
                windows = window_session(msgs, max_messages)
                if not windows and msgs:
                    dropped["bad_episode"] += 1  # no assistant answer
                if len(windows) > max_rows_per_session:
                    # even spread across the session — long sessions must
                    # not dominate the pool with near-duplicate prefixes
                    n = len(windows)
                    windows = [windows[round(i * (n - 1)
                                             / (max_rows_per_session - 1))]
                               for i in range(max_rows_per_session)]
                for window in windows:
                    if g5.episode_problem(window):
                        dropped["bad_episode"] += 1
                        continue
                    key = hashlib.sha256(json.dumps(
                        [{"role": m["role"], "content": m["content"]}
                         for m in window],
                        sort_keys=True).encode()).hexdigest()
                    if key in seen:
                        dropped["duplicate"] += 1
                        continue
                    seen.add(key)
                    rows.append({"messages": window})
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    report = {"schema": SCHEMA, "sources": [str(s) for s in sources],
              "rows": len(rows), "dropped": dropped,
              "max_messages": max_messages,
              "max_rows_per_session": max_rows_per_session,
              "sha256": hashlib.sha256(out.read_bytes()).hexdigest()}
    (out.parent / "pool-report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n")
    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="fp-data session dumps -> gen6_dataset --replay pool")
    ap.add_argument("sources", nargs="+", type=Path,
                    help="session .jsonl files or dirs of them")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-messages", type=int, default=40,
                    help="episode window cap (default 40)")
    ap.add_argument("--max-rows-per-session", type=int, default=5,
                    help="windows kept per session, evenly spread "
                         "(default 5)")
    a = ap.parse_args(argv)
    print(json.dumps(build_pool(a.sources, a.out,
                                max_messages=a.max_messages,
                                max_rows_per_session=a.max_rows_per_session),
                     indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
