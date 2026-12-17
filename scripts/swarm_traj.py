#!/usr/bin/env python3
"""Shared-board swarm trajectories -> SelfForge Gen-5/Gen-6 SFT rows.

Ports the capture-and-filter half of the SmolSwarm recipe (Hugging Face,
Dec 2026, https://huggingface.co/blog/smolswarm): run a small team of
weight-sharing agents on one task over a shared message board, keep the
trajectories that show real collaboration, and fine-tune on each member's
own perspective with the loss masked to that member's own turns.

The load-bearing result being ported: fine-tuning on solo trajectories
raised solo accuracy but cut Team@4 from 69.8% to 60.6% (Solo-SFT's agents
went silent 79% of the time); fine-tuning on filtered collaborative
trajectories improved BOTH solo and team accuracy. The collaboration
filter, not the correctness filter, is what makes the dataset work.

Input is a normalized ``swarm-session/1`` record, one per JSONL line, as a
runner adapter (pi-swarm, Legion, an omp harness) writes it:

    {
      "schema": "swarm-session/1",
      "session": "<run id>",
      "problem_id": "<task id for split-by-task>",
      "goal": "<the task text>",
      "context_window": 131072,
      "team_correct": true,
      "board": [ {"seq": 1, "ts": 0.0, "from": "a", "to": ["b"],
                  "kind": "message", "text": "@b ...", "ref": 0} ],
      "members": [ {
          "id": "a", "role": "worker",
          "final_answer": "42", "correct": true,
          "context_tokens": 90000,
          "events": [ ... the member's own view, in the order it saw it ... ]
      } ]
    }

Member event types (each becomes one chat message in the SFT row, except
``answer``, which is an analysis marker for revision detection):

    {"type": "assistant",   "text": "..."}                    own turn
    {"type": "tool_call",   "tool": "...", "args": ..., "call_id": "c1"}
    {"type": "tool_result", "tool": "...", "call_id": "c1",
     "text": "...", "is_error": false}                        environment
    {"type": "board_post",  "seq": 7, "from": "b", "text": "..."}
                                                            teammate's post as delivered
    {"type": "answer",      "value": "42"}                    declared current answer

Filters (the recipe's three axes; a kept trajectory passes all three):

  correctness   member.correct AND session.team_correct
  quality       no unmatched or errored tool calls, no >=3x repeated
                identical tool calls, no agreement posts the member never
                verified with a tool call, no answer changes after reading
                the board without an intervening tool call, and the
                trajectory fits the context window
  collaboration the member posted its final answer on the board, and the
                team had at least one interaction (a reply, a mention, or
                an answer revision after reading the board)

Not ported here, with reasons, in docs/swarm-distill.md: the swarm runner
itself, the derived-latency replay, and the GRPO team-reward stage.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

SCHEMA = "swarm-session/1"
OUT_SCHEMA = "swarm-sft/1"

# Tool names a board harness uses for talking to teammates (pi-swarm's
# post_message/read_board/swarm_wait, Legion's send/read equivalents).
BOARD_TOOLS = {"post_message", "read_board", "swarm_wait",
               "send_message", "wait_messages", "board_post", "board_read"}

# "Empty agreement": the member concurs with a teammate without ever
# checking the claim itself. Conservative stems only.
AGREE_RE = re.compile(
    r"\b(i agree|agree with|you'?re right|same answer|looks? (correct|right)|concur)\b",
    re.IGNORECASE)
MENTION_RE = re.compile(r"@([A-Za-z_][\w-]*)")
REPEAT_LIMIT = 3   # consecutive identical tool calls = a repetitive loop
CHARS_PER_TOKEN = 4  # rough estimate when context_tokens is absent


def read_sessions(path: Path) -> list[dict]:
    out = []
    for lineno, line in enumerate(Path(path).read_text().splitlines(), 1):
        if not line.strip():
            continue
        obj = json.loads(line)
        if obj.get("schema") != SCHEMA:
            raise ValueError(f"{path}:{lineno}: schema is {obj.get('schema')!r}, want {SCHEMA!r}")
        out.append(obj)
    return out


def _posts(session: dict, member_authored_only=True) -> list[dict]:
    ids = {m.get("id") for m in session.get("members", [])}
    posts = [p for p in session.get("board", []) if isinstance(p, dict)]
    if member_authored_only:
        posts = [p for p in posts if p.get("from") in ids]
    return posts


def board_stats(session: dict) -> dict:
    """SmolSwarm's collaboration dynamics, measured on one session.

    Returns messages per team, silent agents/team, reply rate on mentions,
    and the share of tool calls spent on board communication -- the five
    numbers the recipe tracks to tell real collaboration from parallel
    silence."""
    members = session.get("members", [])
    ids = [m.get("id") for m in members]
    posts = _posts(session)
    posted = {p.get("from") for p in posts}

    mentioned, answered = 0, 0
    for i, p in enumerate(posts):
        tos = set(p.get("to") or []) | (set(MENTION_RE.findall(p.get("text") or "")) & set(ids))
        tos -= {p.get("from")}
        if not tos:
            continue
        mentioned += 1
        later_authors = {q.get("from") for q in posts[i + 1:]}
        if tos & later_authors:
            answered += 1

    tool_calls = [e for m in members for e in m.get("events", [])
                  if isinstance(e, dict) and e.get("type") == "tool_call"]
    board_calls = sum(1 for e in tool_calls if e.get("tool") in BOARD_TOOLS)

    return {
        "posts": len(posts),
        "members": len(members),
        "silent_members": len([m for m in ids if m not in posted]),
        "silent_team": len(posts) == 0,
        "mentions": mentioned,
        "reply_rate": round(answered / mentioned, 4) if mentioned else None,
        "coordination_share": round(board_calls / len(tool_calls), 4) if tool_calls else None,
    }


def team_interactions(session: dict) -> int:
    """Collaboration events across the team: replies (ref), mentions (to or
    @id), and answer revisions a member made after a board post reached it."""
    ids = {m.get("id") for m in session.get("members", [])}
    n = 0
    for p in _posts(session):
        if p.get("ref"):
            n += 1
        tos = set(p.get("to") or []) | (set(MENTION_RE.findall(p.get("text") or "")) & ids)
        if tos - {p.get("from")}:
            n += 1
    for m in session.get("members", []):
        answers, saw_post = [], False
        for e in m.get("events", []):
            if not isinstance(e, dict):
                continue
            if e.get("type") == "board_post" and e.get("from") != m.get("id"):
                saw_post = True
            elif e.get("type") == "answer":
                if saw_post and answers and e.get("value") != answers[-1]:
                    n += 1
                answers.append(e.get("value"))
    return n


def _shared_answer(member: dict, session: dict) -> bool:
    """True when the member put its final answer on the board. Requiring
    this is what drops ~1/3 of correct trajectories in the recipe."""
    final = str(member.get("final_answer") or "")
    for p in _posts(session):
        if p.get("from") == member.get("id") and final and final in (p.get("text") or ""):
            return True
    return False


def quality_problems(member: dict, session: dict) -> list[str]:
    """Trajectory-quality drops: broken tool calls, repetitive loops, empty
    agreements, unverified answer changes, context overflow."""
    problems = set()
    events = [e for e in member.get("events", []) if isinstance(e, dict)]
    calls, results = {}, set()
    prev = None  # (tool, canonical args) of the last tool_call
    streak = 0
    for e in events:
        t = e.get("type")
        if t == "tool_call":
            key = (e.get("tool"), json.dumps(e.get("args"), sort_keys=True, default=str))
            calls[e.get("call_id") or len(calls)] = e
            streak = streak + 1 if key == prev else 1
            prev = key
            if streak >= REPEAT_LIMIT:
                problems.add("repetitive tool loop")
        elif t == "tool_result":
            cid = e.get("call_id")
            if cid in calls:
                calls.pop(cid)
            else:
                problems.add("tool result without call")
            if e.get("is_error"):
                problems.add("errored tool call")
            # A result does not break a repeat streak: a retry loop is
            # call -> result -> call -> result with identical calls.
        else:
            streak, prev = 0, None
    if calls:
        problems.add("unmatched tool call")

    # Agreements and answer changes are judged against verification: did a
    # real (non-board) tool call run between the board post and the act?
    answers = []
    last_post_idx = -1
    last_verify_idx = -1
    for i, e in enumerate(events):
        t = e.get("type")
        if t == "board_post" and e.get("from") != member.get("id"):
            last_post_idx = i
        elif t == "tool_call" and e.get("tool") not in BOARD_TOOLS:
            last_verify_idx = i
        elif t == "assistant" and AGREE_RE.search(e.get("text") or ""):
            if last_post_idx >= 0 and last_verify_idx < last_post_idx:
                problems.add("empty agreement")
        elif t == "answer":
            v = e.get("value")
            if answers and v != answers[-1] and last_post_idx >= 0 and last_verify_idx < last_post_idx:
                problems.add("unverified answer change")
            answers.append(v)

    window = session.get("context_window")
    if window:
        tok = member.get("context_tokens")
        if tok is None:
            tok = sum(len(str(e.get("text") or e.get("args") or ""))
                      for e in events) // CHARS_PER_TOKEN
        if tok > window:
            problems.add("over context window")
    return sorted(problems)


def trajectory_verdict(member: dict, session: dict) -> dict:
    """One member's keep/drop verdict. ``reasons`` names every axis that
    failed, so a drop report can count them like the recipe's Table does."""
    reasons = []
    if member.get("correct") is not True:
        reasons.append("agent not verified correct")
    if session.get("team_correct") is not True:
        reasons.append("team not verified correct")
    reasons.extend(quality_problems(member, session))
    if not _shared_answer(member, session):
        reasons.append("answer never shared on board")
    if team_interactions(session) == 0:
        reasons.append("no team interaction")
    return {"keep": not reasons, "reasons": reasons}


def sft_row(member: dict, session: dict) -> dict:
    """The member's perspective as a chat row. Every message carries
    ``loss``: 1 on the member's own turns (assistant text and its tool
    calls), 0 on the environment's (tool results and teammates' posts).
    The trainer masks loss to the 1s -- SmolSwarm's self-distillation rule
    that teammates' text is context, not target."""
    messages = [{"role": "user", "content": session.get("goal") or "", "loss": 0}]
    for e in member.get("events", []):
        if not isinstance(e, dict):
            continue
        t = e.get("type")
        if t == "assistant":
            messages.append({"role": "assistant", "content": e.get("text") or "", "loss": 1})
        elif t == "tool_call":
            messages.append({
                "role": "assistant", "content": None, "loss": 1,
                "tool_calls": [{"id": e.get("call_id"), "name": e.get("tool"),
                                "arguments": e.get("args")}]})
        elif t == "tool_result":
            messages.append({"role": "tool", "tool_call_id": e.get("call_id"),
                             "name": e.get("tool"), "content": e.get("text") or "", "loss": 0})
        elif t == "board_post" and e.get("from") != member.get("id"):
            messages.append({"role": "user",
                             "content": f"[board #{e.get('seq')} @{e.get('from')}] {e.get('text') or ''}",
                             "loss": 0})
        # "answer" and own "board_post" events are markers; the member's own
        # post already lives in its assistant text.
    return {"schema": OUT_SCHEMA, "problem_id": session.get("problem_id"),
            "session": session.get("session"), "member": member.get("id"),
            "messages": messages}


def build(sessions_path: Path, out_dir: Path) -> dict:
    """Filter a sessions file and write kept rows + a drop report."""
    sessions = read_sessions(sessions_path)
    kept, drops, stats = [], {}, []
    for s in sessions:
        stats.append(board_stats(s))
        for m in s.get("members", []):
            v = trajectory_verdict(m, s)
            if v["keep"]:
                kept.append(sft_row(m, s))
            for r in v["reasons"]:
                drops[r] = drops.get(r, 0) + 1
    out_dir.mkdir(parents=True, exist_ok=True)
    train = out_dir / "swarm_train.jsonl"
    with train.open("w") as f:
        for r in kept:
            f.write(json.dumps(r) + "\n")
    n = len(sessions)
    report = {
        "sessions": n,
        "member_trajectories": sum(len(s.get("members", [])) for s in sessions),
        "kept": len(kept),
        "drop_reasons": dict(sorted(drops.items(), key=lambda kv: -kv[1])),
        "mean_posts_per_team": round(sum(s["posts"] for s in stats) / n, 2) if n else 0,
        "silent_teams": sum(1 for s in stats if s["silent_team"]),
        "out": str(train),
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("sessions", type=Path, help="swarm-session/1 JSONL")
    ap.add_argument("-o", "--out", type=Path, required=True)
    args = ap.parse_args(argv)
    report = build(args.sessions, args.out)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
