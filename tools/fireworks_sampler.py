#!/usr/bin/env python3
"""Budget Fireworks Inkling 2 Small (594B) rollout requests across restarts.

    python3 tools/fireworks_sampler.py --max-rollouts 300 --status
    python3 tools/fireworks_sampler.py --max-rollouts 300 --sampler-cmd 'python3 my_sampler.py' < requests.jsonl

Use the same --session file for every worker sharing a budget. Its ceiling is
fixed on creation. No requests at or after 2027-01-07 00:00 UTC.

By default only print the quota. For sampling, supply a trusted, separately
authorized command that performs ONE rollout per invocation, without retries
or batching. It reads one JSON object (teacher and request) on stdin and writes
one JSON result on stdout. Results go to stdout as JSONL and the session
summary to stderr.

This is a local request ceiling, not billing authorization. Free training does
not grant free sampling; this tool never uses FireworksFreeClient or its key.
"""
from __future__ import annotations

import argparse
from collections.abc import Callable, Iterable, Iterator
from contextlib import closing
import json
import os
from pathlib import Path
import shlex
import sqlite3
import subprocess
import sys
from typing import TypeVar

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from selfforge.fireworks_free import FIREWORKS_FREE_PROMO_END, free_promo_active  # noqa: E402
from selfforge.teacher_rollout_verifier import INKLING_2_SMALL_594B_MODEL  # noqa: E402

MAX_ROLLOUTS = 300
DEFAULT_SESSION = ROOT / "runs" / "fireworks-594b.sqlite3"
Request = TypeVar("Request")
Result = TypeVar("Result")


class RolloutSession:
    """One durable budget. Count attempts, including timeouts of unknown outcome."""

    def __init__(self, db: sqlite3.Connection, max_rollouts: int | None = None):
        limit = MAX_ROLLOUTS if max_rollouts is None else max_rollouts
        if type(limit) is not int or not 0 <= limit <= MAX_ROLLOUTS:
            raise ValueError(f"--max-rollouts must be between 0 and {MAX_ROLLOUTS}")
        self.db = db
        with db:
            db.execute(f"""CREATE TABLE IF NOT EXISTS budget (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                max_rollouts INTEGER NOT NULL CHECK (max_rollouts BETWEEN 0 AND {MAX_ROLLOUTS}),
                used INTEGER NOT NULL DEFAULT 0 CHECK (used BETWEEN 0 AND max_rollouts)
            )""")
            db.execute("INSERT OR IGNORE INTO budget (id, max_rollouts) VALUES (1, ?)", (limit,))
            self.limit = db.execute("SELECT max_rollouts FROM budget").fetchone()[0]
            if max_rollouts is not None and self.limit != limit:
                raise ValueError(f"session already has --max-rollouts {self.limit}")

    def status(self) -> dict:
        used = self.db.execute("SELECT used FROM budget").fetchone()[0]
        expired = not free_promo_active()
        return {
            "teacher": INKLING_2_SMALL_594B_MODEL,
            "max_rollouts": self.limit,
            "used": used,
            "remaining": 0 if expired else self.limit - used,
            "expires_at": f"{FIREWORKS_FREE_PROMO_END}T00:00:00Z",
            "expired": expired,
        }

    def sample(self, requests: Iterable[Request], send: Callable[[Request], Result]) -> Iterator[Result]:
        pending = iter(requests)
        while self.status()["remaining"]:
            try:
                request = next(pending)
            except StopIteration:
                return
            # Input can block. Reserve atomically against other workers and
            # commit before dispatch so a crash cannot refund a sent request.
            with self.db:
                self.db.execute("BEGIN IMMEDIATE")
                if not free_promo_active():
                    return
                reserved = self.db.execute("UPDATE budget SET used = used + 1 WHERE used < max_rollouts")
            # A slow commit can cross midnight. Never dispatch that last slot.
            if reserved.rowcount != 1 or not free_promo_active():
                return
            yield send(request)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--session", type=Path, default=DEFAULT_SESSION, help="shared SQLite session file")
    parser.add_argument("--max-rollouts", type=int, help="session ceiling (default and hard limit: 300)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--status", action="store_true", help="show remaining quota only (default)")
    mode.add_argument("--sampler-cmd", help="one-shot sampler command, invoked without a shell")
    args = parser.parse_args(argv)
    try:
        args.session.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(args.session)) as db:
            session = RolloutSession(db, args.max_rollouts)
            if args.sampler_cmd is None:
                print(json.dumps(session.status()))
                return 0
            command = shlex.split(args.sampler_cmd)
            if not command:
                parser.error("--sampler-cmd must name a command")

            env = os.environ.copy()
            env.pop("FIREWORKS_FREE_API_KEY", None)

            def payloads() -> Iterator[str]:
                for line in sys.stdin:
                    yield json.dumps({"teacher": INKLING_2_SMALL_594B_MODEL, "request": json.loads(line)})

            def send(payload: str) -> object:
                result = subprocess.run(
                    command, input=payload, text=True, stdout=subprocess.PIPE, check=True, env=env
                )
                return json.loads(result.stdout)

            try:
                for result in session.sample(payloads(), send):
                    print(json.dumps(result), flush=True)
            finally:
                print(json.dumps(session.status()), file=sys.stderr)
    except (OSError, ValueError, sqlite3.Error, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
