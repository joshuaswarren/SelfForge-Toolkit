#!/usr/bin/env python3
"""Distill verified refining-harness rollouts into SFT and RLVR replay batches (WB #303).

The loop (arXiv:2605.09998, Continual Harness): each iteration the policy rolls out K steps
through the refining harness; a pairwise process reward model scores every transition over a
sliding window; the lowest-reward windows are relabeled by a teacher (DAgger), and the model
learns from both the relabeled windows (soft SFT, weighted by how low the window scored) and
the verified policy steps (RLVR replay prompts). Because the loop never resets, every batch
carries the snapshot ids it was made from, so a bad iteration can be rolled back exactly.

Batches follow the Gen-5 contracts: SFT rows are ``{"messages": [...], "replay": false, ...}``
with a soft-SFT ``weight``, RLVR rows are ``gen5-task/1`` + ``rollouts`` (grouped by task for
GRPO) tagged ``{"replay": true}``, and every row carries ``provenance`` with the snapshot ids
it was made from. ``sft_overfit_guard`` and ``prepare_corpus`` read the same shapes.

What counts as verified:

* a policy step enters an RLVR prompt only when its own verifier result is ``true``;
* a window enters SFT only when a teacher relabeled it, the relabeled action is verified,
  and the window really was a low one (below the iteration's median window reward - that is
  what makes the teacher label a DAgger correction instead of imitation of good play).

The snapshot ledger is append-only and content-addressed; ``rollback`` restores an ancestor
snapshot into a directory and refuses anything that is not an ancestor of the current head.

Exit 0 when written, 44 when the inputs are refused. Tests:
``tests/test_wb303_harness_colearn.py``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import statistics
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fineenvs
import sft_overfit_guard as guard

SCHEMA = "wb303-colearn/1"
ROLLOUT_SCHEMA = "wb303-rollout/1"
REFUSE = 44
AXES = ("sft", "rlvr")
W_MIN = 0.2  # the soft-SFT weight never reaches 0: a relabel is still a demonstration


class Refused(ValueError):
    """The inputs cannot give batches that mean what they say."""


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    for n, line in enumerate(Path(path).read_text().splitlines(), 1):
        if line.strip():
            try:
                rows.append(json.loads(line))
            except ValueError as error:
                raise Refused(f"{path}:{n}: not JSON: {error}") from error
    return rows


def _digest(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


# ---- snapshots ------------------------------------------------------------------------------

@dataclass
class Snapshot:
    id: str
    kind: str
    parent: str | None
    iteration: int | None
    manifest_sha: str
    files: dict[str, str]


class SnapshotStore:
    """Append-only, content-addressed snapshots of harness/model/environment state.

    Layout under ``root``: ``ledger.jsonl`` (one row per snapshot, oldest first),
    ``objects/<sha256>`` (file contents), and nothing else. A snapshot id is the first
    16 hex digits of its manifest digest, so the same state never enters the ledger twice.
    """

    LEDGER = "ledger.jsonl"
    ID_LEN = 16

    def __init__(self, root: Path):
        self.root = Path(root)
        self.ledger_path = self.root / self.LEDGER
        self.objects = self.root / "objects"

    def rows(self) -> list[dict]:
        if not self.ledger_path.is_file():
            return []
        out = []
        for n, line in enumerate(self.ledger_path.read_text().splitlines(), 1):
            if line.strip():
                try:
                    out.append(json.loads(line))
                except ValueError as error:
                    raise Refused(f"{self.ledger_path}:{n}: not JSON: {error}") from error
        return out

    def head(self) -> str | None:
        rows = self.rows()
        return rows[-1]["id"] if rows else None

    def get(self, snapshot_id: str) -> Snapshot:
        for row in self.rows():
            if row["id"] == snapshot_id:
                return Snapshot(files=row["files"], **{k: row[k] for k in ("id", "kind", "parent", "iteration", "manifest_sha")})
        raise Refused(f"snapshot {snapshot_id} is not in {self.ledger_path}")

    def _manifest(self, dir: Path) -> dict[str, str]:
        files = {}
        for path in sorted(dir.rglob("*")):
            if path.is_symlink():
                raise Refused(f"{path}: snapshots store files, not symlinks")
            if path.is_file():
                files[path.relative_to(dir).as_posix()] = self._absorb(path)
        if not files:
            raise Refused(f"{dir}: nothing to snapshot")
        return files

    def _absorb(self, path: Path) -> str:
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        self.objects.mkdir(parents=True, exist_ok=True)
        object = self.objects / sha
        if not object.is_file():
            shutil.copyfile(path, object)
        return sha

    def snapshot(self, dir: Path, kind: str, iteration: int | None = None) -> Snapshot:
        if kind not in ("harness", "model", "env", "data"):
            raise Refused(f"kind must be harness, model, env or data, got {kind!r}")
        files = self._manifest(Path(dir))
        rows = self.rows()
        files_sha = _digest(files)
        if rows and rows[-1].get("files_sha") == files_sha:
            return self.get(rows[-1]["id"])  # an unchanged re-snapshot is the snapshot it names
        parent = rows[-1]["id"] if rows else None
        manifest_sha = _digest({"kind": kind, "parent": parent, "iteration": iteration, "files": files})
        snapshot_id = manifest_sha[: self.ID_LEN]
        row = {"schema": SCHEMA, "id": snapshot_id, "kind": kind, "parent": parent,
               "iteration": iteration, "manifest_sha": manifest_sha, "files_sha": files_sha, "files": files}
        with self.ledger_path.open("a") as fh:
            fh.write(json.dumps(row) + "\n")
        return self.get(snapshot_id)

    def chain(self, snapshot_id: str) -> list[Snapshot]:
        """The snapshot and its ancestors, oldest first. Refuses a broken or cyclic chain."""
        seen, chain = set(), []
        current: str | None = snapshot_id
        while current:
            if current in seen:
                raise Refused(f"snapshot chain loops at {current}")
            seen.add(current)
            snap = self.get(current)
            chain.append(snap)
            current = snap.parent
        return list(reversed(chain))

    def rollback(self, snapshot_id: str, into: Path) -> Snapshot:
        """Restore a snapshot into an empty directory. The target must be an ancestor of the
        current head (the head itself restores unchanged); nothing is deleted from the store."""
        chain = self.chain(snapshot_id)  # unknown ids are refused here, before anything else
        head = self.head()
        if head is not None and snapshot_id not in [snap.id for snap in self.chain(head)]:
            raise Refused(f"{snapshot_id} is not an ancestor of the head {head}; rollback would fork the loop")
        into = Path(into)
        if into.exists() and any(into.iterdir()):
            raise Refused(f"{into} is not empty")
        into.mkdir(parents=True, exist_ok=True)
        for rel, sha in chain[-1].files.items():
            object = self.objects / sha
            if not object.is_file():
                raise Refused(f"object {sha} for {rel} is missing from the store")
            dest = into / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(object, dest)
        return chain[-1]


# ---- window scoring ------------------------------------------------------------------------

@dataclass
class Window:
    task_id: str
    start: int
    stop: int  # exclusive
    reward: float
    steps: list[dict]


def windows(rollout: Mapping[str, Any], size: int) -> list[Window]:
    """Sliding windows of ``size`` steps, one per start. Every step needs a PRM score."""
    steps = rollout.get("steps")
    if not isinstance(steps, list) or not steps:
        raise Refused(f"{rollout.get('task_id')} iteration {rollout.get('iteration')}: no steps")
    for i, step in enumerate(steps):
        score = step.get("prm")
        if not isinstance(score, (int, float)) or isinstance(score, bool) or not math.isfinite(score):
            raise Refused(f"{rollout.get('task_id')} iteration {rollout.get('iteration')} step {i}: "
                          "no finite PRM score; the process reward model must score every transition")
    return [Window(str(rollout["task_id"]), i, min(i + size, len(steps)),
                   statistics.fmean(s["prm"] for s in steps[i:i + size]), steps[i:i + size])
            for i in range(len(steps))]


def median_window_reward(rolls: Sequence[Window]) -> float:
    if not rolls:
        raise Refused("no windows to score")
    return statistics.median(w.reward for w in rolls)


# ---- the build ------------------------------------------------------------------------------

def _soft_weight(window_reward: float, median: float, w_min: float) -> float:
    """Low reward means the teacher has more to teach: the weight rises towards 1."""
    denom = median if median > 0 else 1.0  # a full-zero iteration weights every relabel at the floor
    return round(min(1.0, max(w_min, 1.0 - window_reward / denom)), 4)


def _teacher_action(label: Mapping[str, Any]) -> str:
    action = label.get("action")
    if not isinstance(action, str) or not action.strip():
        raise Refused("a teacher label without an action cannot be distilled")
    return action


def build(rollouts: Sequence[Mapping[str, Any]], labels: Sequence[Mapping[str, Any]],
          tasks: Sequence[Mapping[str, Any]], store: SnapshotStore, *, window_size: int = 8,
          w_min: float = W_MIN, iteration: int | None = None) -> dict[str, Any]:
    """The DAgger + PRM co-learning build. Returns the report and the two batches."""
    if window_size < 1:
        raise Refused(f"window_size must be at least 1, got {window_size}")
    if not 0 <= w_min < 1:
        raise Refused(f"w_min must be below 1 and not negative, got {w_min}")
    labels_by_key = {}
    for label in labels:
        key = (str(label["task_id"]), int(label["window_start"]))
        if key in labels_by_key:
            raise Refused(f"two teacher labels for {key}")
        labels_by_key[key] = label
    tasks_by_id = {}
    for task in tasks:
        if task.get("schema") != fineenvs.TASK_SCHEMA:
            raise Refused(f"{task.get('task_id')}: RLVR prompts need {fineenvs.TASK_SCHEMA} task records")
        try:
            fineenvs.check_task(task)
        except ValueError as error:
            raise Refused(str(error)) from error
        tasks_by_id[str(task["task_id"])] = task
    if not rollouts:
        raise Refused("the build produced no rows; nothing to distill")
    all_windows, per_rollout = [], {}
    for index, rollout in enumerate(rollouts):
        if rollout.get("schema") != ROLLOUT_SCHEMA:
            raise Refused(f"{rollout.get('task_id')}: rollouts need {ROLLOUT_SCHEMA}")
        snap = rollout.get("snapshot_id")
        if not isinstance(snap, str) or not snap:
            raise Refused(f"{rollout.get('task_id')}: a rollout without snapshot_id has no provenance")
        store.get(snap)  # strict: the snapshot must be in the ledger
        wins = windows(rollout, window_size)
        # the rollout id keeps two same-task iterations of one round from overwriting each other
        per_rollout[(str(rollout["task_id"]), int(rollout["iteration"]), index)] = (rollout, wins)
        all_windows += wins
    median = median_window_reward(all_windows)

    sft, sft_dropped = [], {"unlabeled": 0, "not_low": 0, "teacher_unverified": 0, "no_task": 0}
    rlvr, rlvr_seen = [], set()
    for (task_id, it, _), (rollout, wins) in sorted(per_rollout.items()):
        snap = store.get(rollout["snapshot_id"])
        teacher_snap = rollout.get("teacher_snapshot_id")
        teacher_snap = store.get(teacher_snap) if teacher_snap else None
        for win in wins:
            label = labels_by_key.get((win.task_id, win.start))
            if label is None:
                sft_dropped["unlabeled"] += 1
                continue
            if win.reward >= median:
                sft_dropped["not_low"] += 1  # a teacher label on a good window is imitation, not DAgger
                continue
            if label.get("verified") is not True:
                sft_dropped["teacher_unverified"] += 1
                continue
            task = tasks_by_id.get(task_id)
            if task is None:
                sft_dropped["no_task"] += 1
                continue
            provenance = {"iteration": it, "window": [win.start, win.stop],
                          "window_reward": win.reward, "median_window_reward": median,
                          "snapshots": {"policy": snap.id, "teacher": teacher_snap.id if teacher_snap else None},
                          "batch_sha": _digest({"w": win.reward, "label": label.get("sha256", "")})}
            sft.append({"schema": SCHEMA, "task_id": task_id, "messages": [
                {"role": "system", "content": str(task["prompt"][0]["content"])},
                {"role": "user", "content": json.dumps(win.steps, sort_keys=True)},
                {"role": "assistant", "content": _teacher_action(label)},
            ], "weight": _soft_weight(win.reward, median, w_min), "replay": False,
                "reasoning_effort": "xhigh", "provenance": provenance})
        # RLVR replay prompts: only the steps the verifier passed, grouped by task for GRPO
        task = tasks_by_id.get(task_id)
        verified = [s for s in rollout["steps"] if s.get("verified") is True]
        if task and verified:
            key = task_id
            if key in rlvr_seen:
                raise Refused(f"two rollouts for {key} in one build; GRPO groups would mix iterations")
            rlvr_seen.add(key)
            messages = []
            for s in verified:
                messages += [{"role": "user", "content": s["obs"]},
                             {"role": "assistant", "content": s["action"]}]
            rlvr.append({**task, "replay": True, "rollouts": [{
                "schema": fineenvs.TRAJ_SCHEMA, "task_id": task_id, "policy": rollout.get("policy"),
                "messages": messages,
                "rewards": [1.0 if s.get("verified") else 0.0 for s in verified],
                "prm": [s["prm"] for s in verified], "iteration": it,
                "provenance": {"snapshots": {"policy": snap.id}}, "source": {
                    "dataset": "wb303-harness-colearn", "revision": str(rollout.get("policy_revision") or ""),
                    "rollout_id": str(rollout.get("id") or ""),
                    "policy_revision": str(rollout.get("policy_revision") or "")}}]})
    report = {"schema": SCHEMA, "iteration": iteration, "window_size": window_size, "w_min": w_min,
              "median_window_reward": median, "sft_rows": len(sft), "rlvr_tasks": len(rlvr),
              "sft_dropped": sft_dropped, "w_range": [min((r["weight"] for r in sft), default=0.0),
                                                       max((r["weight"] for r in sft), default=0.0)]}
    if not sft and not rlvr:
        raise Refused("the build produced no rows; nothing to distill")
    for row in sft:
        # an SFT row is fresh data: the replay tag belongs on the RLVR prompts
        if guard.is_replay(row) or not 0 < row["weight"] < 1 + 1e-9:
            raise Refused(f"internal error: SFT row for {row['task_id']} is mis-tagged or out of weight range")
    for prompt in rlvr:
        if not guard.is_replay(prompt) or not prompt["rollouts"]:
            raise Refused(f"internal error: RLVR prompt for {prompt['task_id']} lost its replay tag or its rollouts")
    return {"report": report, "sft": sft, "rlvr": rlvr}


# ---- trainer hook ---------------------------------------------------------------------------

class ColearnHook:
    """The call a trainer makes between iterations. ``after_iteration`` scores, distills and
    snapshots; ``rollback_to`` restores the state an earlier iteration ran from."""

    def __init__(self, store: SnapshotStore, out: Path):
        self.store, self.out = store, Path(out)

    def after_iteration(self, *, iteration: int, policy_rollouts: Sequence[Mapping[str, Any]],
                        labels: Sequence[Mapping[str, Any]], tasks: Sequence[Mapping[str, Any]],
                        harness_dir: Path | None = None, model_dir: Path | None = None,
                        env_dir: Path | None = None, window_size: int = 8, w_min: float = W_MIN) -> dict[str, Any]:
        ids = {kind: (self.store.snapshot(dir, kind, iteration).id if dir else None)
               for kind, dir in (("harness", harness_dir), ("model", model_dir), ("env", env_dir))}
        enriched = []
        for rollout in policy_rollouts:
            row = dict(rollout)
            row["iteration"] = iteration
            row["snapshot_id"] = ids["harness"]  # the hook owns the provenance: the harness it just snapshotted
            enriched.append(row)
        result = build(enriched, labels, tasks, self.store, window_size=window_size, w_min=w_min, iteration=iteration)
        batch_dir = self.out / f"iteration-{iteration:04d}"
        if batch_dir.exists():
            raise Refused(f"{batch_dir} exists already; one build per iteration")
        batch_dir.mkdir(parents=True)
        for name, rows in (("sft.jsonl", result["sft"]), ("rlvr.jsonl", result["rlvr"])):
            with (batch_dir / name).open("w") as fh:
                for row in rows:
                    fh.write(json.dumps(row) + "\n")
        receipt = {**result["report"], "snapshots": ids, "batch_dir": str(batch_dir)}
        (batch_dir / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
        return receipt

    def rollback_to(self, iteration: int, into: Path, kind: str = "harness") -> Snapshot:
        candidates = [row["id"] for row in self.store.rows() if row.get("iteration") == iteration and row["kind"] == kind]
        if not candidates:
            raise Refused(f"no {kind} snapshot for iteration {iteration}")
        return self.store.rollback(candidates[-1], into)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="DAgger + PRM co-learning batches with snapshot provenance (WB #303)")
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("snapshot", help="snapshot a state directory into the ledger")
    for flag in ("--dir", "--snapshots"):
        p.add_argument(flag, type=Path, required=True)
    p.add_argument("--kind", required=True, choices=("harness", "model", "env", "data"))
    p.add_argument("--iteration", type=int)
    p = sub.add_parser("rollback", help="restore an ancestor snapshot into an empty directory")
    p.add_argument("--snapshots", type=Path, required=True)
    p.add_argument("--to", required=True, help="the snapshot id to restore")
    p.add_argument("--into", type=Path, required=True)
    p = sub.add_parser("build", help="distill one iteration into SFT and RLVR replay batches")
    for flag in ("--rollouts", "--labels", "--tasks", "--snapshots", "--sft-out", "--rlvr-out"):
        p.add_argument(flag, type=Path, required=True)
    p.add_argument("--window-size", type=int, default=8)
    p.add_argument("--w-min", type=float, default=W_MIN)
    p.add_argument("--iteration", type=int)
    args = ap.parse_args(argv)
    try:
        store = SnapshotStore(args.snapshots)
        if args.command == "snapshot":
            print(json.dumps({"id": store.snapshot(args.dir, args.kind, args.iteration).id}))
        elif args.command == "rollback":
            print(json.dumps({"restored": store.rollback(args.to, Path(args.into)).id}))
        else:
            result = build(read_jsonl(args.rollouts), read_jsonl(args.labels), read_jsonl(args.tasks), store,
                           window_size=args.window_size, w_min=args.w_min, iteration=args.iteration)
            for path, rows in ((args.sft_out, result["sft"]), (args.rlvr_out, result["rlvr"])):
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("w") as fh:
                    for row in rows:
                        fh.write(json.dumps(row) + "\n")
            print(json.dumps(result["report"], indent=2))
    except (Refused, OSError) as error:
        print(json.dumps({"refused": str(error)}))
        return REFUSE
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
