"""FineEnvs (hf.co/FineEnvs) -> SelfForge Gen-5 RL records.

Loads four FineEnvs task sources and the multi-harness teacher rollouts
into two JSONL record shapes that the Gen-5 MOPD and GRPO code consumes.

Sources (pinned revisions in ``SOURCES``):

  * multiharness       SmolDataEnvs-harbor-train / -test (data-analysis agent
                       tasks run through four harnesses: codex, claude-code,
                       opencode, mini-swe-agent)
  * pr_runtime         repo2rlenv-pr-runtime (real GitHub PRs, graded by
                       running fail-to-pass / pass-to-pass tests)
  * equivalence_tests  repo2rlenv-equivalence-tests
  * lean               openai-math (Lean 4 theorems, graded by Comparator)
  * rollouts           qwen38-27b-harbor-rollouts (Qwen3.8-27B teacher
                       rollouts on the multiharness train tasks)

Every Harbor task set stores its prompt in ``tasks/<dir>/instruction.md``
and per-task facts in ``manifest.parquet`` or ``manifest.json``; only
those files are fetched. Running a task's verifier (Docker / Lean) is the
trainer's job, not this loader's.

Record shapes
-------------
``gen5-task/1`` -- one GRPO prompt::

    {"schema": "gen5-task/1", "task_id": "<family>/<task_dir>",
     "family": ..., "split": "train" | "heldout",
     "prompt": [{"role": "user", "content": <instruction.md>}],
     "verifier": {"kind": "harbor", ...family fields...},
     "validated": true | false | null,   # null = source publishes no check
     "difficulty": str | null,
     "source": {"dataset", "revision", "path"}}

``gen5-traj/1`` -- one finished rollout::

    {"schema": "gen5-traj/1", "task_id": "multiharness/<task_dir>",
     "family": "multiharness", "policy": <teacher model>, "harness": ...,
     "messages": [OpenAI chat messages, ending with the final assistant turn],
     "reward": float in [0, 1], "selection": "success_only",
     "source": {"dataset", "revision", "rollout_id", "policy_revision"}}

Group trajectories by ``task_id`` for GRPO. The published rollouts are
success-only (every ``correctness`` is 1.0) with one rollout per task per
harness, so every GRPO group they form is zero-variance: use them as MOPD
teacher demonstrations, and sample fresh groups from the task records for
GRPO.

Split comes from the dataset id, never from the Hugging Face viewer, which
labels every Harbor set (including the train set) as split "test".
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

TASK_SCHEMA = "gen5-task/1"
TRAJ_SCHEMA = "gen5-traj/1"

# dataset id -> (family, split, pinned revision)
SOURCES = {
    "FineEnvs/SmolDataEnvs-harbor-train":
        ("multiharness", "train", "588744be728257abfb8d4984ec8fab2acbd1f7e1"),
    "FineEnvs/SmolDataEnvs-harbor-test":
        ("multiharness", "heldout", "607665fff01d8fd80936470e57b73d8528753532"),
    "FineEnvs/repo2rlenv-pr-runtime":
        ("pr_runtime", "train", "abade24929575ad10549108f51c681c96b32a667"),
    "FineEnvs/repo2rlenv-equivalence-tests":
        ("equivalence_tests", "train", "507e71b806c4533159a70bec05f92a430389e744"),
    "FineEnvs/openai-math":
        ("lean", "train", "d7056fd31c19fd1a0aed0a0bc3e99026d412b2ca"),
}
ROLLOUTS = "FineEnvs/qwen38-27b-harbor-rollouts"
ROLLOUTS_REVISION = "e96915b0a095850f73351806148f3435a3d68bc5"
HARNESSES = ("codex", "claude-code", "opencode", "mini-swe-agent")

TASK_FILES = ["manifest.parquet", "manifest.json", "test_verified.txt",
              "tasks/*/instruction.md"]


# ---------------- task records ----------------

def task_record(dataset: str, revision: str, task_dir: str, instruction: str,
                verifier: dict, validated: bool | None,
                difficulty: str | None) -> dict:
    family, split, _ = SOURCES[dataset]
    rec = {"schema": TASK_SCHEMA, "task_id": f"{family}/{task_dir}",
           "family": family, "split": split,
           "prompt": [{"role": "user", "content": instruction}],
           "verifier": verifier, "validated": validated,
           "difficulty": difficulty,
           "source": {"dataset": dataset, "revision": revision,
                      "path": f"tasks/{task_dir}"}}
    check_task(rec)
    return rec


def check_task(rec: dict) -> None:
    """Reject a task whose instruction.md is blank (split and validated are
    built from SOURCES and the manifest readers, so they are always legal)."""
    if not rec["prompt"][0]["content"].strip():
        raise ValueError(f"{rec['task_id']}: empty instruction")


def _parquet_rows(path: Path) -> list[dict]:
    import pyarrow.parquet as pq
    return pq.read_table(path).to_pylist()


def _opt_str(v) -> str | None:
    return None if v is None or v == "" else str(v)


def _multiharness_facts(root: Path, split: str):
    verified = None
    if split == "heldout":
        verified = set((root / "test_verified.txt").read_text().split())
    for row in _parquet_rows(root / "manifest.parquet"):
        d = row["task_dir"]
        yield (d, {"kind": "harbor", "reward_mode": row["reward_mode"],
                   "answer": row["gold_answer"]},
               None if verified is None else d in verified,
               _opt_str(row.get("difficulty_tier")))


def _lean_facts(root: Path, split: str):
    for row in _parquet_rows(root / "manifest.parquet"):
        yield (row["task"], {"kind": "harbor", "grader": "lean-comparator"},
               row["oracle_result"] == "accepted", None)


def _repo2rlenv_facts(root: Path, split: str):
    for t in json.loads((root / "manifest.json").read_text())["tasks"]:
        v = t.get("validation")
        ok = (None if v is None else
              bool(v.get("resolved")) and v.get("oracle_reward") == 1.0)
        yield (t["task_id"], {"kind": "harbor",
                              "reward_kinds": list(t["reward_kinds"])},
               ok, _opt_str(t.get("difficulty")))


FACTS = {"multiharness": _multiharness_facts, "lean": _lean_facts,
         "pr_runtime": _repo2rlenv_facts,
         "equivalence_tests": _repo2rlenv_facts}


def load_tasks(dataset: str, root: Path, revision: str | None = None) -> list[dict]:
    """Task records from a local snapshot of ``dataset`` at ``root``."""
    family, split, pinned = SOURCES[dataset]
    rev = revision or pinned
    out = []
    for task_dir, verifier, validated, difficulty in FACTS[family](root, split):
        inst = (root / "tasks" / task_dir / "instruction.md").read_text()
        out.append(task_record(dataset, rev, task_dir, inst, verifier,
                               validated, difficulty))
    return out


# ---------------- trajectory records ----------------

def traj_record(row: dict, revision: str) -> dict:
    nodes = json.loads(row["conversations_json"])
    # One node per model request; the last request's context plus its
    # output is the whole episode (earlier nodes re-render tool turns).
    rec = {"schema": TRAJ_SCHEMA,
           "task_id": f"multiharness/{row['task_id']}",
           "family": "multiharness", "policy": row["teacher_model"],
           "harness": row["harness"], "messages": nodes[-1]["messages"],
           "reward": float(row["correctness"]), "selection": "success_only",
           "source": {"dataset": ROLLOUTS, "revision": revision,
                      "rollout_id": row["rollout_id"],
                      "policy_revision": row["teacher_revision"]}}
    check_traj(rec)
    return rec


def check_traj(rec: dict) -> None:
    """Reject a trajectory a trainer would mis-score."""
    rid = rec["source"].get("rollout_id", "?")
    if not 0.0 <= rec["reward"] <= 1.0:  # also false for NaN
        raise ValueError(f"{rid}: reward must be a finite float in [0, 1]")
    msgs = rec.get("messages") or []
    if not any(m.get("role") == "user" for m in msgs):
        raise ValueError(f"{rid}: no user message")
    if msgs[-1].get("role") != "assistant":
        raise ValueError(f"{rid}: episode does not end with an assistant turn")


def load_trajectories(root: Path, harnesses=HARNESSES,
                      revision: str = ROLLOUTS_REVISION) -> list[dict]:
    out = []
    for h in harnesses:
        for f in sorted((root / "data" / h).glob("train-*.parquet")):
            out.extend(traj_record(row, revision) for row in _parquet_rows(f))
    return out


def drop_heldout(trajs: list[dict], tasks: list[dict]) -> tuple[list[dict], int]:
    """Remove rollouts whose task is held out, so they never reach training."""
    held = {t["task_id"] for t in tasks if t["split"] == "heldout"}
    kept = [t for t in trajs if t["task_id"] not in held]
    return kept, len(trajs) - len(kept)


# ---------------- TwinEnv OS-level domain randomization (#238) ----------------
#
# Lightweight transfer presets: no containers, no filesystem — just the
# OS-level context an agent's tools observe. ``env`` is a delta on the
# base environment (str sets, None unsets); ``attrs`` carries non-env
# knobs a runner may honor (umask, clock jitter). E1 is the untouched
# baseline/control group.

TWINENV_PRESETS: dict[str, dict] = {
    "E1": {
        "name": "baseline",
        "env": {},
        "attrs": {},
    },
    "E2": {
        "name": "posix-minimal",
        "env": {"LC_ALL": "C", "LANG": "C", "TERM": "dumb",
                "TZ": "UTC0", "PATH": "/usr/bin:/bin",
                "EDITOR": None, "VISUAL": None, "PAGER": None},
        "attrs": {},
    },
    "E3": {
        "name": "bsd-userland",
        "env": {"LC_ALL": "en_US.UTF-8", "LANG": "en_US.UTF-8",
                "TZ": "America/New_York", "TMPDIR": "/var/tmp",
                "SHELL": "/bin/sh",
                "PATH": "/usr/local/bin:/usr/bin:/bin:"
                        "/usr/local/sbin:/usr/sbin:/sbin"},
        "attrs": {},
    },
    "E4": {
        "name": "restricted-home",
        "env": {"HOME": "/nonexistent", "TMPDIR": "/tmp/twinenv-e4",
                "XDG_CACHE_HOME": None, "XDG_CONFIG_HOME": None,
                "TZ": "UTC", "LC_ALL": "C.UTF-8"},
        "attrs": {"umask": "027"},
    },
    "E5": {
        "name": "locale-tz-jitter",
        "env": {"LC_ALL": "tr_TR.UTF-8", "LANG": "tr_TR.UTF-8",
                "TZ": "Pacific/Kiritimati", "TMPDIR": "/var/tmp",
                "SHELL": "/bin/bash"},
        "attrs": {"time_jitter_s": 300},
    },
}


def twinenv_preset(preset_id: str) -> dict:
    """A copy of preset E1-E5."""
    try:
        p = TWINENV_PRESETS[preset_id]
    except KeyError:
        raise ValueError(
            f"unknown TwinEnv preset {preset_id!r} "
            f"(expected one of {sorted(TWINENV_PRESETS)})") from None
    return {"name": p["name"], "env": dict(p["env"]),
            "attrs": dict(p["attrs"])}


def twinenv_env(preset_id: str, base: dict | None = None) -> dict:
    """Resolve a preset's env delta against ``base`` (default os.environ)."""
    env = dict(os.environ if base is None else base)
    for k, v in twinenv_preset(preset_id)["env"].items():
        if v is None:
            env.pop(k, None)
        else:
            env[k] = v
    return env


def apply_twinenv(task: dict, preset_id: str) -> dict:
    """Return ``task`` stamped with a TwinEnv context: ``verifier.twinenv``
    + ``env_delta`` (+ ``twinenv_attrs`` when the preset carries non-env
    knobs). The input record is not mutated."""
    p = twinenv_preset(preset_id)
    rec = dict(task)
    ver = dict(task.get("verifier") or {})
    ver["twinenv"] = preset_id
    ver["env_delta"] = p["env"]
    if p["attrs"]:
        ver["twinenv_attrs"] = p["attrs"]
    rec["verifier"] = ver
    return rec


def assign_twinenv(task_id: str, presets: list | None = None) -> str:
    """Deterministically pin a task_id to a preset — same task always lands
    in the same TwinEnv context so GRPO groups stay reproducible."""
    choices = sorted(TWINENV_PRESETS) if presets is None else list(presets)
    if not choices or any(p not in TWINENV_PRESETS for p in choices):
        raise ValueError(
            f"presets must be a nonempty subset of {sorted(TWINENV_PRESETS)}")
    h = int.from_bytes(
        hashlib.blake2s(task_id.encode(), digest_size=4).digest(), "big")
    return choices[h % len(choices)]


# ---------------- fetch + CLI ----------------

def fetch(dataset: str, revision: str, local_dir: Path, patterns: list[str]) -> Path:
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(dataset, repo_type="dataset",
                                  revision=revision, allow_patterns=patterns,
                                  local_dir=str(local_dir)))


def _snapshot(root: Path, dataset: str, revision: str, patterns: list[str],
              offline: bool) -> Path:
    d = root / dataset.split("/", 1)[1]
    if not d.is_dir():
        if offline:
            raise FileNotFoundError(f"{d} missing and --offline set")
        fetch(dataset, revision, d, patterns)
    return d


def _write_jsonl(path: Path, rows: list[dict]) -> str:
    with path.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="FineEnvs -> SelfForge Gen-5 task and trajectory JSONL")
    ap.add_argument("--root", type=Path, required=True,
                    help="dataset snapshots live in ROOT/<name>; fetched if missing")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--harness", action="append", choices=HARNESSES,
                    help="rollout harnesses to load (default: all four)")
    ap.add_argument("--no-rollouts", action="store_true")
    ap.add_argument("--twinenv", action="store_true",
                    help="stamp every task record with its deterministic "
                         "TwinEnv OS-context preset (E1-E5, #238)")
    ap.add_argument("--offline", action="store_true",
                    help="never download; fail if a snapshot is missing")
    a = ap.parse_args(argv)
    tasks = []
    for ds, (_, _, rev) in SOURCES.items():
        tasks += load_tasks(ds, _snapshot(a.root, ds, rev, TASK_FILES, a.offline), rev)
    if a.twinenv:
        tasks = [apply_twinenv(t, assign_twinenv(t["task_id"])) for t in tasks]
    trajs, dropped = [], 0
    if not a.no_rollouts:
        hs = a.harness or list(HARNESSES)
        pats = [f"data/{h}/train-*.parquet" for h in hs]
        rroot = _snapshot(a.root, ROLLOUTS, ROLLOUTS_REVISION, pats, a.offline)
        trajs, dropped = drop_heldout(load_trajectories(rroot, hs), tasks)
    a.out.mkdir(parents=True, exist_ok=True)
    report = {
        "schemas": [TASK_SCHEMA, TRAJ_SCHEMA],
        "sources": {ds: rev for ds, (_, _, rev) in SOURCES.items()}
        | ({ROLLOUTS: ROLLOUTS_REVISION} if not a.no_rollouts else {}),
        "tasks": _counts(tasks),
        "twinenv": (dict(sorted(
            (p, sum(1 for t in tasks if t["verifier"].get("twinenv") == p))
            for p in TWINENV_PRESETS)) if a.twinenv else None),
        "trajectories": len(trajs),
        "trajectories_dropped_heldout": dropped,
        "files": {"tasks.jsonl": _write_jsonl(a.out / "tasks.jsonl", tasks),
                  "trajectories.jsonl": _write_jsonl(a.out / "trajectories.jsonl", trajs)},
    }
    (a.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0


def _counts(tasks: list[dict]) -> dict:
    out: dict = {}
    for t in tasks:
        c = out.setdefault(f"{t['family']}/{t['split']}",
                           {"n": 0, "validated": 0, "unknown": 0})
        c["n"] += 1
        c["validated"] += t["validated"] is True
        c["unknown"] += t["validated"] is None
    return out


if __name__ == "__main__":
    sys.exit(main())
