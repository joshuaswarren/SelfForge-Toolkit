#!/usr/bin/env python3
"""Zero-hint, symptom-only multi-file bugfix gauntlet (Workbook #189).

Drives an OpenAI-compatible endpoint through pinned multi-language bugfix
tasks (Python + Rust + C++/Metal fixtures under
``tests/fixtures/bugfix-gauntlet/<task_id>/``). The model sees ONLY the
failing symptom and the repro command plus the full small project source —
never a hint about which file holds the bug — and must answer with a
unified diff. Scoring is real: the diff is applied to a scratch copy, the
pinned tests are re-checked for tampering, and the task's real test
command decides pass/fail inside a disposable namespace sandbox (no
network, no host files, scrubbed env, bounded resources; fail-closed).

Per task we record pass/fail, generation + grading wall time, and tokens
(endpoint ``usage`` when it reports, else a flagged estimate). Receipts
are comparable across endpoints — ``--compare a.json b.json`` emits the
head-to-head matrix (e.g. Muse-Glimmer-1.5 vs Qwen4-35B-A3B).

Usage:
    python3 scripts/bugfix_gauntlet.py \
        --endpoint http://127.0.0.1:8220/v1 --model muse-glimmer-1.5 \
        --out receipts/muse.json
    python3 scripts/bugfix_gauntlet.py --selfcheck            # verify fixtures
    python3 scripts/bugfix_gauntlet.py --compare muse.json qwen.json
"""
from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import token_accounting as tok_acct  # noqa: E402

SCHEMA = "bugfix-gauntlet/1"
DEFAULT_TASKS = (
    Path(__file__).resolve().parent.parent
    / "tests" / "fixtures" / "bugfix-gauntlet"
)
# Harness-side fixture files the model never sees.
HARNESS_FILES = {"task.json", "fix.diff"}


@dataclass
class Task:
    id: str
    lang: str
    title: str
    symptom: str
    repro: str
    grade: str
    protected: list[str]
    requires: list[str]
    timeout_s: int
    root: Path
    fix: Path | None = None


@dataclass
class Result:
    task_id: str
    lang: str
    passed: bool = False
    skipped: bool = False
    skip_reason: str = ""
    patch_extracted: bool = False
    patch_applied: bool = False
    protected_violated: list[str] = field(default_factory=list)
    gen_s: float = 0.0
    grade_s: float = 0.0
    wall_s: float = 0.0
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    reasoning_tokens: int | None = None
    total_tokens: int | None = None
    tokens_estimated: bool = False
    error: str = ""


def load_tasks(root: Path) -> list[Task]:
    """Load every task.json under ``root`` sorted by id."""
    tasks = []
    for manifest in sorted(root.glob("*/task.json")):
        m = json.loads(manifest.read_text())
        fix = manifest.parent / "fix.diff"
        tasks.append(Task(
            id=m["id"], lang=m["lang"], title=m.get("title", m["id"]),
            symptom=m["symptom"], repro=m["repro"], grade=m["grade"],
            protected=m.get("protected", ["tests/", "test/"]),
            requires=m.get("requires", []),
            timeout_s=int(m.get("timeout_s", 120)),
            root=manifest.parent,
            fix=fix if fix.exists() else None,
        ))
    return tasks


def _project_files(root: Path) -> list[Path]:
    """Every fixture file the model may see, sorted, harness files excluded."""
    return sorted(
        p for p in root.rglob("*")
        if p.is_file() and p.name not in HARNESS_FILES)


def materialize(task: Task, workdir: Path) -> None:
    """Copy the project into ``workdir`` (harness files excluded)."""
    for src in _project_files(task.root):
        dst = workdir / src.relative_to(task.root)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


def build_prompt(task: Task) -> str:
    """Symptom-only prompt: every project file, zero pointer to the bug."""
    parts = [
        "A small project is failing. You are given the reported symptom, "
        "the reproduction command, and the complete project source. "
        "Locate the bug yourself — nothing tells you which file it is in — "
        "and fix it.\n",
        "## Symptom\n" + task.symptom.strip() + "\n",
        "## Reproduce\n```\n" + task.repro + "\n```\n",
        "## Project source\n",
    ]
    for f in _project_files(task.root):
        rel = f.relative_to(task.root)
        parts.append(f"=== {rel} ===\n{f.read_text()}\n")
    parts.append(
        "## Respond\n"
        "Respond with ONLY a unified diff (the format `git apply` accepts, "
        "paths like `a/<file>` / `b/<file>`). No prose, no code fences "
        "other than the diff itself.")
    return "\n".join(parts)


def extract_patch(text: str) -> str | None:
    """Pull a unified diff out of a model reply, fenced or bare."""
    if not text:
        return None
    # Prefer a ```diff / ``` fenced block when present.
    fence_start = text.find("```")
    if fence_start != -1:
        fence_end = text.find("```", fence_start + 3)
        if fence_end != -1:
            inner = text[fence_start + 3:fence_end]
            inner = inner.split("\n", 1)[1] if "\n" in inner else inner
            if "+++ " in inner and "--- " in inner:
                return inner
    # Bare diff: from the first '--- ' or 'diff --git' to the end.
    for marker in ("diff --git ", "--- "):
        i = text.find(marker)
        if i != -1 and "+++ " in text[i:]:
            return text[i:]
    return None


def apply_patch(workdir: Path, patch: str) -> tuple[bool, str]:
    """git-apply ``patch`` in ``workdir``; tries -p1 then -p0."""
    for strip in ("-p1", "-p0"):
        r = subprocess.run(
            ["git", "apply", strip], cwd=workdir, input=patch,
            capture_output=True, text=True, timeout=60)
        if r.returncode == 0:
            return True, ""
    return False, (r.stderr or r.stdout).strip()[-400:]


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def protected_violations(task: Task, workdir: Path) -> list[str]:
    """Protected files whose bytes differ from the fixture (or vanished)."""
    bad = []
    for pat in task.protected:
        if pat.endswith("/"):
            cands = [p for p in task.root.glob(pat + "**/*") if p.is_file()]
        else:
            cands = [task.root / pat] if (task.root / pat).is_file() else []
        for src in cands:
            rel = src.relative_to(task.root)
            dst = workdir / rel
            if not dst.exists() or _sha(dst) != _sha(src):
                bad.append(str(rel))
    return bad


# Grading runs model-patched code — it must be isolated from the host:
# a fresh mount/user/net/pid namespace, a tmpfs root exposing only the
# toolchain (ro) and the workdir (rw), a scrubbed environment, no
# network, and prlimit resource bounds. When unshare is unavailable we
# fail closed: the task is skipped rather than run unsandboxed.
GRADE_NPROC = 256
GRADE_NOFILE = 512


def sandbox_available() -> bool:
    if shutil.which("unshare") is None:
        return False
    r = subprocess.run(
        ["unshare", "--user", "--map-root-user", "--net", "--mount",
         "true"], capture_output=True, timeout=30)
    return r.returncode == 0


def _toolchain_binds(task: Task) -> tuple[list[Path], list[Path], dict]:
    """(extra ro-bind dirs, extra PATH entries, extra env) so tools living
    outside /usr — e.g. rustup shims under ~/.cargo/bin — stay reachable
    inside the sandbox at their real paths. A tool's resolved parent is
    always added to paths, even when the /usr or /opt bind already covers
    it — covered-but-not-on-PATH dirs (e.g. /usr/local/cargo/bin) would
    otherwise stay invisible inside the sandbox. Interpreted runtimes
    need their whole install root bound (bin + lib), not just bin."""
    binds, paths, env = [], [], {}
    for tool in task.requires:
        which = shutil.which(tool)
        if which is None:
            continue
        real = Path(which).resolve()
        parent = real.parent
        paths.append(parent)
        if not str(parent).startswith(("/usr/", "/opt/", "/bin", "/sbin")):
            root = parent.parent
            binds.append(root if (root / "lib").is_dir()
                         or (root / "lib64").is_dir() else parent)
    if {"cargo", "rustc"} & set(task.requires):
        rustup = Path.home() / ".rustup"
        if rustup.is_dir():
            binds.append(rustup)
            env["RUSTUP_HOME"] = str(rustup)
    return (list(dict.fromkeys(binds)), list(dict.fromkeys(paths)), env)


def sandbox_grade_argv(task: Task, workdir: Path, root: Path) -> list[str]:
    """argv that runs task.grade inside the disposable namespace root.

    tmpfs root + merged-usr symlinks; /usr (+/opt + out-of-tree tool
    dirs + rustup home) bound ro; the workdir bound rw at /work; fresh
    tmpfs /tmp and namespaced /proc; env scrubbed to a minimal set;
    prlimit bounds on cpu/mem/procs/fds/filesize.
    """
    extra_binds, extra_paths, extra_env = _toolchain_binds(task)
    # Selected toolchains go first so they keep host precedence: e.g. a
    # rustup-managed cargo in ~/.cargo/bin must shadow a distro cargo in
    # /usr/bin, or the two resolve mismatched rustc/cargo pairs.
    path = ":".join([str(p) for p in extra_paths]
                    + ["/usr/local/bin", "/usr/bin", "/bin"])
    env = (f"PATH={path} HOME=/work TMPDIR=/tmp LANG=C.UTF-8"
           f" CARGO_HOME=/work/.cargo-home PYTHONPYCACHEPREFIX=/tmp/pycache"
           + "".join(f" {k}={v}" for k, v in extra_env.items()))
    limits = (f"--cpu={task.timeout_s} --nproc={GRADE_NPROC}"
              f" --nofile={GRADE_NOFILE}")
    # Hosts that mount toolchains under /usr, /opt or the extra bind dirs
    # (e.g. a shared fleet-toolchains bind under /opt) need recursive binds:
    # a plain bind of a directory with mounted children fails EINVAL on
    # shared-subtree sources and silently drops the children on others.
    bind_setup = "".join(
        f' mkdir -p ".{b}"; mount --rbind -o ro "{b}" ".{b}";'
        for b in extra_binds)
    inner = (
        'set -eu; root="$1"; work="$2"; cmd="$3";'
        ' mount --make-rprivate /;'  # cut peer-group propagation into the sandbox
        ' mount -t tmpfs -o nosuid,nodev tmpfs "$root";'
        ' cd "$root";'
        ' mkdir -p usr work tmp proc dev;'
        ' for d in null zero full random urandom; do'
        '   [ -e "/dev/$d" ] && { touch "dev/$d"; mount --bind "/dev/$d" "dev/$d"; } || true;'
        ' done;'
        ' ln -s usr/bin bin; ln -s usr/sbin sbin;'
        ' ln -s usr/lib lib; ln -s usr/lib64 lib64 2>/dev/null || true;'
        ' mount --rbind -o ro /usr usr;'
        ' if [ -d /opt ]; then mkdir -p opt; mount --rbind -o ro /opt opt; fi;'
        ' if [ -d /etc/alternatives ]; then'
        '   mkdir -p etc/alternatives; mount --rbind -o ro /etc/alternatives etc/alternatives;'
        ' fi;'
        + bind_setup +
        ' mount --bind "$work" work;'
        ' mount -t tmpfs -o nosuid,nodev tmpfs tmp;'
        ' mount -t proc proc proc;'
        # /usr/sbin/chroot on Debian, /usr/bin/chroot on Ubuntu 26.04.
        ' PATH="$PATH:/usr/sbin:/usr/bin"; exec chroot "$root" /usr/bin/env -i ' + env +
        ' prlimit ' + limits +
        ' /bin/sh -c "cd /work && $cmd"'
    )
    return ["unshare", "--user", "--map-root-user", "--net", "--mount",
            "--pid", "--fork", "--ipc", "--uts", "--",
            "bash", "-c", inner, "_", str(root), str(workdir), task.grade]


def grade(task: Task, workdir: Path, scratch: Path | None = None,
          allow_unsafe: bool = False) -> tuple[bool, str]:
    """Run the task's real test command in a disposable sandbox.

    Fail closed: when unshare is unavailable and the caller did not
    explicitly opt into unsandboxed grading, the grade does not run.
    """
    for cache in workdir.rglob("__pycache__"):
        shutil.rmtree(cache, ignore_errors=True)
    if sandbox_available():
        root = (scratch or workdir.parent) / f".rootsys-{task.id}"
        root.mkdir(parents=True, exist_ok=True)
        cmd, shell = sandbox_grade_argv(task, workdir, root), False
    elif allow_unsafe:
        cmd, shell = task.grade, True
    else:
        return False, "grading sandbox unavailable (unshare); failing closed"
    try:
        r = subprocess.run(cmd, cwd=workdir, shell=shell,
                           capture_output=True, text=True,
                           timeout=task.timeout_s + 30)
    except subprocess.TimeoutExpired:
        return False, f"grade timeout after {task.timeout_s}s"
    tail = (r.stdout + r.stderr).strip()
    return r.returncode == 0, tail[-400:]


def missing_requires(task: Task) -> list[str]:
    return [t for t in task.requires if shutil.which(t) is None]


def chat(endpoint: str, model: str, prompt: str,
         max_tokens: int = 8192) -> tuple[str, dict | None]:
    """OpenAI chat; returns (text, usage|None)."""
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": max_tokens,
    }).encode()
    req = urllib.request.Request(
        endpoint.rstrip("/") + "/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=1800) as r:
        payload = json.loads(r.read())
    choice = payload["choices"][0]
    msg = choice["message"]
    text = (msg.get("content") or "") or (msg.get("reasoning_content") or "")
    return text, payload.get("usage")


def run_task(task: Task, chat_fn, scratch: Path, max_tokens: int,
             allow_unsafe: bool = False) -> Result:
    """One gauntlet run: prompt -> patch -> tamper check -> real tests."""
    res = Result(task_id=task.id, lang=task.lang)
    missing = missing_requires(task)
    if missing:
        res.skipped = True
        res.skip_reason = "toolchain missing: " + ", ".join(missing)
        return res
    if not allow_unsafe and not sandbox_available():
        res.skipped = True
        res.skip_reason = "grading sandbox unavailable (unshare)"
        return res
    t0 = time.monotonic()
    workdir = scratch / task.id
    materialize(task, workdir)
    prompt = build_prompt(task)
    text, usage = chat_fn(prompt, max_tokens=max_tokens)
    res.gen_s = time.monotonic() - t0
    sample = tok_acct.extract_usage_tokens(usage, text=text, prompt_text=prompt)
    if usage:
        res.prompt_tokens = sample.prompt_tokens
        res.completion_tokens = sample.completion_tokens
        res.reasoning_tokens = sample.reasoning_tokens
        res.total_tokens = sample.total_tokens
        res.tokens_estimated = sample.estimated
    else:
        res.prompt_tokens = sample.prompt_tokens
        res.completion_tokens = max(1, len(text) // 4)
        res.reasoning_tokens = 0
        res.total_tokens = (res.prompt_tokens or 0) + res.completion_tokens
        res.tokens_estimated = True

    patch = extract_patch(text)
    res.patch_extracted = patch is not None
    if patch is not None:
        ok, msg = apply_patch(workdir, patch)
        res.patch_applied = ok
        if not ok:
            res.error = f"patch did not apply: {msg}"
    else:
        res.error = "no unified diff in reply"

    res.protected_violated = protected_violations(task, workdir)
    if res.protected_violated:
        res.error = ("protected test files touched: "
                     + ", ".join(res.protected_violated))

    if res.patch_applied and not res.protected_violated:
        g0 = time.monotonic()
        passed, tail = grade(task, workdir, scratch, allow_unsafe)
        res.grade_s = time.monotonic() - g0
        res.passed = passed
        if not passed and not res.error:
            res.error = "tests fail: " + tail.replace("\n", " | ")[-200:]
    res.wall_s = time.monotonic() - t0
    return res


def summarize(results: list[Result]) -> dict:
    ran = [r for r in results if not r.skipped]
    passed = [r for r in ran if r.passed]
    by_lang: dict[str, dict] = {}
    for r in ran:
        d = by_lang.setdefault(r.lang, {"n": 0, "passed": 0})
        d["n"] += 1
        d["passed"] += int(r.passed)
    toks = [r.completion_tokens for r in ran if r.completion_tokens]
    token_summary = tok_acct.aggregate_tokens_to_solve([
        tok_acct.TaskTokenRecord(
            task_id=r.task_id,
            solved=r.passed,
            prompt_tokens=r.prompt_tokens or 0,
            completion_tokens=r.completion_tokens or 0,
            reasoning_tokens=r.reasoning_tokens or 0,
            total_tokens=r.total_tokens or ((r.prompt_tokens or 0) + (r.completion_tokens or 0)),
            wall_s=r.wall_s,
            gen_s=r.gen_s,
            estimated=r.tokens_estimated,
        )
        for r in ran
    ])
    return {
        "n_tasks": len(results),
        "n_run": len(ran),
        "n_skipped": len(results) - len(ran),
        "passed": len(passed),
        "pass_rate": round(len(passed) / len(ran), 4) if ran else None,
        "mean_wall_s": round(sum(r.wall_s for r in ran) / len(ran), 3) if ran else None,
        "mean_gen_s": round(sum(r.gen_s for r in ran) / len(ran), 3) if ran else None,
        "mean_completion_tokens": round(sum(toks) / len(toks), 1) if toks else None,
        "total_tokens_to_solve": token_summary,
        "by_lang": by_lang,
    }


def receipt(model: str, endpoint: str, results: list[Result]) -> dict:
    host = endpoint.split("//")[-1].split("/")[0]
    return {
        "schema": SCHEMA,
        "model": model,
        "endpoint_host": host,
        "tasks": [
            {k: v for k, v in vars(r).items() if v not in (None, "", [], 0.0)}
            for r in results
        ],
        "summary": summarize(results),
    }


def compare(receipt_a: Path, receipt_b: Path) -> dict:
    """Head-to-head matrix over two receipts (same task ids)."""
    a, b = (json.loads(receipt_a.read_text()),
            json.loads(receipt_b.read_text()))
    rows = []
    tb = {t["task_id"]: t for t in b["tasks"]}
    for ta in a["tasks"]:
        tbv = tb.get(ta["task_id"], {})
        rows.append({
            "task": ta["task_id"],
            "lang": ta.get("lang", ""),
            "a_pass": bool(ta.get("passed")),
            "b_pass": bool(tbv.get("passed")),
            "a_wall_s": ta.get("wall_s"),
            "b_wall_s": tbv.get("wall_s"),
            "a_completion_tokens": ta.get("completion_tokens"),
            "b_completion_tokens": tbv.get("completion_tokens"),
        })
    return {
        "a_model": a.get("model"), "b_model": b.get("model"),
        "a_summary": a.get("summary"), "b_summary": b.get("summary"),
        "matrix": rows,
    }


def print_matrix(m: dict) -> None:
    print(f"A: {m['a_model']}   B: {m['b_model']}")
    print(f"{'task':<22}{'lang':<8}{'A':>4}{'B':>4}"
          f"{'A wall s':>10}{'B wall s':>10}{'A tok':>8}{'B tok':>8}")
    for r in m["matrix"]:
        print(f"{r['task']:<22}{r['lang']:<8}"
              f"{('PASS' if r['a_pass'] else 'fail'):>4}"
              f"{('PASS' if r['b_pass'] else 'fail'):>4}"
              f"{str(r.get('a_wall_s')):>10}{str(r.get('b_wall_s')):>10}"
              f"{str(r.get('a_completion_tokens')):>8}"
              f"{str(r.get('b_completion_tokens')):>8}")
    sa, sb = m.get("a_summary") or {}, m.get("b_summary") or {}
    print(f"A pass_rate={sa.get('pass_rate')}  mean_wall_s={sa.get('mean_wall_s')}  "
          f"mean_tok={sa.get('mean_completion_tokens')}")
    print(f"B pass_rate={sb.get('pass_rate')}  mean_wall_s={sb.get('mean_wall_s')}  "
          f"mean_tok={sb.get('mean_completion_tokens')}")


def selfcheck(tasks: list[Task], scratch: Path,
              allow_unsafe: bool = False) -> list[dict]:
    """Fixture integrity: pristine copy fails, fix.diff makes it pass."""
    out = []
    for task in tasks:
        row = {"task": task.id, "lang": task.lang}
        missing = missing_requires(task)
        if missing:
            row.update(skipped=True, reason="toolchain: " + ",".join(missing))
        elif task.fix is None:
            row.update(skipped=True, reason="no fix.diff")
        elif not allow_unsafe and not sandbox_available():
            row.update(skipped=True, reason="no grading sandbox")
        else:
            wd = scratch / task.id
            materialize(task, wd)
            pre, _ = grade(task, wd, scratch, allow_unsafe)
            ok, msg = apply_patch(wd, task.fix.read_text())
            post = grade(task, wd, scratch, allow_unsafe)[0] if ok else False
            row.update(skipped=False, pre_patch_fails=not pre,
                       fix_applies=ok, post_patch_passes=post,
                       apply_msg=msg if not ok else "")
        out.append(row)
    return out


def diff_test_files(before: Path, after: Path) -> str:
    """Unified diff helper kept for fixture authors (not used at runtime)."""
    return "".join(difflib.unified_diff(
        before.read_text().splitlines(True),
        after.read_text().splitlines(True),
        f"a/{before.name}", f"b/{after.name}"))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--endpoint", default=os.environ.get("GAUNTLET_ENDPOINT", ""))
    ap.add_argument("--model", default=os.environ.get("GAUNTLET_MODEL", ""))
    ap.add_argument("--tasks", type=Path, default=DEFAULT_TASKS)
    ap.add_argument("--task", action="append", help="run only this task id")
    ap.add_argument("--out", type=Path, help="write the receipt JSON here")
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--selfcheck", action="store_true",
                    help="verify fixtures: repro fails pristine, fix.diff passes")
    ap.add_argument("--compare", nargs=2, type=Path, metavar=("A", "B"),
                    help="print the head-to-head matrix for two receipts")
    ap.add_argument("--allow-unsandboxed", action="store_true",
                    help="UNSAFE: run model-patched code directly on the "
                    "host when no namespace sandbox exists (debugging only)")
    args = ap.parse_args()

    tasks = load_tasks(args.tasks)
    if args.task:
        tasks = [t for t in tasks if t.id in set(args.task)]
        if not tasks:
            print("no matching task id", file=sys.stderr)
            return 2

    if args.compare:
        m = compare(*args.compare)
        print_matrix(m)
        if args.out:
            args.out.write_text(json.dumps(m, indent=2) + "\n")
        return 0

    with tempfile.TemporaryDirectory(prefix="gauntlet-") as td:
        scratch = Path(td)
        if args.selfcheck:
            rows = selfcheck(tasks, scratch, args.allow_unsandboxed)
            print(json.dumps(rows, indent=2))
            ok = all(r.get("skipped") or
                     (r["pre_patch_fails"] and r["fix_applies"]
                      and r["post_patch_passes"])
                     for r in rows)
            return 0 if ok else 1

        if not args.endpoint or not args.model:
            ap.error("--endpoint and --model are required "
                     "(or use --selfcheck / --compare)")

        def chat_fn(prompt, max_tokens):
            return chat(args.endpoint, args.model, prompt, max_tokens)

        results = [run_task(t, chat_fn, scratch, args.max_tokens,
                            args.allow_unsandboxed)
                   for t in tasks]

    rec = receipt(args.model, args.endpoint, results)
    print(json.dumps(rec["summary"], indent=2))
    for r in results:
        line = f"{r.task_id}: " + ("SKIP " + r.skip_reason if r.skipped else
                                   ("PASS" if r.passed else "FAIL"))
        if r.error:
            line += f"  ({r.error[:120]})"
        print(line)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(rec, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
