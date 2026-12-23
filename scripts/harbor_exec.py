#!/usr/bin/env python3
"""FineEnvs/Harbor test-execution grader -- the real ``verify=`` plug-in.

Grades ``reward_kinds: ["test_execution"]`` and
``["test_execution", "diff_similarity"]`` prompts by ACTUALLY running the
task bundle's tests against the candidate artifact -- no hash stubs.

Task bundle layout (Harbor / FineEnvs convention)::

    <root>/tasks/<task_dir>/
        task.toml            # [verifier] timeout_sec, [environment] limits
        instruction.md
        environment/app/     # workspace seeded at /app  (or .../workspace)
        environment/Dockerfile
        tests/               # verifier-style: test.sh -> verify.py writing
                             #   /logs/verifier/reward.txt ; or pytest-style:
                             #   test_*.py / test_r2e_*.py importing the
                             #   workspace module
        solution/patch.diff  # oracle patch (diff_similarity reference)

Response -> workspace:

  * a unified diff (```diff fenced or raw ``---/+++/@@``) is applied to the
    seeded workspace with ``patch``/``git apply``;
  * fenced code blocks tagged ``path=<rel>`` / ``file=<rel>`` write files;
  * a bare code block or whole-response body overwrites the workspace's
    single ``.py`` target (the repo2rlenv-equivalence-tests contract:
    implement the stub in task_module.py).

Isolation (local runner): a ``unshare -rm`` user+mount namespace builds a
scratch rootfs (system dirs bind-mounted, task workspace/tests/logs bound at
the literal /app, /tests, /logs the verifiers hardcode), then chroots in and
runs the verifier with rlimits + wall-clock timeout. Reads outside the
sandbox stay same-uid (a mount namespace does not drop privileges); full
network/kernel isolation needs ``--docker`` where available. Missing
bundles and ungradable artifacts fail CLOSED -- the grade is recorded as
ungradable, never silently 0.
"""
from __future__ import annotations

import difflib
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import sysconfig
import tempfile
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

CHROOT = shutil.which("chroot") or "/usr/sbin/chroot"

SCHEMA = "harbor-exec/1"
DEFAULT_VERIFIER_TIMEOUT = 120
DEFAULT_MEMORY_MB = 2048

_FENCE_RE = re.compile(r"```([a-zA-Z+-]*)[^\S\n]*([^\n]*)\n(.*?)```",
                       re.DOTALL)
_DIFF_MARKS = re.compile(r"^--- \S+\n\+\+\+ \S+\n@@ ", re.MULTILINE)
_PATH_HINT = re.compile(r"(?:path|file|filename)\s*[=:]\s*([^\s`]+)")


class UngradableTask(RuntimeError):
    """The artifact or bundle cannot be honestly graded (missing bundle,
    unapplicable patch, no extractable artifact). Never a silent 0."""


# ------------------------------------------------------------ bundle ----

def bundle_dir(root: Path, task: dict) -> Path:
    """Locate tasks/<task_dir> under the snapshot root."""
    root = Path(root)
    tid = task["task_id"]
    leaf = tid.split("/", 1)[-1]
    cands = [root / "tasks" / leaf, root / leaf]
    src = task.get("source")
    if isinstance(src, dict) and src.get("path"):
        cands.append(root / src["path"])
    for c in cands:
        if (c / "tests").is_dir() or (c / "environment").is_dir():
            return c
    raise UngradableTask(f"{tid}: no task bundle under {root}")


def task_limits(bundle: Path) -> dict:
    out = {"verifier_timeout": DEFAULT_VERIFIER_TIMEOUT,
           "memory_mb": DEFAULT_MEMORY_MB, "cpus": None}
    toml = bundle / "task.toml"
    if toml.exists():
        t = tomllib.loads(toml.read_text())
        v = t.get("verifier", {})
        e = t.get("environment", {})
        out["verifier_timeout"] = int(
            v.get("timeout_sec", out["verifier_timeout"]))
        out["memory_mb"] = int(e.get("memory_mb", out["memory_mb"]))
        out["cpus"] = e.get("cpus")
    return out


# -------------------------------------------------- response -> files ----

def extract_artifacts(response: str) -> dict:
    """Pull the gradable artifact out of a text response.

    Returns {"patch": str|None, "files": {relpath: code}}. A response may
    carry both a patch and files; the patch wins (a diff is unambiguous
    about where it lands).
    """
    files, patch = {}, None
    for lang, hint, body in _FENCE_RE.findall(response or ""):
        if lang in ("diff", "patch") or _DIFF_MARKS.search(body):
            patch = patch or body
            continue
        m = _PATH_HINT.search(hint or "")
        if m:
            files[m.group(1)] = body
    if patch is None and _DIFF_MARKS.search(response or ""):
        patch = response
    return {"patch": patch, "files": files}


def _seed_app(bundle: Path, app: Path) -> int:
    """Copy the bundle's workspace seed; return file count."""
    env = bundle / "environment"
    for cand in (env / "app", env / "workspace", bundle / "workspace"):
        if cand.is_dir():
            shutil.copytree(cand, app, dirs_exist_ok=True)
            return sum(1 for _ in app.rglob("*") if _.is_file())
    app.mkdir(parents=True, exist_ok=True)
    return 0


def _safe_rel(path: str) -> str:
    p = Path(path)
    if p.is_absolute() or ".." in p.parts:
        raise UngradableTask(f"unsafe artifact path {path!r}")
    return str(p)


def _largest_code_block(response: str) -> str | None:
    blocks = [body for _, _, body in _FENCE_RE.findall(response or "")]
    return max(blocks, key=len) if blocks else None


def apply_artifacts(app: Path, artifacts: dict,
                    response: str = "") -> dict:
    """Materialize the candidate artifact into the workspace.

    An artifact that cannot be materialized is a real harness outcome --
    the patch never applied -- so it returns ``applied: False`` (graded 0,
    tests skipped), NOT ungradable. Only bundle/runner problems raise
    UngradableTask."""
    if artifacts["patch"]:
        for strip in ("-p1", "-p0"):
            r = subprocess.run(["patch", strip, "-N", "--dry-run"],
                               input=artifacts["patch"], text=True,
                               capture_output=True, cwd=app, timeout=30)
            if r.returncode == 0:
                r = subprocess.run(["patch", strip, "-N"],
                                   input=artifacts["patch"], text=True,
                                   capture_output=True, cwd=app, timeout=30)
                if r.returncode == 0:
                    return {"applied": True, "mode": f"patch{strip}"}
        return {"applied": False, "mode": "patch",
                "reason": "patch does not apply"}
    if artifacts["files"]:
        try:
            for rel, code in artifacts["files"].items():
                dest = app / _safe_rel(rel)
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_text(code if code.endswith("\n") else code + "\n")
        except UngradableTask as e:
            return {"applied": False, "mode": "files", "reason": str(e)}
        return {"applied": True, "mode": "files",
                "paths": sorted(artifacts["files"])}
    # equivalence-tests contract: single python target gets the response
    py = [p for p in app.glob("*.py")]
    if len(py) == 1:
        code = _largest_code_block(response) or response or ""
        if not code.strip():
            return {"applied": False, "mode": "overwrite",
                    "reason": "empty response"}
        py[0].write_text(code if code.endswith("\n") else code + "\n")
        return {"applied": True, "mode": "overwrite",
                "paths": [py[0].name]}
    return {"applied": False, "mode": "none",
            "reason": "no patch, tagged files, or unique .py target"}


# ---------------------------------------------------------- sandbox ----

_ROOTFS_DIRS = ("usr", "bin", "sbin", "lib", "lib64", "etc", "opt")


def _bind_rootfs(root: Path, home: Path | None) -> list[str]:
    """Bash fragment: build a chroot-able rootfs in $ROOT via bind mounts."""
    lines = [f"mkdir -p {shlex.quote(str(root))}/{{app,tests,logs,proc,"
             "tmp,var,root}"]
    for d in _ROOTFS_DIRS:
        lines.append(f"mkdir -p {shlex.quote(str(root))}/{d} && "
                     f"mount --bind /{d} {shlex.quote(str(root))}/{d}")
    lines.append(f"mkdir -p {shlex.quote(str(root))}/dev && "
                 f"mount -t tmpfs tmpfs {shlex.quote(str(root))}/dev")
    # the LXC device cgroup denies both mknod and device bind-mounts, so
    # the scratch /dev holds REGULAR files: writes sink and reads EOF --
    # the contract verifiers actually need. Real device nodes require
    # --docker on a cgroup-clean host.
    for dev in ("null", "zero", "full", "random", "urandom", "tty"):
        lines.append(f"touch {shlex.quote(str(root))}/dev/{dev}")
    lines.append(f"mount -t proc proc {shlex.quote(str(root))}/proc "
                 "2>/dev/null || true")
    lines.append(f"mount -t tmpfs tmpfs {shlex.quote(str(root))}/tmp")
    if home:
        # user-site packages (e.g. ~/.local/lib/python3.x) stay importable,
        # read-only so the verifier cannot scribble on the real HOME
        lines.append(f"mkdir -p {shlex.quote(str(root))}"
                     f"{shlex.quote(str(home))} && "
                     f"mount -o bind,ro {shlex.quote(str(home))} "
                     f"{shlex.quote(str(root))}{shlex.quote(str(home))}")
    return lines


def _run_namespaced(app: Path, tests: Path, logs: Path, cmd: list[str],
                    limits: dict, timeout: int) -> dict:
    """Run cmd inside a userns+mountns chroot at literal /app /tests /logs."""
    work = Path(tempfile.mkdtemp(prefix="harbor-ns-"))
    root = work / "rootfs"
    binds = _bind_rootfs(root, Path.home() if Path.home().is_dir() else None)
    # Expose the caller's site-packages read-only so the chroot's python3
    # can import pytest & co installed in the caller's env (e.g. a venv).
    extra_py = []
    seen_dirs: set[str] = set()
    for key in ("purelib", "platlib"):
        pkg_dir = sysconfig.get_path(key)
        if pkg_dir and pkg_dir not in seen_dirs and Path(pkg_dir).is_dir():
            seen_dirs.add(pkg_dir)
            dest = f"/sft-{key}"
            binds.append(
                f"mkdir -p {shlex.quote(str(root))}{dest} && "
                f"mount -o bind,ro {shlex.quote(pkg_dir)} "
                f"{shlex.quote(str(root))}{dest}")
            extra_py.append(dest)
    # Bundle verifier scripts call bare `python` -- expose the caller's
    # interpreter dir (venv bin) so `python`/`pytest` resolve to the env
    # that owns the bound site-packages.
    # NOTE: do NOT resolve() -- a venv's python symlinks to the base
    # interpreter, so resolving lands on /usr/bin (no bare `python`).
    exe_dir = str(Path(sys.executable).parent)
    if Path(exe_dir).is_dir():
        binds.append(
            f"mkdir -p {shlex.quote(str(root))}/venv-bin && "
            f"mount -o bind,ro {shlex.quote(exe_dir)} "
            f"{shlex.quote(str(root))}/venv-bin")
    binds += [
        f"mount --bind {shlex.quote(str(app))} {shlex.quote(str(root))}/app",
        # Harbor bundles' test.sh/verifier cmds cd to the literal
        # /workspace -- bind the same seeded app there or grading never
        # sees the artifact (mount-at-/app-only silent-fail bug).
        f"mkdir -p {shlex.quote(str(root))}/workspace && "
        f"mount --bind {shlex.quote(str(app))} "
        f"{shlex.quote(str(root))}/workspace",
        f"mount -o bind,ro {shlex.quote(str(tests))} "
        f"{shlex.quote(str(root))}/tests",
        f"mount --bind {shlex.quote(str(logs))} {shlex.quote(str(root))}/logs",
    ]
    mem_kb = limits["memory_mb"] * 1024
    inner = "\n".join([
        "set -e",
        *binds,
        f"ulimit -t {timeout + 30} -v {mem_kb} -n 1024 2>/dev/null || true",
        "exec " + shlex.quote(CHROOT) + " " + shlex.quote(str(root))
        + " env -i "
        "PATH=/venv-bin:/usr/local/bin:/usr/bin:/bin HOME=/tmp "
        + "PYTHONPATH=/workspace:/app" + "".join(":" + d for d in extra_py) + " "
        + "PYTHONDONTWRITEBYTECODE=1 "
        + "/bin/sh -c " + shlex.quote(
            "cd /app && exec " + " ".join(shlex.quote(c) for c in cmd)),
    ])
    p = subprocess.Popen(["unshare", "-rm", "bash", "-c", inner],
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                         text=True, start_new_session=True)
    try:
        out, err = p.communicate(timeout=timeout + 15)
        res = {"rc": p.returncode, "stdout": out, "stderr": err}
    except subprocess.TimeoutExpired:
        # kill the whole session group -- verifier children die too
        os.killpg(p.pid, signal.SIGKILL)
        out, err = p.communicate()
        res = {"rc": -1, "stdout": out or "", "stderr": "timeout",
               "timeout": True}
    shutil.rmtree(work, ignore_errors=True)
    return res


_NS_OK: bool | None = None


def namespaces_available() -> bool:
    """Cache a real probe of the userns+mountns+chroot recipe."""
    global _NS_OK
    if _NS_OK is not None:
        return _NS_OK
    work = Path(tempfile.mkdtemp(prefix="harbor-probe-"))
    root = work / "rootfs"
    binds = _bind_rootfs(root, None)
    inner = "\n".join(["set -e", *binds,
                       "exec " + shlex.quote(CHROOT) + " "
                       + shlex.quote(str(root)) + " /bin/true"])
    try:
        _NS_OK = subprocess.run(
            ["unshare", "-rm", "bash", "-c", inner],
            capture_output=True, text=True, timeout=30).returncode == 0
    except Exception:
        _NS_OK = False
    shutil.rmtree(work, ignore_errors=True)
    return _NS_OK


# ---------------------------------------------------------- grading ----

def _parse_reward_txt(logs: Path) -> float | None:
    f = logs / "verifier" / "reward.txt"
    if f.exists():
        try:
            return float(f.read_text().strip())
        except ValueError:
            return None
    return None


def _parse_pytest(stdout: str, rc: int) -> tuple[float, dict]:
    """passed/(passed+failed) from pytest -q output; rc==0 and no parse -> 1."""
    p = re.findall(r"(\d+) passed", stdout)
    f = re.findall(r"(\d+) failed", stdout)
    np_, nf_ = (int(p[-1]) if p else 0), (int(f[-1]) if f else 0)
    if np_ + nf_:
        return np_ / (np_ + nf_), {"passed": np_, "failed": nf_}
    return (1.0 if rc == 0 else 0.0), {"passed": np_, "failed": nf_}


def _verifier_cmd(tests: Path) -> tuple[list[str], str]:
    if (tests / "test.sh").exists():
        return ["/bin/bash", "/tests/test.sh"], "verifier"
    if (tests / "verify.py").exists():
        return ["python3", "/tests/verify.py"], "verifier"
    if list(tests.glob("test*.py")) or list(tests.glob("test_r2e_*.py")):
        return ["python3", "-m", "pytest", "/tests", "-x", "-q"], "pytest"
    raise UngradableTask("bundle tests/ has no test.sh, verify.py, or test_*.py")


def diff_similarity(candidate: str, reference: str) -> float:
    """difflib ratio on normalized unified-diff text (index lines dropped)."""
    def norm(d):
        return "\n".join(line for line in (d or "").splitlines()
                         if line.strip() and not line.startswith("index "))
    return difflib.SequenceMatcher(None, norm(candidate),
                                   norm(reference)).ratio()


@dataclass
class Grade:
    reward: float
    ungradable: bool = False
    detail: dict = field(default_factory=dict)


def harbor_verify(root, task: dict, response: str, *,
                  timeout: int | None = None,
                  docker: bool = False) -> Grade:
    """Grade one (task, response) pair with the real test-execution path.

    Returns a Grade; ``reward`` is the float the RL reward consumes.
    ``UngradableTask`` propagates when the bundle or artifact cannot be
    honestly graded -- the recipe's verify= slot must surface it, never
    fabricate a reward.
    """
    bundle = bundle_dir(root, task)
    limits = task_limits(bundle)
    timeout = int(timeout or limits["verifier_timeout"])
    kinds = list(task["verifier"].get("reward_kinds") or ["test_execution"])

    work = Path(tempfile.mkdtemp(prefix="harbor-exec-"))
    try:
        app, tests, logs = work / "app", work / "tests", work / "logs"
        _seed_app(bundle, app)
        shutil.copytree(bundle / "tests", tests)
        (logs / "verifier").mkdir(parents=True)

        artifacts = extract_artifacts(response)
        stage = None
        app_empty = not any(app.iterdir())
        if docker and app_empty:
            # No host-side workspace seed: the real workspace is the
            # image's /workspace (Dockerfile clone at the pinned SHA).
            # Defer artifact application to inside the container.
            stage = work / "harbor_in"
            stage.mkdir()
            if artifacts["patch"]:
                (stage / "patch.diff").write_text(artifacts["patch"])
            for rel, code in artifacts["files"].items():
                dest = stage / "files" / _safe_rel(rel)
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_text(code if code.endswith("\n") else code + "\n")
            (stage / "apply_and_run.sh").write_text(_APPLY_AND_RUN)
            applied = {"applied": True, "mode": "defer-container"}
        elif app_empty:
            # No host seed AND no docker: the workspace lives inside an
            # image we cannot run. A reward here would be fabricated.
            raise UngradableTask(
                "bundle has no environment/app seed and docker=False -- "
                "nothing to apply artifacts against (run with docker)")
        else:
            applied = apply_artifacts(app, artifacts, response)
        if not applied["applied"]:
            # real harness outcome: artifact never materialized -> 0
            d = {"bundle": str(bundle), "kinds": kinds, "applied": applied}
            sol = bundle / "solution" / "patch.diff"
            if sol.exists() and artifacts["patch"]:
                d["diff_similarity"] = round(diff_similarity(
                    artifacts["patch"], sol.read_text()), 4)
            if "test_execution" not in kinds and "diff_similarity" in kinds:
                return Grade(d.get("diff_similarity", 0.0), detail=d)
            return Grade(0.0, detail=d)

        cmd, shape = _verifier_cmd(tests)
        if docker:
            res = _run_docker(bundle, app, tests, logs, cmd, limits, timeout,
                              stage=stage)
        else:
            if not namespaces_available():
                raise UngradableTask(
                    "unshare -rm unavailable; run with docker=True or on a "
                    "host with user+mount namespaces")
            res = _run_namespaced(app, tests, logs, cmd, limits, timeout)

        flag = logs / "verifier" / "applied.flag"
        if flag.exists() and flag.read_text().strip() == "0":
            applied = {"applied": False, "mode": "defer-container",
                       "reason": "in-container apply failed"}

        reward_txt = _parse_reward_txt(logs)
        if shape == "pytest":
            reward, parsed = _parse_pytest(res["stdout"], res["rc"])
        else:
            reward = reward_txt
            parsed = {}
            if reward is None:
                m = re.search(r"reward=([0-9.]+)", res["stdout"] or "")
                reward = float(m.group(1)) if m else (
                    1.0 if res["rc"] == 0 else 0.0)

        detail = {"bundle": str(bundle), "kinds": kinds, "shape": shape,
                  "applied": applied, "rc": res["rc"], "parsed": parsed,
                  "log_tail": (res["stdout"] or "")[-800:]}
        if res.get("timeout"):
            detail["timeout"] = True
            reward = 0.0

        # diff_similarity is a reported component; the exec grade stays the
        # hard gate. A diff_similarity-only task scores on patch distance.
        if "diff_similarity" in kinds:
            sol = bundle / "solution" / "patch.diff"
            if sol.exists() and artifacts["patch"]:
                detail["diff_similarity"] = round(
                    diff_similarity(artifacts["patch"], sol.read_text()), 4)
            if "test_execution" not in kinds:
                reward = detail.get("diff_similarity", 0.0)
        return Grade(float(reward), detail=detail)
    finally:
        shutil.rmtree(work, ignore_errors=True)


_APPLY_AND_RUN = """#!/bin/bash
# Apply staged artifacts into the image's /workspace, then run the verifier.
cd /workspace || { echo 0.0 > /logs/verifier/reward.txt; exit 0; }
applied=0
if [ -f /harbor_in/patch.diff ]; then
  # git first: candidate patches are git-diff format and slim images
  # lack `patch`; git is guaranteed (the Dockerfile clones the repo).
  if git apply --check /harbor_in/patch.diff >/dev/null 2>&1 \\
     && git apply /harbor_in/patch.diff >/dev/null 2>&1; then applied=1
  elif command -v patch >/dev/null 2>&1 \\
     && patch -p1 -N --dry-run </harbor_in/patch.diff >/dev/null 2>&1 \\
     && patch -p1 -N </harbor_in/patch.diff >/dev/null 2>&1; then applied=1
  elif command -v patch >/dev/null 2>&1 \\
     && patch -p0 -N </harbor_in/patch.diff >/dev/null 2>&1; then applied=1; fi
fi
if [ -d /harbor_in/files ] && [ -n "$(ls -A /harbor_in/files)" ]; then
  cp -a /harbor_in/files/. /workspace/ && applied=1
fi
echo "$applied" > /logs/verifier/applied.flag
if [ "$applied" != 1 ]; then
  echo 0.0 > /logs/verifier/reward.txt
  exit 0
fi
exec "$@"
"""


def _run_docker(bundle: Path, app: Path, tests: Path, logs: Path,
                cmd: list[str], limits: dict, timeout: int,
                stage: Path | None = None) -> dict:
    """Container run: build the bundle image once, run with --network none."""
    img = f"harbor-exec-{abs(hash(str(bundle))):x}"
    dockerfile = bundle / "environment" / "Dockerfile"
    if dockerfile.exists():
        b = subprocess.run(
            ["docker", "build", "-q", "-t", img,
             "-f", str(dockerfile), str(bundle / "environment")],
            capture_output=True, text=True, timeout=1800)
        if b.returncode != 0:
            raise UngradableTask(f"docker build failed: {b.stderr[-400:]}")
    else:
        img = "python:3.11-slim"
    run = ["docker", "run", "--rm", "--network", "none",
           "--memory", f"{limits['memory_mb']}m",
           *(["--cpus", str(limits["cpus"])] if limits.get("cpus") else []),
           "-v", f"{tests}:/tests:ro",
           "-v", f"{logs}:/logs:rw"]
    if stage is not None:
        # workspace lives in the image at /workspace; artifacts staged
        # read-only, applied by apply_and_run.sh before the verifier.
        run += ["-v", f"{stage}:/harbor_in:ro", "-w", "/workspace"]
        cmd = ["/bin/bash", "/harbor_in/apply_and_run.sh", *cmd]
    elif any(app.iterdir()):
        # host-seeded workspace: bind at /workspace (bundle contract) AND
        # /app (legacy cmds that hardcode it).
        run += ["-v", f"{app}:/workspace:rw", "-v", f"{app}:/app:rw",
                "-w", "/workspace"]
    else:
        run += ["-v", f"{app}:/app:rw", "-w", "/app"]
    run += [img] + cmd
    try:
        r = subprocess.run(run, capture_output=True, text=True,
                           timeout=timeout + 60)
        return {"rc": r.returncode, "stdout": r.stdout, "stderr": r.stderr}
    except subprocess.TimeoutExpired as e:
        return {"rc": -1, "stdout": e.stdout or "", "stderr": "timeout",
                "timeout": True}


def make_verify(root, *, timeout: int | None = None,
                docker: bool = False, record: list | None = None):
    """The ``verify(task, response) -> float`` callable for
    gen5_recipe.score_responses / gen6_recipe.rl_step. Grades are appended
    to ``record`` when given; ungradable tasks raise."""
    def verify(task: dict, response: str) -> float:
        g = harbor_verify(root, task, response, timeout=timeout,
                          docker=docker)
        if record is not None:
            record.append({"task_id": task["task_id"], "reward": g.reward,
                           "detail": g.detail})
        return g.reward
    return verify


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, required=True,
                    help="task-bundle snapshot root (tasks/<dir>/{environment,"
                         "tests,solution})")
    ap.add_argument("--task", type=Path, required=True,
                    help="one staged gen5-task/1 record (JSON)")
    ap.add_argument("--response", type=Path, required=True,
                    help="candidate response text (patch / file writes)")
    ap.add_argument("--timeout", type=int)
    ap.add_argument("--docker", action="store_true")
    a = ap.parse_args(argv)
    try:
        g = harbor_verify(a.root, json.loads(a.task.read_text()),
                          a.response.read_text(), timeout=a.timeout,
                          docker=a.docker)
    except UngradableTask as e:
        print(json.dumps({"schema": SCHEMA, "ok": False, "ungradable": True,
                          "error": str(e)}, indent=1))
        return 2
    out = {"schema": SCHEMA, "ok": True, "reward": g.reward,
           "detail": g.detail}
    print(json.dumps(out, indent=1, sort_keys=True, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
