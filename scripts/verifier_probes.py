# Ported from facebookresearch/ArtRL evolve/verifier_probes.py.
# Copyright (c) Meta Platforms, Inc. and affiliates.
# BSD 3-Clause License -- see data/bsd-3-clause-artrl.txt.

"""Replay verifier-authored semantic controls, contract-bound to ./sandbox.

The blind verifier writes ``run/verifier-probes/contract.json`` (a ``cases``
array quoting the public requirement each wrong control targets) plus
``correct.sh`` and one ``wrong-N.sh`` per case. This module validates the
contract BEFORE any replay: every quote must appear verbatim (modulo
whitespace/emphasis) in its cited public source -- ``instruction.md`` or a
file under ``environment/`` -- so a probe can only check what the task
states; case/script counts must match; scripts must be distinct and
nonempty.

Replay then binds to the caller's ``./sandbox`` command -- ``reset``,
``exec``, ``grade``, ``down`` -- the same contract
``evolve/agents/independent_verifier_probes.md`` gives the agent: each
control in its own fresh container, ``correct`` must grade 0-exit and every
``wrong-N`` must grade nonzero, else the verifier's grader missed (or wrongly
fails) the semantic difference.
"""

from __future__ import annotations

import datetime
import errno
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def run_executable(argv, **kwargs) -> subprocess.CompletedProcess:
    """subprocess.run, retried when exec races a concurrent write (ETXTBSY).

    A thread that just wrote an executable can have its fd inherited by a
    child another thread is forking, so exec fails for a moment even though
    the file is complete."""
    for attempt in range(8):
        try:
            return subprocess.run(argv, **kwargs)
        except OSError as exc:
            if exc.errno != errno.ETXTBSY or attempt == 7:
                raise
            time.sleep(0.1 * (attempt + 1))
    raise AssertionError("unreachable")


class SemanticProbeMisses(RuntimeError):
    def __init__(self, messages: list[str], log_path: Path):
        self.log_path = log_path
        super().__init__("; ".join(messages) + f"; see {log_path}")


class SemanticProbeContract(RuntimeError):
    """The author wrote an incomplete contract or mismatched control scripts.

    Recoverable: the session that wrote them is on disk and can be asked to
    reconcile the contract and scripts before any sandbox replay begins.
    """


class _SandboxTransportFailure(RuntimeError):
    pass


_QUOTE_MIN_CHARS = 12

# Stderr shape of an unconfirmed sandbox transport failure (the command's
# effect is unknown, so grading must replay from reset, never just re-grade).
_TRANSPORT_ERROR = re.compile(
    r"sandbox error: \w*(?:BadGateway|Unavailable|Timeout)\w*: [^\n]*\n?"
)


def _normalized(text: str) -> str:
    """Whitespace collapsed and markdown emphasis/backticks dropped, so a quote
    copied out of rendered markdown still matches the file it came from."""
    return " ".join(re.sub(r"[`*]", "", text).split())


def _check_quote(pkg: Path, index: int, case: dict) -> None:
    """A case's ``quote`` must appear, as written, in the ``source`` it names:
    ``instruction.md`` or a file under ``environment/`` -- what the agent can
    read. A check whose clause cannot be quoted from there grades something the
    task never stated."""
    quote, source = case.get("quote"), case.get("source")
    if not isinstance(quote, str) or len(_normalized(quote)) < _QUOTE_MIN_CHARS:
        raise SemanticProbeContract(
            f"Semantic probe contract case {index} needs a `quote`: the public "
            f"sentence it checks, copied verbatim (at least {_QUOTE_MIN_CHARS} characters)"
        )
    if not isinstance(source, str) or not source.strip():
        raise SemanticProbeContract(
            f"Semantic probe contract case {index} needs a `source`: "
            "instruction.md or a path under environment/"
        )
    rel = Path(source.strip().removeprefix("./"))
    if (
        rel.is_absolute()
        or ".." in rel.parts
        or not (
            rel == Path("instruction.md")
            or (rel.parts and rel.parts[0] == "environment")
        )
    ):
        raise SemanticProbeContract(
            f"Semantic probe contract case {index}: source {source!r} is not "
            "instruction.md or a file under environment/"
        )
    path = pkg / rel
    try:
        text = path.read_text(errors="replace")
    except OSError:
        raise SemanticProbeContract(
            f"Semantic probe contract case {index}: source {source!r} does not exist"
        ) from None
    if _normalized(quote) not in _normalized(text):
        raise SemanticProbeContract(
            f"Semantic probe contract case {index}: its quote does not appear in "
            f"{source}. Quote the sentence the check rests on exactly as written, "
            "or drop the check if no public sentence states it"
        )


def load_probe_contract(pkg: Path) -> tuple[dict, list[str], dict[str, str]]:
    """Validate replay inputs before starting a sandbox."""
    probes = pkg / "run" / "verifier-probes"
    try:
        contract = json.loads((probes / "contract.json").read_text())
    except (FileNotFoundError, json.JSONDecodeError) as error:
        raise SemanticProbeContract(
            f"Missing or invalid probe contract: {error}"
        ) from error
    if not isinstance(contract, dict):
        raise SemanticProbeContract("Semantic probe contract must be an object")
    cases = contract.get("cases")
    if not isinstance(cases, list) or not cases:
        raise SemanticProbeContract("Semantic probe contract requires nonempty cases")
    for index, case in enumerate(cases, 1):
        for key in ("requirement", "wrong_behavior", "expected_failure"):
            if (
                not isinstance(case, dict)
                or not isinstance(case.get(key), str)
                or not case[key].strip()
            ):
                raise SemanticProbeContract(
                    f"Semantic probe contract case {index} missing {key}"
                )
        _check_quote(pkg, index, case)
    names = ["correct", *(f"wrong-{index}" for index in range(1, len(cases) + 1))]
    missing = [name for name in names if not (probes / f"{name}.sh").is_file()]
    extra = sorted(
        p.stem for p in probes.glob("wrong-*.sh") if p.stem not in names and p.is_file()
    )
    if missing or extra:
        raise SemanticProbeContract(
            f"contract declares {len(cases)} wrong case(s); "
            + (f"no script for {', '.join(missing)}" if missing else "")
            + ("; " if missing and extra else "")
            + (f"script(s) no case declares: {', '.join(extra)}" if extra else "")
        )
    scripts = {name: (probes / f"{name}.sh").read_text() for name in names}
    if any(not script.strip() for script in scripts.values()) or len(
        set(scripts.values())
    ) != len(scripts):
        raise SemanticProbeContract(
            "Semantic probes require distinct, nonempty scripts"
        )
    return contract, names, scripts


def verify_probes(
    pkg: Path,
    env: dict[str, str],
    timeout: int,
    *,
    down_own: bool = True,
    sandbox: str = "sandbox",
    transport_error: re.Pattern[str] = _TRANSPORT_ERROR,
    deadline: Callable[[str, int], int] | None = None,
    max_workers: int | None = None,
) -> None:
    """Replay every control, each in its own fresh sandbox, all at once.

    ``down_own=False`` leaves ``pkg``'s own container alone: the agent running
    ``./sandbox probes`` from its workspace keeps the container it works in.
    ``sandbox`` is the executable the workspace binds (the contract's
    ``./sandbox`` shim). ``deadline``, when given, maps ``(phase label,
    timeout)`` to a possibly tighter per-command timeout.
    """
    # PROBE_COMMAND_TIMEOUT_SEC caps every probe command (host side and the
    # in-sandbox exec): a witness that deadlocks otherwise holds its case for
    # the rest of the rewrite budget. 0 (default) leaves ``timeout`` the cap.
    cap = int(os.environ.get("PROBE_COMMAND_TIMEOUT_SEC", "0"))
    if cap > 0:
        timeout = min(timeout, cap)
    probes = pkg / "run" / "verifier-probes"
    contract, names, scripts = load_probe_contract(pkg)
    log_path = pkg / "run" / "verifier-probe-results.jsonl"
    missed = []
    log_lock = threading.Lock()

    def record(**values):
        with log_lock, log_path.open("a") as stream:
            stream.write(
                json.dumps(
                    {
                        "time": datetime.datetime.now(
                            datetime.timezone.utc
                        ).isoformat(),
                        **values,
                    }
                )
                + "\n"
            )

    def package_hashes():
        return {
            str(p.relative_to(pkg)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in pkg.rglob("*")
            if p.is_file() and "run" not in p.relative_to(pkg).parts
        }

    original_hashes = package_hashes()

    def probe_hashes():
        return {
            name: hashlib.sha256((probes / name).read_bytes()).hexdigest()
            for name in ["contract.json", *(f"{name}.sh" for name in names)]
        }

    original_probe_hashes = probe_hashes()
    record(
        status="start",
        contract=contract,
        scripts=scripts,
        package_sha256=original_hashes,
        probe_sha256=original_probe_hashes,
    )

    def run(
        case: str,
        phase: str,
        args: list[str],
        expected: int,
        attempt: int = 1,
        workspace: Path = pkg,
    ):
        record(
            case=case,
            phase=phase,
            status="start",
            args=args,
            attempt=attempt,
            workspace=str(workspace),
        )
        if phase == "grade":
            (workspace / "run" / "last-grade.json").unlink(missing_ok=True)
        command_timeout = (
            deadline(f"semantic probe {case}/{phase}", timeout)
            if deadline is not None and phase != "down"
            else timeout
        )
        try:
            result = run_executable(
                [str(workspace / sandbox), *args],
                cwd=workspace,
                env=env,
                capture_output=True,
                text=True,
                timeout=command_timeout,
            )
        except subprocess.TimeoutExpired:
            record(case=case, phase=phase, status="timeout", attempt=attempt)
            raise
        record(
            case=case,
            phase=phase,
            status="finished",
            returncode=result.returncode,
            stdout=result.stdout,
            stderr=result.stderr,
            attempt=attempt,
        )
        # An unconfirmed command may have changed state; replay from reset,
        # never just re-grade.
        if (
            phase in ("setup", "grade")
            and result.returncode == 2
            and not result.stdout
            and transport_error.fullmatch(result.stderr)
        ):
            raise _SandboxTransportFailure(
                f"Semantic probe {case}/{phase}: {result.stderr.strip()}"
            )
        if phase == "grade":
            diagnostic_path = workspace / "run" / "last-grade.json"
            if diagnostic_path.exists():
                record(
                    case=case,
                    phase="grade_diagnostics",
                    status="finished",
                    attempt=attempt,
                    result=json.loads(diagnostic_path.read_text()),
                )
            # Some graders provide only a reward; preserve details where available.
            record(case=case, phase="grade_details", status="start", attempt=attempt)
            details = run_executable(
                [
                    str(workspace / sandbox),
                    "exec",
                    "if [ -f /logs/verifier/ctrf.json ]; then cat /logs/verifier/ctrf.json; fi",
                ],
                cwd=workspace,
                env=env,
                capture_output=True,
                text=True,
                timeout=(
                    deadline(f"semantic probe {case}/grade details", timeout)
                    if deadline is not None
                    else timeout
                ),
            )
            record(
                case=case,
                phase="grade_details",
                status="finished",
                returncode=details.returncode,
                stdout=details.stdout,
                stderr=details.stderr,
                attempt=attempt,
            )
        if result.returncode != expected:
            message = f"Semantic probe {case}/{phase}: expected exit {expected}, got {result.returncode}"
            if phase == "grade" and (
                (case.startswith("wrong-") and result.returncode == 0)
                or (case == "correct" and result.returncode == 1)
            ):
                # Collect all semantic misses for repair; setup and grading errors still abort.
                missed.append(message)
            else:
                raise RuntimeError(f"{message}; see {log_path}")

    def replay_case(case):
        workspace = workspaces / case
        # Never copy a live container ID into another case's workspace.
        shutil.copytree(
            pkg,
            workspace,
            ignore=lambda directory, entries: {"run"}
            if Path(directory) == pkg
            else set(),
        )
        (workspace / "run").mkdir()
        for name in (
            "seed_size.json",
            "resources.json",
            "seed_literals.json",
            "pretest.json",
        ):
            source = pkg / "run" / name
            if source.exists():
                shutil.copy2(source, workspace / "run" / name)
        try:
            for attempt in (1, 2):
                try:
                    run(case, "reset", ["reset"], 0, attempt, workspace)
                    # Scripts execute only through the sandbox, never on the host.
                    run(
                        case,
                        "setup",
                        ["exec", scripts[case], "--timeout", str(timeout)],
                        0,
                        attempt,
                        workspace,
                    )
                    run(
                        case,
                        "grade",
                        ["grade"],
                        0 if case == "correct" else 1,
                        attempt,
                        workspace,
                    )
                    break
                except _SandboxTransportFailure as error:
                    if attempt == 2:
                        record(
                            case=case,
                            status="transport_failed",
                            attempt=attempt,
                            error=str(error),
                        )
                        raise
                    if (
                        package_hashes() != original_hashes
                        or probe_hashes() != original_probe_hashes
                    ):
                        record(
                            case=case,
                            status="recovery_refused",
                            reason="inputs_changed",
                        )
                        raise RuntimeError(
                            f"Semantic probe inputs changed before recovery; see {log_path}"
                        ) from error
                    record(
                        case=case,
                        status="transport_retry",
                        attempt=attempt + 1,
                        error=str(error),
                        package_sha256=original_hashes,
                        probe_sha256=original_probe_hashes,
                    )
        finally:
            run(case, "down", ["down"], 0, workspace=workspace)

    try:
        workspaces = Path(tempfile.mkdtemp(prefix="probe-cases-", dir=pkg / "run"))
        errors = []
        with ThreadPoolExecutor(
            max_workers=max_workers or min(3000, len(names))
        ) as pool:
            futures = {case: pool.submit(replay_case, case) for case in names}
            for case, future in futures.items():
                try:
                    future.result()
                except Exception as error:
                    record(case=case, status="error", error=str(error))
                    errors.append(error)
        if errors:
            raise errors[0]
        if missed:
            missed.sort()
            record(status="failed", errors=missed)
            raise SemanticProbeMisses(missed, log_path)
        record(status="passed")
    finally:
        if down_own:
            run("cleanup", "down", ["down"], 0)
