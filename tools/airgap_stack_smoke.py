#!/usr/bin/env python3
"""Run the five projects together with no network, and write one pass/fail receipt.

    python3 tools/airgap_stack_smoke.py --receipt receipt.json \\
        --repo remnic=../remnic --repo darkhorse=../darkhorse \\
        --repo coreglass=../coreglass --repo neuralsplice=../neuralsplice

Everything runs in one network namespace whose only interface is loopback:

  selfforge     makes a tiny model and serves it with its Transformers backend
  neuralsplice  `splice up` puts its native door in front of that model
  remnic        the built server stores a memory and recalls it
  darkhorse     recalls from Remnic, asks the model through the door, and
                sends the turn back to Remnic
  coreglass     scans the model's weights and times the door against the model

The darkhorse step passes only if the memory it recalled reached the SelfForge
model. It drives Darkhorse's own Remnic client and NeuralSplice backend, not
the desktop daemon.

NeuralSplice's tools/airgap_smoke.py isolates the run and counts the attempts:
the kernel sees every packet that would leave, even when the caller hides the
error. It must first catch attempts planted for it. Not counted: a UDP socket
that connects and never sends, and Unix sockets to daemons on the host.

Darkhorse is private. --without-darkhorse runs the other four and requires
--darkhorse-receipt FILE, a fresh recorded audit and smoke from Darkhorse CI.
The stack receipt says INCOMPLETE even when that record passes: it is not a
shared run of all five. --plant-outbound makes one swallowed attempt to show
that the run fails.

--selfforge-receipt FILE adds the egress receipt of SelfForge's own audit
(ci_airgap_smoke.py --receipt FILE) to SelfForge's row and to the total. The run
fails if that file is missing, is not such a receipt, or did not pass.

--remnic-receipt FILE does the same for Remnic's own audit (its
scripts/airgap-smoke.mjs --receipt FILE). The run also fails if that receipt is
for another commit than the Remnic checkout tested here.

--neuralsplice-receipt FILE does the same for NeuralSplice's own audit (its
tools/airgap_smoke.py --json FILE), and fails on a step that audit skipped. That
audit does not write its commit: add it to FILE as `commit`.

--coreglass-receipt FILE does the same for Coreglass's own audit (its
tools/ci/airgap_audit.py --out FILE). Add the commit to FILE here too.

The receipt is read back after it is written. The run fails unless the file
itself has `outbound_cloud_calls` equal to 0, in total and for each project run.

Exit codes: 0 every requested step passed and nothing tried to leave; 1 a step
failed; 2 bad arguments, or attempts could not be counted, or the receipt does
not show zero; 3 something tried to leave.
"""

import argparse
import contextlib
import importlib.util
import json
import os
import shlex
import signal
import socket
import subprocess
import sys
import tempfile
import time
import types
import urllib.request
from collections.abc import Iterable, Iterator
from datetime import datetime, timezone
from pathlib import Path

import airgap_stack_parts as parts
from airgap_verdict import RECEIPTS, judge, load, recorded_component
from ci_airgap_smoke import OFFLINE_FLAGS

ROOT = Path(__file__).resolve().parents[1]
PARTS = Path(parts.__file__).resolve()
COMPONENTS = ("selfforge", "neuralsplice", "remnic", "darkhorse", "coreglass")
FLAGS = {**OFFLINE_FLAGS, "COREGLASS_AIR_GAPPED": "1"}
TOKEN = "airgap-stack"  # for a server that only exists inside the namespace
PASSED, STEP_FAILED, CANNOT_COUNT, OUTBOUND = 0, 1, 2, 3


def load_gate(neuralsplice: Path) -> types.ModuleType:
    spec = importlib.util.spec_from_file_location("ns_airgap", neuralsplice / "tools/airgap_smoke.py")
    gate = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = gate
    spec.loader.exec_module(gate)
    return gate


def free_port() -> int:
    with socket.create_server(("127.0.0.1", 0)) as server:
        return server.getsockname()[1]


class Stack:
    def __init__(self, gate: types.ModuleType, repos: dict[str, Path], scratch: Path,
                 services: contextlib.ExitStack) -> None:
        self.gate, self.repos, self.scratch, self.services = gate, repos, scratch, services
        home = scratch / "home"
        home.mkdir()
        # Nothing from the caller: no provider key, proxy or desktop bus can be used.
        self.env = {"PATH": os.environ["PATH"], "HOME": str(home), "LANG": "C.UTF-8", "TMPDIR": str(scratch),
                    "PYTHONDONTWRITEBYTECODE": "1", "REMNIC_AUTH_TOKEN": TOKEN, **FLAGS}
        self.model, self.prompts = scratch / "model", scratch / "prompts.jsonl"
        self.urls: dict[str, str] = {}
        self.evidence: dict[str, dict] = {}

    def url(self, component: str) -> str:
        if component not in self.urls:
            raise self.gate.StepFailed(f"not run: {component} is not up")
        return self.urls[component]

    def run(self, *command: str, ok: tuple[int, ...] = (0,), **env: str) -> str:
        try:
            done = subprocess.run(command, env={**self.env, **env}, cwd=self.scratch, capture_output=True,
                                  text=True, timeout=180, check=False)
        except subprocess.TimeoutExpired as error:
            raise self.gate.StepFailed(f"{Path(command[0]).name} did not finish in 180 s") from error
        if done.returncode not in ok:
            raise self.gate.StepFailed(f"exit {done.returncode}: {(done.stderr or done.stdout)[-2000:]}")
        return done.stdout

    @contextlib.contextmanager
    def service(self, name: str, command: list[str], ready: str, **env: str) -> Iterator[None]:
        log = self.scratch / f"{name}.log"
        with log.open("w") as output:
            process = subprocess.Popen(command, env={**self.env, **env}, cwd=self.scratch, stdout=output,
                                       stderr=subprocess.STDOUT, start_new_session=True)
        try:
            deadline = time.monotonic() + 120
            while True:
                request = urllib.request.Request(ready, headers={"Authorization": f"Bearer {TOKEN}"})
                with contextlib.suppress(OSError), urllib.request.urlopen(request, timeout=5):
                    break
                if process.poll() is not None or time.monotonic() > deadline:
                    raise self.gate.StepFailed(f"{name} did not start: {log.read_text(errors='replace')[-2000:]}")
                time.sleep(0.2)
            yield
        finally:
            with contextlib.suppress(ProcessLookupError, subprocess.TimeoutExpired):
                os.killpg(process.pid, signal.SIGTERM)
                process.wait(timeout=20)
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            process.wait()

    # --- one step per project ---

    def selfforge(self) -> None:
        self.run(sys.executable, "-c",
                 "import sys, pathlib; from airgap_stack_parts import make_model; make_model(pathlib.Path(sys.argv[1]))",
                 str(self.model), PYTHONPATH=str(PARTS.parent))
        port = free_port()
        url = f"http://127.0.0.1:{port}"
        self.services.enter_context(self.service(
            "selfforge", [sys.executable, str(PARTS), "engine", str(self.model), str(port), str(self.prompts)],
            f"{url}/health"))
        answer = parts.ask(url, parts.MODEL, parts.QUESTION)
        if answer != parts.ask(url, parts.MODEL, parts.QUESTION):
            raise self.gate.StepFailed("the same prompt gave two answers")
        self.urls["selfforge"] = url
        self.evidence["selfforge"] = {"served_model": parts.MODEL, "answer_characters": len(answer)}

    def neuralsplice(self) -> None:
        engine, repo = self.url("selfforge"), self.repos["neuralsplice"]
        port = free_port()
        url = f"http://127.0.0.1:{port}"
        path = os.pathsep.join((str(repo / "composer/src"), str(repo / "layer-splice")))
        splice = [sys.executable, "-m", "hccomposer.cli"]
        self.services.enter_context(self.service(
            "neuralsplice",
            [*splice, "up", "--endpoints", f"{engine}@llamacpp", "--port", str(port),
             "--lengths", "64,256,1024", "--decode-tokens", "8",
             "--state", str(self.scratch / "topology.json"), "--out", str(self.scratch / "service")],
            f"{url}/v1/models", PYTHONPATH=path))
        self.run(*splice, "doctor", "--url", url, PYTHONPATH=path)
        if parts.ask(url, parts.MODEL, parts.QUESTION) != parts.ask(engine, parts.MODEL, parts.QUESTION):
            raise self.gate.StepFailed("the door changed the model's answer")
        self.urls["neuralsplice"] = url
        self.evidence["neuralsplice"] = {"doctor": "passed", "answer_matches_engine": True}

    def remnic(self) -> None:
        port = free_port()
        url = f"http://127.0.0.1:{port}"
        config = self.scratch / "remnic.config.json"
        config.write_text(json.dumps({
            "remnic": {"memoryDir": str(self.scratch / "memory"), "openaiApiKey": False},
            # QMD may not be installed: open after its first failed warm-up, not a minute later.
            "server": {"readinessDegradedAfterAttempts": 1}}))
        self.services.enter_context(self.service(
            "remnic", ["node", str(self.repos["remnic"] / "packages/remnic-server/bin/remnic-server.js"),
                       "--config", str(config), "--host", "127.0.0.1", "--port", str(port)],
            f"{url}/engram/v1/health"))

        def post(route: str, body: dict) -> str:
            request = urllib.request.Request(
                f"{url}/engram/v1/{route}", json.dumps(body).encode(),
                {"Authorization": f"Bearer {TOKEN}", "Content-Type": "application/json"})
            with urllib.request.urlopen(request, timeout=30) as response:
                return response.read().decode()

        post("memories", {"content": "The Quillback ferry leaves from the copper pier.", "category": "fact"})
        if "copper pier" not in post("recall", {"query": "Where does the Quillback ferry leave from?"}):
            raise self.gate.StepFailed("recall did not return the stored memory")
        self.urls["remnic"] = url
        self.evidence["remnic"] = {"stored_and_recalled": True}

    def darkhorse(self) -> None:
        memory, door = self.url("remnic"), self.url("neuralsplice")
        before = self.prompts.read_text().count("\n")
        turn = json.loads(self.run(sys.executable, str(PARTS), "darkhorse", memory, door,
                                   PYTHONPATH=str(self.repos["darkhorse"])))
        asked = [json.loads(line) for line in self.prompts.read_text().splitlines()[before:]]
        if not any(parts.FACT in prompt and parts.QUESTION in prompt for prompt in asked):
            raise self.gate.StepFailed("the recalled memory did not reach the SelfForge model")
        self.evidence["darkhorse"] = {**turn, "memory_reached_model": True}

    def coreglass(self) -> None:
        engine, door = self.url("selfforge"), self.url("neuralsplice")
        coreglass, path = [sys.executable, "-m", "coreglass"], str(self.repos["coreglass"])
        # The model has one dead row, the padding embedding, and exit 1 reports it.
        scan = json.loads(self.run(*coreglass, "dead-scan", str(self.model), "--json", ok=(1,), PYTHONPATH=path))
        if scan["totals"]["dead_rows"] != 1:
            raise self.gate.StepFailed(f"dead-scan should find the one padding row: {scan['totals']}")
        arms = [shlex.join([sys.executable, str(PARTS), "ask", url, parts.MODEL, parts.QUESTION])
                for url in (engine, door)]
        timing = json.loads(self.run(*coreglass, "abab", "--a", arms[0], "--b", arms[1], "--load", "turn",
                                     "--pairs", "5", "--json", PYTHONPATH=path))
        load, = timing["loads"]
        self.evidence["coreglass"] = {"tensors_scanned": scan["totals"]["tensors_scanned"], "dead_rows": 1,
                                      "timed_pairs": len(load["pairs"])}


def plant_outbound() -> None:
    with contextlib.suppress(OSError):
        socket.create_connection(("192.0.2.77", 443), timeout=2).close()


def inside(args: argparse.Namespace) -> int:
    gate = load_gate(args.repos["neuralsplice"])
    with tempfile.TemporaryDirectory(prefix="airgap-stack-") as directory:
        scratch = Path(directory)
        gate.isolate(scratch)
        interfaces = [name for _, name in socket.if_nameindex()]
        namespace = os.readlink("/proc/self/ns/net")
        if interfaces != ["lo"] or namespace == args.host_namespace:
            raise gate.CannotCount(f"not isolated: {namespace} has {interfaces}")
        counter = gate.OutboundCounter()
        gate.self_check(counter)
        services = contextlib.ExitStack()
        stack = Stack(gate, args.repos, scratch, services)
        try:
            steps = [(name, getattr(stack, name)) for name in COMPONENTS if name in args.repos]
            if args.plant_outbound:
                steps.append(("planted attempt", plant_outbound))
            # Stopping them is a step too: a process can try to leave as it exits.
            _, report = gate.run_steps(counter, [*steps, ("shutdown", services.close)])
        finally:
            services.close()
    report |= {"evidence": stack.evidence,
               "isolation": {"network_namespace": namespace, "interfaces": interfaces, "counter_self_check": "passed"}}
    args.report.write_text(json.dumps(report))
    return PASSED


def revision(repo: Path) -> dict:
    def git(*command: str) -> str | None:
        done = subprocess.run(["git", "-C", str(repo), *command], capture_output=True, text=True, check=False)
        return done.stdout.strip() if done.returncode == 0 else None

    changes = git("status", "--porcelain", "--untracked-files=no")
    return {"commit": git("rev-parse", "HEAD"), "modified": None if changes is None else bool(changes)}


def build_receipt(report: dict | None, revisions: dict[str, dict], error: str | None = None) -> tuple[int, dict]:
    """`report` is None when nothing was counted, which is not zero calls."""
    rows = {row["step"]: row for row in (report or {}).get("steps", ())}
    components = {}
    for name in COMPONENTS:
        row = rows.pop(name, None)
        components[name] = {
            **revisions.get(name, {"commit": None, "modified": None}),
            "verdict": row["verdict"] if row else "NOT RUN",
            "outbound_cloud_calls": len(row["outbound"]) if row else None,
            "calls": row["outbound"] if row else [],
            "detail": row["detail"] if row else "",
            "evidence": (report or {}).get("evidence", {}).get(name, {}),
        }
    calls = report and sum(len(row["outbound"]) for row in report["steps"])
    ran = [name for name in COMPONENTS if name in revisions]
    passed = report is not None and all(components[name]["verdict"] == "PASS" for name in ran) \
        and all(row["verdict"] == "PASS" for row in rows.values())
    code = CANNOT_COUNT if report is None else OUTBOUND if calls else PASSED if passed else STEP_FAILED
    verdict = "FAIL" if code else "PASS" if len(ran) == len(COMPONENTS) else "INCOMPLETE"
    return code, {
        "schema": "selfforge-stack-airgap-receipt/1",
        "verdict": verdict,
        "outbound_cloud_calls": calls,
        "not_run": [name for name in COMPONENTS if components[name]["verdict"] == "NOT RUN"],
        "isolation": (report or {}).get("isolation"),
        "offline_flags": FLAGS,
        "components": components,
        "other_steps": list(rows.values()),
        "ci_run": os.environ.get("GITHUB_RUN_ID"),
        "error": error,
    }


def add_egress_receipt(code: int, receipt: dict, path: Path, name: str = "selfforge") -> int:
    """Count a project's own egress receipt in the stack's, and return the new exit code.

    A receipt that is missing or has no count makes the counts null, not zero.
    """
    row = receipt["components"][name]
    calls = None
    egress, problem = load(path)
    if egress is not None:
        calls, problem = judge(egress, RECEIPTS[name])
    # Not SelfForge's: it has GITHUB_SHA, which in another project's CI is that project's commit.
    if name != "selfforge" and problem is None and (row["commit"] is None or egress.get("commit") != row["commit"]):
        calls = None  # zero calls at another commit says nothing about this one
        problem = f"it is for commit {egress.get('commit')!r}, but the smoke tested {row['commit']!r}"
    row["egress_receipt"] = egress
    for counted in (receipt, row):
        before = counted["outbound_cloud_calls"]
        counted["outbound_cloud_calls"] = None if before is None or calls is None else before + calls
    if problem is None:
        return code
    row["verdict"] = receipt["verdict"] = "FAIL"
    receipt["error"] = "; ".join(filter(None, (receipt["error"], f"{name}: egress receipt: {problem}")))
    if calls:
        return OUTBOUND
    return code or (CANNOT_COUNT if calls is None else STEP_FAILED)


def add_darkhorse_receipt(code: int, receipt: dict, path: Path) -> int:
    recorded = recorded_component(path, RECEIPTS["darkhorse"], datetime.now(timezone.utc))
    # Leave the local smoke row as NOT RUN; the private CI audit is separate evidence.
    receipt["components"]["darkhorse"]["recorded_egress"] = recorded
    if recorded["verdict"] == "PASS":
        return code

    # A rejected record can prove an outbound attempt, but it cannot vouch for zero.
    calls, total = recorded["outbound_cloud_calls"], receipt["outbound_cloud_calls"]
    receipt["outbound_cloud_calls"] = total + calls if calls and total is not None else None
    receipt["verdict"] = "FAIL"
    receipt["error"] = "; ".join(filter(None, (receipt["error"], f"darkhorse: {recorded['problem']}")))
    return OUTBOUND if calls else code or CANNOT_COUNT


def receipt_problem(path: Path, ran: Iterable[str]) -> str | None:
    """Why the receipt on disk does not show zero outbound calls, or None if it does."""
    receipt = json.loads(path.read_text(encoding="utf-8"))
    rows = {"receipt": receipt, **{name: receipt.get("components", {}).get(name, {}) for name in ran}}
    for where, row in rows.items():
        if "outbound_cloud_calls" not in row:
            return f"{where}: outbound_cloud_calls is missing"
        calls = row["outbound_cloud_calls"]
        if type(calls) is not int or calls != 0:  # type(): False == 0
            return f"{where}: outbound_cloud_calls is {calls!r}, not 0"
    return None


def parse(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo", action="append", default=[], metavar="NAME=PATH")
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--selfforge-receipt", type=Path, metavar="FILE")
    parser.add_argument("--remnic-receipt", type=Path, metavar="FILE")
    parser.add_argument("--neuralsplice-receipt", type=Path, metavar="FILE")
    parser.add_argument("--coreglass-receipt", type=Path, metavar="FILE")
    parser.add_argument("--darkhorse-receipt", type=Path, metavar="FILE")
    parser.add_argument("--without-darkhorse", action="store_true")
    parser.add_argument("--plant-outbound", action="store_true")
    parser.add_argument("--report", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--host-namespace", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    args.receipt.unlink(missing_ok=True)  # an interrupted run must not leave an earlier PASS behind
    if args.without_darkhorse and args.darkhorse_receipt is None:
        parser.error("--without-darkhorse requires --darkhorse-receipt")
    if args.darkhorse_receipt is not None and not args.without_darkhorse:
        parser.error("--darkhorse-receipt requires --without-darkhorse")
    args.repos = {"selfforge": ROOT}
    for item in args.repo:
        name, _, path = item.partition("=")
        if name not in COMPONENTS or not path or not Path(path).is_dir():
            parser.error(f"--repo {item}: want NAME=DIRECTORY, NAME one of {', '.join(COMPONENTS)}")
        args.repos[name] = Path(path).resolve()
    wanted = set(COMPONENTS) - ({"darkhorse"} if args.without_darkhorse else set())
    if set(args.repos) != wanted:
        parser.error(f"--repo must name exactly: {', '.join(sorted(wanted - {'selfforge'}))}")
    return args


def main(argv: list[str]) -> int:
    args = parse(argv)
    if args.report:
        return inside(args)
    report = error = None
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "report.json"
        try:
            gate = load_gate(args.repos["neuralsplice"])
            gate.check_host()
            done = subprocess.run([*gate.UNSHARE, sys.executable, str(Path(__file__).resolve()), *argv,
                                   "--report", str(path), "--host-namespace", os.readlink("/proc/self/ns/net")],
                                  check=False)
            if done.returncode == 0:
                report = json.loads(path.read_text())
            else:
                error = f"the isolated run ended with exit {done.returncode} before it could report"
        except (OSError, RuntimeError, ValueError) as why:
            error = str(why)
    code, receipt = build_receipt(report, {name: revision(repo) for name, repo in args.repos.items()}, error)
    if args.selfforge_receipt:
        code = add_egress_receipt(code, receipt, args.selfforge_receipt)
    if args.remnic_receipt:
        code = add_egress_receipt(code, receipt, args.remnic_receipt, "remnic")
    if args.neuralsplice_receipt:
        code = add_egress_receipt(code, receipt, args.neuralsplice_receipt, "neuralsplice")
    if args.coreglass_receipt:
        code = add_egress_receipt(code, receipt, args.coreglass_receipt, "coreglass")
    if args.darkhorse_receipt:
        code = add_darkhorse_receipt(code, receipt, args.darkhorse_receipt)
    error = receipt["error"]
    args.receipt.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    problem = receipt_problem(args.receipt, args.repos)
    if code == PASSED and problem:
        code, error = CANNOT_COUNT, problem
        receipt |= {"verdict": "FAIL", "error": error}  # the kept file must not say PASS
        args.receipt.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    count = "uncounted" if receipt.get("outbound_cloud_calls") is None else receipt["outbound_cloud_calls"]
    print(f"[airgap-stack] {receipt['verdict']}: outbound cloud calls: {count}" + (f"; {error}" if error else ""))
    return code


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
