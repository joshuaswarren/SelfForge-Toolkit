#!/usr/bin/env python3
"""Run the SelfForge smoke under a Linux outbound-network counter.

    python3 tools/ci_airgap_smoke.py bash tests/test_gen5_train.sh
    python3 tools/ci_airgap_smoke.py --log blocked.jsonl COMMAND [ARG ...]
    python3 tools/ci_airgap_smoke.py --receipt receipt.json COMMAND [ARG ...]

--log appends one JSON line per blocked cloud call: the syscall, the address it
was for, and the raw trace line. A clean run appends nothing.

--receipt writes one JSON document for the run, clean or not: the offline flags
that were set, the number of egress calls, and each call as --log records it.
`outbound_cloud_calls` is null, never 0, when the calls could not be counted.

Trace from process startup through all threads and children, including native
libraries. Inject failure *before* connect or a datagram send can reach the
network. The counter lives outside the smoke, so even a caught error counts.
The smoke needs no socket IPC: strace blocks those calls too, but Unix sockets
and kernel netlink requests aren't cloud calls. io_uring is reported as absent,
because its submissions would connect without any syscall for strace to see.
"""

import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path


CALLS = ("connect", "sendto", "sendmsg", "sendmmsg")
ENTRY = re.compile(r"\b(" + "|".join(CALLS) + r")\(")
# strace writes <UNIX-STREAM:[…]> for some Unix sockets and <UNIX:[…]> for others.
LOCAL = re.compile(r"sa_family=AF_(UNIX|NETLINK)\b|<(UNIX[-:]|NETLINK:)")


ADDRESS = re.compile(r'inet_(?:addr|pton)\((?:AF_INET6, )?"([^"]+)"')
PORT = re.compile(r"sin6?_port=htons\((\d+)\)")


def blocked_call(line: str) -> dict:
    """What a trace line tried to reach. A send on a bare buffer names no address."""
    address, port = ADDRESS.search(line), PORT.search(line)
    return {
        "syscall": ENTRY.search(line)[1],
        "address": address and address[1],
        "port": port and int(port[1]),
        "trace": line,
    }


# Fail hub lookups up front; the counter still catches anything that tries.
# SELFFORGE_AIRGAPPED covers what the counter can't see: a generated HTML
# report that would load CDN assets later, in the user's browser.
OFFLINE_FLAGS = {
    "HF_HUB_OFFLINE": "1",
    "HF_HUB_DISABLE_TELEMETRY": "1",
    "SELFFORGE_AIRGAPPED": "1",
}


def write_receipt(path: Path, command: list[str], status: int, exit_code: int | None,
                  blocked: list[str] | None, error: str | None = None) -> None:
    """`blocked` is None when there is no trace to count, which is not zero calls."""
    path.write_text(json.dumps({
        "schema": "selfforge-airgap-receipt/1",
        "verdict": "FAIL" if status else "PASS",
        "offline_flags": OFFLINE_FLAGS,
        "outbound_cloud_calls": None if blocked is None else len(blocked),
        "calls": [blocked_call(line) for line in blocked or ()],
        "command": command,
        "command_exit_code": exit_code,
        "commit": os.environ.get("GITHUB_SHA"),
        "error": error,
    }, indent=2) + "\n", encoding="utf-8")


def main(command: list[str]) -> int:
    outputs: dict[str, Path] = {}
    while command[:1] in (["--log"], ["--receipt"]) and len(command) > 1:
        outputs[command[0]], command = Path(command[1]), command[2:]
    log, receipt = outputs.get("--log"), outputs.get("--receipt")
    if receipt:  # invalid or interrupted runs must not leave an earlier PASS behind
        receipt.unlink(missing_ok=True)
    if not command:
        print("usage: ci_airgap_smoke.py [--log FILE] [--receipt FILE] COMMAND [ARG ...]",
              file=sys.stderr)
        return 2

    def uncounted(error: str, exit_code: int | None = None) -> int:
        print(f"[airgap] FAIL: {error}", file=sys.stderr)
        if receipt:
            write_receipt(receipt, command, 2, exit_code, None, error)
        return 2

    calls = ",".join(CALLS)
    env = {**os.environ, **OFFLINE_FLAGS}
    with tempfile.TemporaryDirectory() as tmp:
        trace = Path(tmp) / "network.trace"
        try:
            result = subprocess.run(
                [
                    "strace",
                    "-f",
                    "--seccomp-bpf",
                    "-q",
                    "-s0",  # don't record payloads
                    "--decode-fds=socket",
                    f"--trace={calls},io_uring_setup",
                    f"--inject={calls}:error=ENETUNREACH",
                    "--inject=io_uring_setup:error=ENOSYS",
                    f"--output={trace}",
                    "--",
                    *command,
                ],
                env=env,
            )
            lines = trace.read_text(errors="replace").splitlines()
        except OSError as exc:
            return uncounted(f"cannot collect strace: {exc}")

    # -q keeps process exit records even when no sockets were touched. Never
    # interpret a missing/empty trace as evidence of zero cloud calls.
    if not any("+++ exited with " in line for line in lines):
        return uncounted("no completed trace", result.returncode)

    # Count syscall entries, not resumed lines or successes. Count unknown
    # destinations too: e.g. sendmmsg can print only an abbreviated buffer.
    blocked = [line for line in lines if ENTRY.search(line) and not LOCAL.search(line)]
    cloud_calls = len(blocked)
    if log:
        with log.open("a", encoding="utf-8") as out:
            out.writelines(json.dumps(blocked_call(line)) + "\n" for line in blocked)
    status = result.returncode or int(cloud_calls > 0)
    if receipt:
        write_receipt(receipt, command, status, result.returncode, blocked)
    verdict = "FAIL" if status else "PASS"
    unit = "cloud call" if cloud_calls == 1 else "cloud calls"
    print(f"[airgap] {verdict}: {cloud_calls} {unit}")
    return status


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
