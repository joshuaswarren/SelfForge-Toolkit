#!/usr/bin/env python3
"""Run the SelfForge smoke under a Linux outbound-network counter.

    python3 tools/ci_airgap_smoke.py bash tests/test_gen5_train.sh

Trace from process startup through all threads and children, including native
libraries. Inject failure *before* connect or a datagram send can reach the
network. The counter lives outside the smoke, so even a caught error counts.
The smoke needs no socket IPC: strace blocks those calls too, but Unix sockets
and kernel netlink requests aren't cloud calls. io_uring is reported as absent,
because its submissions would connect without any syscall for strace to see.
"""

import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path


CALLS = ("connect", "sendto", "sendmsg", "sendmmsg")
ENTRY = re.compile(r"\b(" + "|".join(CALLS) + r")\(")
LOCAL = re.compile(r"sa_family=AF_(UNIX|NETLINK)\b|<(UNIX-|NETLINK:)")


def main(command: list[str]) -> int:
    if not command:
        print("usage: ci_airgap_smoke.py COMMAND [ARG ...]", file=sys.stderr)
        return 2

    calls = ",".join(CALLS)
    # Fail hub lookups up front; the counter still catches anything that tries.
    # SELFFORGE_AIRGAPPED covers what the counter can't see: a generated HTML
    # report that would load CDN assets later, in the user's browser.
    env = {
        **os.environ,
        "HF_HUB_OFFLINE": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1",
        "SELFFORGE_AIRGAPPED": "1",
    }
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
            print(f"[airgap] FAIL: cannot collect strace: {exc}", file=sys.stderr)
            return 2

    # -q keeps process exit records even when no sockets were touched. Never
    # interpret a missing/empty trace as evidence of zero cloud calls.
    if not any("+++ exited with " in line for line in lines):
        print("[airgap] FAIL: no completed trace", file=sys.stderr)
        return 2

    # Count syscall entries, not resumed lines or successes. Count unknown
    # destinations too: e.g. sendmmsg can print only an abbreviated buffer.
    cloud_calls = sum(
        1 for line in lines if ENTRY.search(line) and not LOCAL.search(line)
    )
    status = result.returncode or int(cloud_calls > 0)
    verdict = "FAIL" if status else "PASS"
    unit = "cloud call" if cloud_calls == 1 else "cloud calls"
    print(f"[airgap] {verdict}: {cloud_calls} {unit}")
    return status


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
