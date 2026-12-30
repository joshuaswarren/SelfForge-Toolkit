#!/usr/bin/env python3
"""Write the egress log: the outbound call sites, and what air-gapped mode does to each.

    python3 tools/airgap_log.py --repo selfforge=. --repo remnic=../remnic --out egress.jsonl

Each project is a checkout on this machine. tools/airgap_audit.py finds the call
sites. Every mechanism found is then run here twice against a listener on this
machine: once normally, where it must connect (or the probe proves nothing), and
once under tools/ci_airgap_smoke.py, where the listener must see no connection.

One JSON line per call site. `state` is
  blocked   its mechanism was run under the gate and could not connect;
            `evidence` is the syscall the gate refused, or the offline setting
            that kept it from dialling
  outside   the gate cannot reach it; `evidence` says why
  unproven  no probe ran for its mechanism here

The proof is per mechanism, not per call site: the sites themselves are not run.
A client object is one site, where it is made, however many requests it sends.

Exit codes: 0 every site is blocked or outside; 1 a site is unproven or a
mechanism got through; 2 bad arguments.
"""

import argparse
import contextlib
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GATE = ROOT / "tools" / "ci_airgap_smoke.py"
sys.path.insert(0, str(ROOT / "tools"))

import airgap_audit  # noqa: E402

# (mechanism, needs, command). {port} is the listener; "py:" runs Python with
# scripts/ importable, "js:" runs Node. SelfForge's own function is called where
# one fits.
PROBES = [
    ("urllib", None, "py:import commontraces_watch as m; m.fetch_bytes('http://127.0.0.1:{port}/')"),
    ("http.client", None, "py:from selfforge import fireworks_free as m;"
                          "m._HOST = '127.0.0.1:{port}'; m._read_resource('x', 'k')"),
    ("socket", None, "py:import socket; socket.create_connection(('127.0.0.1', {port}))"),
    # transformers installs httpx2, the drop-in the vendored benches fall back to.
    ("httpx", "httpx|httpx2", "py:import importlib.util as u;"
                              "m = __import__('httpx' if u.find_spec('httpx') else 'httpx2');"
                              "m.get('http://127.0.0.1:{port}/')"),
    ("aiohttp", "aiohttp", "py:import aiohttp, asyncio\n"
                           "async def main():\n"
                           "    async with aiohttp.ClientSession() as s: await s.get('http://127.0.0.1:{port}/')\n"
                           "asyncio.run(main())"),
    ("hf-hub", "huggingface_hub", "py:import pathlib, fineenvs;"
                                  "fineenvs.fetch('selfforge/none', 'main', pathlib.Path('out'), ['*'])"),
    ("hf-from_pretrained", "transformers", "py:from transformers import AutoConfig;"
                                           "AutoConfig.from_pretrained('selfforge/none')"),
    ("hf-datasets", "datasets", "py:from datasets import load_dataset; load_dataset('selfforge/none')"),
    # Vendor SDKs dial from native code, which no Python-level guard would see.
    ("vendor-sdk", None, "py:import ctypes, socket, struct; s = socket.socket();"
                         "a = struct.pack('=H', 2) + struct.pack('!H', {port}) + bytes([127, 0, 0, 1]) + bytes(8);"
                         "ctypes.CDLL(None).connect(s.fileno(), a, 16)"),
    # Go and Zig enter the kernel without libc; C and Qt go through it, as above.
    ("native", None, "py:import ctypes, platform, socket, struct; s = socket.socket();"
                     "a = struct.pack('=H', 2) + struct.pack('!H', {port}) + bytes([127, 0, 0, 1]) + bytes(8);"
                     "n = dict(x86_64=42, aarch64=203)[platform.machine()];"
                     "ctypes.CDLL(None).syscall(n, s.fileno(), a, 16)"),
    ("node-fetch", "node", "js:fetch('http://127.0.0.1:{port}/').catch(() => 0)"),
    ("node-http", "node", "js:require('http').get('http://127.0.0.1:{port}/').on('error', () => 0)"),
    ("node-socket", "node", "js:require('net').connect({port}, '127.0.0.1').on('error', () => 0)"),
    ("spawn", "curl", "curl -s -m 10 http://127.0.0.1:{port}/"),
    ("spawn", "git", "git ls-remote http://127.0.0.1:{port}/x.git"),
    ("spawn", "ssh", "ssh -F none -o BatchMode=yes -o ConnectTimeout=5 -p {port} 127.0.0.1 true"),
]
PROGRAMS = {"curl", "git", "node", "ssh"}  # needs that are looked up on PATH, not imported
# Runs outside any process under the gate.
OUTSIDE = {
    "browser": "runs in a browser, which is not started under the gate",
    "device": "runs in a phone or macOS app; the gate is Linux only",
}


@contextlib.contextmanager
def listener():
    """A loopback server outside the air gap that records every connection."""
    hits = []
    with socket.create_server(("127.0.0.1", 0)) as server:
        def serve():
            while True:
                try:
                    conn, peer = server.accept()
                except OSError:
                    return
                hits.append(peer)
                with conn:
                    conn.settimeout(2)
                    try:
                        conn.recv(65536)
                        conn.sendall(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                    except OSError:
                        pass

        threading.Thread(target=serve, daemon=True).start()
        yield server.getsockname()[1], hits
        server.shutdown(socket.SHUT_RDWR)


def connections(port, hits):
    """Every connection made so far, including any the listener has yet to accept.

    Connections are accepted in order, so once our own shows up, all earlier
    ones have too.
    """
    with socket.create_connection(("127.0.0.1", port), timeout=30) as marker:
        own = marker.getsockname()
        marker.shutdown(socket.SHUT_WR)
        deadline = time.monotonic() + 30
        while own not in hits:
            if time.monotonic() > deadline:
                raise RuntimeError("the listener stopped accepting")
            time.sleep(0.01)
    seen = [peer for peer in hits if peer != own]
    hits.clear()
    return seen


def available(needs):
    """Whether the program is on PATH, or a fresh interpreter has one of the modules."""
    if not needs or needs in PROGRAMS:
        return not needs or bool(shutil.which(needs))
    code = f"import importlib.util as u; raise SystemExit(not any(map(u.find_spec, {needs.split('|')!r})))"
    return subprocess.run([sys.executable, "-c", code]).returncode == 0


def run(command, port, cwd, *, airgap, log=None):
    if command.startswith("py:"):
        argv = [sys.executable, "-c", command[3:].format(port=port)]
    elif command.startswith("js:"):
        argv = ["node", "-e", command[3:].format(port=port)]
    else:
        argv = command.format(port=port).split()
    if airgap:
        argv = [sys.executable, str(GATE), *(["--log", str(log)] if log else []), *argv]
    env = {k: v for k, v in os.environ.items()
           if not k.startswith("HF_") and not k.lower().endswith("_proxy")}
    env |= {
        "PYTHONPATH": os.pathsep.join([str(ROOT / "scripts"), str(ROOT)]),
        "HF_ENDPOINT": f"http://127.0.0.1:{port}",
        "HF_HOME": str(cwd / "hf"),
    }
    return subprocess.run(argv, cwd=cwd, env=env, capture_output=True, text=True,
                          timeout=180, stdin=subprocess.DEVNULL)


def prove(mechanism, command, port, hits, cwd):
    """Run one probe both ways. Returns the evidence; raises AssertionError if it proves nothing."""
    control = run(command, port, cwd, airgap=False)
    if not connections(port, hits):
        raise AssertionError(f"the probe never dialled, so it proves nothing: {control.stderr[-800:]}")

    log = cwd / "blocked.jsonl"
    log.unlink(missing_ok=True)
    gated = run(command, port, cwd, airgap=True, log=log)
    if connections(port, hits):
        raise AssertionError("it connected in air-gapped mode")
    verdict = re.search(r"\[airgap\] (?:PASS|FAIL): (\d+) cloud call", gated.stdout)
    if not verdict:
        raise AssertionError(f"the gate gave no verdict: {gated.stderr[-800:]}")
    blocked = [json.loads(line) for line in log.read_text().splitlines()]
    if len(blocked) != int(verdict[1]):
        raise AssertionError(f"{verdict[1]} blocked calls but {len(blocked)} logged")
    if mechanism.startswith("hf-"):
        # HF_HUB_OFFLINE turns these to the local cache before they dial.
        if blocked:
            raise AssertionError(f"it dialled despite HF_HUB_OFFLINE: {blocked[0]['trace']}")
        return "HF_HUB_OFFLINE=1: local cache only, never dials"
    if not blocked:
        raise AssertionError("blocked without being counted")
    # The pid and port change on every run; the rest is stable.
    return re.sub(r"^\d+\s+|<[^>]*>|htons\(\d+\)", lambda m: "htons(…)" if m[0][0] == "h" else "",
                  blocked[0]["trace"])


def prove_all(mechanisms):
    """{mechanism: (state, evidence)} for each one, running every probe it has."""
    results = {}
    with tempfile.TemporaryDirectory() as tmp, listener() as (port, hits):
        for mechanism in sorted(mechanisms):
            if mechanism in OUTSIDE:
                results[mechanism] = ("outside", OUTSIDE[mechanism])
                continue
            probes = [p for p in PROBES if p[0] == mechanism]
            state, evidence = ("blocked", None) if probes else ("unproven", "no probe for this mechanism")
            for _, needs, command in probes:
                if not available(needs):
                    state, evidence = "unproven", f"{needs} is not installed"
                    break
                try:
                    proof = prove(mechanism, command, port, hits, Path(tmp))
                    evidence = evidence or proof  # every probe must pass; the first one is quoted
                except (AssertionError, OSError, RuntimeError, subprocess.TimeoutExpired) as exc:
                    state, evidence = "unproven", str(exc)
                    break
            results[mechanism] = (state, evidence)
    return results


def commit(root):
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, check=True,
                          capture_output=True, text=True).stdout.strip()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo", action="append", required=True, metavar="NAME=PATH",
                        help="a project to log; repeat for more")
    parser.add_argument("--out", type=Path, required=True, help="JSONL file to write")
    args = parser.parse_args()
    repos = {}
    for item in args.repo:
        name, _, path = item.partition("=")
        if not name or not Path(path or "?").is_dir() or name in repos:
            parser.error(f"--repo {item}: want a new NAME and an existing PATH")
        repos[name] = Path(path)

    sites = {name: airgap_audit.scan(root) for name, root in repos.items()}
    results = prove_all({s.mechanism for found in sites.values() for s in found})

    with args.out.open("w", encoding="utf-8") as out:
        for name, found in sites.items():
            head = commit(repos[name])
            for s in found:
                state, evidence = results[s.mechanism]
                out.write(json.dumps({"project": name, "commit": head, **s._asdict(),
                                      "state": state, "evidence": evidence}, ensure_ascii=False) + "\n")

    for mechanism, (state, evidence) in results.items():
        print(f"{mechanism:20} {state:9} {evidence}")
    print()
    failed = False
    for name, found in sites.items():
        states = Counter(results[s.mechanism][0] for s in found)
        failed |= not found or states["unproven"] > 0  # an empty scan is a wrong path, not a clean project
        print(f"{name:14} {len(found):4} egress points: {states['blocked']} blocked, "
              f"{states['outside']} outside the gate, {states['unproven']} unproven")
    print(f"egress log: {'FAIL' if failed else 'PASS'}: {args.out}")
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
