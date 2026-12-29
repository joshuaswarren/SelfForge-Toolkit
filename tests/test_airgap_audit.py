"""Every network mechanism in the repo is shut off in air-gapped mode.

tools/airgap_audit.py finds the call sites. Each mechanism it finds is run here
twice against a listener on this machine: once normally, where it must connect
(or the probe proves nothing), and once under tools/ci_airgap_smoke.py, where
the listener must see no connection.
"""

import json
import os
import re
import shutil
import socket
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
GATE = ROOT / "tools" / "ci_airgap_smoke.py"
sys.path.insert(0, str(ROOT / "tools"))

import airgap_audit  # noqa: E402

requires_strace = pytest.mark.skipif(
    not sys.platform.startswith("linux") or not shutil.which("strace"),
    reason="air-gapped mode uses Linux strace",
)

# (mechanism, needs, command). {port} is the listener; "py:" runs Python with
# scripts/ importable. SelfForge's own function is called where one fits.
PROBES = [
    ("urllib", None, "py:import commontraces_watch as m; m.fetch_bytes('http://127.0.0.1:{port}/')"),
    ("http.client", None, "py:from selfforge import fireworks_free as m;"
                          "m._HOST = '127.0.0.1:{port}'; m._read_resource('x', 'k')"),
    ("socket", None, "py:import socket; socket.create_connection(('127.0.0.1', {port}))"),
    # transformers installs httpx2, the drop-in the vendored benches fall back to.
    ("httpx", "httpx|httpx2", "py:import importlib.util as u;"
                              "m = __import__('httpx' if u.find_spec('httpx') else 'httpx2');"
                              "m.get('http://127.0.0.1:{port}/')"),
    ("hf-hub", "huggingface_hub", "py:import pathlib, fineenvs;"
                                  "fineenvs.fetch('selfforge/none', 'main', pathlib.Path('out'), ['*'])"),
    ("hf-from_pretrained", "transformers", "py:from transformers import AutoConfig;"
                                           "AutoConfig.from_pretrained('selfforge/none')"),
    ("hf-datasets", "datasets", "py:from datasets import load_dataset; load_dataset('selfforge/none')"),
    # Vendor SDKs dial from native code, which no Python-level guard would see.
    ("vendor-sdk", None, "py:import ctypes, socket, struct; s = socket.socket();"
                         "a = struct.pack('=H', 2) + struct.pack('!H', {port}) + bytes([127, 0, 0, 1]) + bytes(8);"
                         "ctypes.CDLL(None).connect(s.fileno(), a, 16)"),
    ("spawn", "curl", "curl -s -m 10 http://127.0.0.1:{port}/"),
    ("spawn", "git", "git ls-remote http://127.0.0.1:{port}/x.git"),
    ("spawn", "ssh", "ssh -F none -o BatchMode=yes -o ConnectTimeout=5 -p {port} 127.0.0.1 true"),
]
# Runs in the user's browser, outside any process SelfForge starts. See
# test_dashboard_requests_stay_on_its_own_origin and
# test_comparison_report_has_no_remote_assets_in_airgapped_mode.
BROWSER = "browser"


@pytest.fixture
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


def importable(names):
    """Whether a fresh interpreter has one of `names`; other tests alias modules in this one."""
    code = f"import importlib.util as u; raise SystemExit(not any(map(u.find_spec, {names.split('|')!r})))"
    return subprocess.run([sys.executable, "-c", code]).returncode == 0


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
            assert time.monotonic() < deadline, "the listener stopped accepting"
            time.sleep(0.01)
    seen = [peer for peer in hits if peer != own]
    hits.clear()
    return seen


def run(command, port, cwd, *, airgap):
    if command.startswith("py:"):
        argv = [sys.executable, "-c", command[3:].format(port=port)]
    else:
        argv = command.format(port=port).split()
    if airgap:
        argv = [sys.executable, str(GATE), *argv]
    env = {k: v for k, v in os.environ.items()
           if not k.startswith("HF_") and not k.lower().endswith("_proxy")}
    env |= {
        "PYTHONPATH": os.pathsep.join([str(ROOT / "scripts"), str(ROOT)]),
        "HF_ENDPOINT": f"http://127.0.0.1:{port}",
        "HF_HOME": str(cwd / "hf"),
    }
    return subprocess.run(argv, cwd=cwd, env=env, capture_output=True, text=True,
                          timeout=180, stdin=subprocess.DEVNULL)


def test_every_mechanism_found_has_a_probe():
    found = {site.mechanism for site in airgap_audit.scan()}
    assert found <= {p[0] for p in PROBES} | {BROWSER}


@requires_strace
@pytest.mark.parametrize("mechanism,needs,command", PROBES,
                         ids=[f"{m}-{n}" if m == "spawn" else m for m, n, _ in PROBES])
def test_mechanism_connects_normally_but_not_in_airgapped_mode(
        mechanism, needs, command, listener, tmp_path):
    if needs and not (shutil.which(needs) if mechanism == "spawn" else importable(needs)):
        pytest.skip(f"{needs} is not installed")
    port, hits = listener

    control = run(command, port, tmp_path, airgap=False)
    assert connections(port, hits), f"the probe never dialled, so it proves nothing: {control.stderr[-800:]}"

    gated = run(command, port, tmp_path, airgap=True)
    assert connections(port, hits) == []
    verdict = re.search(r"\[airgap\] (?:PASS|FAIL): (\d+) cloud call", gated.stdout)
    assert verdict, gated.stderr[-800:]
    if mechanism.startswith("hf-"):
        # HF_HUB_OFFLINE turns these to the local cache before they dial.
        assert verdict[1] == "0", gated.stdout + gated.stderr[-800:]
    else:
        assert int(verdict[1]) > 0, "blocked without being counted"


@requires_strace
def test_cached_hub_repo_loads_from_disk_in_airgapped_mode(listener, tmp_path):
    pytest.importorskip("transformers")
    port, hits = listener
    repo = tmp_path / "hf" / "hub" / "models--selfforge--cached"
    snapshot = repo / "snapshots" / ("0" * 40)
    snapshot.mkdir(parents=True)
    (repo / "refs").mkdir()
    (repo / "refs" / "main").write_text("0" * 40)
    (snapshot / "config.json").write_text(json.dumps({"model_type": "gpt2", "n_layer": 7}))
    result = run("py:from transformers import AutoConfig;"
                 "print('layers', AutoConfig.from_pretrained('selfforge/cached').n_layer)",
                 port, tmp_path, airgap=True)
    assert "layers 7" in result.stdout, result.stderr[-800:]
    assert "[airgap] PASS: 0 cloud calls" in result.stdout
    assert connections(port, hits) == []


@requires_strace
def test_docker_socket_is_unreachable_in_airgapped_mode(tmp_path):
    # `docker build` pulls through the daemon, which runs outside the trace. The
    # call is not counted as cloud, so it has to be blocked at the Unix socket.
    path = tmp_path / "docker.sock"
    code = f"py:import socket; print('rc', socket.socket(socket.AF_UNIX).connect_ex({str(path)!r}))"
    with socket.socket(socket.AF_UNIX) as daemon:
        daemon.bind(str(path))
        daemon.listen()
        assert "rc 0" in run(code, 0, tmp_path, airgap=False).stdout
        assert "rc 101" in run(code, 0, tmp_path, airgap=True).stdout  # ENETUNREACH


def test_dashboard_requests_stay_on_its_own_origin():
    web = ROOT / "vendor" / "tool-eval-bench" / "tool_eval_bench" / "web"
    policy = (web / "security.py").read_text(encoding="utf-8")
    assert "\"connect-src 'self'\"" in policy
    assert "\"default-src 'self'\"" in policy or "\"default-src 'none'\"" in policy


@requires_strace
def test_comparison_report_has_no_remote_assets_in_airgapped_mode(tmp_path):
    vendor = ROOT / "vendor" / "tool-eval-bench"
    code = (f"py:import sys; sys.path.insert(0, {str(vendor)!r});"
            "from tool_eval_bench.compare_reports._html import html_head; print(html_head())")
    remote = [s for s in airgap_audit.scan() if s.call.startswith("remote asset")]
    assert {s.path for s in remote} == {
        "vendor/tool-eval-bench/tool_eval_bench/compare_reports/_html.py"}
    assert "https://" in run(code, 0, tmp_path, airgap=False).stdout
    gated = run(code, 0, tmp_path, airgap=True).stdout
    assert "https://" not in gated
    assert "</style>" in gated and "[airgap] PASS: 0 cloud calls" in gated


def scan_python(source):
    return [(s.mechanism, s.call) for s in airgap_audit.scan_python("x.py", textwrap.dedent(source))]


@pytest.mark.parametrize("source,expected", [
    ("import urllib.request as u\nu.urlopen('x')", [("urllib", "urllib.request.urlopen")]),
    ("def f():\n    from httpx import AsyncClient as C\n    C()", [("httpx", "httpx.AsyncClient")]),
    ("import urllib.request\nurllib.request.Request('http://x')", []),
    ("M.from_pretrained(p, local_files_only=True)",
     [("hf-from_pretrained", "M.from_pretrained [local_files_only]")]),
    ("run(['ssh', *OPTS, host])", [("spawn", "ssh … …")]),
    ("run(['git', '-C', d, 'fetch'])", [("spawn", "git fetch")]),
    ("run(['git', 'status'])", []),
    ("BANNED = {'a': ('curl', 'wget', 'ssh')}", []),
    ("steps = {'up': f'hf upload {repo} .'}", [("spawn", "command text: hf")]),
    ('"""Run curl http://x to fetch."""', []),
    ("HEAD = '<script src=\"https://cdn.example/x.js\"></script>'",
     [("browser", "remote asset: cdn.example")]),
])
def test_python_scan(source, expected):
    assert scan_python(source) == expected


@pytest.mark.parametrize("line,expected", [
    ('"$RIFT" list --json', ["rift"]),
    ('"$VENV/bin/pip" install -q x', ["pip"]),
    ("git clone --quiet URL && git fetch origin", ["git clone", "git fetch"]),
    ("# curl http://x", []),
    ("git checkout main", []),
])
def test_shell_scan(line, expected):
    assert [s.call for s in airgap_audit.scan_shell("x.sh", line)] == expected
