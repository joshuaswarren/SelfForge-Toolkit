"""Every network mechanism in the repo is shut off in air-gapped mode.

tools/airgap_audit.py finds the call sites. Each mechanism it finds is run here
twice against a listener on this machine: once normally, where it must connect
(or the probe proves nothing), and once under tools/ci_airgap_smoke.py, where
the listener must see no connection.
"""

import json
import shutil
import socket
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
GATE = ROOT / "tools" / "ci_airgap_smoke.py"
sys.path.insert(0, str(ROOT / "tools"))

import airgap_audit  # noqa: E402
import airgap_log  # noqa: E402
from airgap_log import PROBES, connections, run  # noqa: E402

requires_strace = pytest.mark.skipif(
    not sys.platform.startswith("linux") or not shutil.which("strace"),
    reason="air-gapped mode uses Linux strace",
)

# Runs in the user's browser, outside any process SelfForge starts. See
# test_dashboard_requests_stay_on_its_own_origin and
# test_comparison_report_has_no_remote_assets_in_airgapped_mode.
BROWSER = "browser"


@pytest.fixture
def listener():
    with airgap_log.listener() as served:
        yield served


def test_every_mechanism_found_has_a_probe():
    found = {site.mechanism for site in airgap_audit.scan()}
    assert found <= {p[0] for p in PROBES} | {BROWSER}


@requires_strace
@pytest.mark.parametrize("mechanism,needs,command", PROBES,
                         ids=[f"{m}-{n}" if m == "spawn" else m for m, n, _ in PROBES])
def test_mechanism_connects_normally_but_not_in_airgapped_mode(
        mechanism, needs, command, listener, tmp_path):
    if not airgap_log.available(needs):
        pytest.skip(f"{needs} is not installed")
    assert airgap_log.prove(mechanism, command, *listener, tmp_path)


@requires_strace
@pytest.mark.parametrize("kind", ["SOCK_STREAM", "SOCK_DGRAM"])
def test_a_local_socket_pair_is_not_a_cloud_call(kind, tmp_path):
    code = f"py:import socket; a, b = socket.socketpair(socket.AF_UNIX, socket.{kind}); a.send(b'x')"
    assert "[airgap] FAIL: 0 cloud calls" in run(code, 0, tmp_path, airgap=True).stdout  # blocked, so it raises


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
    # Saved through the real writer: the head is only one part of the page.
    code = (f"py:import sys, types; sys.path.insert(0, {str(vendor)!r});"
            "from tool_eval_bench.compare_reports._html import write_comparison_document as write;"
            "pair = types.SimpleNamespace(wdn='a', ver='1', date_str='today');"
            "write('report.html', pair, page_title='t', subtitle='s', footer_label='f',"
            " sections=['<p>the results</p>'], confirm_prefix='')")
    pages = {}
    for airgap in (False, True):
        result = run(code, 0, tmp_path, airgap=airgap)
        assert result.returncode == 0, result.stderr[-800:]
        pages[airgap] = (tmp_path / "report.html").read_text(encoding="utf-8")
    assert airgap_audit.REMOTE_ASSET.search(pages[False])
    assert airgap_audit.REMOTE_ASSET.search(pages[True]) is None
    assert "</style>" in pages[True] and "<p>the results</p>" in pages[True]


def test_every_page_that_makes_requests_is_covered_by_a_test_here():
    web = "vendor/tool-eval-bench/tool_eval_bench/web/static/"
    assert {s.path for s in airgap_audit.scan() if s.mechanism == BROWSER} == {
        web + "live.js", web + "state.js",  # test_dashboard_requests_stay_on_its_own_origin
        "vendor/tool-eval-bench/tool_eval_bench/compare_reports/_html.py"}


def scan_python(source):
    return [(s.mechanism, s.call) for s in airgap_audit.scan_python("x.py", textwrap.dedent(source))]


@pytest.mark.parametrize("source,expected", [
    ("import urllib.request as u\nu.urlopen('x')", [("urllib", "urllib.request.urlopen")]),
    ("def f():\n    from httpx import AsyncClient as C\n    C()", [("httpx", "httpx.AsyncClient")]),
    ("import urllib.request\nurllib.request.Request('http://x')", []),
    # A client is listed once, where it is made, however many requests it sends.
    ("import http.client\nc = http.client.HTTPSConnection(h)\nc.request('GET', '/a')\nc.request('GET', '/b')",
     [("http.client", "http.client.HTTPSConnection")]),
    ("M.from_pretrained(p, local_files_only=True)",
     [("hf-from_pretrained", "M.from_pretrained [local_files_only]")]),
    ("run(['ssh', *OPTS, host])", [("spawn", "ssh … …")]),
    ("run(['git', '-C', d, 'fetch'])", [("spawn", "git fetch")]),
    ("run(['git', 'status'])", []),
    ("run(['cargo', 'install', x])\nrun(['cargo', 'test'])", [("spawn", "cargo install")]),
    ("BANNED = {'a': ('curl', 'wget', 'ssh')}", []),
    ("steps = {'up': f'hf upload {repo} .'}", [("spawn", "command text: hf")]),
    ("import aiohttp\naiohttp.request('GET', u)\naiohttp.ClientTimeout(1)", [("aiohttp", "aiohttp.request")]),
    ("import smtplib\nsmtplib.SMTP_SSL(h, 465)", [("socket", "smtplib.SMTP_SSL")]),
    ("import imaplib\nimaplib.IMAP4_SSL(h)", [("socket", "imaplib.IMAP4_SSL")]),
    ("self._socket_mod.create_connection(a)", [("socket", "self._socket_mod.create_connection")]),
    ("import asyncio\nasyncio.get_running_loop().create_datagram_endpoint(P)",
     [("socket", "asyncio.get_running_loop().create_datagram_endpoint")]),
    ("from mlx_lm import load\nload(repo)", [("hf-from_pretrained", "mlx_lm.load")]),
    ("from sentence_transformers import SentenceTransformer as S\nS(m)",
     [("hf-from_pretrained", "sentence_transformers.SentenceTransformer")]),
    ("subprocess.run(['codex', 'exec', p])\nNAMES = ['codex', 'exec']", [("spawn", "codex")]),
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
    ("sudo apt-get install -y jq", ["apt-get"]),
    ("apt-get update -qq", ["apt-get"]),
    ("cargo test && brew list", []),
])
def test_shell_scan(line, expected):
    assert [s.call for s in airgap_audit.scan_shell("x.sh", line)] == expected


@pytest.mark.parametrize("path,source,expected", [
    ("src/a.ts", "const r = await fetch(url);", [("node-fetch", "fetch")]),
    ("src/a.ts", "const f = opts.fetchImpl ?? globalThis.fetch;", [("node-fetch", "globalThis.fetch")]),
    ("src/a.ts", "// fetch(url)\nasync function fetch(url) {\n}", []),
    ("src/a.ts", "class A {\n  async fetch(url: string): Promise<void> {\n  }\n}", []),
    ("src/a.ts", "const f: typeof fetch = stub;\nmemory.fetch(id);", []),
    ("src/a.ts", 'import https from "node:https";\ntransport.request(opts);', [("node-http", "transport.request")]),
    ("src/a.ts", "rpc.request(opts);\nrequest(opts);", []),
    ("src/a.ts", 'import { request } from "undici";\nrequest(url);', [("node-http", "request")]),
    ("src/a.ts", "axios.get(url);\naxios.create({});", [("node-http", "axios.get")]),
    ("src/a.ts", "new StreamableHTTPClientTransport(url);\nnew StdioClientTransport(c);",
     [("node-fetch", "StreamableHTTPClientTransport")]),
    ("src/a.ts", 'spawnSync("git", ["-C", dir, "fetch"]);\nspawnSync("git", ["status"]);', [("spawn", "git fetch")]),
    ("web/a.js", "fetch('/api');", [("browser", "fetch")]),
    ("ui/a.tsx", "fetch('/api');", [("browser", "fetch")]),
    ("a.go", 'http.Get(u)\nnet.Dial("unix", p)', [("native", "http.Get")]),
    ("a.zig", "const r = try client.fetch(.{});", [("native", "client.fetch")]),
    ("a.c", "if (connect(fd, ai->ai_addr, n) == 0)", [("native", "connect")]),
    ("a.cpp", "connect(button, &QPushButton::clicked, this, &W::go);", []),
    ("a.cpp", "m_ws->connectToHost(h, 80);\nm_net.get(QNetworkRequest(u));\nmap.get(key);",
     [("native", "connectToHost"), ("native", "get")]),
    ("a.qml", "var x = new XMLHttpRequest();\nQt.openUrlExternally(u)",
     [("native", "XMLHttpRequest"), ("browser", "openUrlExternally")]),
    ("a.swift", "let (d, _) = try await session.bytes(for: r)", [("device", "session.bytes")]),
    ("a.kt", "httpClient.newCall(request).execute()", [("device", "newCall")]),
    ("a.kt", 'loadUrl("about:blank")\nview.loadUrl(url)', [("device", "loadUrl")]),
])
def test_other_language_scan(path, source, expected):
    found = airgap_audit.SCANNERS[Path(path).suffix](path, source)
    assert [(s.mechanism, s.call) for s in found] == expected


def test_unix_sockets_are_not_egress():
    assert scan_python("import socket\nsocket.socket(socket.AF_UNIX)\nsocket.socket()") == [("socket", "socket.socket")]


@pytest.mark.parametrize("path,is_test", [
    ("packages/core/src/a.test.ts", True), ("tests/a.py", True), ("pkg/tests/a.py", True), ("a_test.go", True),
    ("packages/core/src/latest.ts", False), ("tools/contest.py", False),
])
def test_test_files_are_left_out(path, is_test):
    assert airgap_audit.is_test(Path(path)) == is_test


@pytest.fixture
def write_log(tmp_path, monkeypatch, capsys):
    """Log one-file projects, given as name=source. Returns (exit code, output, entries)."""
    def write(**sources):
        out = tmp_path / "egress.jsonl"
        argv = ["airgap_log.py", "--out", str(out)]
        for name, source in sources.items():
            root = tmp_path / name
            root.mkdir()
            (root / "a.py").write_text(source)
            subprocess.run(["git", "init", "-q"], cwd=root, check=True)
            subprocess.run(["git", "add", "."], cwd=root, check=True)
            argv += ["--repo", f"{name}={root}"]
        monkeypatch.setattr(sys, "argv", argv)
        monkeypatch.setattr(airgap_log, "commit", lambda root: f"head of {root.name}")
        code = airgap_log.main()
        return code, capsys.readouterr().out, [json.loads(line) for line in out.read_text().splitlines()]
    return write


@requires_strace
def test_log_lists_every_site_of_every_project_with_its_evidence(write_log):
    code, output, entries = write_log(
        one="import socket\nsocket.create_connection(('x', 1))\n",
        two="import urllib.request as u\nu.urlopen('x')\nH = '<script src=\"https://c.example/x\">'\n")
    assert code == 0, output
    assert [(e["project"], e["path"], e["line"], e["state"]) for e in entries] == [
        ("one", "a.py", 2, "blocked"), ("two", "a.py", 2, "blocked"), ("two", "a.py", 3, "outside")]
    assert all("ENETUNREACH" in e["evidence"] and "INJECTED" in e["evidence"] for e in entries[:2])
    assert [e["commit"] for e in entries] == ["head of one", "head of two", "head of two"]


def test_log_fails_on_a_mechanism_nothing_proves(write_log):
    code, output, entries = write_log(one="import websockets\nwebsockets.connect('x')\n")
    assert code == 1 and "egress log: FAIL" in output
    assert [e["state"] for e in entries] == ["unproven"]


def test_log_fails_on_a_project_with_no_sites(write_log):
    code, _, entries = write_log(empty="x = 1\n")
    assert code == 1 and entries == []


def test_a_probe_that_gets_through_is_not_called_blocked(monkeypatch, listener, tmp_path):
    # A gate that runs the command and blocks nothing.
    gate = tmp_path / "gate.py"
    gate.write_text("import subprocess, sys; subprocess.run(sys.argv[3:]); print('[airgap] PASS: 0 cloud calls')")
    monkeypatch.setattr(airgap_log, "GATE", gate)
    command = next(c for m, _, c in PROBES if m == "socket")
    with pytest.raises(AssertionError, match="connected in air-gapped mode"):
        airgap_log.prove("socket", command, *listener, tmp_path)
