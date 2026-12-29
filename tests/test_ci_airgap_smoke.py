"""Exercise the same process boundary as the air-gapped Gen-5 CI smoke."""

import json
import platform
import shutil
import socket
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

GATE = Path(__file__).resolve().parents[1] / "tools" / "ci_airgap_smoke.py"
requires_strace = pytest.mark.skipif(
    not sys.platform.startswith("linux") or not shutil.which("strace"),
    reason="the CI air-gap counter uses Linux strace",
)


def run_smoke(code, *options):
    return subprocess.run(
        [sys.executable, str(GATE), *map(str, options), sys.executable, "-c", textwrap.dedent(code)],
        capture_output=True,
        text=True,
        timeout=20,
    )


@requires_strace
def test_clean_smoke_reports_zero_and_excludes_local_ipc():
    result = run_smoke("""
        import socket
        with socket.socket(socket.AF_UNIX) as local:
            local.connect_ex('/nonexistent/selfforge.sock')
        print('smoke finished')
    """)
    assert result.returncode == 0, result.stderr
    assert "smoke finished" in result.stdout
    assert "[airgap] PASS: 0 cloud calls" in result.stdout


@requires_strace
def test_swallowed_connect_and_retry_still_fail_smoke():
    # Loopback only: even a broken guard must not contact an external host.
    result = run_smoke("""
        import errno, socket
        with socket.socket() as sock:
            try:
                sock.connect(('127.0.0.1', 0))
            except OSError as exc:
                assert exc.errno == errno.ENETUNREACH
            assert sock.connect_ex(('127.0.0.1', 0)) == errno.ENETUNREACH
        print('both attempts blocked')
    """)
    assert "both attempts blocked" in result.stdout, result.stderr
    assert result.returncode == 1
    assert "[airgap] FAIL: 2 cloud calls" in result.stdout


@requires_strace
def test_descendant_datagram_without_connect_is_counted():
    child = textwrap.dedent("""
        import errno, socket
        with socket.socket(type=socket.SOCK_DGRAM) as sock:
            try:
                sock.sendto(b'test', ('127.0.0.1', 9))
            except OSError as exc:
                assert exc.errno == errno.ENETUNREACH
                print('datagram blocked')
    """)
    result = run_smoke(f"""
        import subprocess, sys
        subprocess.run([sys.executable, '-c', {child!r}], check=True)
    """)
    assert "datagram blocked" in result.stdout, result.stderr
    assert result.returncode == 1
    assert "[airgap] FAIL: 1 cloud call" in result.stdout


@requires_strace
@pytest.mark.skipif(not socket.has_ipv6, reason="requires IPv6")
def test_ipv6_connect_ex_is_counted():
    result = run_smoke("""
        import errno, socket
        with socket.socket(socket.AF_INET6) as sock:
            assert sock.connect_ex(('::1', 0)) == errno.ENETUNREACH
    """)
    assert result.returncode == 1
    assert "[airgap] FAIL: 1 cloud call" in result.stdout, result.stderr


@requires_strace
def test_swallowed_http_request_by_hostname_is_counted():
    # The realistic leak: a library phones home and hides the failure. The
    # hostname is reserved and the counter blocks DNS, so nothing leaves.
    result = run_smoke("""
        import urllib.request
        try:
            urllib.request.urlopen('http://telemetry.invalid/ping', timeout=5)
        except OSError:
            print('request swallowed')
    """)
    assert "request swallowed" in result.stdout, result.stderr
    assert result.returncode == 1
    assert "[airgap] FAIL: " in result.stdout
    assert "FAIL: 0 cloud calls" not in result.stdout


@requires_strace
@pytest.mark.skipif(platform.machine() not in ("x86_64", "aarch64"), reason="syscall number")
def test_io_uring_cannot_bypass_the_counter():
    result = run_smoke("""
        import ctypes, errno
        libc = ctypes.CDLL(None, use_errno=True)
        params = ctypes.create_string_buffer(120)
        assert libc.syscall(425, 1, params) == -1
        assert ctypes.get_errno() == errno.ENOSYS
    """)
    assert result.returncode == 0, result.stderr
    assert "[airgap] PASS: 0 cloud calls" in result.stdout


@requires_strace
def test_zero_calls_do_not_mask_smoke_failure():
    result = run_smoke("raise SystemExit(44)")
    assert result.returncode == 44
    assert "[airgap] FAIL: 0 cloud calls" in result.stdout


@requires_strace
def test_receipt_lists_zero_egress_with_the_offline_flag_set(tmp_path):
    receipt = tmp_path / "receipt.json"
    result = run_smoke("""
        import os
        assert os.environ['SELFFORGE_AIRGAPPED'] == os.environ['HF_HUB_OFFLINE'] == '1'
    """, "--receipt", receipt)
    assert result.returncode == 0, result.stderr
    report = json.loads(receipt.read_text())
    assert report["schema"] == "selfforge-airgap-receipt/1"
    assert (report["verdict"], report["outbound_cloud_calls"], report["calls"]) == ("PASS", 0, [])
    assert report["offline_flags"]["SELFFORGE_AIRGAPPED"] == "1"
    assert (report["command_exit_code"], report["error"]) == (0, None)


@requires_strace
@pytest.mark.parametrize("proxy", [None, "http://127.0.0.1:3128"], ids=["ambient", "configured-proxy"])
def test_receipt_names_a_swallowed_external_call_and_the_run_fails(tmp_path, monkeypatch, proxy):
    if proxy:
        for name in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
            monkeypatch.setenv(name, proxy)
        for name in ("NO_PROXY", "no_proxy"):
            monkeypatch.delenv(name, raising=False)
    # 192.0.2.1 is reserved for documentation, and the gate blocks the call anyway.
    receipt, log = tmp_path / "receipt.json", tmp_path / "blocked.jsonl"
    result = run_smoke("""
        import urllib.request
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        try:
            opener.open('http://192.0.2.1:8080/ping', timeout=5)
        except OSError:
            pass
    """, "--log", log, "--receipt", receipt)
    assert result.returncode == 1
    report = json.loads(receipt.read_text())
    assert (report["verdict"], report["outbound_cloud_calls"]) == ("FAIL", 1)
    assert report["command_exit_code"] == 0  # the command hid it; the receipt does not
    [call] = report["calls"]
    assert (call["syscall"], call["address"], call["port"]) == ("connect", "192.0.2.1", 8080)
    assert json.loads(log.read_text()) == call


@requires_strace
def test_receipt_of_a_failing_command_is_not_a_pass(tmp_path):
    receipt = tmp_path / "receipt.json"
    assert run_smoke("raise SystemExit(44)", "--receipt", receipt).returncode == 44
    report = json.loads(receipt.read_text())
    assert (report["verdict"], report["outbound_cloud_calls"], report["command_exit_code"]) == ("FAIL", 0, 44)


def test_missing_command_removes_stale_pass_receipt(tmp_path):
    receipt = tmp_path / "receipt.json"
    receipt.write_text('{"verdict": "PASS", "outbound_cloud_calls": 0}')
    result = subprocess.run(
        [sys.executable, str(GATE), "--receipt", str(receipt)],
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert result.returncode == 2
    assert "usage:" in result.stderr
    assert not receipt.exists()


def test_missing_counter_fails_closed(monkeypatch, tmp_path):
    monkeypatch.setenv("PATH", str(tmp_path))
    receipt = tmp_path / "receipt.json"
    receipt.write_text('{"verdict": "PASS", "outbound_cloud_calls": 0}')  # left by an earlier run
    result = run_smoke("print('should not run')", "--receipt", receipt)
    assert result.returncode != 0
    assert "cannot collect strace" in result.stderr
    assert not result.stdout
    report = json.loads(receipt.read_text())
    assert (report["verdict"], report["outbound_cloud_calls"]) == ("FAIL", None)
    assert "cannot collect strace" in report["error"]


def test_empty_trace_is_not_a_clean_run(monkeypatch, tmp_path):
    tracer = tmp_path / "strace"
    tracer.write_text(
        "#!/bin/sh\n"
        'for arg; do case "$arg" in --output=*) : > "${arg#--output=}";; esac; done\n'
    )
    tracer.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path))
    receipt = tmp_path / "receipt.json"
    result = run_smoke("pass", "--receipt", receipt)
    assert result.returncode != 0
    assert "no completed trace" in result.stderr
    assert "0 cloud calls" not in result.stdout
    report = json.loads(receipt.read_text())
    assert (report["verdict"], report["outbound_cloud_calls"]) == ("FAIL", None)
