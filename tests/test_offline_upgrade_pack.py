"""Tests for scripts/offline_upgrade_pack.py: what is applied, and that nothing else ever is.

Every refusal test also checks that the installed stack is exactly as it was. Standard library and
pytest only; the one server is on loopback.
"""
from __future__ import annotations

import ast
import fcntl
import functools
import http.client
import http.server
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import threading
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import offline_upgrade_pack as oup  # noqa: E402
import rsi3_ed25519 as ed25519  # noqa: E402

SECRET = bytes(range(32))
PUBLIC = ed25519.publickey(SECRET)
SCRIPT = ROOT / "scripts" / "offline_upgrade_pack.py"


def make(tmp_path: Path, version: str, sequence: int, text: str | None = None, secret: bytes = SECRET) -> Path:
    source = tmp_path / f"src-{version}-{sequence}"
    (source / "bin").mkdir(parents=True)
    (source / "bin" / "run").write_text(f"#!/bin/sh\necho {text or version}\n")
    (source / "bin" / "run").chmod(0o755)
    (source / "@scope").mkdir()
    (source / "@scope" / "a+b c.js").write_text("x")
    out = tmp_path / f"{version}-{sequence}.tar"
    oup.build({"remnic": source, "selfforge": source}, version, sequence, secret, out)
    return out


def members(bundle: Path) -> list[tuple[tarfile.TarInfo, bytes]]:
    with tarfile.open(bundle) as archive:
        return [(m, archive.extractfile(m).read()) for m in archive]


def rewrite(bundle: Path, rows: list[tuple[tarfile.TarInfo, bytes]]) -> Path:
    with tarfile.open(bundle, "w") as archive:
        for member, data in rows:
            member.size = len(data)
            archive.addfile(member, io.BytesIO(data))
    return bundle


def signed(bundle: Path, change) -> Path:
    """The bundle with its manifest changed and signed again with the right key."""
    rows = members(bundle)
    manifest = json.loads(rows[0][1])
    change(manifest)
    raw = json.dumps(manifest).encode()
    rows[0] = (rows[0][0], raw)
    rows[1] = (rows[1][0], ed25519.sign(oup.CONTEXT + raw, SECRET).hex().encode())
    return rewrite(bundle, rows)


def snapshot(root: Path) -> dict[str, str]:
    return {str(path.relative_to(root)): os.readlink(path) if path.is_symlink() else
            path.read_text() if path.is_file() else "" for path in sorted(root.rglob("*"))}


@pytest.fixture(scope="session")
def first_release(tmp_path_factory):
    base = tmp_path_factory.mktemp("first")
    oup.apply(str(make(base, "1.0", 5)), PUBLIC, base / "stack")
    return base


@pytest.fixture
def stack(tmp_path, first_release):
    """A stack with release 1.0, sequence 5, applied; its bundle is tmp_path/1.0-5.tar."""
    shutil.copytree(first_release, tmp_path, symlinks=True, dirs_exist_ok=True)
    return tmp_path / "stack"


@pytest.fixture
def mirror(tmp_path):
    class Handler(http.server.SimpleHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/redirect":
                self.send_response(302)
                self.send_header("Location", "http://127.0.0.1:1/x.tar")
                self.end_headers()
            elif self.path == "/short":
                self.send_response(200)
                self.send_header("Content-Length", "5000")
                self.end_headers()
                self.wfile.write(b"x" * 100)
            else:
                super().do_GET()

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Handler, directory=str(tmp_path)))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()
    server.server_close()


def refuse(source, stack: Path, reason: str, public: bytes = PUBLIC, **options) -> None:
    before = snapshot(stack)
    with pytest.raises(oup.PackError, match=reason):
        oup.apply(str(source), public, stack, **options)
    assert snapshot(stack) == before


# ---- applying ---------------------------------------------------------------------

def test_apply_installs_every_file_and_switches_current(tmp_path, stack):
    assert os.readlink(stack / "current") == "releases/1.0"
    manifest, changed = oup.apply(str(make(tmp_path, "1.1", 6)), PUBLIC, stack)
    assert changed and oup.components(manifest) == ["remnic", "selfforge"]
    assert os.readlink(stack / "current") == "releases/1.1"
    run = stack / "current" / "remnic" / "bin" / "run"
    assert subprocess.check_output([run], text=True) == "1.1\n"
    assert (stack / "current" / "selfforge" / "@scope" / "a+b c.js").stat().st_mode & 0o777 == 0o644
    assert "1.0" in (stack / "releases" / "1.0" / "remnic" / "bin" / "run").read_text()
    assert not list(stack.glob(".stage-*"))


def test_apply_downloads_from_a_mirror(tmp_path, stack, mirror, monkeypatch):
    for name in ("http_proxy", "HTTP_PROXY", "all_proxy"):
        monkeypatch.setenv(name, "http://127.0.0.1:1")
    bundle = make(tmp_path, "1.1", 6)
    assert oup.apply(f"{mirror}/{bundle.name}", PUBLIC, stack)[1]
    assert os.readlink(stack / "current") == "releases/1.1"
    assert not list(stack.glob(".stage-*"))


def test_apply_reads_a_file_url(tmp_path, stack):
    bundle = make(tmp_path, "1.1", 6).rename(tmp_path / "a b.tar")
    assert oup.apply(bundle.as_uri(), PUBLIC, stack)[1]


def test_same_bundle_again_changes_nothing_and_repairs_damage(tmp_path, stack):
    bundle = tmp_path / "1.0-5.tar"
    before = snapshot(stack)
    assert not oup.apply(str(bundle), PUBLIC, stack)[1]
    assert snapshot(stack) == before
    (stack / "current" / "remnic" / "bin" / "run").write_text("damaged")
    assert oup.apply(str(bundle), PUBLIC, stack)[1]
    assert os.readlink(stack / "current") == "releases/1.0-2"
    assert "1.0" in (stack / "current" / "remnic" / "bin" / "run").read_text()


def test_leftovers_of_a_killed_run_are_removed(tmp_path, stack):
    (stack / ".stage-dead").mkdir()
    (stack / ".stage-dead" / "download.tar").write_text("half")
    oup.apply(str(make(tmp_path, "1.1", 6)), PUBLIC, stack)
    assert not list(stack.glob(".stage-*"))


def test_build_is_deterministic(tmp_path):
    first = make(tmp_path, "1.0", 5).read_bytes()
    oup.build({name: tmp_path / "src-1.0-5" for name in ("selfforge", "remnic")}, "1.0", 5, SECRET, tmp_path / "b.tar")
    assert (tmp_path / "b.tar").read_bytes() == first


# ---- refusing ---------------------------------------------------------------------

def test_another_key_is_refused(tmp_path, stack):
    other = bytes(32)
    refuse(make(tmp_path, "1.1", 6, secret=other), stack, "signature")
    refuse(make(tmp_path, "1.2", 7), stack, "signature", public=ed25519.publickey(other))


def test_a_signature_without_the_bundle_context_is_refused(tmp_path, stack):
    rows = members(bundle := make(tmp_path, "1.1", 6))
    rows[1] = (rows[1][0], ed25519.sign(rows[0][1], SECRET).hex().encode())
    refuse(rewrite(bundle, rows), stack, "signature")


def test_a_changed_manifest_is_refused(tmp_path, stack):
    rows = members(bundle := make(tmp_path, "1.1", 6))
    rows[0] = (rows[0][0], rows[0][1].replace(b'"sequence":6', b'"sequence":9'))
    refuse(rewrite(bundle, rows), stack, "signature")


@pytest.mark.parametrize("change,reason", [
    (lambda rows: rows.__setitem__(-1, (rows[-1][0], rows[-1][1][:-1] + b"!")), "SHA-256"),
    (lambda rows: rows.__setitem__(-1, (rows[-1][0], rows[-1][1] + b"!")), "another size"),
    (lambda rows: rows.pop(), "missing"),
    (lambda rows: rows.append((tarfile.TarInfo("remnic/extra"), b"x")), "not in the manifest"),
    (lambda rows: rows.pop(1), "manifest.sig"),
])
def test_changed_contents_are_refused(tmp_path, stack, change, reason):
    rows = members(bundle := make(tmp_path, "1.1", 6))
    change(rows)
    refuse(rewrite(bundle, rows), stack, reason)


def test_a_link_in_the_tar_is_refused(tmp_path, stack):
    rows = members(bundle := make(tmp_path, "1.1", 6))
    rows[-1][0].type, rows[-1][0].linkname = tarfile.SYMTYPE, "/etc/passwd"
    refuse(rewrite(bundle, [*rows[:-1], (rows[-1][0], b"")]), stack, "not a regular file")


def test_a_bundle_cut_short_is_refused(tmp_path, stack):
    bundle = make(tmp_path, "1.1", 6)
    data = bundle.read_bytes()
    for size in (0, 700, len(data) // 2, len(data) - 10240):
        bundle.write_bytes(data[:size])
        before = snapshot(stack)
        with pytest.raises((oup.PackError, tarfile.TarError)):
            oup.apply(str(bundle), PUBLIC, stack)
        assert snapshot(stack) == before


@pytest.mark.parametrize("path", [
    "../evil", "/etc/evil", "remnic/../../evil", "remnic//x", "remnic/./x", "remnic\\x", "manifest.json",
    "manifest.json/x", "remnic/a\nb", "remnic/", 7,
])
def test_a_signed_manifest_still_cannot_name_a_path_outside(tmp_path, stack, path):
    bundle = signed(make(tmp_path, "1.1", 6), lambda m: m["files"][0].update(path=path))
    refuse(bundle, stack, "not a path")


@pytest.mark.parametrize("change,reason", [
    (lambda m: m.update(version="../x"), "version"),
    (lambda m: m.update(version=".."), "version"),
    (lambda m: m.update(sequence=True), "sequence"),
    (lambda m: m.update(schema="other"), "schema"),
    (lambda m: m.update(files=[]), "no file"),
    (lambda m: m["files"][1].update(path=m["files"][0]["path"].upper().replace("REMNIC", "remnic")), "same place"),
    (lambda m: m["files"][1].update(path=m["files"][0]["path"] + "/x"), "same place"),
])
def test_a_malformed_signed_manifest_is_refused(tmp_path, stack, change, reason):
    refuse(signed(make(tmp_path, "1.1", 6), change), stack, reason)


def test_downgrade_needs_the_flag(tmp_path, stack):
    old, same = make(tmp_path, "0.9", 4), make(tmp_path, "1.0b", 5)
    refuse(old, stack, "sequence 4 is not above 5")
    refuse(same, stack, "sequence 5 is not above 5")
    oup.apply(str(old), PUBLIC, stack, allow_downgrade=True)
    assert os.readlink(stack / "current") == "releases/0.9"


def test_unknown_installed_release_is_refused_without_the_flag(tmp_path, stack):
    bundle = make(tmp_path, "1.1", 6)
    (stack / "current" / "manifest.json").unlink()
    refuse(bundle, stack, "cannot tell")
    assert oup.apply(str(bundle), PUBLIC, stack, allow_downgrade=True)[1]


def test_a_real_directory_at_current_is_never_replaced(tmp_path):
    into = tmp_path / "stack"
    (into / "current").mkdir(parents=True)
    (into / ".lock").touch()
    refuse(make(tmp_path, "1.1", 6), into, "not a symlink", allow_downgrade=True)


def test_two_applies_at_once_are_refused(tmp_path, stack):
    bundle = make(tmp_path, "1.1", 6)
    with open(stack / ".lock") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        refuse(bundle, stack, "another apply")


def test_build_refuses_links(tmp_path):
    source = tmp_path / "src"
    source.mkdir()
    (source / "link").symlink_to("/etc/hostname")
    with pytest.raises(oup.PackError, match="not a regular file"):
        oup.build({"remnic": source}, "1.0", 1, SECRET, tmp_path / "x.tar")
    assert not (tmp_path / "x.tar").exists()


# ---- where a bundle may come from ---------------------------------------------------

@pytest.mark.parametrize("source", [
    "http://8.8.8.8/x.tar", "http://169.254.169.254/x.tar", "http://0.0.0.0/x.tar", "http://100.64.0.1/x.tar",
    "http://[2606:4700::1]/x.tar", "http://[::ffff:8.8.8.8]/x.tar", "http://[fe80::1]/x.tar",
    "http://example.com/x.tar", "http://localhost/x.tar", "http://2130706433/x.tar", "http://10.0.0.1@8.8.8.8/x.tar",
    "https://10.0.0.1/x.tar", "ftp://10.0.0.1/x.tar", "s3://bucket/x.tar", "file://server/x.tar", "http:///x.tar",
])
def test_other_sources_are_refused_before_any_connection(stack, source, monkeypatch):
    def connect(*args, **options):
        raise AssertionError("opened a connection")

    monkeypatch.setattr(http.client, "HTTPConnection", connect)
    monkeypatch.setattr("socket.getaddrinfo", connect)
    refuse(source, stack, "not a|is a name|is not a loopback")


@pytest.mark.parametrize("path,reason", [("redirect", "302"), ("short", "100 of 5000"), ("absent.tar", "404")])
def test_a_bad_answer_from_the_mirror_is_refused(stack, mirror, path, reason):
    refuse(f"{mirror}/{path}", stack, reason)


# ---- all five components ---------------------------------------------------------------

def five(tmp_path: Path, *left_out: str) -> dict[str, Path]:
    sources = {name: tmp_path / "five" / name for name in oup.STACK if name not in left_out}
    for name, source in sources.items():
        source.mkdir(parents=True)
        (source / "run").write_text(name)
    return sources


def test_the_full_stack_is_the_one_the_airgap_smoke_runs():
    smoke = (ROOT / "tools" / "airgap_stack_smoke.py").read_text()
    line = next(line for line in smoke.splitlines() if line.startswith("COMPONENTS = "))
    assert sorted(ast.literal_eval(line.removeprefix("COMPONENTS = "))) == list(oup.STACK)


def test_full_stack_takes_all_five(tmp_path):
    key, out, into = tmp_path / "k", tmp_path / "b.tar", tmp_path / "stack"
    cli("keygen", key)
    given = [part for name, source in five(tmp_path).items() for part in ("--component", f"{name}={source}")]
    built = cli("build", *given, "--version", "1", "--sequence", 1, "--secret-key", key, "--out", out, "--full-stack")
    assert built.returncode == 0, built.stderr
    assert cli("verify", out, "--public-key", f"{key}.pub", "--full-stack").returncode == 0
    assert cli("apply", out, "--public-key", f"{key}.pub", "--into", into, "--full-stack").returncode == 0
    assert all((into / "current" / name / "run").read_text() == name for name in oup.STACK)


@pytest.mark.parametrize("absent", oup.STACK)
def test_full_stack_refuses_a_bundle_without_one_of_the_five(tmp_path, stack, absent):
    key, out = tmp_path / "k", tmp_path / "b.tar"
    key.write_text(SECRET.hex())
    (tmp_path / "k.pub").write_text(PUBLIC.hex())
    sources = five(tmp_path, absent)
    given = [part for name, source in sources.items() for part in ("--component", f"{name}={source}")]
    built = cli("build", *given, "--version", "9", "--sequence", 9, "--secret-key", key, "--out", out, "--full-stack")
    assert built.returncode == 1 and f"missing {absent}" in built.stderr and not out.exists()
    oup.build(sources, "9", 9, SECRET, out)
    before = snapshot(stack)
    for command in (["verify", out], ["apply", out, "--into", stack]):
        refused = cli(*command, "--public-key", f"{key}.pub", "--full-stack")
        assert refused.returncode == 1 and f"missing {absent}" in refused.stderr
    assert snapshot(stack) == before


def test_full_stack_refuses_a_component_it_does_not_know():
    with pytest.raises(oup.PackError, match="unknown extra"):
        oup.check_full_stack([*oup.STACK, "extra"])


def test_files_that_differ_in_case_are_named_and_one_can_be_left_out(tmp_path):
    source, out = tmp_path / "src", tmp_path / "b.tar"
    source.mkdir()
    (source / "THEORY.MD").write_text("old")
    (source / "THEORY.md").write_text("new")
    if len(list(source.iterdir())) == 1:
        pytest.skip("this disk ignores case")
    with pytest.raises(oup.PackError, match="'remnic/THEORY.MD' and 'remnic/THEORY.md'"):
        oup.build({"remnic": source}, "1", 1, SECRET, out)
    assert not out.exists()
    manifest = oup.build({"remnic": source}, "1", 1, SECRET, out, ["remnic/THEORY.MD"])
    assert [entry["path"] for entry in manifest["files"]] == ["remnic/THEORY.md"]


@pytest.mark.parametrize("exclude,reason", [("remnic/absent", "names no file"), ("remnic/f", "leaves nothing of remnic")])
def test_an_exclude_that_does_not_fit_is_refused(tmp_path, exclude, reason):
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "f").write_text("x")
    with pytest.raises(oup.PackError, match=reason):
        oup.build({"remnic": tmp_path / "src"}, "1", 1, SECRET, tmp_path / "b.tar", [exclude])
    assert not (tmp_path / "b.tar").exists()


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads every folder")
def test_a_folder_that_cannot_be_read_is_refused_not_left_out(tmp_path):
    source, out = tmp_path / "src", tmp_path / "b.tar"
    (source / "sub").mkdir(parents=True)
    (source / "a").write_text("a")
    (source / "sub" / "b").write_text("b")
    (source / "sub").chmod(0)
    try:
        with pytest.raises(oup.PackError, match="sub: cannot be read"):
            oup.build({"remnic": source}, "1", 1, SECRET, out)
    finally:
        (source / "sub").chmod(0o755)
    assert not out.exists()


def test_the_manifest_is_not_parsed_before_its_signature_is_checked(tmp_path, monkeypatch):
    bundle = make(tmp_path, "1", 1)
    monkeypatch.setattr(oup, "_check_manifest", lambda raw: pytest.fail("parsed"))
    with pytest.raises(oup.PackError, match="signature"):
        oup.read_bundle(bundle, ed25519.publickey(bytes(32)))


def test_current_moves_by_one_replace_after_the_release_is_in_place(tmp_path, stack, monkeypatch):
    bundle, moves, replace = make(tmp_path, "1.1", 6), [], os.replace

    def watched(source, target):
        assert os.readlink(stack / "current") == "releases/1.0"
        assert (Path(source).parent.parent / os.readlink(source) / "remnic" / "bin" / "run").is_file()
        moves.append(Path(target))
        replace(source, target)

    monkeypatch.setattr(os, "replace", watched)
    oup.apply(str(bundle), PUBLIC, stack)
    assert moves == [stack / "current"] and os.readlink(stack / "current") == "releases/1.1"


def test_exclude_works_from_the_command_line(tmp_path):
    key, source, out = tmp_path / "k", tmp_path / "src", tmp_path / "b.tar"
    key.write_text(SECRET.hex())
    source.mkdir()
    (source / "keep").write_text("x")
    (source / "drop").write_text("x")
    built = cli("build", "--component", f"remnic={source}", "--version", "1", "--sequence", 1, "--secret-key", key,
                "--out", out, "--exclude", "remnic/drop")
    assert built.returncode == 0, built.stderr
    assert [entry["path"] for entry in oup.read_bundle(out, PUBLIC)["files"]] == ["remnic/keep"]


# ---- command line --------------------------------------------------------------------

def cli(*args, gate=()) -> subprocess.CompletedProcess:
    return subprocess.run([*gate, sys.executable, str(SCRIPT), *map(str, args)], capture_output=True, text=True)


def test_command_line_from_key_to_stack(tmp_path):
    key, out, into = tmp_path / "k", tmp_path / "b.tar", tmp_path / "stack"
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "f").write_text("hello")
    assert cli("keygen", key).returncode == 0
    assert key.stat().st_mode & 0o777 == 0o600
    assert cli("keygen", key).returncode == 1
    built = cli("build", "--component", f"remnic={tmp_path / 'src'}", "--version", "1", "--sequence", 1,
                "--secret-key", key, "--out", out)
    assert built.returncode == 0, built.stderr
    assert cli("verify", out, "--public-key", f"{key}.pub").stdout.startswith("verified: version 1, sequence 1")
    applied = cli("apply", out, "--public-key", f"{key}.pub", "--into", into)
    assert applied.returncode == 0, applied.stderr
    assert (into / "current" / "remnic" / "f").read_text() == "hello"
    out.write_bytes(out.read_bytes().replace(b"hello", b"hellO"))
    refused = cli("verify", out, "--public-key", f"{key}.pub")
    assert refused.returncode == 1 and refused.stderr.startswith("refused: ")


@pytest.mark.skipif(not sys.platform.startswith("linux") or not shutil.which("strace"),
                    reason="air-gapped mode uses Linux strace")
def test_apply_makes_no_outbound_call_under_the_airgap_gate(tmp_path):
    (tmp_path / "pub").write_text(PUBLIC.hex())
    receipt = tmp_path / "receipt.json"
    gate = [sys.executable, str(ROOT / "tools" / "ci_airgap_smoke.py"), "--receipt", str(receipt)]
    done = cli("apply", make(tmp_path, "1.0", 1), "--public-key", tmp_path / "pub", "--into", tmp_path / "stack", gate=gate)
    assert done.returncode == 0, done.stderr
    assert json.loads(receipt.read_text())["outbound_cloud_calls"] == 0
    assert (tmp_path / "stack" / "current" / "remnic" / "bin" / "run").exists()
