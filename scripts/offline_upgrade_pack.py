#!/usr/bin/env python3
"""Build, verify and apply a signed upgrade bundle for a stack that has no internet access.

    python3 scripts/offline_upgrade_pack.py keygen release.key          # also writes release.key.pub
    python3 scripts/offline_upgrade_pack.py build --secret-key release.key --version 2027.1 --sequence 7 \\
        --component selfforge=dist/selfforge --component remnic=dist/remnic --out stack-2027.1.tar
    python3 scripts/offline_upgrade_pack.py verify SOURCE --public-key release.key.pub
    python3 scripts/offline_upgrade_pack.py apply SOURCE --public-key release.key.pub --into /opt/stack

SOURCE is a path, a file:// URL, or http://ADDRESS[:PORT]/... where ADDRESS is a loopback or private IP
address. Names are refused, because looking one up can leave the network; so are proxies and redirects.
Plain HTTP is enough: the signature, not the transport, is what is trusted.

`apply` writes <into>/releases/<version>/<component>/... and then points the symlink <into>/current at it
in one step. Until that step the running release is untouched. It runs nothing from the bundle and
restarts nothing. Details: docs/offline-upgrade-pack.md

Exit 0: done. 1: refused, reason on stderr. 2: wrong arguments.
"""
from __future__ import annotations

import argparse
import contextlib
import fcntl
import hashlib
import http.client
import ipaddress
import os
import re
import shutil
import sys
import tarfile
import tempfile
from pathlib import Path
from typing import Any, Iterable, Iterator
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import rsi3_ed25519 as ed25519  # noqa: E402
from selfforge import upgrade_pack as up  # noqa: E402
from selfforge.upgrade_pack import PackError  # noqa: E402

SCHEMA = "selfforge/offline-upgrade-bundle/v1"
MANIFEST, SIGNATURE = "manifest.json", "manifest.sig"
# Signed in front of the manifest, so a signature made for anything else never fits a bundle.
CONTEXT = SCHEMA.encode() + b"\n"
# Not link-local: 169.254.169.254 is where clouds serve instance metadata.
MIRROR_NETWORKS = [ipaddress.ip_network(net) for net in (
    "127.0.0.0/8", "10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "::1/128", "fc00::/7")]
TIMEOUT_SECONDS = 60
# What --full-stack requires. The same five as COMPONENTS in tools/airgap_stack_smoke.py.
STACK = ("coreglass", "darkhorse", "neuralsplice", "remnic", "selfforge")

_CHUNK = 1 << 20
_VERSION = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")
_COMPONENT = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}")  # no dot, so never manifest.json


# ---- keys -----------------------------------------------------------------------

def _read_hex(path: Path, size: int, what: str) -> bytes:
    text = path.read_text(encoding="ascii").strip()
    if not re.fullmatch(rf"[0-9a-f]{{{size * 2}}}", text):
        raise PackError(f"{path}: not {what} ({size * 2} lower-case hex digits)")
    return bytes.fromhex(text)


def keygen(path: Path) -> Path:
    """Write a new secret key at `path`, readable by its owner only, and the public key beside it."""
    public_path = Path(f"{path}.pub")
    for target in (path, public_path):
        if os.path.lexists(target):
            raise PackError(f"{target}: exists already")
    secret, public = ed25519.keygen()
    with open(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w", encoding="ascii") as sink:
        sink.write(secret.hex() + "\n")
    with open(public_path, "x", encoding="ascii") as sink:
        sink.write(public.hex() + "\n")
    return public_path


# ---- manifest -------------------------------------------------------------------

def _check_path(path: Any) -> str:
    """`<component>/<path>`. Wider than an eval pack allows: packages hold names with @, + and spaces."""
    if (not isinstance(path, str) or not path.isprintable() or "\\" in path or "/" not in path
            or any(part in ("", ".", "..") or len(part.encode()) > 255 for part in path.split("/"))
            or not _COMPONENT.fullmatch(path.split("/")[0])):
        raise PackError(f"{path!r} is not a path a bundle may hold")
    return path


def _check_manifest(raw: bytes) -> dict[str, Any]:
    manifest = up._loads(raw, MANIFEST)
    if not isinstance(manifest, dict) or manifest.get("schema") != SCHEMA:
        raise PackError(f"{MANIFEST}: schema is not {SCHEMA!r}")
    if set(manifest) != {"schema", "version", "sequence", "files"}:
        raise PackError(f"{MANIFEST}: needs exactly schema, version, sequence and files")
    if not isinstance(manifest["version"], str) or not _VERSION.fullmatch(manifest["version"]):
        raise PackError(f"{MANIFEST}: version {manifest['version']!r} is not a name of letters, digits, '.', '_', '-'")
    if type(manifest["sequence"]) is not int or manifest["sequence"] < 1:
        raise PackError(f"{MANIFEST}: sequence is not a whole number above 0")
    if not isinstance(manifest["files"], list) or not manifest["files"]:
        raise PackError(f"{MANIFEST}: lists no file")
    paths = []
    for entry in manifest["files"]:
        if not isinstance(entry, dict) or set(entry) != {"path", "sha256", "bytes", "executable"}:
            raise PackError(f"{MANIFEST}: a file needs exactly path, sha256, bytes and executable")
        paths.append(_check_path(entry["path"]))
        if (not isinstance(entry["sha256"], str) or not re.fullmatch(r"[0-9a-f]{64}", entry["sha256"])
                or type(entry["bytes"]) is not int or entry["bytes"] < 0 or type(entry["executable"]) is not bool):
            raise PackError(f"{MANIFEST}: {entry['path']!r} has a sha256, size or executable flag that is not one")
    # A case-insensitive disk would write two such files, or a file and a folder, to one place.
    places: dict[str, str] = {}
    for path in paths:
        if (other := places.get(path.casefold())) is not None:
            raise PackError(f"{MANIFEST}: two files have the same place: {other!r} and {path!r}")
        places[path.casefold()] = path
    for path in paths:
        for cut in (at for at, letter in enumerate(path) if letter == "/"):
            if (other := places.get(path[:cut].casefold())) is not None:
                raise PackError(f"{MANIFEST}: two files have the same place: {other!r} and {path!r}")
    return manifest


def components(manifest: dict[str, Any]) -> list[str]:
    return sorted({entry["path"].split("/")[0] for entry in manifest["files"]})


def check_full_stack(names: Any) -> None:
    missing, extra = sorted(set(STACK) - set(names)), sorted(set(names) - set(STACK))
    if missing or extra:
        raise PackError("not the full stack: " + "; ".join(
            f"{what} {', '.join(those)}" for what, those in (("missing", missing), ("unknown", extra)) if those))


# ---- build ------------------------------------------------------------------------

def build(sources: dict[str, Path], version: str, sequence: int, secret: bytes, out: Path,
          exclude: Iterable[str] = ()) -> dict[str, Any]:
    """Write the signed bundle at `out`, without the files `exclude` names as `<component>/<path>`.
    The same inputs and key give the same bytes."""
    if os.path.lexists(out):
        raise PackError(f"{out}: exists already")
    found: dict[str, Path] = {}
    files = []
    excluded = set(exclude)
    unused = set(excluded)
    for name, root in sorted(sources.items()):
        for inside, source in up._source_files(root):
            if f"{name}/{inside}" in excluded:
                unused.discard(f"{name}/{inside}")
                continue
            path = _check_path(f"{name}/{inside}")
            stream, size = up._open_regular(source)
            with stream:
                files.append({"path": path, "sha256": hashlib.file_digest(stream, "sha256").hexdigest(),
                              "bytes": size, "executable": bool(os.fstat(stream.fileno()).st_mode & 0o100)})
            found[path] = source
    if unused:
        raise PackError(f"--exclude names no file: {', '.join(sorted(unused))}")
    if emptied := sorted(set(sources) - {path.split("/")[0] for path in found}):
        raise PackError(f"--exclude leaves nothing of {', '.join(emptied)}")
    raw = up._canon({"schema": SCHEMA, "version": version, "sequence": sequence, "files": files})
    _check_manifest(raw)
    with tempfile.TemporaryDirectory(prefix=".offline-upgrade-", dir=out.parent) as stage:
        staged = Path(stage) / "bundle.tar"
        with tarfile.open(staged, "w", format=tarfile.PAX_FORMAT) as archive:
            for name, data in ((MANIFEST, raw), (SIGNATURE, ed25519.sign(CONTEXT + raw, secret).hex().encode())):
                (Path(stage) / name).write_bytes(data)
                _add(archive, name, Path(stage) / name, len(data))
            for entry in files:
                _add(archive, entry["path"], found[entry["path"]], entry["bytes"])
        # Reading it back also catches a source file that changed after it was hashed.
        manifest = read_bundle(staged, ed25519.publickey(secret))
        if os.path.lexists(out):
            raise PackError(f"{out}: exists already")
        os.rename(staged, out)
    return manifest


def _add(archive: tarfile.TarFile, name: str, source: Path, size: int) -> None:
    member = tarfile.TarInfo(name)  # time 0, owner 0, mode 0644
    member.size = size
    stream, _ = up._open_regular(source)
    with stream:
        archive.addfile(member, stream)


# ---- download ---------------------------------------------------------------------

def fetch(source: str, folder: Path) -> Path:
    """The bundle as a local file. An http source is downloaded into `folder`."""
    if "://" not in source:
        return Path(source)
    url = urlsplit(source)
    if url.scheme == "file" and url.netloc in ("", "localhost"):
        return Path(unquote(url.path))
    if url.scheme != "http" or url.username is not None or not url.hostname:
        raise PackError(f"{source}: not a path, a file:// URL or an http:// URL of a local mirror")
    try:
        address = ipaddress.ip_address(url.hostname)
    except ValueError:
        raise PackError(f"{source}: {url.hostname!r} is a name; give the mirror's IP address") from None
    if not any(address in network for network in MIRROR_NETWORKS):
        raise PackError(f"{source}: {address} is not a loopback or private address")
    # http.client reads no proxy settings and follows no redirect.
    connection = http.client.HTTPConnection(str(address), url.port or 80, timeout=TIMEOUT_SECONDS)
    with contextlib.closing(connection):
        connection.request("GET", (url.path or "/") + (f"?{url.query}" if url.query else ""))
        response = connection.getresponse()
        if response.status != 200:
            raise PackError(f"{source}: the mirror answered {response.status}, not 200")
        size = response.length
        if size is None:
            raise PackError(f"{source}: the mirror gave no Content-Length")
        if size > shutil.disk_usage(folder).free:
            raise PackError(f"{source}: {size} bytes do not fit on the disk of {folder}")
        target, received = folder / "download.tar", 0
        with open(target, "xb") as sink:
            while chunk := response.read(_CHUNK):
                received += len(chunk)
                sink.write(chunk)
    if received != size:
        raise PackError(f"{source}: the download stopped after {received} of {size} bytes")
    return target


# ---- verify -----------------------------------------------------------------------

def read_bundle(path: Path, public: bytes, into: Path | None = None) -> dict[str, Any]:
    """The manifest, after the signature and every file were checked. With `into`, an empty directory,
    the files are written there as they are hashed, so the bytes checked are the bytes written."""
    members = up._tar_members(path)

    def head(wanted: str, limit: int) -> bytes:
        name, size, stream = next(members, ("", 0, None))
        if name != wanted or stream is None or size > limit:
            raise PackError(f"{path}: {wanted} is not where a bundle has it, or is too large")
        return stream.read(limit)

    with contextlib.closing(members):
        raw, signature = head(MANIFEST, up.MAX_MANIFEST_BYTES), head(SIGNATURE, 128)
        # Nothing in the manifest is looked at before this.
        if not re.fullmatch(rb"[0-9a-f]{128}", signature) or not ed25519.verify(
                CONTEXT + raw, bytes.fromhex(signature.decode()), public):
            raise PackError(f"{path}: the signature is not one by this public key")
        manifest = _check_manifest(raw)
        if into is not None:
            needed = sum(entry["bytes"] for entry in manifest["files"])
            if needed > shutil.disk_usage(into).free:
                raise PackError(f"{path}: {needed} bytes do not fit on the disk of {into}")
            _write(into / MANIFEST, [raw], False)
            _write(into / SIGNATURE, [signature], False)
        for entry in manifest["files"]:
            name, size, stream = next(members, ("", 0, None))
            if name != entry["path"] or stream is None or size != entry["bytes"]:
                raise PackError(f"{path}: {entry['path']!r} is missing, out of order or of another size")
            digest = hashlib.sha256()
            chunks = _hashed(stream, digest)
            if into is not None:
                _write(into / name, chunks, entry["executable"])
            else:
                for _ in chunks:
                    pass
            if digest.hexdigest() != entry["sha256"]:
                raise PackError(f"{path}: {name!r} does not match its SHA-256")
        extra = next(members, None)
        if extra is not None:
            raise PackError(f"{path}: {extra[0]!r} is not in the manifest")
    return manifest


def _hashed(stream: Any, digest: Any) -> Iterator[bytes]:
    while chunk := stream.read(_CHUNK):
        digest.update(chunk)
        yield chunk


def _write(target: Path, chunks: Any, executable: bool) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "xb") as sink:
        sink.writelines(chunks)
        os.fchmod(sink.fileno(), 0o755 if executable else 0o644)
        sink.flush()
        os.fsync(sink.fileno())


# ---- apply -----------------------------------------------------------------------

def _sync_folder(folder: Path | str) -> None:
    descriptor = os.open(folder, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _installed(current: Path) -> dict[str, Any] | None:
    """The manifest of the release in use, or None when there is none yet."""
    if not os.path.lexists(current):
        return None
    if not current.is_symlink():
        raise PackError(f"{current}: exists and is not a symlink this script made")
    return _check_manifest((current / MANIFEST).read_bytes())


def _intact(release: Path, manifest: dict[str, Any]) -> bool:
    """Every file of the manifest is in `release` as it was installed. Files added later are ignored."""
    for entry in manifest["files"]:
        try:
            stream, size = up._open_regular(release / entry["path"])
        except PackError:
            return False
        with stream:
            if (size != entry["bytes"] or bool(os.fstat(stream.fileno()).st_mode & 0o100) != entry["executable"]
                    or hashlib.file_digest(stream, "sha256").hexdigest() != entry["sha256"]):
                return False
    return True


def apply(source: str, public: bytes, into: Path, allow_downgrade: bool = False,
          full_stack: bool = False) -> tuple[dict[str, Any], bool]:
    """Install the bundle and make it current: its manifest, and whether anything changed."""
    into.mkdir(parents=True, exist_ok=True)
    with open(into / ".lock", "w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise PackError(f"{into}: another apply is running") from None
        for stale in into.glob(".stage-*"):  # of a run that was killed: the lock says none is running
            shutil.rmtree(stale)
        stage = Path(tempfile.mkdtemp(prefix=".stage-", dir=into))
        try:
            return _apply_locked(source, public, into, stage, allow_downgrade, full_stack)
        finally:
            shutil.rmtree(stage, ignore_errors=True)


def _apply_locked(source: str, public: bytes, into: Path, stage: Path,
                  allow_downgrade: bool, full_stack: bool) -> tuple[dict[str, Any], bool]:
    current, releases = into / "current", into / "releases"
    try:
        before = _installed(current)
    except (OSError, PackError) as error:
        if not (allow_downgrade and current.is_symlink()):
            raise PackError(f"cannot tell which release is installed ({error}); if {current} is a symlink, "
                            "--allow-downgrade applies the bundle anyway") from None
        before = None
    staged = stage / "release"
    staged.mkdir()
    manifest = read_bundle(fetch(source, stage), public, staged)
    if full_stack:
        check_full_stack(components(manifest))
    if before == manifest:
        if _intact(current, manifest):
            return manifest, False
    elif before and manifest["sequence"] <= before["sequence"] and not allow_downgrade:
        raise PackError(f"{source}: sequence {manifest['sequence']} is not above {before['sequence']}, "
                        f"which is installed ({before['version']}); --allow-downgrade applies it anyway")
    for folder, _, _ in os.walk(staged):
        _sync_folder(folder)
    releases.mkdir(exist_ok=True)
    # A release is never overwritten: a repair, or another bundle of that version, gets its own folder.
    name, number = manifest["version"], 1
    while os.path.lexists(releases / name):
        number += 1
        name = f"{manifest['version']}-{number}"
    os.rename(staged, releases / name)
    _sync_folder(releases)
    os.symlink(f"releases/{name}", stage / "current")
    os.replace(stage / "current", current)
    _sync_folder(into)
    return manifest, True


# ---- command line ----------------------------------------------------------------

def _component(text: str) -> tuple[str, Path]:
    name, equals, root = text.partition("=")
    if not equals or not root or not _COMPONENT.fullmatch(name):
        raise argparse.ArgumentTypeError(f"{text!r} is not NAME=DIRECTORY")
    return name, Path(root)


def _run(args: argparse.Namespace) -> str:
    if args.command == "keygen":
        return f"wrote {args.path} (keep it secret) and {keygen(args.path)}"
    if args.command == "build":
        sources = dict(args.component)
        if len(sources) != len(args.component):
            raise PackError("a component is given twice")
        if args.full_stack:
            check_full_stack(sources)
        manifest = build(sources, args.version, args.sequence, _read_hex(args.secret_key, 32, "a secret key"),
                         args.out, args.exclude)
        done = f"built {args.out}"
    else:
        public = _read_hex(args.public_key, 32, "a public key")
        if args.command == "verify":
            with tempfile.TemporaryDirectory() as folder:
                manifest = read_bundle(fetch(args.source, Path(folder)), public)
            if args.full_stack:
                check_full_stack(components(manifest))
            done = "verified"
        else:
            manifest, changed = apply(args.source, public, args.into, args.allow_downgrade, args.full_stack)
            done = f"{'applied' if changed else 'already applied'}: {args.into / 'current'}"
    return (f"{done}: version {manifest['version']}, sequence {manifest['sequence']}, "
            f"{len(manifest['files'])} files, components {', '.join(components(manifest))}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("keygen", help="make a signing key pair")
    command.add_argument("path", type=Path, help="secret key file; the public key goes to PATH.pub")
    command = commands.add_parser("build", help="build and sign a bundle")
    command.add_argument("--component", type=_component, action="append", required=True, metavar="NAME=DIRECTORY")
    command.add_argument("--version", required=True)
    command.add_argument("--sequence", type=int, required=True, help="a number that rises with every release")
    command.add_argument("--secret-key", type=Path, required=True)
    command.add_argument("--out", type=Path, required=True)
    command.add_argument("--exclude", action="append", default=[], metavar="NAME/PATH", help="leave this file out")
    command.add_argument("--full-stack", action="store_true", help=f"refuse unless it holds {', '.join(STACK)}")
    for name, text in (("verify", "check a bundle and install nothing"), ("apply", "fetch, check and install a bundle")):
        command = commands.add_parser(name, help=text)
        command.add_argument("source", help="path, file:// URL, or http:// URL of a mirror at a private address")
        command.add_argument("--public-key", type=Path, required=True)
        command.add_argument("--full-stack", action="store_true", help=f"refuse unless it holds {', '.join(STACK)}")
    command.add_argument("--into", type=Path, required=True, help="the directory the stack is installed in")
    command.add_argument("--allow-downgrade", action="store_true", help="accept a sequence that is not higher")
    try:
        print(_run(parser.parse_args(argv)))
    except (PackError, OSError, ValueError, tarfile.TarError, http.client.HTTPException) as error:
        print(f"refused: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
