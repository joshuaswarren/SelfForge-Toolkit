#!/usr/bin/env python3
"""Promote winning SelfForge generation artifacts into the flagship HF repo.

Defaults to ``joshuaswarren/SelfForge-35B`` so every winning generation's
primary GGUF, GGUF LoRA, and MLX-4bit release weights land in the single
flagship repository alongside prior generations (never siloing releases into
standalone repos and never deleting or overwriting existing generation links).

Uses Hugging Face Hub server-side ``CommitOperationCopy`` when promoting from
staging repos (zero local disk/bandwidth) and ``CommitOperationAdd`` when
uploading local files.

Promotion gate (G43): the same Fireworks promo expiry check ``selfforge.rsi
gate`` applies. From ``fireworks_free.FIREWORKS_FREE_PROMO_END`` (the
2027-01-07 00:00 UTC cutoff) on, every Fireworks path bills at paid rates, so
the gate refuses a release unless it declares its paid fallback with
``--paid-fallback-usd`` and that fallback is exactly $0. The clock is the UTC
date; no flag moves it, so the check cannot be dodged from the command line.

Exit status: 0 promoted (or dry run planned); 2 refused overwrite, refused a
release after the Fireworks promo without a $0 paid fallback, or invalid arguments.
"""
from __future__ import annotations

import argparse
from datetime import date
from decimal import Decimal
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from selfforge import fireworks_free  # noqa: E402

DEFAULT_FLAGSHIP_REPO = "joshuaswarren/SelfForge-35B"


@dataclass(frozen=True)
class CopySpec:
    src_repo: str
    src_path: str
    dst_path: str


@dataclass(frozen=True)
class LocalSpec:
    local_path: Path
    dst_path: str


def parse_file_spec(spec: str) -> tuple[str, str]:
    """Parse ``SRC`` or ``SRC:DST`` into ``(src, dst)``."""
    if ":" in spec:
        src, dst = spec.split(":", 1)
    else:
        src = dst = spec
    src, dst = src.strip(), dst.strip()
    if not src or not dst:
        raise ValueError(f"invalid file spec {spec!r}: expected SRC or SRC:DST")
    return src, dst


def check_collisions(
    dst_paths: list[str],
    existing_files: set[str],
    *,
    allow_overwrite: bool = False,
) -> list[str]:
    """Return sorted destination paths that would overwrite existing files."""
    if allow_overwrite:
        return []
    return sorted(p for p in dst_paths if p in existing_files)


def expand_mlx_repo_files(
    src_repo: str,
    repo_files: list[str],
    mlx_subdir: str,
) -> list[CopySpec]:
    """Map all non-.gitattributes files in a staging MLX repo into ``mlx_subdir/``."""
    prefix = mlx_subdir.strip("/")
    if not prefix:
        raise ValueError("mlx_subdir must be non-empty")
    return [
        CopySpec(src_repo=src_repo, src_path=f, dst_path=f"{prefix}/{f}")
        for f in repo_files
        if f != ".gitattributes"
    ]


def collect_local_specs(
    local_files: list[str],
    local_mlx_dir: Path | None = None,
    mlx_subdir: str = "",
) -> list[LocalSpec]:
    """Build local upload specs from ``--local-file`` and optional MLX dir."""
    specs: list[LocalSpec] = []
    for raw in local_files:
        src_s, dst = parse_file_spec(raw)
        p = Path(src_s)
        if dst == src_s:
            dst = p.name
        specs.append(LocalSpec(local_path=p, dst_path=dst))
    if local_mlx_dir is not None:
        prefix = (mlx_subdir or local_mlx_dir.name).strip("/")
        if not prefix:
            raise ValueError("mlx_subdir must be non-empty")
        for p in sorted(local_mlx_dir.rglob("*")):
            if p.is_file() and p.name != ".gitattributes":
                rel = p.relative_to(local_mlx_dir).as_posix()
                specs.append(LocalSpec(local_path=p, dst_path=f"{prefix}/{rel}"))
    return specs


def resolve_token() -> str | None:
    if os.environ.get("HF_TOKEN"):
        return os.environ["HF_TOKEN"].strip()
    tf = os.environ.get("HF_TOKEN_FILE")
    if tf and Path(tf).is_file():
        return Path(tf).read_text().strip()
    for p in (
        Path.home() / ".config/homelab-secrets/huggingface-write-token",
        Path.home() / ".cache/huggingface/token",
    ):
        if p.is_file():
            return p.read_text().strip()
    return None


_USD = re.compile(r"\d+(?:\.\d+)?\Z")


def usd_arg(raw: str) -> Decimal:
    """argparse ``type`` for ``--paid-fallback-usd``: an exact plain non-negative decimal.

    Signs, exponents, NaN, infinity and underscores are refused, and the value
    stays a Decimal: float() would round "0." + "0" * 323 + "1" down to 0.0 and
    pass a positive cost off as $0. The same Decimal is what gen6_pipeline.py
    forwards.
    """
    if not _USD.fullmatch(raw.strip()):
        raise argparse.ArgumentTypeError(f"expected a USD amount such as 0 or 12.50, got {raw!r}")
    return Decimal(raw)


def _is_exact_zero(value: object) -> bool:
    """A Decimal or int zero. A float has already lost the digits that prove it."""
    if isinstance(value, bool) or not isinstance(value, (Decimal, int)):
        return False
    return value == 0


def usd_text(value: object) -> str:
    """The amount as plain decimal text, every digit kept.

    str(Decimal("0." + "0" * 323 + "1")) is "1E-324", which the parser above
    refuses as an exponent; fixed-point formatting keeps what was typed, so
    gen6_pipeline.py forwards exactly what it parsed and the log shows the
    number the operator wrote.
    """
    return format(value, "f") if isinstance(value, Decimal) else str(value)


def check_fireworks_promo(
    today: date | None, paid_fallback_usd: Decimal | int | None
) -> tuple[bool, str]:
    """(ok, message) for the Fireworks promo on a release dated ``today``.

    ``today`` defaults to the UTC clock. Before the cutoff nothing is required
    and the message is empty; from the cutoff on, the release must declare its
    paid fallback and that must be exactly $0 - compared as given, never
    through float.
    """
    if fireworks_free.free_promo_active(today):
        return True, ""
    ended = (f"Fireworks free-training promo ended at the "
             f"{fireworks_free.FIREWORKS_FREE_PROMO_END} 00:00 UTC cutoff")
    if paid_fallback_usd is None:
        return False, (f"{ended}: {fireworks_free.PAID_FALLBACK_REQUIREMENT} "
                       "-- declare it with --paid-fallback-usd 0")
    if not _is_exact_zero(paid_fallback_usd):
        return False, (f"{ended}: paid fallback is {usd_text(paid_fallback_usd)} USD, "
                       f"but {fireworks_free.PAID_FALLBACK_REQUIREMENT}")
    return True, f"{ended}: paid fallback declared at $0"


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Promote winning SelfForge artifacts into the flagship HF repo."
    )
    ap.add_argument(
        "--flagship-repo",
        default=DEFAULT_FLAGSHIP_REPO,
        help=f"target flagship HF repo (default: {DEFAULT_FLAGSHIP_REPO})",
    )
    ap.add_argument(
        "--from-repo",
        action="append",
        default=[],
        metavar="REPO=SRC[:DST]",
        help="server-side copy file from staging HF repo (repeatable)",
    )
    ap.add_argument(
        "--from-mlx-repo",
        default="",
        help="staging HF MLX repo to copy server-side into --mlx-subdir",
    )
    ap.add_argument(
        "--mlx-subdir",
        default="",
        help="destination subfolder in flagship repo (e.g. SelfForge-35B-Gen7-MLX-4bit)",
    )
    ap.add_argument(
        "--local-file",
        action="append",
        default=[],
        metavar="PATH[:DST]",
        help="local GGUF/LoRA file to upload directly into flagship repo (repeatable)",
    )
    ap.add_argument(
        "--local-mlx-dir",
        type=Path,
        default=None,
        help="local MLX folder to upload into --mlx-subdir",
    )
    ap.add_argument(
        "--commit-message",
        default="Promote winning generation weights into flagship repo",
    )
    ap.add_argument(
        "--allow-overwrite",
        action="store_true",
        help="permit overwriting existing files in flagship repo (default: refuse)",
    )
    ap.add_argument(
        "--paid-fallback-usd",
        type=usd_arg,
        default=None,
        metavar="USD",
        help="cost of the release's paid fallback once the Fireworks free-training "
             f"promo ends ({fireworks_free.FIREWORKS_FREE_PROMO_END} 00:00 UTC); required "
             "from the cutoff on and it must be 0 (default: refuse)",
    )
    ap.add_argument(
        "--dryrun",
        action="store_true",
        help="print planned operations without mutating HF",
    )
    return ap


def parse_from_repo_arg(raw: str) -> CopySpec:
    if "=" not in raw:
        raise ValueError(f"invalid --from-repo {raw!r}: expected REPO=SRC[:DST]")
    repo, file_spec = raw.split("=", 1)
    src, dst = parse_file_spec(file_spec)
    return CopySpec(src_repo=repo.strip(), src_path=src, dst_path=dst)


def main(argv: list[str] | None = None, *, today: date | None = None) -> int:
    """``today`` defaults to the UTC date; tests inject a simulated one."""
    a = build_parser().parse_args(argv)
    copies = [parse_from_repo_arg(r) for r in a.from_repo]
    locals_ = collect_local_specs(a.local_file, a.local_mlx_dir, a.mlx_subdir)

    if a.from_mlx_repo and not a.mlx_subdir:
        raise SystemExit("--from-mlx-repo requires --mlx-subdir")
    if not (copies or locals_ or a.from_mlx_repo):
        raise SystemExit(
            "nothing to promote: pass --from-repo, --from-mlx-repo, "
            "--local-file, or --local-mlx-dir"
        )

    # Offline, before any HF access, and binding on a dry run too: a dry run
    # is a rehearsal of the release, so it shows the refusal the real one gets.
    ok, message = check_fireworks_promo(today, a.paid_fallback_usd)
    if not ok:
        print(f"REFUSED: {message}", file=sys.stderr)
        return 2
    if message:
        print(f"[gate] {message}")

    token = resolve_token()
    if a.dryrun:
        print(f"[dryrun] target flagship repo: {a.flagship_repo}")
        for c in copies:
            print(f"  COPY  {c.src_repo}:{c.src_path} -> {c.dst_path}")
        if a.from_mlx_repo:
            print(f"  COPY  {a.from_mlx_repo}:* -> {a.mlx_subdir.strip('/')}/")
        for loc in locals_:
            print(f"  ADD   {loc.local_path} -> {loc.dst_path}")
        return 0

    from huggingface_hub import CommitOperationAdd, CommitOperationCopy, HfApi

    api = HfApi(token=token)
    if a.from_mlx_repo:
        mlx_files = api.list_repo_files(a.from_mlx_repo, repo_type="model")
        copies.extend(expand_mlx_repo_files(a.from_mlx_repo, mlx_files, a.mlx_subdir))

    existing = set(api.list_repo_files(a.flagship_repo, repo_type="model"))
    dst_paths = [c.dst_path for c in copies] + [loc.dst_path for loc in locals_]
    collisions = check_collisions(dst_paths, existing, allow_overwrite=a.allow_overwrite)
    if collisions:
        print(
            f"REFUSED: would overwrite existing flagship file(s): {', '.join(collisions)} "
            "(pass --allow-overwrite to override)",
            file=sys.stderr,
        )
        return 2

    ops = [
        CommitOperationCopy(
            src_repo_id=c.src_repo,
            src_repo_type="model",
            src_path_in_repo=c.src_path,
            path_in_repo=c.dst_path,
        )
        for c in copies
    ] + [
        CommitOperationAdd(
            path_in_repo=loc.dst_path,
            path_or_fileobj=str(loc.local_path),
        )
        for loc in locals_
    ]

    info = api.create_commit(
        repo_id=a.flagship_repo,
        repo_type="model",
        operations=ops,
        commit_message=a.commit_message,
    )
    print(f"Promoted {len(ops)} file(s) into {a.flagship_repo}: {info.oid} ({info.commit_url})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
