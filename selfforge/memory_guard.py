"""Non-swapping KV/RSS memory guard for 16 GB tier hosts (Goal G27 / A3458).

Prevents swap thrash on 16 GB machines through three fail-closed layers:
1. Pure KV + weight + workspace sizing against a hard RAM ceiling that preserves
   OS/desktop headroom (`PROFILE_16GB`).
2. Linux cgroup v2 scope enforcement (`MemoryMax` + `MemorySwapMax=0`) verified
   inside the scope before `exec` — never retrying unguarded.
3. Runtime reservation ledger and watchdog that refuses overcommit across cold
   starts and terminates any worker that touches swap, exceeds RSS, or erodes
   desktop headroom.

Isolated pre-exec verification (`python3 -I selfforge/memory_guard.py
--verify-scope <limit> -- <cmd...>`) uses stdlib only.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import sys
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

GIB = 1024 ** 3
MIB = 1024 ** 2
KIB = 1024

DESKTOP_RESERVE = 2 * GIB
WORKSPACE_BYTES = 256 * MIB
KV_BLOCK_TOKENS = 256
MIN_CONTEXT_TOKENS = 8192
GUARDED_TIER_MAX_GB = 16


def _require_int(value: Any, name: str, *, min_value: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    if value < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {value}")
    return value


def _require_finite_nonneg(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    val = float(value)
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"{name} must be finite and >= 0, got {value!r}")
    return val


@dataclass(frozen=True)
class MemoryProfile:
    """Hardware memory profile with hard non-swapping headroom reserves."""

    name: str
    total_ram_bytes: int
    available_ram_bytes: int
    desktop_reserve_bytes: int = DESKTOP_RESERVE
    max_context_tokens: int | None = None

    def __post_init__(self) -> None:
        total = _require_int(self.total_ram_bytes, "total_ram_bytes", min_value=1)
        avail = _require_int(self.available_ram_bytes, "available_ram_bytes", min_value=0)
        reserve = _require_int(self.desktop_reserve_bytes, "desktop_reserve_bytes", min_value=0)
        if avail > total:
            raise ValueError(f"available_ram_bytes ({avail}) exceeds total_ram_bytes ({total})")
        if reserve > total:
            raise ValueError(f"desktop_reserve_bytes ({reserve}) exceeds total_ram_bytes ({total})")
        if self.max_context_tokens is not None:
            _require_int(self.max_context_tokens, "max_context_tokens", min_value=1)

    @property
    def tier_gb(self) -> int:
        return int(round(self.total_ram_bytes / GIB))


PROFILE_16GB = MemoryProfile(
    name="16gb",
    total_ram_bytes=16 * GIB,
    available_ram_bytes=12 * GIB,
    desktop_reserve_bytes=DESKTOP_RESERVE,
    max_context_tokens=32768,
)

PROFILES: dict[str, MemoryProfile] = {
    PROFILE_16GB.name: PROFILE_16GB,
}


@dataclass(frozen=True)
class KVFootprint:
    """Sized KV/RSS footprint for one local inference worker."""

    profile_name: str
    tier_gb: int
    weights_bytes: int
    extra_bytes: int
    workspace_bytes: int
    kv_bytes_per_token: int
    context_tokens: int
    kv_bytes: int
    kv_budget_bytes: int
    required_bytes: int
    budget_bytes: int
    rss_limit_bytes: int
    fits: bool
    reason: str = ""


@dataclass(frozen=True)
class MemoryReading:
    """Instantaneous host memory and swap-thrash counters."""

    total_bytes: int
    available_bytes: int
    swap_used_bytes: int
    swap_in_pages: int
    swap_out_pages: int


@dataclass(frozen=True)
class ScopeCheck:
    """Verified kernel cgroup v2 memory and swap ceilings."""

    cgroup_path: Path
    memory_max_bytes: int
    swap_max_bytes: int
    swap_current_bytes: int


@dataclass(frozen=True)
class GuardEvent:
    """Audit record for admission, refusal, or watchdog termination."""

    action: str
    reason: str
    pid: int | None = None
    bytes_involved: int = 0


def rss_budget_bytes(profile: MemoryProfile, *, reserved_bytes: int = 0) -> int:
    """Hard non-swapping RSS ceiling for a profile, preserving OS/desktop reserve."""
    reserved = _require_int(reserved_bytes, "reserved_bytes", min_value=0)
    os_reserve = max(profile.desktop_reserve_bytes, profile.total_ram_bytes // 4)
    physical_cap = profile.total_ram_bytes - os_reserve
    live_cap = profile.available_ram_bytes - profile.desktop_reserve_bytes
    return max(0, min(physical_cap, live_cap) - reserved)


def required_bytes(
    weights_bytes: int,
    kv_bytes: int,
    *,
    extra_bytes: int = 0,
    workspace_bytes: int = WORKSPACE_BYTES,
) -> int:
    """Total resident bytes required by weights, KV cache, extras, and workspace."""
    w = _require_int(weights_bytes, "weights_bytes", min_value=0)
    kv = _require_int(kv_bytes, "kv_bytes", min_value=0)
    ex = _require_int(extra_bytes, "extra_bytes", min_value=0)
    ws = _require_int(workspace_bytes, "workspace_bytes", min_value=0)
    return w + ex + ws + kv


def size_kv_rss(
    profile: MemoryProfile,
    *,
    weights_bytes: int,
    kv_bytes_per_token: int,
    requested_context: int = MIN_CONTEXT_TOKENS,
    reserved_bytes: int = 0,
    extra_bytes: int = 0,
    workspace_bytes: int = WORKSPACE_BYTES,
) -> KVFootprint:
    """Size a worker's KV slot and hard RSS limit against a memory profile."""
    weights = _require_int(weights_bytes, "weights_bytes", min_value=0)
    per_token = _require_int(kv_bytes_per_token, "kv_bytes_per_token", min_value=1)
    req_ctx = _require_int(requested_context, "requested_context", min_value=1)
    reserved = _require_int(reserved_bytes, "reserved_bytes", min_value=0)
    extra = _require_int(extra_bytes, "extra_bytes", min_value=0)
    workspace = _require_int(workspace_bytes, "workspace_bytes", min_value=0)

    target = min(req_ctx, profile.max_context_tokens) if profile.max_context_tokens else req_ctx
    budget = rss_budget_bytes(profile, reserved_bytes=reserved)
    kv_avail = max(0, min(target * per_token, budget - weights - extra - workspace))
    if target >= KV_BLOCK_TOKENS:
        tokens = (kv_avail // per_token // KV_BLOCK_TOKENS) * KV_BLOCK_TOKENS
    else:
        tokens = min(target, kv_avail // per_token)
    kv = tokens * per_token
    minimum = min(target, MIN_CONTEXT_TOKENS)
    req = required_bytes(weights, max(kv, minimum * per_token), extra_bytes=extra, workspace_bytes=workspace)

    reason = ""
    if weights == 0:
        reason = "weights_bytes must be positive"
    elif budget < workspace:
        reason = "RAM budget smaller than runtime workspace"
    elif tokens < minimum:
        reason = f"KV budget fits {tokens} tokens (< {minimum} minimum context)"
    elif req > budget:
        reason = f"required RSS ({req} B) exceeds budget ({budget} B)"

    fits = reason == ""
    rss_limit = min(budget, req) if fits else 0
    return KVFootprint(
        profile_name=profile.name,
        tier_gb=profile.tier_gb,
        weights_bytes=weights,
        extra_bytes=extra,
        workspace_bytes=workspace,
        kv_bytes_per_token=per_token,
        context_tokens=tokens,
        kv_bytes=kv,
        kv_budget_bytes=kv,
        required_bytes=req,
        budget_bytes=budget,
        rss_limit_bytes=rss_limit,
        fits=fits,
        reason=reason,
    )


def _page_size(page_size: int | None = None) -> int:
    if page_size is not None:
        return _require_int(page_size, "page_size", min_value=1)
    try:
        return int(os.sysconf("SC_PAGE_SIZE"))
    except (AttributeError, OSError, ValueError):
        return 4096


def page_align_down(limit_bytes: int, page_size: int | None = None) -> int:
    """Round a byte limit down to the kernel page size; refuse <= 0."""
    raw = _require_int(limit_bytes, "limit_bytes", min_value=1)
    page = _page_size(page_size)
    aligned = raw - (raw % page)
    if aligned <= 0:
        raise ValueError(f"limit_bytes ({raw}) rounds down to 0 at page size {page}")
    return aligned


def scope_argv(
    argv: Sequence[str],
    rss_limit_bytes: int,
    *,
    page_size: int | None = None,
) -> list[str]:
    """Wrap worker argv in a Linux cgroup v2 scope with MemoryMax and MemorySwapMax=0."""
    if not argv:
        raise ValueError("worker argv must not be empty")
    aligned = page_align_down(rss_limit_bytes, page_size)
    return [
        "systemd-run",
        "--user",
        "--scope",
        "--quiet",
        "--collect",
        "-p",
        f"MemoryMax={aligned}",
        "-p",
        "MemorySwapMax=0",
        "--",
        sys.executable,
        "-I",
        str(Path(__file__).resolve()),
        "--verify-scope",
        str(aligned),
        "--",
        *argv,
    ]


def _parse_cgroup_limit_token(raw: str, name: str) -> int | None:
    if raw in {"max", "infinity"}:
        return None
    try:
        val = int(raw)
    except ValueError as exc:
        raise ValueError(f"invalid {name} value: {raw!r}") from exc
    if val < 0:
        raise ValueError(f"{name} must not be negative: {val}")
    return val


def parse_scope_flags(argv: Sequence[str]) -> tuple[int | None, int | None]:
    """Extract (MemoryMax, MemorySwapMax) from a systemd-run --scope argv prefix."""
    if not argv or Path(argv[0]).name != "systemd-run":
        return None, None
    prefix: list[str] = []
    for tok in argv[1:]:
        if tok == "--":
            break
        prefix.append(tok)
    if "--scope" not in prefix:
        return None, None

    mem_max: int | None = None
    swap_max: int | None = None
    idx = 0
    while idx < len(prefix):
        tok = prefix[idx]
        prop: str | None = None
        if tok in {"-p", "--property"}:
            if idx + 1 >= len(prefix):
                raise ValueError(f"{tok} requires a property argument")
            prop = prefix[idx + 1]
            idx += 2
        elif tok.startswith("--property="):
            prop = tok.split("=", 1)[1]
            idx += 1
        else:
            idx += 1
            continue
        key, sep, val = prop.partition("=")
        if not sep:
            continue
        if key == "MemoryMax":
            mem_max = _parse_cgroup_limit_token(val, "MemoryMax")
        elif key == "MemorySwapMax":
            swap_max = _parse_cgroup_limit_token(val, "MemorySwapMax")
    return mem_max, swap_max


def verify_scope(
    limit_bytes: int,
    *,
    membership: Path = Path("/proc/self/cgroup"),
    cgroup_root: Path = Path("/sys/fs/cgroup"),
) -> ScopeCheck:
    """Verify the current process runs in a cgroup v2 scope with swap=0 and MemoryMax<=limit."""
    limit = _require_int(limit_bytes, "limit_bytes", min_value=1)
    try:
        lines = membership.read_text().splitlines()
    except OSError as exc:
        raise MemoryError("no swap-free memory scope for local inference: unreadable cgroup") from exc

    for line in lines:
        if not line.startswith("0::/"):
            continue
        scope = cgroup_root / line[4:]
        try:
            swap_max_raw = (scope / "memory.swap.max").read_text().strip()
            mem_max_raw = (scope / "memory.max").read_text().strip()
            swap_cur = int((scope / "memory.swap.current").read_text().strip())
            mem_max = int(mem_max_raw)
            swap_max = int(swap_max_raw)
        except (OSError, ValueError) as exc:
            raise MemoryError(
                "no swap-free memory scope for local inference: missing or unbounded memory controller"
            ) from exc
        if swap_max == 0 and swap_cur == 0 and 0 < mem_max <= limit:
            return ScopeCheck(
                cgroup_path=scope,
                memory_max_bytes=mem_max,
                swap_max_bytes=swap_max,
                swap_current_bytes=swap_cur,
            )
        raise MemoryError(
            "no swap-free memory scope for local inference: "
            f"memory.max={mem_max}, memory.swap.max={swap_max}, memory.swap.current={swap_cur}"
        )

    raise MemoryError("no swap-free memory scope for local inference: no cgroup v2 membership")


def read_proc_memory(
    meminfo_path: Path = Path("/proc/meminfo"),
    vmstat_path: Path = Path("/proc/vmstat"),
) -> MemoryReading:
    """Read Linux physical RAM and swap counters from /proc/meminfo and /proc/vmstat."""
    mem: dict[str, int] = {}
    for line in meminfo_path.read_text().splitlines():
        key, sep, rest = line.partition(":")
        if not sep:
            continue
        parts = rest.split()
        if parts and parts[0].isdigit():
            mem[key] = int(parts[0]) * KIB
    if "MemTotal" not in mem or "MemAvailable" not in mem:
        raise OSError("MemTotal/MemAvailable missing from meminfo")
    swap_total = mem.get("SwapTotal", 0)
    swap_free = mem.get("SwapFree", swap_total)
    swap_used = max(0, swap_total - swap_free)

    pswpin = 0
    pswpout = 0
    if vmstat_path.exists():
        for line in vmstat_path.read_text().splitlines():
            parts = line.split()
            if len(parts) == 2 and parts[1].isdigit():
                if parts[0] == "pswpin":
                    pswpin = int(parts[1])
                elif parts[0] == "pswpout":
                    pswpout = int(parts[1])
    return MemoryReading(
        total_bytes=mem["MemTotal"],
        available_bytes=mem["MemAvailable"],
        swap_used_bytes=swap_used,
        swap_in_pages=pswpin,
        swap_out_pages=pswpout,
    )


def read_proc_rss_swap(pid: int, *, proc_root: Path = Path("/proc")) -> tuple[int, int]:
    """Read (VmRSS, VmSwap) in bytes for one Linux process."""
    rss = 0
    swap = 0
    for line in (proc_root / str(pid) / "status").read_text().splitlines():
        if line.startswith("VmRSS:"):
            rss = int(line.split()[1]) * KIB
        elif line.startswith("VmSwap:"):
            swap = int(line.split()[1]) * KIB
    return rss, swap


class KVMemoryGuard:
    """Admission ledger + swap/RSS pressure watchdog for <=16 GB hosts."""

    def __init__(
        self,
        *,
        profile: MemoryProfile = PROFILE_16GB,
        memory_probe: Callable[[], MemoryReading] = read_proc_memory,
        process_probe: Callable[[int], tuple[int, int]] = read_proc_rss_swap,
        spawn_exec: Callable[..., Awaitable[Any]] = asyncio.create_subprocess_exec,
        platform: str | None = None,
        page_size: int | None = None,
        scope_builder: Callable[..., list[str]] = scope_argv,
    ) -> None:
        self.profile = profile
        self._memory_probe = memory_probe
        self._process_probe = process_probe
        self._spawn_exec = spawn_exec
        self._platform = sys.platform if platform is None else platform
        self._page_size = _page_size(page_size)
        self._scope_builder = scope_builder
        self._workers: dict[int, tuple[Any, int]] = {}
        self._starting: int = 0
        self._baseline_swap_pages: int | None = None
        self.events: list[GuardEvent] = []

    @property
    def reserved_bytes(self) -> int:
        live = sum(cap for proc, cap in self._workers.values() if proc.returncode is None)
        return self._starting + live

    def _reap_exited(self) -> None:
        for key in [k for k, (p, _) in self._workers.items() if p.returncode is not None]:
            self._workers.pop(key, None)

    def _record(self, action: str, reason: str, *, pid: int | None = None, bytes_involved: int = 0) -> GuardEvent:
        ev = GuardEvent(action=action, reason=reason, pid=pid, bytes_involved=bytes_involved)
        self.events.append(ev)
        return ev

    def _probe_and_check_swap(self) -> tuple[MemoryReading, bool]:
        reading = self._memory_probe()
        swap_pages = reading.swap_in_pages + reading.swap_out_pages
        if self._baseline_swap_pages is None:
            self._baseline_swap_pages = swap_pages
        thrash = swap_pages > self._baseline_swap_pages
        return reading, thrash

    def _pending_unfaulted_bytes(self) -> int:
        pending = self._starting
        for proc, cap in self._workers.values():
            if proc.returncode is not None:
                continue
            try:
                rss, _ = self._process_probe(proc.pid)
                pending += max(0, cap - rss)
            except (OSError, ValueError, LookupError):
                pending += cap
        return pending

    def _headroom_bytes(self, reading: MemoryReading) -> int:
        os_reserve = max(self.profile.desktop_reserve_bytes, reading.total_bytes // 4)
        physical_remaining = max(0, (reading.total_bytes - os_reserve) - self.reserved_bytes)
        pending = self._pending_unfaulted_bytes()
        live_remaining = max(0, (reading.available_bytes - pending) - self.profile.desktop_reserve_bytes)
        return min(physical_remaining, live_remaining)

    async def spawn(self, argv: Sequence[str], footprint: KVFootprint, **kwargs: Any) -> Any:
        """Admit and launch a worker inside a non-swapping scope on <=16 GB hosts."""
        if not footprint.fits:
            self._record("refuse", "over_budget", bytes_involved=footprint.required_bytes)
            raise MemoryError("local inference exceeds the KV/RSS memory budget")

        self._reap_exited()
        guarded = footprint.tier_gb <= GUARDED_TIER_MAX_GB or self.profile.tier_gb <= GUARDED_TIER_MAX_GB
        if not guarded:
            return await self._spawn_exec(*argv, **kwargs)

        limit = page_align_down(footprint.rss_limit_bytes, self._page_size)
        reading, swap_thrash = self._probe_and_check_swap()
        if swap_thrash:
            self._record("refuse", "swap_thrash", bytes_involved=limit)
            raise MemoryError("swap thrash detected on 16 GB host; refusing worker admission")
        if limit > self._headroom_bytes(reading):
            self._record("refuse", "insufficient_ram", bytes_involved=limit)
            raise MemoryError("insufficient physical memory for another local worker")

        # shortcut: Linux enforces MemorySwapMax=0 in cgroup v2; non-Linux hosts
        # rely on pre-launch admission + runtime RSS/headroom watchdog until an
        # OS-native non-swapping sandbox is wired.
        if self._platform.startswith("linux"):
            launch_argv = self._scope_builder(argv, limit, page_size=self._page_size)
        else:
            launch_argv = list(argv)

        # Claim reservation synchronously before awaiting subprocess launch so
        # concurrent cold starts cannot commit the same physical RAM twice.
        self._starting += limit
        try:
            proc = await self._spawn_exec(*launch_argv, **kwargs)
        except FileNotFoundError as exc:
            self._record("refuse", "scope_unavailable", bytes_involved=limit)
            raise MemoryError("a swap-free systemd user scope is required on <=16 GB hosts") from exc
        finally:
            self._starting -= limit

        self._workers[id(proc)] = (proc, limit)
        self._record("admit", "within_budget", pid=getattr(proc, "pid", None), bytes_involved=limit)
        return proc

    def check_once(self) -> list[GuardEvent]:
        """Run one deterministic watchdog sweep over all live guarded workers."""
        self._reap_exited()
        if not self._workers:
            return []
        reading, swap_thrash = self._probe_and_check_swap()
        fired: list[GuardEvent] = []
        for key, (proc, limit) in list(self._workers.items()):
            if proc.returncode is not None:
                self._workers.pop(key, None)
                continue
            try:
                rss, swap = self._process_probe(proc.pid)
            except (OSError, ValueError, LookupError):
                rss, swap = 0, 0

            reason = ""
            if swap > 0:
                reason = "process_swap"
            elif swap_thrash:
                reason = "swap_thrash"
            elif rss > limit:
                reason = "rss_exceeded"
            elif reading.available_bytes < self.profile.desktop_reserve_bytes:
                reason = "headroom_low"

            if reason:
                proc.terminate()
                self._workers.pop(key, None)
                fired.append(
                    self._record("terminate", reason, pid=getattr(proc, "pid", None), bytes_involved=rss or limit)
                )
        return fired


def _cli_check(args: argparse.Namespace) -> int:
    profile = PROFILES[args.profile]
    weights = int(round(_require_finite_nonneg(args.weights_gb, "--weights-gb") * GIB))
    kv_per_tok = int(round(_require_finite_nonneg(args.kv_kib_per_token, "--kv-kib-per-token") * KIB))
    extra = int(round(_require_finite_nonneg(args.extra_gb, "--extra-gb") * GIB))
    fp = size_kv_rss(
        profile,
        weights_bytes=weights,
        kv_bytes_per_token=kv_per_tok,
        requested_context=args.context,
        extra_bytes=extra,
    )
    if args.json:
        print(json.dumps(asdict(fp), indent=2, allow_nan=False))
    else:
        verdict = "FITS" if fp.fits else f"REFUSED ({fp.reason})"
        print(
            f"{fp.profile_name}: {verdict} | ctx={fp.context_tokens} "
            f"rss_limit={fp.rss_limit_bytes / GIB:.2f} GiB / budget={fp.budget_bytes / GIB:.2f} GiB"
        )
    return 0 if fp.fits else 1


def main(argv: Sequence[str] | None = None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    # Fast isolated path invoked by systemd-run before exec: no argparse overhead
    # on wrapped worker flags.
    if len(raw) >= 4 and raw[0] == "--verify-scope" and raw[2] == "--":
        verify_scope(int(raw[1]))
        os.execvp(raw[3], raw[3:])

    parser = argparse.ArgumentParser(
        prog="python3 -m selfforge.memory_guard",
        description="Non-swapping KV/RSS memory guard for 16 GB tier hosts.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    chk = sub.add_parser("check", help="check whether a model + KV plan fits a profile without swap")
    chk.add_argument("--profile", choices=sorted(PROFILES), default="16gb")
    chk.add_argument("--weights-gb", type=float, required=True)
    chk.add_argument("--kv-kib-per-token", type=float, required=True)
    chk.add_argument("--context", type=int, default=MIN_CONTEXT_TOKENS)
    chk.add_argument("--extra-gb", type=float, default=0.0)
    chk.add_argument("--json", action="store_true")
    args = parser.parse_args(raw)
    try:
        return _cli_check(args)
    except ValueError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
