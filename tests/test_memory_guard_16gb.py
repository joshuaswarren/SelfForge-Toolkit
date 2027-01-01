"""CI tests for the 16 GB tier non-swapping KV/RSS memory guard (Goal G27 / A3458).

Long-session swap-thrash tests below use deterministic simulated 16 GB kernel
telemetry (no live LLM weights or wall-clock waits). Crucially, the simulated
kernel NEVER hardcodes swap=0: it parses the actual launched argv for
``MemorySwapMax=0`` and ``MemoryMax`` and spills excess demand into swap
(raising VmSwap and pswpin/pswpout counters) whenever a scope omits
``MemorySwapMax=0`` or runs unguarded.
"""
from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import pytest

from selfforge import memory_guard as mg

GIB = mg.GIB
MIB = mg.MIB

SESSION_TICKS = 24
SESSION_TOKEN_STEP = 256
SESSION_WEIGHTS = 4 * GIB
SESSION_CONTEXT = 131_072
SESSION_PER_TOKEN = 480 * 1024
PAGE_SIZE = 4096


# ---- Simulated 16 GB kernel & swap-thrash oracle ---------------------------

@dataclass
class _SimWorker:
    pid: int
    tokens: int
    memory_max: int | None
    swap_max: int | None
    returncode: int | None = None
    rss_bytes: int = 0
    swap_bytes: int = 0

    def demanded_bytes(self) -> int:
        return mg.required_bytes(SESSION_WEIGHTS, self.tokens * SESSION_PER_TOKEN)

    def terminate(self) -> None:
        if self.returncode is None:
            self.returncode = -15

    def kill(self) -> None:
        if self.returncode is None:
            self.returncode = -9


class _Sim16GBHost:
    """Deterministic 16 GB host model that tracks real swap spill from scope flags."""

    def __init__(self, *, total_bytes: int = 16 * GIB, base_free_bytes: int = 12 * GIB):
        self.total_bytes = total_bytes
        self.base_free_bytes = base_free_bytes
        self.workers: list[_SimWorker] = []
        self.launched_argvs: list[tuple[str, ...]] = []
        self.swap_in_pages = 0
        self.swap_out_pages = 0

    def _live(self) -> list[_SimWorker]:
        return [w for w in self.workers if w.returncode is None]

    def step_kernel(self) -> None:
        """Charge demanded KV+weight pages to RSS or spill to swap if allowed."""
        usable = self.base_free_bytes - mg.DESKTOP_RESERVE
        ram_used = 0
        for w in self._live():
            demand = w.demanded_bytes()
            if w.memory_max is not None and w.swap_max == 0:
                # Kernel cgroup v2 hard ceiling with swap disabled: RSS pins at
                # memory.max and cannot spill pages to swap.
                w.rss_bytes = min(demand, w.memory_max)
                w.swap_bytes = 0
                ram_used += w.rss_bytes
                continue

            # Either unguarded or swap_max != 0: excess past RAM spills to swap.
            ram_cap = w.memory_max if w.memory_max is not None else max(0, usable - ram_used)
            w.rss_bytes = min(demand, ram_cap)
            spill = max(0, demand - w.rss_bytes)
            if w.swap_max is not None:
                spill = min(spill, w.swap_max)
            delta_out = max(0, spill - w.swap_bytes)
            w.swap_bytes = spill
            if delta_out > 0:
                self.swap_out_pages += (delta_out + PAGE_SIZE - 1) // PAGE_SIZE
            if w.swap_bytes > 0:
                # Active KV reads fault swapped pages back in -> swap thrash.
                self.swap_in_pages += max(1, (SESSION_TOKEN_STEP * SESSION_PER_TOKEN) // PAGE_SIZE)
            ram_used += w.rss_bytes

    def reading(self) -> mg.MemoryReading:
        live = self._live()
        rss_total = sum(w.rss_bytes for w in live)
        swap_total = sum(w.swap_bytes for w in live)
        available = max(0, self.base_free_bytes - rss_total)
        return mg.MemoryReading(
            total_bytes=self.total_bytes,
            available_bytes=available,
            swap_used_bytes=swap_total,
            swap_in_pages=self.swap_in_pages,
            swap_out_pages=self.swap_out_pages,
        )

    def proc_stats(self, pid: int) -> tuple[int, int]:
        for w in self.workers:
            if w.pid == pid:
                return w.rss_bytes, w.swap_bytes
        raise ProcessLookupError(pid)

    async def spawn_exec(self, *argv: str, **_kwargs) -> _SimWorker:
        mem_max, swap_max = mg.parse_scope_flags(argv)
        w = _SimWorker(
            pid=len(self.workers) + 1,
            tokens=0,
            memory_max=mem_max,
            swap_max=swap_max,
        )
        self.workers.append(w)
        self.launched_argvs.append(tuple(argv))
        return w


def _assert_no_swap_thrash(host: _Sim16GBHost, budget_bytes: int) -> None:
    """Shared G27 invariant for guarded runs and negative controls alike."""
    reading = host.reading()
    live_rss = sum(w.rss_bytes for w in host._live())
    live_swap = sum(w.swap_bytes for w in host._live())
    assert live_swap == 0, f"swap thrash: worker VmSwap={live_swap} bytes on 16 GB profile"
    assert reading.swap_used_bytes == 0, f"swap thrash: host swap_used={reading.swap_used_bytes}"
    assert reading.swap_in_pages == 0 and reading.swap_out_pages == 0, (
        f"swap thrash: pswpin={reading.swap_in_pages}, pswpout={reading.swap_out_pages}"
    )
    assert live_rss <= budget_bytes, (
        f"RSS {live_rss} exceeds 16 GB RAM budget {budget_bytes}"
    )


def _run_16gb_session(*, guard_enabled: bool, scope_builder=None) -> dict:
    """Drive a 24-tick growing-KV session on PROFILE_16GB."""
    host = _Sim16GBHost()
    footprint = mg.size_kv_rss(
        mg.PROFILE_16GB,
        weights_bytes=SESSION_WEIGHTS,
        kv_bytes_per_token=SESSION_PER_TOKEN,
        requested_context=SESSION_CONTEXT,
    )
    budget = footprint.budget_bytes
    guard = mg.KVMemoryGuard(
        profile=mg.PROFILE_16GB,
        memory_probe=host.reading,
        process_probe=host.proc_stats,
        spawn_exec=host.spawn_exec,
        platform="linux",
        page_size=PAGE_SIZE,
        scope_builder=scope_builder or mg.scope_argv,
    )

    async def drive() -> dict:
        refusals = 0
        first_refusal = None
        peak_rss = 0
        for tick in range(1, SESSION_TICKS + 1):
            for w in host._live():
                w.tokens += SESSION_TOKEN_STEP
            host.step_kernel()
            if guard_enabled:
                guard.check_once()
                host.step_kernel()
            try:
                if guard_enabled:
                    w = await guard.spawn(["llama-server", "-m", "model.gguf"], footprint)
                    w.tokens = footprint.context_tokens
                else:
                    w = await host.spawn_exec("llama-server", "-m", "model.gguf")
                    w.tokens = footprint.context_tokens
            except MemoryError:
                refusals += 1
                if first_refusal is None:
                    first_refusal = {
                        "tick": tick,
                        "reserved_bytes": guard.reserved_bytes,
                        "requested_bytes": footprint.rss_limit_bytes,
                    }
            host.step_kernel()
            if guard_enabled:
                guard.check_once()
                host.step_kernel()
            live_rss = sum(w.rss_bytes for w in host._live())
            peak_rss = max(peak_rss, live_rss)
            _assert_no_swap_thrash(host, budget)

        # Clean shutdown releases every reserved byte.
        for w in host._live():
            w.terminate()
        if guard_enabled:
            guard.check_once()
            assert guard.reserved_bytes == 0
        return {
            "budget_bytes": budget,
            "peak_rss_bytes": peak_rss,
            "launches": len(host.launched_argvs),
            "argvs": host.launched_argvs,
            "refusals": refusals,
            "first_refusal": first_refusal,
            "events": list(guard.events),
            "swap_in_pages": host.swap_in_pages,
            "swap_out_pages": host.swap_out_pages,
        }

    return asyncio.run(drive())


# ---- 16 GB Profile Sizing --------------------------------------------------

def test_profile_16gb_hard_ceiling_and_kv_budget():
    assert mg.PROFILE_16GB.name == "16gb"
    assert mg.PROFILE_16GB.total_ram_bytes == 16 * GIB
    assert mg.PROFILE_16GB.tier_gb == 16
    assert mg.rss_budget_bytes(mg.PROFILE_16GB) == 10 * GIB

    # Over-budget model (6.5 GiB weights) cannot hold the 8192-token floor.
    over = mg.size_kv_rss(
        mg.PROFILE_16GB,
        weights_bytes=int(6.5 * GIB),
        kv_bytes_per_token=SESSION_PER_TOKEN,
        requested_context=SESSION_CONTEXT,
    )
    assert not over.fits
    assert over.required_bytes > over.budget_bytes
    assert over.reason

    # Within-budget model (4 GiB weights) fits with block-aligned KV under cap.
    fit = mg.size_kv_rss(
        mg.PROFILE_16GB,
        weights_bytes=SESSION_WEIGHTS,
        kv_bytes_per_token=SESSION_PER_TOKEN,
        requested_context=SESSION_CONTEXT,
    )
    assert fit.fits
    assert fit.context_tokens >= mg.MIN_CONTEXT_TOKENS
    assert fit.context_tokens % mg.KV_BLOCK_TOKENS == 0
    assert fit.kv_bytes <= fit.budget_bytes - SESSION_WEIGHTS - mg.WORKSPACE_BYTES
    assert fit.rss_limit_bytes <= fit.budget_bytes


def test_sizing_rejects_invalid_inputs():
    with pytest.raises(ValueError):
        mg.size_kv_rss(mg.PROFILE_16GB, weights_bytes=-1, kv_bytes_per_token=1024)
    with pytest.raises(ValueError):
        mg.size_kv_rss(mg.PROFILE_16GB, weights_bytes=GIB, kv_bytes_per_token=0)
    with pytest.raises(ValueError):
        mg.size_kv_rss(mg.PROFILE_16GB, weights_bytes=GIB, kv_bytes_per_token=1024, requested_context=0)
    with pytest.raises(ValueError):
        mg.size_kv_rss(mg.PROFILE_16GB, weights_bytes=True, kv_bytes_per_token=1024)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        mg.rss_budget_bytes(mg.PROFILE_16GB, reserved_bytes=-1)

    zero_w = mg.size_kv_rss(mg.PROFILE_16GB, weights_bytes=0, kv_bytes_per_token=1024)
    assert not zero_w.fits


# ---- Core G27 CI Gate: No Swap Thrash on 16 GB Profile ---------------------

def test_16gb_profile_guarded_session_has_zero_swap_thrash():
    result = _run_16gb_session(guard_enabled=True)
    assert result["launches"] >= 1
    assert result["refusals"] >= 1
    assert result["peak_rss_bytes"] <= result["budget_bytes"]
    assert result["swap_in_pages"] == 0
    assert result["swap_out_pages"] == 0
    for argv in result["argvs"]:
        mem_max, swap_max = mg.parse_scope_flags(argv)
        assert swap_max == 0
        assert mem_max is not None and 0 < mem_max <= result["budget_bytes"]
        assert mem_max % PAGE_SIZE == 0
    first = result["first_refusal"]
    assert first is not None
    assert first["requested_bytes"] + first["reserved_bytes"] > result["budget_bytes"]


def test_negative_control_unguarded_16gb_session_triggers_swap_thrash():
    with pytest.raises(AssertionError, match="swap thrash"):
        _run_16gb_session(guard_enabled=False)


def test_negative_control_missing_memory_swap_max_zero_triggers_swap_thrash():
    """Mutation control (w71 bug class): dropping MemorySwapMax=0 MUST fail."""
    def broken_scope(argv, limit, *, page_size=None):
        full = mg.scope_argv(argv, limit, page_size=page_size)
        idx = full.index("MemorySwapMax=0")
        del full[idx - 1 : idx + 1]
        return full

    with pytest.raises(AssertionError, match="swap thrash"):
        _run_16gb_session(guard_enabled=True, scope_builder=broken_scope)


def test_parse_scope_flags_ignores_non_systemd_commands():
    assert mg.parse_scope_flags(["llama-server", "-p", "MemorySwapMax=0", "-p", "MemoryMax=4096"]) == (None, None)
    assert mg.parse_scope_flags(["systemd-run", "-p", "MemorySwapMax=0", "--", "worker"]) == (None, None)


def test_extra_bytes_and_historical_boot_swap_baseline():
    # Extra bytes (e.g. draft model / LoRA / PLE resident slice) push a tight 16 GB fit over budget.
    base = mg.size_kv_rss(
        mg.PROFILE_16GB,
        weights_bytes=SESSION_WEIGHTS,
        kv_bytes_per_token=SESSION_PER_TOKEN,
        requested_context=SESSION_CONTEXT,
    )
    tight = mg.size_kv_rss(
        mg.PROFILE_16GB,
        weights_bytes=SESSION_WEIGHTS,
        extra_bytes=int(2.5 * GIB),
        kv_bytes_per_token=SESSION_PER_TOKEN,
        requested_context=SESSION_CONTEXT,
    )
    assert base.fits and not tight.fits

    # Historical pre-session boot swap counters must not false-positive when no new swap occurs,
    # while +1 new swap page during the session triggers immediate refusal/termination.
    host = _Sim16GBHost()
    host.swap_in_pages = 40
    host.swap_out_pages = 12
    guard = mg.KVMemoryGuard(
        profile=mg.PROFILE_16GB,
        memory_probe=host.reading,
        process_probe=host.proc_stats,
        spawn_exec=host.spawn_exec,
        platform="linux",
        page_size=PAGE_SIZE,
    )
    w = asyncio.run(guard.spawn(["llama-server"], base))
    assert guard.check_once() == []
    host.swap_out_pages += 1
    fired = guard.check_once()
    assert w.returncode is not None
    assert any(e.reason == "swap_thrash" for e in fired)


# ---- Guard Admission, Concurrency, Fail-Closed Scope, Watchdog -------------

def test_guard_refuses_over_budget_footprint_with_specific_error():
    over = mg.size_kv_rss(
        mg.PROFILE_16GB,
        weights_bytes=int(6.5 * GIB),
        kv_bytes_per_token=SESSION_PER_TOKEN,
        requested_context=SESSION_CONTEXT,
    )
    host = _Sim16GBHost()
    guard = mg.KVMemoryGuard(
        profile=mg.PROFILE_16GB,
        memory_probe=host.reading,
        process_probe=host.proc_stats,
        spawn_exec=host.spawn_exec,
        platform="linux",
        page_size=PAGE_SIZE,
    )
    with pytest.raises(MemoryError, match="KV/RSS memory budget"):
        asyncio.run(guard.spawn(["llama-server"], over))
    assert guard.reserved_bytes == 0
    assert not host.launched_argvs


def test_guard_fails_closed_without_systemd_run_and_never_retries():
    fit = mg.size_kv_rss(
        mg.PROFILE_16GB,
        weights_bytes=SESSION_WEIGHTS,
        kv_bytes_per_token=SESSION_PER_TOKEN,
        requested_context=SESSION_CONTEXT,
    )
    calls = 0

    async def missing_systemd(*_argv, **_kwargs):
        nonlocal calls
        calls += 1
        raise FileNotFoundError("systemd-run")

    host = _Sim16GBHost()
    guard = mg.KVMemoryGuard(
        profile=mg.PROFILE_16GB,
        memory_probe=host.reading,
        process_probe=host.proc_stats,
        spawn_exec=missing_systemd,
        platform="linux",
        page_size=PAGE_SIZE,
    )
    with pytest.raises(MemoryError, match="swap-free"):
        asyncio.run(guard.spawn(["llama-server"], fit))
    assert calls == 1
    assert guard.reserved_bytes == 0


def test_concurrent_cold_starts_cannot_double_commit_16gb_ram():
    """Two simultaneous 6 GiB slots on a 10 GiB budget: only one may enter."""
    fit = mg.size_kv_rss(
        mg.PROFILE_16GB,
        weights_bytes=int(5.5 * GIB),
        kv_bytes_per_token=64 * 1024,
        requested_context=8192,
    )
    assert fit.fits and fit.rss_limit_bytes > 5 * GIB
    host = _Sim16GBHost()
    entered = asyncio.Event()
    release = asyncio.Event()

    async def slow_spawn(*argv, **kwargs):
        entered.set()
        await release.wait()
        return await host.spawn_exec(*argv, **kwargs)

    guard = mg.KVMemoryGuard(
        profile=mg.PROFILE_16GB,
        memory_probe=host.reading,
        process_probe=host.proc_stats,
        spawn_exec=slow_spawn,
        platform="linux",
        page_size=PAGE_SIZE,
    )

    async def race():
        t1 = asyncio.create_task(guard.spawn(["worker-1"], fit))
        await entered.wait()
        with pytest.raises(MemoryError, match="insufficient physical memory"):
            await guard.spawn(["worker-2"], fit)
        release.set()
        w1 = await t1
        return w1

    w1 = asyncio.run(race())
    assert len(host.launched_argvs) == 1
    assert guard.reserved_bytes == mg.page_align_down(fit.rss_limit_bytes, PAGE_SIZE)
    w1.terminate()
    guard.check_once()
    assert guard.reserved_bytes == 0


@pytest.mark.parametrize("trigger", ["process_swap", "swap_thrash", "rss_exceeded", "headroom_low"])
def test_watchdog_terminates_worker_on_every_pressure_signal(trigger):
    fit = mg.size_kv_rss(
        mg.PROFILE_16GB,
        weights_bytes=SESSION_WEIGHTS,
        kv_bytes_per_token=SESSION_PER_TOKEN,
        requested_context=SESSION_CONTEXT,
    )
    host = _Sim16GBHost()
    rss_override: dict[int, tuple[int, int]] = {}
    reading_override: list[mg.MemoryReading | None] = [None]

    def probe_mem():
        return reading_override[0] or host.reading()

    def probe_proc(pid):
        return rss_override.get(pid, host.proc_stats(pid))

    guard = mg.KVMemoryGuard(
        profile=mg.PROFILE_16GB,
        memory_probe=probe_mem,
        process_probe=probe_proc,
        spawn_exec=host.spawn_exec,
        platform="linux",
        page_size=PAGE_SIZE,
    )
    w = asyncio.run(guard.spawn(["llama-server"], fit))
    assert guard.reserved_bytes > 0

    if trigger == "process_swap":
        rss_override[w.pid] = (SESSION_WEIGHTS, PAGE_SIZE)
    elif trigger == "swap_thrash":
        reading_override[0] = mg.MemoryReading(
            total_bytes=16 * GIB,
            available_bytes=8 * GIB,
            swap_used_bytes=PAGE_SIZE,
            swap_in_pages=0,
            swap_out_pages=1,
        )
    elif trigger == "rss_exceeded":
        rss_override[w.pid] = (fit.rss_limit_bytes + PAGE_SIZE, 0)
    elif trigger == "headroom_low":
        reading_override[0] = mg.MemoryReading(
            total_bytes=16 * GIB,
            available_bytes=mg.DESKTOP_RESERVE - PAGE_SIZE,
            swap_used_bytes=0,
            swap_in_pages=0,
            swap_out_pages=0,
        )

    events = guard.check_once()
    assert w.returncode is not None
    assert guard.reserved_bytes == 0
    assert any(e.action == "terminate" and e.reason == trigger for e in events)


# ---- Linux cgroup v2 Scope Verification ------------------------------------

def _make_cgroup(tmp_path: Path, *, mem_max: str, swap_max: str, swap_current: str = "0"):
    scope = tmp_path / "cgroup" / "user.slice" / "run-test.scope"
    scope.mkdir(parents=True)
    (scope / "memory.max").write_text(f"{mem_max}\n")
    (scope / "memory.swap.max").write_text(f"{swap_max}\n")
    (scope / "memory.swap.current").write_text(f"{swap_current}\n")
    membership = tmp_path / "cgroup_self"
    membership.write_text("0::/user.slice/run-test.scope\n")
    return membership, tmp_path / "cgroup"


def test_verify_scope_accepts_bounded_zero_swap_cgroup(tmp_path):
    limit = 4 * GIB
    membership, root = _make_cgroup(tmp_path, mem_max=str(limit), swap_max="0", swap_current="0")
    check = mg.verify_scope(limit, membership=membership, cgroup_root=root)
    assert check.memory_max_bytes == limit
    assert check.swap_max_bytes == 0
    assert check.swap_current_bytes == 0


@pytest.mark.parametrize(
    "mem_max,swap_max,swap_current",
    [
        (str(4 * GIB), "max", "0"),          # swap unrestricted
        (str(4 * GIB), "4096", "0"),         # non-zero swap cap
        ("max", "0", "0"),                   # RAM unrestricted
        (str(5 * GIB), "0", "0"),            # RAM cap exceeds requested limit
        ("0", "0", "0"),                     # invalid zero limit
        (str(4 * GIB), "0", "4096"),         # pages already swapped
    ],
)
def test_verify_scope_fails_closed_on_unsafe_cgroup(tmp_path, mem_max, swap_max, swap_current):
    membership, root = _make_cgroup(
        tmp_path, mem_max=mem_max, swap_max=swap_max, swap_current=swap_current
    )
    with pytest.raises(MemoryError, match="swap-free"):
        mg.verify_scope(4 * GIB, membership=membership, cgroup_root=root)


def test_verify_scope_isolated_cli_entrypoint_fails_closed_outside_scope():
    proc = subprocess.run(
        [
            sys.executable,
            "-I",
            str(Path(mg.__file__).resolve()),
            "--verify-scope",
            str(4 * GIB),
            "--",
            sys.executable,
            "-c",
            "print('should-not-run')",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    # Normal CI runner process does not have MemorySwapMax=0 + MemoryMax<=4GiB.
    assert proc.returncode != 0
    assert "should-not-run" not in proc.stdout


# ---- /proc Readers & CLI ---------------------------------------------------

def test_proc_readers_parse_fixtures_and_live_linux_proc(tmp_path):
    meminfo = tmp_path / "meminfo"
    meminfo.write_text(
        "MemTotal:       16777216 kB\n"
        "MemAvailable:   12582912 kB\n"
        "SwapTotal:       8388608 kB\n"
        "SwapFree:        8388600 kB\n"
    )
    vmstat = tmp_path / "vmstat"
    vmstat.write_text("pswpin 3\npswpout 7\n")
    reading = mg.read_proc_memory(meminfo_path=meminfo, vmstat_path=vmstat)
    assert reading.total_bytes == 16 * GIB
    assert reading.available_bytes == 12 * GIB
    assert reading.swap_used_bytes == 8 * 1024
    assert reading.swap_in_pages == 3
    assert reading.swap_out_pages == 7

    proc_dir = tmp_path / "proc" / "42"
    proc_dir.mkdir(parents=True)
    (proc_dir / "status").write_text("Name:\tworker\nVmRSS:\t  1024 kB\nVmSwap:\t    16 kB\n")
    rss, swap = mg.read_proc_rss_swap(42, proc_root=tmp_path / "proc")
    assert rss == 1024 * 1024
    assert swap == 16 * 1024

    if sys.platform.startswith("linux"):
        live = mg.read_proc_memory()
        assert live.total_bytes > 0
        self_rss, self_swap = mg.read_proc_rss_swap(os.getpid())
        assert self_rss > 0 and self_swap >= 0


def test_cli_check_16gb_profile_json(capsys):
    rc_ok = mg.main([
        "check",
        "--profile", "16gb",
        "--weights-gb", "4.0",
        "--kv-kib-per-token", "480",
        "--context", "32768",
        "--json",
    ])
    assert rc_ok == 0
    ok_payload = json.loads(capsys.readouterr().out)
    assert ok_payload["fits"] is True
    assert ok_payload["rss_limit_bytes"] <= ok_payload["budget_bytes"]

    rc_over = mg.main([
        "check",
        "--profile", "16gb",
        "--weights-gb", "6.5",
        "--kv-kib-per-token", "480",
        "--context", "32768",
        "--json",
    ])
    assert rc_over == 1
    over_payload = json.loads(capsys.readouterr().out)
    assert over_payload["fits"] is False
