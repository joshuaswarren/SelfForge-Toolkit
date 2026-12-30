"""PLE mmap streaming + unified-memory KV budget estimator for Apple Silicon.

EXP-016 (WB #301) clean-room transfer. Answers one question before a run
starts: given a model's per-layer-embedding (PLE) table and KV plan, what
RSS will the process actually reach on a unified-memory host, and does it
fit the host budget?

The estimator never loads model weights: it reads shapes only.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass, field


@dataclass(frozen=True)
class PLETable:
    """One per-layer-embedding table as it would sit in an mmap-backed file."""

    name: str
    n_rows: int
    n_cols: int
    dtype_bytes: int

    @property
    def table_bytes(self) -> int:
        return self.n_rows * self.n_cols * self.dtype_bytes


@dataclass
class KVPlan:
    """KV cache plan: n_layers × n_kv_heads × head_dim × 2 (K+V) per token."""

    n_layers: int
    n_kv_heads: int
    head_dim: int
    dtype_bytes: int

    def bytes_per_token(self) -> int:
        # K and V each store one vector per KV head per layer.
        return self.n_layers * self.n_kv_heads * self.head_dim * 2 * self.dtype_bytes


@dataclass(frozen=True)
class HostProfile:
    """Apple Silicon host: unified memory, one pool for CPU and GPU."""

    name: str
    total_gb: float
    # Fraction of RAM the OS lets a single process commit before pressure.
    commit_fraction: float = 0.75
    mmap_cache_gb: float = 2.0  # page-cache budget mmap tables may share
    fixed_rss_gb: float = 1.0  # runtime, dispatch, allocator arenas

    @property
    def budget_bytes(self) -> int:
        return int((self.total_gb - self.mmap_cache_gb) * 1e9 * self.commit_fraction)


@dataclass
class BudgetReport:
    host: str
    table_bytes: int
    mmap_resident_bytes: int  # RSS contribution of PLE tables via mmap
    kv_bytes: int
    fixed_bytes: int
    projected_rss_bytes: int
    budget_bytes: int
    fits: bool
    over_by_bytes: int
    notes: list[str] = field(default_factory=list)


def mmap_resident_bytes(tables: list[PLETable], touch_fraction: float) -> int:
    """RSS from mmap'd tables: only touched pages become resident.

    Streaming access (touch once, then window-read) keeps residency at
    touch_fraction of the table; full random access converges to 1.0.
    """
    if not 0.0 <= touch_fraction <= 1.0:
        raise ValueError(f"touch_fraction must be in [0,1], got {touch_fraction}")
    return int(sum(t.table_bytes for t in tables) * touch_fraction)


def estimate_budget(
    tables: list[PLETable],
    kv: KVPlan,
    host: HostProfile,
    context_tokens: int,
    touch_fraction: float = 0.10,
) -> BudgetReport:
    """Project RSS for a PLE-mmap streaming run and check it against the host."""
    if kv.bytes_per_token() < 0:
        raise ValueError(f"KV plan dims must not be negative, got {kv}")
    if context_tokens < 0:
        raise ValueError(f"context_tokens must not be negative, got {context_tokens}")
    tables_total = sum(t.table_bytes for t in tables)
    resident = mmap_resident_bytes(tables, touch_fraction)
    kv_bytes = kv.bytes_per_token() * context_tokens
    fixed = int(host.fixed_rss_gb * 1e9)
    projected = resident + kv_bytes + fixed
    budget = host.budget_bytes
    over = max(0, projected - budget)
    notes = []
    if resident < tables_total and kv_bytes > 0:
        notes.append(
            f"streaming residency {resident/1e9:.2f} GB of {tables_total/1e9:.2f} GB table"
        )
    if over:
        notes.append(
            f"reduce context to <= {max(0, int((budget - resident - fixed) / max(1, kv.bytes_per_token())))} tokens"
            if kv.bytes_per_token()
            else "reduce table residency"
        )
    return BudgetReport(
        host=host.name,
        table_bytes=tables_total,
        mmap_resident_bytes=resident,
        kv_bytes=kv_bytes,
        fixed_bytes=fixed,
        projected_rss_bytes=projected,
        budget_bytes=budget,
        fits=over == 0,
        over_by_bytes=over,
        notes=notes,
    )


def largest_safe_context(tables: list[PLETable], kv: KVPlan, host: HostProfile, touch_fraction: float = 0.10) -> int:
    """Largest context token count that fits, 0 if even zero-context does not."""
    fixed = int(host.fixed_rss_gb * 1e9)
    resident = mmap_resident_bytes(tables, touch_fraction)
    per_tok = kv.bytes_per_token()
    if per_tok <= 0:
        raise ValueError(f"KV plan has non-positive bytes per token, got {per_tok}")
    slack = host.budget_bytes - resident - fixed
    if slack < 0:
        return 0
    return int(slack // per_tok)


def parse_table_spec(spec: str) -> PLETable:
    """'name:rows:cols:dtype_bytes', e.g. 'ple20b:128256:4096:2'."""
    parts = spec.split(":")
    if len(parts) != 4:
        raise ValueError(f"table spec must be name:rows:cols:dtype_bytes, got {spec!r}")
    name, rows, cols, dt = parts[0], int(parts[1]), int(parts[2]), int(parts[3])
    if rows <= 0 or cols <= 0 or dt <= 0:
        raise ValueError(f"table dims must be positive, got {spec!r}")
    if not math.isfinite(rows * cols * dt):
        raise ValueError("table size overflow")
    return PLETable(name=name, n_rows=rows, n_cols=cols, dtype_bytes=dt)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    p.add_argument("--table", action="append", default=[], help="name:rows:cols:dtype_bytes")
    p.add_argument("--layers", type=int, required=True, help="KV layers")
    p.add_argument("--kv-heads", type=int, required=True, help="KV heads (GQA: grouped count)")
    p.add_argument("--head-dim", type=int, required=True)
    p.add_argument("--kv-dtype-bytes", type=int, default=2)
    p.add_argument("--context-tokens", type=int, required=True)
    p.add_argument("--host-gb", type=float, required=True, help="unified memory GB")
    p.add_argument("--host-name", default="apple-silicon")
    p.add_argument("--touch-fraction", type=float, default=0.10)
    p.add_argument("--json", action="store_true")
    a = p.parse_args(argv)
    for flag, value in (("--layers", a.layers), ("--kv-heads", a.kv_heads),
                        ("--head-dim", a.head_dim), ("--kv-dtype-bytes", a.kv_dtype_bytes),
                        ("--context-tokens", a.context_tokens)):
        if value < 0:
            # a negative KV rate or context makes kv_bytes negative, the
            # projected RSS under-reports and the gate can print FITS for a
            # run that does not fit
            p.error(f"{flag} must not be negative, got {value}")
    tables = [parse_table_spec(s) for s in a.table]
    kv = KVPlan(a.layers, a.kv_heads, a.head_dim, a.kv_dtype_bytes)
    host = HostProfile(name=a.host_name, total_gb=a.host_gb)
    report = estimate_budget(tables, kv, host, a.context_tokens, a.touch_fraction)
    safe = largest_safe_context(tables, kv, host, a.touch_fraction)
    if a.json:
        print(json.dumps({
            "report": report.__dict__ | {"notes": report.notes},
            "largest_safe_context_tokens": safe,
        }, indent=2))
    else:
        verdict = "FITS" if report.fits else "OVER BUDGET"
        print(f"{a.host_name}: {verdict}")
        print(f"  tables {report.table_bytes/1e9:.2f} GB -> resident {report.mmap_resident_bytes/1e9:.2f} GB")
        print(f"  kv @{a.context_tokens} tok: {report.kv_bytes/1e9:.2f} GB | fixed {report.fixed_bytes/1e9:.2f} GB")
        print(f"  projected RSS {report.projected_rss_bytes/1e9:.2f} GB vs budget {report.budget_bytes/1e9:.2f} GB")
        print(f"  largest safe context: {safe} tokens")
        for n in report.notes:
            print(f"  note: {n}")
    return 0 if report.fits else 1


if __name__ == "__main__":
    sys.exit(main())
