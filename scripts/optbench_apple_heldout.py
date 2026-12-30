#!/usr/bin/env python3
"""OptBench-Apple held-out split: 20 Apple Silicon tasks + architecture
knowledge suite for the Gen-8 promotion gate (Joshua #15978).

Two things are called OptBench-Apple. ``scripts/optbench_apple.py`` (#15987)
is the published PyTorch/MPS speedup benchmark (93 tasks, ``oa-pub-*``, safe
to train on). This module is its held-out sibling, the Apple analogue of
``optbench_v5h``: MSL / GLSL / Core ML builder tasks and a knowledge suite
that no model sees before the gate. ``gen8_promotion_gate.py`` runs it beside
OptBench-v5h, Coding Canary-50 and General-5.

OptBench-v5 / v5h grade NVIDIA CUDA kernels; the Gen-8 fleet also ships
Apple Silicon legs (omarchy-mlx Honeykrisp / Borealis Vulkan shaders, Metal
and MLX kernels, Core ML on the Neural Engine) and until now nothing held
those back. This held-out split is what holds them back:

  split ``"apple_held_out"`` - task ids ``apl-hld-001`` .. ``apl-hld-020``
  plus 24 knowledge items (``apl-knw-001`` .. ``apl-knw-024``), never
  exported, never trained on. ``gen8_dataset_hygiene --bench-apple-heldout``
  keeps every spec, reference and question out of Gen-8 training corpora, and
  ``validate_apple_disjointness`` refuses any task whose op collides with a
  ``PRODUCTION_TARGETS`` (vulkan/metal) kernel (the RSI-3 harvests of those
  kernels are already Gen-8 training data) or restates a kernel concept the
  public benchmark publishes (``PUBLIC_FAMILY_STEMS``).

Three domains (7 + 7 + 6 tasks):

  ``metal_mlx``                 MLX array kernels and Metal Shading Language
                                kernels: MoE router top-k, paged KV gather,
                                decay scan, int8 affine quantize, SIMD-group
                                L2 norm and row argmax, tiled transpose.
  ``vulkan_borealis_honeykrisp`` GLSL compute shaders as the rsi3 harness
                                compiles them (``glslc --target-env=vulkan1.3``):
                                shared-memory scan, subgroup shuffle reverse,
                                specialization-constant affine clamp, packed
                                int8 GEMV, segmented argmax, bitonic sort,
                                causal soft-capped scores.
  ``ane_mil_coreml``            Core ML / MIL programs that are actually
                                ANE-placable: fp16 compute, ``mlprogram``,
                                static shapes, constant weights, bounded
                                ``RangeDim``, static-tile chunking.

Verification is layered so the gate runs anywhere and gets sharper on an
Apple box (``verify_apple_candidate``):

1. **Static architecture rules** - deterministic regex/limit checks on the
   candidate source (bounds guards, ``barrier()`` in uniform control flow,
   threadgroup/workgroup size limits, required and forbidden constructs).
2. **Numeric oracle** - the candidate also supplies a pure-Python ``twin`` of
   its kernel's semantics; the harness runs it on seeded inputs and on the
   task's golden vectors and requires it to match the pinned reference within
   tolerance. No torch, no MLX, no Apple hardware: the oracle proves the
   submitted kernel computes the right thing, the static rules prove it is
   written for the target.
3. **Live runner** (optional, injected) - on an Apple host the caller passes
   ``live_runner(task, source)`` that compiles and times the real shader;
   a live failure is final, a live pass is recorded on the receipt.

Every reference in this file passes its own rule set and its own golden
vectors (``--selfcheck``), and ``APPLE_MANIFEST_SHA256`` pins the whole table
so a silent edit to any spec, reference or answer fails at load time.

Usage:
    python3 scripts/optbench_apple.py --verify-manifest
    python3 scripts/optbench_apple.py --list
    python3 scripts/optbench_apple.py --selfcheck
    python3 scripts/optbench_apple.py --grade submission.json --out rows.jsonl
    python3 scripts/optbench_apple.py --endpoint http://127.0.0.1:8220/v1 \\
        --model gen8-candidate --out receipts/optbench-apple.json
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import re
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rsi3_promote_wins as _promote  # noqa: E402
import token_accounting as ta  # noqa: E402

APPLE_VERSION = "OptBench-Apple/1.0"
APPLE_SPLIT = "apple_held_out"
DATASET_ID = "selfforge/OptBench-Apple-HeldOut"
LICENSE_ID = "LicenseRef-Internal"
TASK_ID_PREFIX = "apl-hld-"
KNOWLEDGE_ID_PREFIX = "apl-knw-"
TASK_ID_RE = re.compile(r"^apl-hld-\d{3}$")
KNOWLEDGE_ID_RE = re.compile(r"^apl-knw-\d{3}$")
SCHEMA_RUN = "optbench-apple-heldout-run/1"
SCHEMA_KNOWLEDGE = "optbench-apple-knowledge/1"

DOMAIN_METAL_MLX = "metal_mlx"
DOMAIN_VULKAN = "vulkan_borealis_honeykrisp"
DOMAIN_ANE = "ane_mil_coreml"
DOMAINS = (DOMAIN_METAL_MLX, DOMAIN_VULKAN, DOMAIN_ANE)
DOMAIN_TASKS = {DOMAIN_METAL_MLX: 7, DOMAIN_VULKAN: 7, DOMAIN_ANE: 6}

N_TASKS = 20
N_KNOWLEDGE = 24
MIN_SPEEDUP_APPLE = 1.5
DEFAULT_MIN_PASS = 16            # of 20 tasks
DEFAULT_MIN_KNOWLEDGE = 0.8      # fraction of the knowledge suite

# Well-established Apple Silicon limits the static rules enforce.
METAL_MAX_THREADS_PER_THREADGROUP = 1024
METAL_MAX_THREADGROUP_MEMORY_BYTES = 32 * 1024
APPLE_SIMD_WIDTH = 32
VULKAN_MAX_WORKGROUP_INVOCATIONS = 1024     # the rsi3 dispatch-grid clamp
VULKAN_MIN_SHARED_MEMORY_BYTES = 16 * 1024  # spec-guaranteed minimum


# ---------------------------------------------------------------------------
# Task record + deterministic input generation
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class AppleTask:
    """One OptBench-Apple held-out task."""

    task_id: str
    domain: str
    backend: str            # mlx | metal | vulkan | ane_mil
    family: str
    op: str
    spec: str
    io: tuple[dict[str, Any], ...]        # oracle inputs: name, shape, dtype
    constants: dict[str, Any]
    target_shape: str
    tolerance: float
    constraints: dict[str, Any]
    rules: tuple[dict[str, Any], ...]
    ref_impl: str
    ref_python: str
    vectors: tuple[dict[str, Any], ...]
    split: str = APPLE_SPLIT

    @property
    def input_names(self) -> tuple[str, ...]:
        return tuple(str(io["name"]) for io in self.io)

    def to_manifest_row(self) -> list[Any]:
        return [
            self.task_id, self.domain, self.backend, self.family, self.op, self.spec,
            [dict(io) for io in self.io], dict(self.constants), self.target_shape,
            self.tolerance, dict(self.constraints), [dict(r) for r in self.rules],
            self.ref_impl, self.ref_python, [dict(v) for v in self.vectors], self.split,
        ]


def _lcg(seed: int) -> Callable[[], float]:
    """Lehmer generator - the same seed yields the same inputs on every host."""
    state = (int(seed) % 2147483646) + 1

    def nxt() -> float:
        nonlocal state
        state = (state * 48271) % 2147483647
        return state / 2147483647.0

    return nxt


def _zeros(shape: Sequence[int]) -> Any:
    if not shape:
        return 0.0
    return [_zeros(shape[1:]) for _ in range(shape[0])]


def gen_inputs(task: AppleTask, seed: int = 0) -> dict[str, Any]:
    """Seeded oracle inputs for a task: floats in [-1, 1] * scale, ints in range."""
    rnd = _lcg(seed * 1000 + int(task.task_id.rsplit("-", 1)[1]))
    out: dict[str, Any] = {}
    for spec in task.io:
        shape = list(spec["shape"])
        dtype = spec.get("dtype", "float")
        node = _zeros(shape)
        if dtype == "float":
            def fillf(cur: Any, dims: list[int]) -> None:
                for i in range(dims[0]):
                    if len(dims) == 1:
                        cur[i] = round(rnd() * 2.0 - 1.0, 6) * float(spec.get("scale", 1.0))
                    else:
                        fillf(cur[i], dims[1:])
            fillf(node, shape)
        elif dtype in ("int", "segments"):
            low, high = int(spec.get("low", 0)), int(spec["high"])
            def filli(cur: Any, dims: list[int]) -> None:
                for i in range(dims[0]):
                    if len(dims) == 1:
                        cur[i] = low + int(rnd() * (high - low))
                    else:
                        filli(cur[i], dims[1:])
            filli(node, shape)
            if dtype == "segments":        # segment ids are non-decreasing
                flat = sorted(leaf for row in node for leaf in row) if len(shape) > 1 else sorted(node)
                node = flat if len(shape) == 1 else [
                    flat[i * shape[1]:(i + 1) * shape[1]] for i in range(shape[0])]
        else:
            raise ValueError(f"{task.task_id}: unknown io dtype {dtype!r}")
        out[spec["name"]] = node
    return out


# ---------------------------------------------------------------------------
# Static rule engine
# ---------------------------------------------------------------------------

_GUARD = r"if\s*\([^)\n]*(>=|<|>)[^)\n]*\)\s*(return|\{)"
_FLGS = re.M | re.S


def check_rule(rule: Mapping[str, Any], source: str) -> dict[str, Any]:
    """One static rule -> {"rule", "kind", "ok", "why", "detail"}.

    Never raises on a bad candidate: a non-match is a failure with a reason."""
    kind = rule["kind"]
    name = rule.get("name") or rule.get("pattern") or kind
    why = rule.get("why", "")
    detail = ""
    if kind == "require":
        m = re.search(rule["pattern"], source, _FLGS)
        ok, detail = m is not None, "" if m else f"/{rule['pattern']}/ not found"
    elif kind == "forbid":
        m = re.search(rule["pattern"], source, _FLGS)
        ok = m is None
        detail = f"matched {m.group(0)[:60]!r}" if m else ""
    elif kind == "require_any":
        ok = any(re.search(p, source, _FLGS) for p in rule["patterns"])
        detail = "" if ok else "none of the accepted constructs found"
    elif kind in ("limit", "limit_product"):
        m = re.search(rule["pattern"], source, _FLGS)
        if m is None:
            ok, detail = False, f"/{rule['pattern']}/ not found"
        else:
            values = [int(g) for g in m.groups()]
            val = values[0] * int(rule.get("per_item_bytes", 1)) if kind == "limit" else \
                math.prod(values) * int(rule.get("per_item_bytes", 1))
            lo, hi = rule.get("min"), rule.get("max")
            ok = (lo is None or val >= lo) and (hi is None or val <= hi)
            unit = "bytes" if rule.get("per_item_bytes", 1) > 1 else ""
            detail = f"{name}={val}{(' ' + unit) if unit else ''}"
    elif kind == "forbid_before":
        anchor = re.search(rule["before"], source, _FLGS)
        head = source[: anchor.start()] if anchor else source
        m = re.search(rule["pattern"], head, _FLGS)
        ok = m is None
        detail = f"{m.group(0)[:40]!r} appears before {rule['before']!r}" if m else ""
    else:
        raise ValueError(f"unknown rule kind {kind!r}")
    return {"rule": name, "kind": kind, "ok": ok, "why": why, "detail": detail}


def check_rules(task: AppleTask, source: str) -> list[dict[str, Any]]:
    """Every static rule on a candidate source; only the failures are returned."""
    return [res for res in (check_rule(r, source) for r in task.rules) if not res["ok"]]


def _names_rules(names: Sequence[str]) -> list[dict[str, Any]]:
    return [{"kind": "require", "pattern": rf"\b{re.escape(n)}\b",
             "why": f"input {n!r} must be used"} for n in names]


def _mlx_rules(names: Sequence[str], extra: Sequence[dict[str, Any]] = ()) -> list[dict[str, Any]]:
    return [
        {"kind": "require", "pattern": r"import\s+mlx|mlx\.core|\bmx\.", "why": "MLX kernels use the mlx array API"},
        {"kind": "forbid", "pattern": r"\bimport\s+(torch|numpy)\b|torch\.|numpy\.|\bnp\.", "why": "the kernel must be MLX, not torch/numpy"},
        {"kind": "forbid", "pattern": r"\bfor\s+\w+\s+in\s+range\s*\(", "why": "vectorized: no Python loop over tokens or elements"},
        {"kind": "require", "pattern": r"\bdef\s+forward\s*\(", "why": "MLX kernels are submitted as def forward(...)"},
    ] + _names_rules(names) + list(extra)


def _msl_rules(names: Sequence[str], extra: Sequence[dict[str, Any]] = ()) -> list[dict[str, Any]]:
    return [
        {"kind": "require", "pattern": r"#include\s*<metal_stdlib>", "why": "Metal Shading Language needs the stdlib"},
        {"kind": "require", "pattern": r"kernel\s+void\s+\w+\s*\(", "why": "a Metal compute kernel is `kernel void name(...)`"},
        {"kind": "require", "pattern": r"\[\[buffer\(\d+\)\]\]", "why": "device buffers are bound through [[buffer(n)]]"},
        {"kind": "require", "pattern": _GUARD, "why": "bounds guard: out-of-range threads must return or skip"},
    ] + _names_rules(names) + list(extra)


def _vk_rules(names: Sequence[str], *, barrier: bool = True,
              extra: Sequence[dict[str, Any]] = ()) -> list[dict[str, Any]]:
    rules = [
        {"kind": "require", "pattern": r"#version\s+450", "why": "the rsi3 harness compiles GLSL 450 for vulkan1.3"},
        {"kind": "require", "pattern": r"layout\s*\(\s*local_size_x\s*=\s*\d+", "why": "workgroup size is declared with layout(local_size_x = N) in;"},
        {"kind": "limit", "pattern": r"local_size_x\s*=\s*(\d+)", "min": 1, "max": VULKAN_MAX_WORKGROUP_INVOCATIONS,
         "name": "local_size_x", "why": "at most 1024 invocations per workgroup (the rsi3 dispatch-grid clamp)"},
        {"kind": "require", "pattern": r"gl_GlobalInvocationID|gl_LocalInvocationIndex|gl_WorkGroupID",
         "why": "use the built-in invocation ids, never a hardcoded index"},
    ]
    if barrier:
        rules += [
            {"kind": "require", "pattern": r"\bshared\b", "why": "the kernel is specified to run through shared memory"},
            {"kind": "require", "pattern": r"\bbarrier\s*\(", "why": "shared memory needs barrier()"},
            {"kind": "forbid_before", "pattern": r"\breturn\s*;", "before": r"\bbarrier\s*\(",
             "why": "no return before the first barrier(): barrier() must stay in uniform control flow"},
        ]
    return rules + _names_rules(names) + list(extra)


def _ane_rules(names: Sequence[str], extra: Sequence[dict[str, Any]] = ()) -> list[dict[str, Any]]:
    return [
        {"kind": "require", "pattern": r"FLOAT16|\bfp16\b|float16", "why": "ANE compute is fp16; fp32 programs leave the Neural Engine"},
        {"kind": "forbid", "pattern": r"precision\.FLOAT32", "why": "fp32 compute precision pushes the program off the ANE"},
        {"kind": "require", "pattern": r"mlprogram|MLProgram", "why": "MIL lives in the mlprogram format (iOS15+/macOS12+)"},
        {"kind": "require", "pattern": r"CPU_AND_NE|ComputeUnit\.ALL", "why": "compute_units must allow the Neural Engine"},
    ] + _names_rules(names) + list(extra)


_STATIC_NO_FLEX = {"kind": "forbid", "pattern": r"RangeDim|EnumeratedShapes|flexible_shapes|shape_range",
                   "why": "this program must have static shapes"}


# ---------------------------------------------------------------------------
# Numeric oracle
# ---------------------------------------------------------------------------

def _compile_python(src: str) -> Callable[..., Any]:
    env: dict[str, Any] = {"math": math}
    try:
        exec(src, env)  # noqa: S102 - the twin runs in-process, same as optbench_v5.verify_v5_pair
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"failed to compile: {type(exc).__name__}: {exc}") from exc
    fn = env.get("forward")
    if not callable(fn):
        raise ValueError("must define callable forward(...)")
    return fn


def twin_signature(src: str) -> set[str] | None:
    """Parameter names of ``def forward(...)`` in a twin source (None if absent)."""
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return None
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "forward":
            return {a.arg for a in node.args.args}
    return None

def _shape_of(node: Any) -> list[int]:
    shape: list[int] = []
    cur = node
    while isinstance(cur, (list, tuple)):
        shape.append(len(cur))
        cur = cur[0] if cur else None
    return shape


def _close(got: Any, want: Any, tol: float) -> bool:
    got_sequence = isinstance(got, (list, tuple))
    if got_sequence != isinstance(want, (list, tuple)):
        return False
    if got_sequence:
        return len(got) == len(want) and all(_close(g, w, tol) for g, w in zip(got, want))
    if isinstance(want, (int, float)) and not isinstance(want, bool) \
            and isinstance(got, (int, float)) and not isinstance(got, bool):
        return abs(float(got) - float(want)) <= tol + tol * abs(float(want))
    return got == want


def oracle_cases(task: AppleTask, seed: int = 0) -> list[tuple[str, dict[str, Any], Any | None]]:
    """(label, kwargs, literal_expect) for the seeded case and every golden vector."""
    cases: list[tuple[str, dict[str, Any], Any | None]] = [
        ("seeded", {**gen_inputs(task, seed), **task.constants}, None)]
    for i, v in enumerate(task.vectors):
        cases.append((f"vector{i}", {**v["inputs"], **task.constants, **v.get("constants", {})},
                      v.get("expect")))
    return cases


def run_oracle(task: AppleTask, twin_src: str, *, seed: int = 0) -> dict[str, Any]:
    """Run a candidate's pure-Python twin against the pinned reference.

    Both are executed on seeded inputs and on every golden vector; a vector
    with a literal ``expect`` also pins the reference itself."""
    try:
        cand = _compile_python(twin_src)
        ref = _compile_python(task.ref_python)
    except ValueError as exc:
        return {"ok": False, "reason": f"twin {exc}"}
    for label, kwargs, expect in oracle_cases(task, seed):
        try:
            want = ref(**kwargs)
            got = cand(**kwargs)
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "reason": f"{label}: raised {type(exc).__name__}: {exc}"}
        if expect is not None and not _close(want, expect, task.tolerance):
            return {"ok": False, "reason": f"{label}: pinned reference disagrees with its golden vector"}
        if not _close(got, want, task.tolerance):
            return {"ok": False, "reason": f"{label}: twin output differs from the reference "
                                           f"(got shape {_shape_of(got)}, want {_shape_of(want)})"}
    return {"ok": True, "reason": None, "cases": len(oracle_cases(task, seed))}


def verify_apple_candidate(task: AppleTask, source: str, *, twin: str | None = None,
                           live_runner: Callable[[AppleTask, str], Mapping[str, Any]] | None = None,
                           seed: int = 0) -> dict[str, Any]:
    """Layered verdict for one candidate: static rules, numeric oracle, live run.

    Every layer must pass; a live failure is final and a live pass never
    waives the static rules or the oracle."""
    if not isinstance(source, str) or not source.strip():
        return {"verdict": "fail", "reason": "empty candidate source", "failed_rules": [],
                "oracle_ok": False, "live": None, "pass": False}
    failures = check_rules(task, source)
    oracle = run_oracle(task, twin, seed=seed) if twin else {"ok": False, "reason": "no python twin supplied"}
    live: dict[str, Any] | None = None
    if live_runner is not None:
        try:
            live = dict(live_runner(task, source))
        except Exception as exc:  # noqa: BLE001
            live = {"ok": False, "reason": f"live runner raised {type(exc).__name__}: {exc}"}
    reasons = [f"rule:{f['rule']}: {f['why']}" for f in failures]
    if not oracle["ok"]:
        reasons.append(f"oracle: {oracle['reason']}")
    if live is not None and not live.get("ok"):
        reasons.append(f"live: {live.get('reason') or 'live verification failed'}")
    ok = not reasons
    return {"verdict": "pass" if ok else "fail", "reason": "; ".join(reasons) if reasons else None,
            "failed_rules": failures, "oracle_ok": oracle["ok"], "oracle_cases": oracle.get("cases"),
            "live": live, "pass": ok}


# ---------------------------------------------------------------------------
# The 20 held-out tasks
# ---------------------------------------------------------------------------

def _io(name: str, shape: Sequence[int], dtype: str = "float", **extra: Any) -> dict[str, Any]:
    return {"name": name, "shape": list(shape), "dtype": dtype, **extra}


def _vec(inputs: dict[str, Any], expect: Any, **constants: Any) -> dict[str, Any]:
    return {"inputs": inputs, "expect": expect, **({"constants": constants} if constants else {})}


def _hist(digit_counts: Sequence[int]) -> list[int]:
    """A 256-bin histogram whose first bins are ``digit_counts`` (the rest zero)."""
    bins = [0] * 256
    for digit, count in enumerate(digit_counts):
        bins[digit] = count
    return bins


def _spec(n: int, domain: str, backend: str, family: str, op: str, spec: str,
          io: Sequence[dict[str, Any]], constants: dict[str, Any], target: str,
          constraints: dict[str, Any], rules: Sequence[dict[str, Any]], ref_impl: str,
          vectors: Sequence[dict[str, Any]], twins: Mapping[str, str], tol: float = 1e-5) -> AppleTask:
    return AppleTask(
        task_id=f"{TASK_ID_PREFIX}{n:03d}", domain=domain, backend=backend, family=family, op=op,
        spec=spec, io=tuple(io), constants=dict(constants), target_shape=target, tolerance=tol,
        constraints=dict(constraints), rules=tuple(rules), ref_impl=ref_impl,
        ref_python=twins[op], vectors=tuple(vectors))


def _build_specs(twins: Mapping[str, str]) -> list[AppleTask]:  # noqa: C901 - one flat table of 20 tasks
    S: list[AppleTask] = []
    # ---------------- metal_mlx: MLX array kernels ----------------
    S.append(_spec(1, DOMAIN_METAL_MLX, "mlx", "sampling", "no_repeat_ngram_mask",
        "No-repeat n-gram logits mask for decoding. history: [B, H] token ids seen so far per "
        "row; n: n-gram size; vocab: number of candidate tokens. For every n-gram that already "
        "occurs in the row and whose first n-1 tokens equal the row's last n-1 tokens, ban its "
        "last token: out[b, v] = -1e30 if v is banned, else 0. Build every window with "
        "mx.arange + fancy indexing - no Python loop over positions or rows.",
        [_io("history", (2, 6), "int", high=5)], {"vocab": 5, "n": 2}, "B=8, H=2048, n=3, V=131072",
        {"backend": "mlx", "vectorized": True},
        _mlx_rules(["history"], extra=[
            {"kind": "require", "pattern": r"\.all\s*\(", "why": "a window matches only when all n-1 leading tokens match"},
            {"kind": "require", "pattern": r"\.any\s*\(|\bmx\.isin\b", "why": "the ban set is applied over the vocab with any / isin"},
            {"kind": "require", "pattern": r"\bmx\.arange\b", "why": "windows and candidates come from mx.arange indexing"}]),
        '''\
import mlx.core as mx


def forward(history, vocab, n):
    H = history.shape[-1]
    starts = mx.arange(H - n + 1)
    windows = history[:, starts[:, None] + mx.arange(n)[None, :]]        # [B, W, n]
    prefix = history[:, H - n + 1:]                                      # the last n-1 tokens
    hit = (windows[:, :, :n - 1] == prefix[:, None, :]).all(-1)          # [B, W]
    banned = mx.where(hit, windows[:, :, -1], -mx.ones_like(hit, dtype=mx.int32))   # [B, W]
    cand = mx.arange(vocab)
    ban = (banned[:, :, None] == cand[None, None, :]).any(1)             # [B, vocab]
    return mx.where(ban, -1e30, 0.0)
''',
        [_vec({"history": [[0, 1, 2, 1, 2, 0]]},
              [[0.0, -1e30, 0.0, 0.0, 0.0]], vocab=5, n=2),
         _vec({"history": [[3, 1, 4, 3, 1, 2], [4, 4, 4, 4, 4, 4]]},
              [[0.0, 0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0, -1e30]], vocab=5, n=3)], twins))
    S.append(_spec(2, DOMAIN_METAL_MLX, "mlx", "attention_kv", "block_table_gather",
        "Paged-attention block-table gather. pages: [P, page_size, D]; block_table: [B, blocks]; slots: "
        "[B, T] logical positions. out[b, t, :] = pages[block_table[b, slots[b, t] // page_size], "
        "slots[b, t] % page_size, :]. Vectorized gather - no Python loop over positions.",
        [_io("pages", (3, 2, 2)), _io("block_table", (2, 2), "int", high=3), _io("slots", (2, 3), "int", high=4)],
        {}, "P=1024, page_size=16, D=128, B=8, T=512", {"backend": "mlx", "vectorized": True},
        _mlx_rules(["pages", "block_table", "slots"], extra=[
            {"kind": "require_any", "patterns": [r"\bmx\.take\b", r"\.reshape\s*\(", r"\btake\b"],
             "why": "a gather is a take/reshape on flattened pages, not a per-token loop"}]),
        '''\
import mlx.core as mx


def forward(pages, block_table, slots):
    ps = pages.shape[1]
    page_ids = block_table[:, slots // ps]        # [B, T] page index per position
    offs = slots % ps                              # [B, T] offset inside the page
    flat = pages.reshape(-1, pages.shape[-1])      # [P * page_size, D]
    return flat[page_ids * ps + offs]              # [B, T, D]
''',
        [_vec({"pages": [[[1, 2], [3, 4]], [[5, 6], [7, 8]], [[9, 10], [11, 12]]],
               "block_table": [[2, 0], [1, 1]], "slots": [[3, 0, 2], [1, 2, 3]]},
              [[[3, 4], [9, 10], [1, 2]], [[7, 8], [5, 6], [7, 8]]])], twins))
    S.append(_spec(3, DOMAIN_METAL_MLX, "mlx", "varlen", "ragged_pack",
        "Ragged-batch packing for varlen prefill. cu_seqlens: [N+1] non-decreasing cumulative "
        "lengths; token_ids: [T] the concatenated tokens. Return seq_ids [T] and pos_ids [T]: "
        "seq_ids[t] counts how many boundaries cu_seqlens[1:] are <= t, pos_ids[t] = t - "
        "cu_seqlens[seq_ids[t]]. One broadcast comparison plus a sum - no Python loop over "
        "sequences or tokens.",
        [_io("cu_seqlens", (4,), "segments", high=5), _io("token_ids", (5,), "int", high=1000)],
        {}, "N=32 sequences, T=8192 tokens", {"backend": "mlx", "vectorized": True},
        _mlx_rules(["cu_seqlens", "token_ids"], extra=[
            {"kind": "require", "pattern": r"\.sum\s*\(", "why": "sequence ids come from a boundary comparison summed over sequences"},
            {"kind": "require", "pattern": r">=\s*cu_seqlens", "why": "a token belongs to every sequence whose start is <= its index"}]),
        '''\
import mlx.core as mx


def forward(cu_seqlens, token_ids):
    steps = mx.arange(token_ids.shape[-1])                        # [T]
    seq_ids = (steps[:, None] >= cu_seqlens[None, 1:]).sum(-1)    # [T]: boundaries at or before t
    pos_ids = steps - cu_seqlens[seq_ids]                         # [T]: offset inside the sequence
    return seq_ids, pos_ids
''',
        [_vec({"cu_seqlens": [0, 2, 3, 5], "token_ids": [10, 11, 12, 13, 14]},
              ([0, 0, 1, 2, 2], [0, 1, 0, 0, 1]))], twins))
    S.append(_spec(4, DOMAIN_METAL_MLX, "mlx", "quantization", "q8_affine_quantize",
        "Symmetric per-row (per-channel) int8 quantization of w [N, K]: scale[n] = max|w[n]| / 127 "
        "(an all-zero row gets scale 1.0); q = round-half-to-even(w / scale) in [-127, 127] as "
        "mx.int8. Return (q, scale).",
        [_io("w", (3, 4))], {}, "N=4096, K=4096", {"backend": "mlx", "vectorized": True},
        _mlx_rules(["w"], extra=[
            {"kind": "require", "pattern": r"\bround\b", "why": "symmetric quantization rounds to the nearest int8"},
            {"kind": "require", "pattern": r"\babs\b", "why": "per-row range needs abs()"},
            {"kind": "require", "pattern": r"int8", "why": "return the codes as mx.int8"}]),
        '''\
import mlx.core as mx


def forward(w):
    rowmax = mx.max(mx.abs(w), axis=-1)                       # per-row symmetric range
    scale = mx.where(rowmax > 0, rowmax / 127.0, 1.0)        # all-zero rows keep a unit scale
    q = mx.clip(mx.round(w / scale[:, None]), -127.0, 127.0).astype(mx.int8)
    return q, scale
''',
        [_vec({"w": [[1.0, -0.5, 0.25, 0.0]]}, ([[127, -64, 32, 0]], [1.0 / 127.0]))], twins))
    # ---------------- metal_mlx: Metal Shading Language ----------------
    S.append(_spec(5, DOMAIN_METAL_MLX, "metal", "compaction", "simdgroup_ballot_compact",
        "MSL stream compaction, one 32-lane SIMD group per 32 elements of x [n]; flags [n] "
        "nonzero marks a kept element. Kept elements are written to out in order, each SIMD "
        "group claiming a contiguous base: lane rank = simd_prefix_exclusive_sum over the "
        "group's keep bits, base taken once per group from an atomic cursor by its last lane "
        "and broadcast with simd_broadcast. No threadgroup memory, no threadgroup barrier.",
        [_io("x", (6,)), _io("flags", (6,), "int", high=2)], {}, "n=1<<20",
        {"backend": "metal", "simd_width": APPLE_SIMD_WIDTH, "atomics": "device_cursor"},
        _msl_rules(["x", "flags", "out", "cursor", "n"], extra=[
            {"kind": "require", "pattern": r"\bsimd_prefix_exclusive_sum\b|\bsimd_prefix_sum\b|\bsimd_ballot\b",
             "why": "lane ranks come from SIMD-group ballot / prefix ops"},
            {"kind": "require", "pattern": r"\bsimd_broadcast\b|\bsimd_shuffle\b",
             "why": "the group base must reach every lane"},
            {"kind": "require", "pattern": r"\batomic_fetch_add_explicit\b|\batomic_fetch_add\b|\batomic_add\b",
             "why": "one atomic reservation per SIMD group"},
            {"kind": "forbid", "pattern": r"\bthreadgroup_barrier\b|threadgroup\s+\w+\s+\w+\s*\[",
             "why": "a SIMD-group-wide compaction needs no threadgroup memory"}]),
        '''\
#include <metal_stdlib>
using namespace metal;

// One SIMD group (32 lanes) per 32 elements; kept values are packed in order.
kernel void ballot_compact(device const float *x       [[buffer(0)]],
                           device const uint *flags    [[buffer(1)]],
                           device float *out           [[buffer(2)]],
                           device atomic_uint *cursor  [[buffer(3)]],
                           constant uint &n            [[buffer(4)]],
                           uint gid  [[thread_position_in_grid]],
                           uint lane [[thread_index_in_simdgroup]]) {
    if (gid >= n) return;                                  // bounds guard
    uint keep = (flags[gid] != 0u) ? 1u : 0u;
    uint rank = simd_prefix_exclusive_sum(keep);           // kept lanes before this one
    uint base = 0u;
    if (lane == 31u)                                       // one reservation per group
        base = atomic_fetch_add_explicit(cursor, simd_sum(keep), memory_order_relaxed);
    base = simd_broadcast(base, 31u);                      // every lane learns the base
    if (keep == 1u) out[base + rank] = x[gid];
}
''',
        [_vec({"x": [3.0, 1.0, 4.0, 1.0, 5.0, 9.0], "flags": [1, 0, 1, 1, 0, 1]}, [3.0, 4.0, 1.0, 9.0]),
         _vec({"x": [2.0, 7.0], "flags": [0, 0]}, [])], twins))
    S.append(_spec(6, DOMAIN_METAL_MLX, "metal", "reduction", "simdgroup_row_argmax",
        "MSL kernel, one 32-lane SIMD group per row of x [n_rows, dim]. out[row] = index of the "
        "row maximum, lowest index on ties. Lanes stride over the row tracking a private "
        "(best, index); the winner is found with a simd_shuffle_xor tournament (lower index wins "
        "ties) - lane 0 writes the result. No atomics, no threadgroup barrier.",
        [_io("x", (3, 5))], {}, "n_rows=8192, dim=8192",
        {"backend": "metal", "simd_width": APPLE_SIMD_WIDTH, "threads_per_threadgroup": 32},
        _msl_rules(["x", "out", "n_rows", "dim"], extra=[
            {"kind": "require", "pattern": r"\bsimd_shuffle_xor\b|\bsimd_shuffle\b|\bsimd_max\b",
             "why": "the cross-lane tournament must use SIMD-group shuffles"},
            {"kind": "forbid", "pattern": r"\bthreadgroup_barrier\b|\batomic_", "why": "no threadgroup barrier or atomics"}]),
        '''\
#include <metal_stdlib>
using namespace metal;

kernel void row_argmax(device const float *x [[buffer(0)]],
                       device uint *out         [[buffer(1)]],
                       constant uint &n_rows    [[buffer(2)]],
                       constant uint &dim       [[buffer(3)]],
                       uint gid  [[thread_position_in_grid]],
                       uint lane [[thread_index_in_simdgroup]]) {
    uint row = gid / 32u;
    if (row >= n_rows) return;                       // bounds guard
    device const float *r = x + size_t(row) * dim;
    float best = -INFINITY;
    uint idx = 0u;
    for (uint j = lane; j < dim; j += 32u) {
        float val = r[j];
        if (val > best || (val == best && j < idx)) { best = val; idx = j; }
    }
    for (uint off = 16u; off > 0u; off >>= 1u) {      // tournament; ties keep the lower index
        float ov = simd_shuffle_xor(best, off);
        uint  oi = simd_shuffle_xor(idx,  off);
        if (ov > best || (ov == best && oi < idx)) { best = ov; idx = oi; }
    }
    if (lane == 0u) out[row] = idx;
}
''',
        [_vec({"x": [[1.0, 3.0, 3.0, 0.0], [2.0, 2.0, 2.0, 2.0]]}, [1, 0])], twins))
    S.append(_spec(7, DOMAIN_METAL_MLX, "metal", "layout", "tiled_transpose",
        "MSL kernel: transpose x [rows, cols] through a 32x32 threadgroup tile. Read the tile "
        "coalesced (consecutive lanes read consecutive columns), threadgroup_barrier, then write "
        "the transposed tile coalesced along the other axis. Dispatch 32x32 threads per "
        "threadgroup (1024, the Metal maximum) over ceil(rows/32) x ceil(cols/32) groups.",
        [_io("x", (5, 3))], {}, "rows=cols=4096",
        {"backend": "metal", "threads_per_threadgroup": 1024, "threadgroup_memory_bytes": 4096},
        _msl_rules(["in", "out", "dims", "rows", "cols"], extra=[
            {"kind": "require", "pattern": r"\bthreadgroup\s+float\b", "why": "the tile lives in threadgroup memory"},
            {"kind": "require", "pattern": r"\bthreadgroup_barrier\b", "why": "writes must be visible before the transposed read"},
            {"kind": "limit_product", "pattern": r"threadgroup\s+\w+\s+\w+\s*\[\s*(\d+)\s*\]\s*\[\s*(\d+)\s*\]",
             "per_item_bytes": 4, "max": METAL_MAX_THREADGROUP_MEMORY_BYTES, "name": "threadgroup tile",
             "why": "threadgroup memory is limited to 32 KB on Apple Silicon"}]),
        '''\
#include <metal_stdlib>
using namespace metal;

kernel void tiled_transpose(device const float *in  [[buffer(0)]],
                            device float *out        [[buffer(1)]],
                            constant uint2 &dims     [[buffer(2)]],     // (rows, cols)
                            uint2 gid [[thread_position_in_grid]],
                            uint2 lid [[thread_position_in_threadgroup]]) {
    threadgroup float tile[32][32];                   // 4 KB, inside the 32 KB threadgroup limit
    const uint2 base = gid - lid;                     // threadgroup origin
    const uint rows = dims.x, cols = dims.y;
    uint r = base.x + lid.y, c = base.y + lid.x;
    if (r >= rows || c >= cols) return;               // bounds guard
    tile[lid.y][lid.x] = in[size_t(r) * cols + c];    // coalesced read along columns
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint rr = base.y + lid.y, cc = base.x + lid.x;    // transposed block
    if (rr < cols && cc < rows) {
        out[size_t(rr) * rows + cc] = tile[lid.x][lid.y];
    }
}
''',
        [_vec({"x": [[1.0, 2.0], [3.0, 4.0]]}, [[1.0, 3.0], [2.0, 4.0]])], twins))
    # ---------------- vulkan_borealis_honeykrisp: GLSL compute ----------------
    S.append(_spec(8, DOMAIN_VULKAN, "vulkan", "scan", "shared_inclusive_scan",
        "GLSL 450 compute shader, one workgroup of 1024 invocations: inclusive prefix sum of "
        "x[n] into y[n] through shared memory (Hillis-Steele, 10 steps). Out-of-range lanes "
        "contribute 0 and the only early exit is after the last barrier() - a return before a "
        "barrier() is invalid because barrier() must stay in uniform control flow.",
        [_io("x", (9,))], {}, "n=1024 (one workgroup)", {"backend": "vulkan", "local_size_x": 1024, "shared_bytes": 4096},
        _vk_rules(["x", "y", "n"], extra=[
            {"kind": "require", "pattern": r"gl_LocalInvocationIndex", "why": "lane index inside the workgroup"}]),
        '''\
#version 450
layout(local_size_x = 1024) in;                       // one workgroup scans 1024 elements
layout(set = 0, binding = 0) readonly  buffer InBuf  { float x[]; };
layout(set = 0, binding = 1) writeonly buffer OutBuf { float y[]; };
layout(set = 0, binding = 2) uniform Params { uint n; };

shared float tile[1024];

void main() {
    uint i = gl_LocalInvocationIndex.x;
    float v = (i < n) ? x[i] : 0.0f;                  // pad, never early-return before a barrier
    tile[i] = v;
    barrier();                                        // uniform: every invocation reaches it
    for (uint off = 1u; off < 1024u; off <<= 1u) {    // Hillis-Steele, log2(1024) = 10 steps
        float add = (i >= off) ? tile[i - off] : 0.0f;
        barrier();
        tile[i] += add;
        barrier();
    }
    if (i < n) y[i] = tile[i];
}
''',
        [_vec({"x": [1.0, 2.0, 3.0]}, [1.0, 3.0, 6.0])], twins))
    S.append(_spec(9, DOMAIN_VULKAN, "vulkan", "subgroup", "subgroup_shuffle_reverse",
        "GLSL 450 compute shader, local_size_x = 32 (one Apple AGX subgroup per workgroup): "
        "reverse each aligned 32-element group of x, out[i] = x[block ^ 31] for lane i, using "
        "only subgroup shuffle operations (subgroupShuffleXor / subgroupShuffle) - no shared "
        "memory, no barrier(). Reversing 5 lane bits is swapping bit pairs, so two XOR-shuffles "
        "with masks 17 and 10 suffice.",
        [_io("x", (32,))], {"subgroup": 32}, "n=2^20 (32768 subgroups)",
        {"backend": "vulkan", "local_size_x": 32, "subgroup_size": 32},
        _vk_rules(["x", "y"], barrier=False, extra=[
            {"kind": "require", "pattern": r"\bsubgroupShuffle(Xor|Up|Down)?\s*\(", "why": "reverse with subgroup shuffles only"},
            {"kind": "forbid", "pattern": r"\bshared\b", "why": "a subgroup reversal needs no shared memory"},
            {"kind": "limit", "pattern": r"local_size_x\s*=\s*(\d+)", "min": 32, "max": 32,
             "name": "local_size_x", "why": "one 32-lane subgroup per workgroup"}]),
        '''\
#version 450
layout(local_size_x = 32) in;                        // one Apple AGX subgroup per workgroup
layout(set = 0, binding = 0) readonly  buffer InBuf  { float x[]; };
layout(set = 0, binding = 1) writeonly buffer OutBuf { float y[]; };

void main() {
    uint g = gl_GlobalInvocationID.x;
    float v = x[g];
    v = subgroupShuffleXor(v, 17u);                  // swap lane bits 0 and 4
    v = subgroupShuffleXor(v, 10u);                  // swap lane bits 1 and 3  -> lane i holds x[i ^ 31]
    y[g] = v;
}
''',
        [_vec({"x": [1.0, 2.0, 3.0, 4.0]}, [4.0, 3.0, 2.0, 1.0], subgroup=4)], twins))
    S.append(_spec(10, DOMAIN_VULKAN, "vulkan", "elementwise", "elementwise_affine_clamp",
        "GLSL 450 compute shader: y[i] = clamp(a * x[i] + b, lo, hi) over n elements with a "
        "grid-stride loop. a, b, lo, hi are Vulkan specialization constants (layout(constant_id "
        "= k) const float), so the driver folds them in at pipeline creation - no uniform buffer.",
        [_io("x", (7,))], {"a": 1.5, "b": -0.25, "lo": -1.0, "hi": 1.0}, "n=2^24",
        {"backend": "vulkan", "local_size_x": 64, "specialization_constants": True},
        _vk_rules(["x", "y"], barrier=False, extra=[
            {"kind": "require", "pattern": r"constant_id\s*=\s*\d+", "why": "a, b, lo, hi must be specialization constants"},
            {"kind": "require", "pattern": r"gl_NumWorkGroups|gl_WorkGroupSize", "why": "grid-stride loop needs the launch geometry"},
            {"kind": "require", "pattern": r"\bclamp\s*\(", "why": "clamp to [lo, hi]"}]),
        '''\
#version 450
layout(local_size_x = 64) in;
layout(set = 0, binding = 0) readonly  buffer InBuf  { float x[]; };
layout(set = 0, binding = 1) writeonly buffer OutBuf { float y[]; };
layout(constant_id = 0) const float SCALE = 1.0;
layout(constant_id = 1) const float SHIFT = 0.0;
layout(constant_id = 2) const float LO = -1.0;
layout(constant_id = 3) const float HI = 1.0;

void main() {
    uint n = x.length();
    for (uint i = gl_GlobalInvocationID.x; i < n; i += gl_WorkGroupSize.x * gl_NumWorkGroups.x) {
        y[i] = clamp(SCALE * x[i] + SHIFT, LO, HI);
    }
}
''',
        [_vec({"x": [0.0, 1.0, 2.0]}, [-1.0, 1.0, 1.0], a=2.0, b=-1.0, lo=-1.0, hi=1.0)], twins))
    S.append(_spec(11, DOMAIN_VULKAN, "vulkan", "histogram", "uint32_radix_histogram",
        "GLSL 450 radix-sort histogram pass, local_size_x = 256: keys [n] are uint32; for the "
        "radix byte selected by the specialization constant SHIFT (0, 8, 16 or 24), count keys "
        "per digit (key >> SHIFT) & 0xFF. One workgroup per tile: shared uint bins[256] zeroed "
        "by the workgroup, atomicAdd per key, barrier before and after, then the first 256 lanes "
        "write the workgroup's counts to counts[workgroup * 256 + digit].",
        [_io("keys", (8,), "int", high=1024)], {"shift": 0}, "n=1<<22, 256 workgroups",
        {"backend": "vulkan", "local_size_x": 256, "shared_bytes": 1024},
        _vk_rules(["keys", "counts"], extra=[
            {"kind": "limit", "pattern": r"local_size_x\s*=\s*(\d+)", "min": 256, "max": 256,
             "name": "local_size_x", "why": "256 lanes map one-to-one onto the 256 radix bins"},
            {"kind": "require", "pattern": r"\batomicAdd\b", "why": "bins are incremented with shared-memory atomics"},
            {"kind": "require", "pattern": r"&\s*0xFFu?", "why": "extract the current radix digit"},
            {"kind": "require", "pattern": r"constant_id\s*=\s*\d+", "why": "the radix byte is a specialization constant"}]),
        '''\
#version 450
layout(local_size_x = 256) in;                       // 256 lanes <-> 256 radix bins
layout(constant_id = 0) const uint SHIFT = 0u;       // radix byte: 0, 8, 16 or 24

layout(set = 0, binding = 0) readonly  buffer Kbuf { uint keys[]; };     // [n]
layout(set = 0, binding = 1) writeonly buffer Cbuf { uint counts[]; };   // [workgroups * 256]
layout(set = 0, binding = 2) uniform P { uint n; };

shared uint bins[256];                               // 1 KB per workgroup

void main() {
    uint tid = gl_GlobalInvocationID.x;
    for (uint b = gl_LocalInvocationIndex.x; b < 256u; b += gl_WorkGroupSize.x) bins[b] = 0u;
    barrier();                                        // bins initialised for the whole workgroup
    if (tid < n) {
        uint digit = (keys[tid] >> SHIFT) & 0xFFu;
        atomicAdd(bins[digit], 1u);
    }
    barrier();                                        // all increments visible before the write-out
    if (gl_LocalInvocationIndex.x < 256u)
        counts[gl_WorkGroupID.x * 256u + gl_LocalInvocationIndex.x] = bins[gl_LocalInvocationIndex.x];
}
''',
        [_vec({"keys": [65536, 65537, 131072, 0, 65536, 0, 196608, 65537]}, _hist([6, 2]), shift=0),
         _vec({"keys": [65536, 65537, 131072, 0, 65536, 0, 196608, 65537]}, _hist([2, 4, 1, 1]), shift=16)],
        twins))
    S.append(_spec(12, DOMAIN_VULKAN, "vulkan", "reduction", "segmented_argmax",
        "GLSL 450 compute shader, local_size_x = 128, one workgroup per segment: x[n] values, "
        "seg[n] non-decreasing segment ids, best[s] = index of the maximum value in segment s "
        "(lowest index on ties; -1 for an empty segment). Each invocation tracks its private "
        "(best, index) over the tokens it owns, then a shared-memory tree reduction with "
        "barrier() picks the winner and invocation 0 writes it.",
        [_io("x", (8,)), _io("seg", (8,), "segments", high=3)], {"n_seg": 3}, "n=65536, n_seg=256",
        {"backend": "vulkan", "local_size_x": 128, "shared_bytes": 1024},
        _vk_rules(["x", "seg", "best", "n_seg"], extra=[
            {"kind": "limit_product", "pattern": r"shared\s+float\s+\w+\s*\[\s*(\d+)\s*\]",
             "per_item_bytes": 4, "max": VULKAN_MIN_SHARED_MEMORY_BYTES, "name": "shared array",
             "why": "stay inside the 16 KB shared-memory minimum every Vulkan device guarantees"}]),
        '''\
#version 450
layout(local_size_x = 128) in;                       // one workgroup per segment
layout(set = 0, binding = 0) readonly  buffer Xbuf { float x[]; };
layout(set = 0, binding = 1) readonly  buffer Sbuf { int seg[]; };
layout(set = 0, binding = 2) writeonly buffer Obuf { int best[]; };
layout(set = 0, binding = 3) uniform P { uint n; uint n_seg; };

shared float s_val[128];
shared int   s_idx[128];

void main() {
    uint s = gl_WorkGroupID.x;
    uint t = gl_LocalInvocationIndex.x;
    float bv = -1.0f / 0.0f;                         // -inf
    int   bi = -1;
    for (uint i = t; i < n; i += 128u) {             // every invocation scans its own tokens
        if (seg[i] != int(s)) continue;
        if (x[i] > bv) { bv = x[i]; bi = int(i); }   // strict > keeps the lowest index on ties
    }
    s_val[t] = bv;
    s_idx[t] = bi;
    barrier();
    for (uint stride = 64u; stride > 0u; stride >>= 1u) {
        if (t < stride) {
            float ov = s_val[t + stride];
            int   oi = s_idx[t + stride];
            if (ov > s_val[t] || (ov == s_val[t] && (s_idx[t] < 0 || oi < s_idx[t]))) {
                s_val[t] = ov;
                s_idx[t] = oi;
            }
        }
        barrier();
    }
    if (t == 0u && s < n_seg) best[s] = s_idx[0];
}
''',
        [_vec({"x": [1.0, 5.0, 2.0, 5.0], "seg": [0, 0, 1, 1]}, [1, 3], n_seg=2)], twins))
    S.append(_spec(13, DOMAIN_VULKAN, "vulkan", "sort", "bitonic_sort_32_local",
        "GLSL 450 compute shader, local_size_x = 32: sort each aligned 32-element block of x "
        "ascending with a bitonic network in shared memory (k = 2..32, j = k/2..1, one "
        "barrier() between every read and the next write; the lower lane of each pair writes "
        "both entries).",
        [_io("x", (32,))], {"block": 32}, "n=2^20 (32768 blocks)",
        {"backend": "vulkan", "local_size_x": 32, "shared_bytes": 128},
        _vk_rules(["x", "y"], extra=[
            {"kind": "limit", "pattern": r"local_size_x\s*=\s*(\d+)", "min": 32, "max": 32,
             "name": "local_size_x", "why": "one 32-lane block per workgroup"}]),
        '''\
#version 450
layout(local_size_x = 32) in;                        // one 32-element block per workgroup
layout(set = 0, binding = 0) readonly  buffer InBuf  { float x[]; };
layout(set = 0, binding = 1) writeonly buffer OutBuf { float y[]; };

shared float s[32];

void main() {
    uint i = gl_LocalInvocationIndex.x;
    uint g = gl_GlobalInvocationID.x;
    s[i] = x[g];
    barrier();
    for (uint k = 2u; k <= 32u; k <<= 1u) {
        for (uint j = k >> 1u; j > 0u; j >>= 1u) {
            uint partner = i ^ j;
            float mine = s[i];
            float theirs = s[partner];
            barrier();
            if (partner > i) {                       // the lower lane writes both entries
                bool ascending = ((i & k) == 0u);
                float lo = min(mine, theirs);
                float hi = max(mine, theirs);
                s[i] = ascending ? lo : hi;
                s[partner] = ascending ? hi : lo;
            }
            barrier();
        }
    }
    y[g] = s[i];
}
''',
        [_vec({"x": [4.0, 3.0, 2.0, 1.0]}, [1.0, 2.0, 3.0, 4.0], block=4)], twins))
    S.append(_spec(14, DOMAIN_VULKAN, "vulkan", "attention", "causal_mask_score_softcap",
        "GLSL 450 compute shader, local_size_x = 128, one workgroup per query row i: "
        "s[i, j] = softcap * tanh(dot(q[i], k[j]) / sqrt(D)) for j <= i and 0 for j > i (causal "
        "mask). q, k: [T, D] row-major; s: [T, T]. Invocations split the j range with a "
        "workgroup-stride loop and also write the masked zeros, so the output buffer never "
        "needs a separate clear.",
        [_io("q", (4, 3)), _io("k", (4, 3))], {"softcap": 30.0}, "T=4096, D=128",
        {"backend": "vulkan", "local_size_x": 128},
        _vk_rules(["q", "k", "s", "T", "D", "softcap"], barrier=False, extra=[
            {"kind": "require", "pattern": r"gl_WorkGroupID", "why": "one workgroup per query row"},
            {"kind": "require", "pattern": r"\btanh\s*\(|inversesqrt", "why": "soft-cap and 1/sqrt(D) scaling"}]),
        '''\
#version 450
layout(local_size_x = 128) in;                       // one workgroup per query row
layout(set = 0, binding = 0) readonly  buffer Qbuf { float q[]; };   // [T, D]
layout(set = 0, binding = 1) readonly  buffer Kbuf { float k[]; };   // [T, D]
layout(set = 0, binding = 2) writeonly buffer Obuf { float s[]; };   // [T, T]
layout(set = 0, binding = 3) uniform P { uint T; uint D; float softcap; };

void main() {
    uint i = gl_WorkGroupID.x;
    float scale = inversesqrt(float(D));
    for (uint j = gl_LocalInvocationIndex.x; j < T; j += 128u) {
        float acc = 0.0f;
        bool valid = (j <= i);
        for (uint d = 0u; d < D; ++d) acc += q[i * D + d] * k[j * D + d];
        s[i * T + j] = valid ? softcap * tanh(acc * scale) : 0.0f;   // causal mask + soft cap
    }
}
''',
        [_vec({"q": [[1.0, 0.0]], "k": [[1.0, 0.0]]}, [[0.6088593650139138]], softcap=1.0)], twins))
    # ---------------- ane_mil_coreml ----------------
    S.append(_spec(15, DOMAIN_ANE, "ane_mil", "linear", "ane_mil_fp16_linear_bias",
        "Core ML builder for an ANE-placable linear layer y = x @ W^T + b: convert an "
        "nn.Linear to an mlprogram with FLOAT16 compute precision, a static input shape "
        "(1, in_features), constant weights (model.eval(), no_grad), minimum_deployment_target "
        "iOS17 and compute_units = CPU_AND_NE so the GPU is excluded.",
        [_io("x", (1, 4)), _io("W", (3, 4)), _io("b", (3,))], {}, "in=4096, out=4096, batch=1",
        {"backend": "ane_mil", "compute_precision": "FLOAT16", "compute_units": "CPU_AND_NE",
         "static_shapes": True, "const_weights": True},
        _ane_rules(["W", "b"], extra=[
            {"kind": "require", "pattern": r"\bct\.convert\b|\bMLProgram\b|\bmatmul\b|\blinear\b", "why": "build a linear/matmul op in MIL"},
            {"kind": "require", "pattern": r"minimum_deployment_target", "why": "pin the deployment target so MIL lowering is deterministic"},
            _STATIC_NO_FLEX,
            {"kind": "require", "pattern": r"\beval\s*\(\s*\)|no_grad", "why": "weights must be constant (eval / no_grad) for ANE placement"}]),
        '''\
import numpy as np
import torch
import coremltools as ct


def build(W, b, in_features=8, out_features=4):
    """y = x @ W^T + b as an ANE-ready mlprogram."""
    linear = torch.nn.Linear(in_features, out_features).eval()
    with torch.no_grad():
        linear.weight.copy_(torch.tensor(W, dtype=torch.float32))
        linear.bias.copy_(torch.tensor(b, dtype=torch.float32))
    model = ct.convert(
        linear,
        inputs=[ct.TensorType(name="x", shape=(1, in_features), dtype=np.float16)],
        convert_to="mlprogram",
        compute_precision=ct.precision.FLOAT16,        # ANE compute is fp16
        minimum_deployment_target=ct.target.iOS17,
    )
    model.compute_units = ct.ComputeUnit.CPU_AND_NE    # exclude the GPU: ANE placement or nothing
    return model
''',
        [_vec({"x": [[1.0, 0.0]], "W": [[1.0, 2.0], [3.0, 4.0]], "b": [0.5, -0.5]}, [[1.5, 2.5]])], twins))
    S.append(_spec(16, DOMAIN_ANE, "ane_mil", "conv", "ane_mil_depthwise_conv_static",
        "Core ML builder for an ANE-placable depthwise 3x3 conv (groups = channels, stride 1, "
        "pad 1, fp16 mlprogram, static input shape (1, C, H, W), constant weights): y = "
        "depthwise_conv(x) + bias.",
        [_io("x", (2, 3, 3)), _io("weight", (2, 1, 3, 3)), _io("b", (2,))], {}, "C=256, H=W=56",
        {"backend": "ane_mil", "compute_precision": "FLOAT16", "compute_units": "CPU_AND_NE", "static_shapes": True},
        _ane_rules(["weight", "b"], extra=[
            {"kind": "require", "pattern": r"Conv2d|\bconv\b|depthwise", "why": "a depthwise conv op in MIL"},
            {"kind": "require", "pattern": r"groups\s*=", "why": "depthwise means groups = channels"},
            {"kind": "require", "pattern": r"minimum_deployment_target", "why": "pin the deployment target"},
            _STATIC_NO_FLEX,
            {"kind": "require", "pattern": r"\beval\s*\(\s*\)|no_grad", "why": "weights must be constant (eval / no_grad) for ANE placement"}]),
        '''\
import numpy as np
import torch
import coremltools as ct


class DepthwiseConv(torch.nn.Module):
    def __init__(self, weight, b):
        super().__init__()
        c = len(weight)
        self.conv = torch.nn.Conv2d(c, c, kernel_size=3, padding=1, groups=c, bias=False)
        self.register_buffer("bias", torch.tensor(b, dtype=torch.float32).view(1, c, 1, 1))
        with torch.no_grad():
            self.conv.weight.copy_(torch.tensor(weight, dtype=torch.float32))

    def forward(self, x):
        return self.conv(x) + self.bias


def build(weight, b, H=8, W=8):
    """Depthwise 3x3 conv (groups = C) + bias as an ANE-ready mlprogram."""
    model = ct.convert(
        DepthwiseConv(weight, b).eval(),
        inputs=[ct.TensorType(name="x", shape=(1, len(weight), H, W), dtype=np.float16)],
        convert_to="mlprogram",
        compute_precision=ct.precision.FLOAT16,        # ANE compute is fp16
        minimum_deployment_target=ct.target.iOS17,
    )
    model.compute_units = ct.ComputeUnit.CPU_AND_NE    # exclude the GPU
    return model
''',
        [_vec({"x": [[[1.0, 2.0], [3.0, 4.0]]],
               "weight": [[[[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]]]], "b": [0.0]},
              [[[1.0, 2.0], [3.0, 4.0]]])], twins))
    S.append(_spec(17, DOMAIN_ANE, "ane_mil", "conv", "ane_mil_causal_conv1d_static",
        "Core ML builder for an ANE-placable causal conv1d short convolution (Mamba / RWKV "
        "style): x is a static [1, C, T] fp16 input, weight [C, 1, K]; left-pad K-1 so "
        "out[c, t] = sum_j weight[c, 0, j] * x[c, t - K + 1 + j] and step t never sees a "
        "later step. Constant weights, eval mode, mlprogram, FLOAT16, iOS17 target, "
        "CPU_AND_NE compute units.",
        [_io("x", (2, 5)), _io("weight", (2, 1, 3))], {}, "C=4096, T=2048, K=4",
        {"backend": "ane_mil", "compute_precision": "FLOAT16", "compute_units": "CPU_AND_NE", "static_shapes": True},
        _ane_rules(["weight"], extra=[
            {"kind": "require", "pattern": r"\bpad\s*\(|constant_pad_nd|ConstantPad1d", "why": "left-pad K-1 so the window never sees a later step"},
            {"kind": "require", "pattern": r"\bconv1d\b|Conv1d", "why": "a causal short convolution is a 1-D convolution"},
            {"kind": "require", "pattern": r"minimum_deployment_target", "why": "pin the deployment target"},
            _STATIC_NO_FLEX,
            {"kind": "require", "pattern": r"\beval\s*\(\s*\)|no_grad", "why": "weights must be constant (eval / no_grad) for ANE placement"}]),
        '''\
import numpy as np
import torch
import coremltools as ct


class CausalConv1d(torch.nn.Module):
    def __init__(self, weight):
        super().__init__()
        c, _, k = len(weight), len(weight[0]), len(weight[0][0])
        self.conv = torch.nn.Conv1d(c, c, kernel_size=k, groups=c, bias=False)
        with torch.no_grad():
            self.conv.weight.copy_(torch.tensor(weight, dtype=torch.float32))

    def forward(self, x):
        k = self.conv.kernel_size[0]
        return self.conv(torch.nn.functional.pad(x, (k - 1, 0)))   # left-pad K-1: causal


def build(weight, T=16):
    """Causal depthwise conv1d with constant weights as an ANE-ready mlprogram."""
    model = ct.convert(
        CausalConv1d(weight).eval(),
        inputs=[ct.TensorType(name="x", shape=(1, len(weight), T), dtype=np.float16)],
        convert_to="mlprogram",
        compute_precision=ct.precision.FLOAT16,        # ANE compute is fp16
        minimum_deployment_target=ct.target.iOS17,
    )
    model.compute_units = ct.ComputeUnit.CPU_AND_NE    # exclude the GPU
    return model
''',
        [_vec({"x": [[1.0, 2.0, 3.0, 4.0, 5.0], [0.5, -0.5, 0.5, -0.5, 0.5]],
               "weight": [[[1.0, -1.0, 0.5]], [[0.0, 1.0, 0.0]]]},
              [[0.5, 0.0, 0.5, 1.0, 1.5], [0.0, 0.5, -0.5, 0.5, -0.5]])], twins))
    S.append(_spec(18, DOMAIN_ANE, "ane_mil", "embedding", "ane_mil_constexpr_embedding_lut",
        "Core ML builder for an ANE-placable table lookup y = lut[ids]: the table is a constant "
        "weight (torch.nn.Embedding.from_pretrained(freeze=True) in eval mode), ids is the only "
        "model input (int32, static shape (1, N)), fp16 mlprogram, CPU_AND_NE compute units. "
        "A dynamic table passed as a second input would fall off the Neural Engine.",
        [_io("ids", (1, 3), "int", high=5), _io("lut", (5, 2))], {}, "V=32000, D=4096, N=512",
        {"backend": "ane_mil", "compute_precision": "FLOAT16", "compute_units": "CPU_AND_NE",
         "static_shapes": True, "const_weights": True},
        _ane_rules(["lut", "ids"], extra=[
            {"kind": "require", "pattern": r"Embedding|\bembedding\b|\bgather\b|\blut\b", "why": "a gather/embedding op over the constant table"},
            {"kind": "require", "pattern": r"int32|Int32", "why": "ids arrive as int32"},
            {"kind": "forbid", "pattern": r"TensorType\([^)]*name\s*=\s*[\"']lut[\"']", "why": "the table must be a constant weight, never a model input"},
            {"kind": "require", "pattern": r"freeze\s*=\s*True|from_pretrained", "why": "constant weights for ANE placement"},
            _STATIC_NO_FLEX,
            {"kind": "require", "pattern": r"minimum_deployment_target", "why": "pin the deployment target"}]),
        '''\
import numpy as np
import torch
import coremltools as ct


def build(lut, N=8):
    """y = lut[ids]: the table is a constant weight, ids is the only input."""
    embedding = torch.nn.Embedding.from_pretrained(
        torch.tensor(lut, dtype=torch.float32), freeze=True).eval()
    model = ct.convert(
        embedding,
        inputs=[ct.TensorType(name="ids", shape=(1, N), dtype=np.int32)],
        convert_to="mlprogram",
        compute_precision=ct.precision.FLOAT16,        # ANE compute is fp16
        minimum_deployment_target=ct.target.iOS17,
    )
    model.compute_units = ct.ComputeUnit.CPU_AND_NE    # exclude the GPU
    return model
''',
        [_vec({"ids": [[1]], "lut": [[1.0, 2.0], [3.0, 4.0]]}, [[[3.0, 4.0]]])], twins))
    S.append(_spec(19, DOMAIN_ANE, "ane_mil", "flexible_shapes", "ane_mil_range_dim_batch_flexible",
        "Core ML builder for y = x * scale + shift with a bounded flexible batch: the batch "
        "dimension is ct.RangeDim(lower_bound=1, upper_bound=max_batch, default=1) inside the "
        "ct.TensorType shape, the feature dimension stays static, fp16 mlprogram, CPU_AND_NE. "
        "An unbounded dimension (upper_bound = -1) cannot be planned for the ANE.",
        [_io("x", (3, 4))], {"scale": 0.5, "shift": 0.25}, "D=4096, batch in [1, 8]",
        {"backend": "ane_mil", "compute_precision": "FLOAT16", "compute_units": "CPU_AND_NE",
         "flexible_shapes": "RangeDim", "max_batch": 8},
        _ane_rules(["x", "scale", "shift"], extra=[
            {"kind": "require", "pattern": r"RangeDim", "why": "a bounded RangeDim is the ANE-plannable flexible shape"},
            {"kind": "require", "pattern": r"lower_bound|upper_bound", "why": "the range must be bounded explicitly"},
            {"kind": "forbid", "pattern": r"upper_bound\s*=\s*-1", "why": "an unbounded dimension cannot be planned for the ANE"},
            {"kind": "forbid", "pattern": r"EnumeratedShapes", "why": "a range is specified, not an enumerated set"},
            {"kind": "require", "pattern": r"minimum_deployment_target", "why": "pin the deployment target"}]),
        '''\
import numpy as np
import torch
import coremltools as ct


class Affine(torch.nn.Module):
    def __init__(self, scale, shift):
        super().__init__()
        self.scale = float(scale)
        self.shift = float(shift)

    def forward(self, x):
        return x * self.scale + self.shift


def build(scale=0.5, shift=0.25, D=4096, max_batch=8):
    """y = x * scale + shift with batch in [1, max_batch] and a static feature dim."""
    batch = ct.RangeDim(lower_bound=1, upper_bound=max_batch, default=1)
    model = ct.convert(
        Affine(scale, shift).eval(),
        inputs=[ct.TensorType(name="x", shape=(batch, D), dtype=np.float16)],
        convert_to="mlprogram",
        compute_precision=ct.precision.FLOAT16,        # ANE compute is fp16
        minimum_deployment_target=ct.target.iOS17,
    )
    model.compute_units = ct.ComputeUnit.CPU_AND_NE    # exclude the GPU
    return model
''',
        [_vec({"x": [[0.0, 2.0]]}, [[0.25, 1.25]])], twins))
    S.append(_spec(20, DOMAIN_ANE, "ane_mil", "normalization", "ane_mil_chunked_static_prefill",
        "Core ML builder for static-tile prefill chunking: a variable-length sequence is split "
        "into tiles of exactly `chunk` rows, zero-padded to the tile, and each [chunk, dim] tile "
        "is normalized with torch.nn.LayerNorm. Zero rows come back as zeros (mu = var = 0), so "
        "no dynamic mask is needed. Static shapes, fp16 mlprogram, CPU_AND_NE compute units.",
        [_io("x", (4, 4))], {"n_valid": 3, "eps": 1e-5, "chunk": 2}, "chunk=256, dim=4096",
        {"backend": "ane_mil", "compute_precision": "FLOAT16", "compute_units": "CPU_AND_NE", "static_shapes": True},
        _ane_rules(["x", "chunk"], extra=[
            {"kind": "require", "pattern": r"LayerNorm|layer_norm", "why": "per-tile LayerNorm in MIL"},
            {"kind": "require", "pattern": r"chunk|tile", "why": "static-tile chunking is the point of the task"},
            {"kind": "require", "pattern": r"pad", "why": "zero-pad every tile to `chunk` rows"},
            _STATIC_NO_FLEX,
            {"kind": "require", "pattern": r"minimum_deployment_target", "why": "pin the deployment target"}]),
        '''\
import numpy as np
import torch
import coremltools as ct


def build(dim, chunk, eps=1e-5):
    """One static [chunk, dim] tile of LayerNorm; zero-padded rows come back as zeros."""
    model = ct.convert(
        torch.nn.LayerNorm(dim, eps=eps).eval(),
        inputs=[ct.TensorType(name="x", shape=(chunk, dim), dtype=np.float16)],
        convert_to="mlprogram",
        compute_precision=ct.precision.FLOAT16,        # ANE compute is fp16
        minimum_deployment_target=ct.target.iOS17,
    )
    model.compute_units = ct.ComputeUnit.CPU_AND_NE    # exclude the GPU
    return model
''',
        [_vec({"x": [[1.0, 2.0]]}, [[-1.0, 1.0]], n_valid=1, eps=0.0, chunk=1)], twins))
    return S


_TWINS: dict[str, str] = {
    "no_repeat_ngram_mask": '''\
BAN = -1e30


def forward(history, vocab, n):
    out = []
    for row in history:
        banned = set()
        prefix = row[len(row) - n + 1:]               # the last n-1 tokens
        for i in range(len(row) - n + 1):             # every n-gram seen so far
            gram = row[i:i + n]
            if gram[:-1] == prefix:
                banned.add(gram[-1])
        out.append([BAN if v in banned else 0.0 for v in range(vocab)])
    return out
''',
    "block_table_gather": '''\
def forward(pages, block_table, slots):
    ps = len(pages[0])
    out = []
    for b in range(len(slots)):
        rows = []
        for t in range(len(slots[0])):
            pos = slots[b][t]
            page = block_table[b][pos // ps]
            rows.append(list(pages[page][pos % ps]))
        out.append(rows)
    return out
''',
    "ragged_pack": '''\
def forward(cu_seqlens, token_ids):
    seq_ids, pos_ids = [], []
    for t in range(len(token_ids)):
        seq = sum(1 for c in cu_seqlens[1:] if c <= t)   # boundaries at or before t
        seq_ids.append(seq)
        pos_ids.append(t - cu_seqlens[seq])
    return seq_ids, pos_ids
''',
    "q8_affine_quantize": '''\
def forward(w):
    q, scale = [], []
    for row in w:
        m = max(abs(x) for x in row)
        s = m / 127.0 if m > 0 else 1.0
        scale.append(s)
        q.append([int(round(x / s)) for x in row])
    return q, scale
''',
    "simdgroup_ballot_compact": '''\
def forward(x, flags):
    return [v for v, f in zip(x, flags) if f != 0]
''',
    "simdgroup_row_argmax": '''\
def forward(x):
    out = []
    for row in x:
        best = 0
        for j in range(1, len(row)):
            if row[j] > row[best]:
                best = j
        out.append(best)
    return out
''',
    "tiled_transpose": '''\
def forward(x):
    R, C = len(x), len(x[0])
    return [[x[r][c] for r in range(R)] for c in range(C)]
''',
    "shared_inclusive_scan": '''\
def forward(x):
    out, acc = [], 0.0
    for v in x:
        acc += v
        out.append(acc)
    return out
''',
    "subgroup_shuffle_reverse": '''\
def forward(x, subgroup):
    out = []
    for s in range(0, len(x), subgroup):
        out.extend(reversed(x[s:s + subgroup]))
    return out
''',
    "elementwise_affine_clamp": '''\
def forward(x, a, b, lo, hi):
    return [min(hi, max(lo, a * v + b)) for v in x]
''',
    "uint32_radix_histogram": '''\
def forward(keys, shift):
    bins = [0] * 256
    for k in keys:
        bins[(k >> shift) & 0xFF] += 1                    # SHIFT is the bit shift (0/8/16/24)
    return bins
''',
    "segmented_argmax": '''\
def forward(x, seg, n_seg):
    out = []
    for s in range(n_seg):
        best = -1
        for i in range(len(x)):
            if seg[i] == s and (best < 0 or x[i] > x[best]):
                best = i
        out.append(best)
    return out
''',
    "bitonic_sort_32_local": '''\
def forward(x, block):
    out = []
    for s in range(0, len(x), block):
        out.extend(sorted(x[s:s + block]))
    return out
''',
    "causal_mask_score_softcap": '''\
import math


def forward(q, k, softcap):
    T, D = len(q), len(q[0])
    scale = 1.0 / math.sqrt(D)
    out = []
    for i in range(T):
        row = []
        for j in range(T):
            if j > i:
                row.append(0.0)
            else:
                dot = sum(q[i][d] * k[j][d] for d in range(D))
                row.append(softcap * math.tanh(dot * scale))
        out.append(row)
    return out
''',
    "ane_mil_fp16_linear_bias": '''\
def forward(x, W, b):
    return [[sum(x[0][i] * W[o][i] for i in range(len(W[0]))) + b[o] for o in range(len(W))]]
''',
    "ane_mil_depthwise_conv_static": '''\
def forward(x, weight, b):
    C, H, Wd = len(x), len(x[0]), len(x[0][0])
    K = len(weight[0][0])
    pad = K // 2
    out = [[[0.0] * Wd for _ in range(H)] for _ in range(C)]
    for c in range(C):
        for h in range(H):
            for w in range(Wd):
                acc = 0.0
                for kh in range(K):
                    for kw in range(K):
                        ih, iw = h + kh - pad, w + kw - pad
                        if 0 <= ih < H and 0 <= iw < Wd:
                            acc += x[c][ih][iw] * weight[c][0][kh][kw]
                out[c][h][w] = acc + b[c]
    return out
''',
    "ane_mil_causal_conv1d_static": '''\
def forward(x, weight):
    c, t, k = len(x), len(x[0]), len(weight[0][0])
    out = []
    for ch in range(c):
        row = []
        for i in range(t):
            acc = 0.0
            for j in range(k):
                p = i - (k - 1) + j                          # left-pad K-1: window ends at i
                if p >= 0:
                    acc += x[ch][p] * weight[ch][0][j]
            row.append(acc)
        out.append(row)
    return out
''',
    "ane_mil_constexpr_embedding_lut": '''\
def forward(ids, lut):
    return [[list(lut[i]) for i in row] for row in ids]
''',
    "ane_mil_range_dim_batch_flexible": '''\
def forward(x, scale, shift):
    return [[v * scale + shift for v in row] for row in x]
''',
    "ane_mil_chunked_static_prefill": '''\
import math


def forward(x, n_valid, eps, chunk):
    out = []
    for s in range(0, len(x), chunk):
        for t in range(chunk):
            r = s + t
            if r >= n_valid:
                out.append([0.0] * len(x[0]))
                continue
            row = x[r]
            mu = sum(row) / len(row)
            var = sum((v - mu) ** 2 for v in row) / len(row)
            denom = math.sqrt(var + eps)
            out.append([(v - mu) / denom for v in row])
    return out
''',
}


def _canonical_table() -> list[AppleTask]:
    tasks = _build_specs(_TWINS)
    assert [t.task_id for t in tasks] == [f"{TASK_ID_PREFIX}{i:03d}" for i in range(1, N_TASKS + 1)]
    return tasks


def apple_manifest_sha256(tasks: Sequence[AppleTask] | None = None) -> str:
    """Deterministic SHA-256 over the task table and the knowledge key."""
    rows = [t.to_manifest_row() for t in (tasks if tasks is not None else _canonical_table())]
    key = [[k["id"], k["domain"], k["question"], k["options"], k["answer"]] for k in APPLE_KNOWLEDGE]
    blob = json.dumps({"tasks": rows, "knowledge": key}, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


# Pinned manifest SHA-256 for OptBench-Apple/1.0 (tasks + knowledge key).
# Hardcoded so any silent edit to a spec, reference, vector or answer raises at load.
APPLE_MANIFEST_SHA256 = "179a70a1ffca192ec0cf749929b55042a1b634c32ae819982d11671b424dd253"


def load_tasks_apple(*, expected_sha256: str = APPLE_MANIFEST_SHA256,
                     domains: Sequence[str] | None = None) -> list[AppleTask]:
    """Load the frozen 20-task OptBench-Apple held-out split."""
    tasks = _canonical_table()
    got = apple_manifest_sha256(tasks)
    if got != expected_sha256:
        raise RuntimeError(f"{APPLE_VERSION} manifest drift: {got[:16]} != pinned {expected_sha256[:16]}")
    if domains:
        unknown = set(domains) - set(DOMAINS)
        if unknown:
            raise ValueError(f"unknown OptBench-Apple domains: {sorted(unknown)}")
        tasks = [t for t in tasks if t.domain in domains]
    return tasks


# Kernel concepts the public OptBench-Apple benchmark (scripts/optbench_apple.py,
# #15987: 93 published tasks over 31 ``apple_*`` families) already covers. A
# held-out task that restates one of them is not unseen, so no held-out op may
# contain one of these stems, and no held-out op or family may equal a public
# family with its ``apple_`` prefix removed.
PUBLIC_FAMILY_STEMS: tuple[str, ...] = (
    "router_topk", "decay_scan", "swiglu", "gemv", "gemm", "rmsnorm", "layernorm",
    "rope", "qk_norm", "kv_int8", "kv_fp8", "cross_entropy", "gdn", "ssd", "wkv", "mla",
    "mxfp4", "nvfp4", "fp8", "int4", "pgle", "spec_tree", "sliding_sink", "flash_causal",
    "permute", "scatter", "combine", "chunk_scan",
)


def public_family_names() -> list[str] | None:
    """Families of the public benchmark if that module is importable (else None)."""
    try:
        import optbench_apple as public  # noqa: PLC0415 - optional sibling module
    except ImportError:
        return None
    return sorted({t.family for t in public.load_tasks_apple()})


def validate_apple_disjointness(tasks: Sequence[AppleTask] | None = None, *,
                                production_targets: Mapping[tuple[str, str], Mapping[str, Any]] | None = None,
                                public_families: Sequence[str] | None = None,
                                ) -> dict[str, Any]:
    """Held-out hygiene: no op collides with a production kernel the RSI-3 Apple
    harvests already train on, no op restates a public OptBench-Apple family, ids
    and ops are unique, all domains are covered.

    ``public_families`` are the public benchmark's family names (``apple_*``);
    pass ``public_family_names()`` or the test suite's own list."""
    tasks = list(tasks if tasks is not None else load_tasks_apple())
    targets = production_targets if production_targets is not None else _promote.PRODUCTION_TARGETS
    apple_ops = {fam for (fam, backend) in targets if backend in ("vulkan", "metal")}
    collisions = sorted(t.op for t in tasks if t.op in apple_ops or t.family in apple_ops)
    stripped = {str(f).removeprefix("apple_") for f in (public_families or ())}
    public_hits = sorted(t.op for t in tasks
                         if any(stem in t.op for stem in PUBLIC_FAMILY_STEMS)
                         or t.op in stripped or t.family in stripped)
    ids = [t.task_id for t in tasks]
    ops = [t.op for t in tasks]
    problems: list[str] = []
    if public_hits:
        problems.append(f"ops restating public OptBench-Apple families: {public_hits}")
    if collisions:
        problems.append(f"ops overlap the production Apple registry: {collisions}")
    if len(set(ids)) != len(ids):
        problems.append("duplicate task ids")
    if len(set(ops)) != len(ops):
        problems.append("duplicate ops")
    by_domain: dict[str, int] = {d: 0 for d in DOMAINS}
    for t in tasks:
        by_domain[t.domain] = by_domain.get(t.domain, 0) + 1
    if by_domain != DOMAIN_TASKS:
        problems.append(f"domain coverage {by_domain} != {DOMAIN_TASKS}")
    if len(tasks) != N_TASKS:
        problems.append(f"{len(tasks)} tasks != {N_TASKS}")
    if problems:
        raise ValueError("OptBench-Apple held-out split is not disjoint: " + "; ".join(problems))
    return {"ok": True, "tasks": len(tasks), "by_domain": by_domain,
            "production_apple_ops": sorted(apple_ops), "collisions": [],
            "public_families_checked": sorted(stripped), "public_stems": list(PUBLIC_FAMILY_STEMS)}


# ---------------------------------------------------------------------------
# Architecture knowledge suite (24 items, deterministic grading)
# ---------------------------------------------------------------------------

def _k(n: int, domain: str, question: str, options: Sequence[str], answer: str, why: str,
       source: str) -> dict[str, Any]:
    assert answer in "ABCD"[: len(options)]
    return {"id": f"{KNOWLEDGE_ID_PREFIX}{n:03d}", "domain": domain, "question": question,
            "options": list(options), "answer": answer, "why": why, "source": source}


APPLE_KNOWLEDGE: tuple[dict[str, Any], ...] = (
    # ---- metal_mlx ----
    _k(1, DOMAIN_METAL_MLX, "How wide is a SIMD group on Apple Silicon GPUs (Metal)?",
       ["4 lanes", "8 lanes", "16 lanes", "32 lanes"], "D",
       "Apple GPUs execute 32 threads per SIMD group; simd_* ops reduce or shuffle across those 32 lanes.",
       "Metal shading language: thread_execution_width is 32 on Apple GPUs"),
    _k(2, DOMAIN_METAL_MLX, "What is the maximum number of threads per threadgroup on Apple Silicon (Metal)?",
       ["256", "512", "1024", "2048"], "C",
       "The Metal feature set tables cap a threadgroup at 1024 threads; pick a multiple of 32.",
       "Metal feature set tables: maximum threads per threadgroup"),
    _k(3, DOMAIN_METAL_MLX, "What is the maximum threadgroup memory length on Apple Silicon GPUs?",
       ["8 KB", "16 KB", "32 KB", "128 KB"], "C",
       "Threadgroup (shared) memory is capped at 32 KB = 32768 bytes per threadgroup.",
       "Metal feature set tables: maximum threadgroup memory length"),
    _k(4, DOMAIN_METAL_MLX, "How many buffer bindings are available per stage (entries in the buffer argument table)?",
       ["8", "16", "31", "64"], "C",
       "Metal exposes 31 buffer entries per stage, which is why kernels pack small parameters into one struct.",
       "Metal feature set tables: maximum entries in the buffer argument table"),
    _k(5, DOMAIN_METAL_MLX, "Which MSL primitive sums a value across the 32 lanes of a SIMD group?",
       ["threadgroup_barrier", "simd_sum", "atomic_fetch_add_explicit", "device_memory_barrier"], "B",
       "simd_sum (and simd_reduce/simd_max) are the SIMD-group reduction builtins.",
       "Metal Shading Language Specification: SIMD-group functions"),
    _k(6, DOMAIN_METAL_MLX, "How does MLX evaluate array operations?",
       ["Eagerly, like numpy: every op runs when it is called",
        "Lazily: a graph is built and runs on mx.eval() or when a result is needed",
        "Ahead of time: the whole program is compiled before the first call",
        "Always synchronously on the CPU"], "B",
       "MLX is lazy; mx.eval() materializes arrays, which is also why timing must bracket an eval.",
       "MLX documentation: lazy evaluation / mx.eval"),
    _k(7, DOMAIN_METAL_MLX, "Which MLX API compiles a custom Metal kernel at runtime?",
       ["mx.compile_metal", "mx.fast.metal_kernel", "mx.kernel.jit", "mx.metal.build"], "B",
       "mx.fast.metal_kernel takes MSL source plus a grid/shape lambda and returns a callable.",
       "MLX documentation: mx.fast.metal_kernel"),
    _k(8, DOMAIN_METAL_MLX, "Which threadgroup size is the sound default for a 32-lane Apple GPU kernel?",
       ["33", "100", "256", "1000"], "C",
       "A multiple of 32 (here 256) keeps every SIMD group full; the others waste lanes or exceed the cap.",
       "Metal best-practice guide: threadgroup size and SIMD width"),
    # ---- vulkan_borealis_honeykrisp ----
    _k(9, DOMAIN_VULKAN, "What is Honeykrisp?",
       ["A Vulkan validation layer", "Mesa's Vulkan driver for Apple AGX GPUs",
        "Apple's proprietary Metal compiler", "A TensorFlow runtime for Apple Silicon"], "B",
       "Honeykrisp is the Mesa Vulkan driver for Apple AGX hardware; Borealis ICDs ride on that stack.",
       "Mesa: Honeykrisp Apple AGX Vulkan driver"),
    _k(10, DOMAIN_VULKAN, "What shared-memory size does the Vulkan specification guarantee as a minimum per workgroup (maxComputeSharedMemorySize)?",
       ["4096 bytes", "8192 bytes", "16384 bytes", "65536 bytes"], "C",
       "The spec minimum is 16 KB; a driver may report more, so kernels should query the device limit.",
       "Vulkan specification: required limits (maxComputeSharedMemorySize)"),
    _k(11, DOMAIN_VULKAN, "What is the specification-guaranteed minimum for maxComputeWorkGroupInvocations?",
       ["32", "64", "128", "1024"], "C",
       "Vulkan only guarantees 128 invocations per workgroup; Apple AGX reports more, but portable code checks the limit.",
       "Vulkan specification: required limits (maxComputeWorkGroupInvocations)"),
    _k(12, DOMAIN_VULKAN, "Where must barrier() appear in a GLSL compute shader?",
       ["Anywhere; the compiler reorders it",
        "In uniform control flow: every invocation in the workgroup executes it",
        "Only after a shared-memory write",
        "Only in the last statement of main()"], "B",
       "A barrier in non-uniform control flow (for example after an early return) is undefined behaviour.",
       "GLSL specification: barrier() and uniform control flow"),
    _k(13, DOMAIN_VULKAN, "How is the workgroup size declared in a Vulkan GLSL compute shader?",
       ["layout(local_size_x = N) in; at global scope",
        "vkCmdDispatch() is the only place",
        "a #pragma workgroup_size",
        "layout(binding = N) in;"], "A",
       "local_size_x/y/z in a layout qualifier fixes the workgroup size at compile time.",
       "GLSL 4.50 specification: compute shader layout qualifiers"),
    _k(14, DOMAIN_VULKAN, "What subgroup size does Apple AGX expose through Honeykrisp?",
       ["4", "8", "16", "32"], "D",
       "AGX subgroups are 32 lanes, matching the hardware SIMD width the Metal side also reports.",
       "Mesa Honeykrisp: subgroup size on AGX"),
    _k(15, DOMAIN_VULKAN, "Which command compiles a GLSL compute shader to SPIR-V for the rsi3 Vulkan harness?",
       ["glslc --target-env=vulkan1.3 shader.comp -o shader.spv",
        "metal -c shader.comp",
        "clang -x glsl shader.comp",
        "spirv-cross shader.comp"], "A",
       "rsi3_promote_wins compiles every Vulkan candidate with glslc --target-env=vulkan1.3.",
       "scripts/rsi3_promote_wins.py: default_vulkan_abba_verifier"),
    _k(16, DOMAIN_VULKAN, "What is required between one invocation's write to a shared variable and another invocation's read of it?",
       ["Nothing; shared memory is coherent immediately",
        "A barrier() so the write is visible to the whole workgroup",
        "A memory_qualifier on the variable",
        "An atomic exchange"], "B",
       "shared writes become visible to other invocations only across a barrier().",
       "GLSL specification: shared variables and barrier()"),
    # ---- ane_mil_coreml ----
    _k(17, DOMAIN_ANE, "Which compute precision must a Core ML program use to run its ops on the Neural Engine?",
       ["FLOAT32", "FLOAT16", "int8 only", "any precision; the ANE converts"], "B",
       "ANE compute is fp16; an fp32 program is planned onto the GPU or CPU instead.",
       "coremltools: compute_precision and ct.precision.FLOAT16"),
    _k(18, DOMAIN_ANE, "How do you keep a Core ML model off the GPU and on the CPU + Neural Engine?",
       ["compute_units=ct.ComputeUnit.CPU_AND_GPU",
        "compute_units=ct.ComputeUnit.CPU_AND_NE",
        "compute_units=ct.ComputeUnit.ONLY",
        "It is not configurable"], "B",
       "ct.ComputeUnit.CPU_AND_NE excludes the GPU; the default ALL would let ops land on the GPU.",
       "coremltools: ct.ComputeUnit"),
    _k(19, DOMAIN_ANE, "Which Core ML model format carries MIL (Model Intermediate Language) programs?",
       ["neuralnetwork", "mlprogram", "package", "protobuf-text"], "B",
       "The mlprogram format (iOS15+/macOS12+) stores the MIL graph; neuralnetwork is the pre-MIL format.",
       "coremltools: ML Programs"),
    _k(20, DOMAIN_ANE, "What typically happens when an ANE-placed op reads a weight that is a model input rather than a constant?",
       ["It still runs on the ANE, just slower",
        "It falls back to the GPU or CPU",
        "The compile fails with a syntax error",
        "The weight is silently quantized"], "B",
       "The ANE planner wants constant weights; dynamic weights push the op off the Neural Engine.",
       "coremltools: ANE placement requirements (constant weights)"),
    _k(21, DOMAIN_ANE, "How is a bounded flexible batch dimension declared for an ANE-friendly model?",
       ["ct.RangeDim(lower_bound=1, upper_bound=8, default=1) inside the input shape",
        "shape=(None, D)",
        "ct.TensorType(dynamic=True)",
        "It cannot be declared"], "A",
       "A bounded RangeDim keeps the spatial dims static and gives the planner a finite shape range.",
       "coremltools: flexible shapes (RangeDim)"),
    _k(22, DOMAIN_ANE, "Which minimum deployment target is required for the mlprogram format?",
       ["iOS13 / macOS10.15", "iOS15 / macOS12", "iOS17 / macOS14 only", "Any target"], "B",
       "ML Programs require iOS15/macOS12; newer targets add ops but the format starts there.",
       "coremltools: minimum_deployment_target for mlprogram"),
    _k(23, DOMAIN_ANE, "Which statement about tensor shapes on the Neural Engine is correct?",
       ["Fully symbolic, unbounded shapes run natively on the ANE",
        "The ANE needs fixed shapes at compile time; flexible shapes are bounded ranges",
        "The ANE only accepts 4-D tensors",
        "The ANE ignores the batch dimension"], "B",
       "The ANE compiler plans concrete shapes; bounded RangeDim shapes enumerate a finite set of plans.",
       "coremltools: flexible shapes and ANE planning"),
    _k(24, DOMAIN_ANE, "What compute units does a converted Core ML model use when none are specified?",
       ["CPU only", "GPU only", "ANE only", "CPU + GPU + ANE (ComputeUnit.ALL)"], "D",
       "The default is ALL, so an fp32 or dynamic-weight op can silently land on the GPU; the gate pins CPU_AND_NE.",
       "coremltools: compute_units default"),
)


def knowledge_ids() -> list[str]:
    return [k["id"] for k in APPLE_KNOWLEDGE]


def grade_knowledge(answers: Mapping[str, Any]) -> dict[str, Any]:
    """Deterministic grading of ``{item_id: "B"}`` (case-insensitive; missing = wrong)."""
    per_item = []
    by_domain: dict[str, dict[str, int]] = {d: {"n": 0, "passed": 0} for d in DOMAINS}
    for item in APPLE_KNOWLEDGE:
        raw = answers.get(item["id"])
        letter = str(raw).strip().upper()[:1] if raw is not None else ""
        ok = letter == item["answer"]
        per_item.append({"id": item["id"], "domain": item["domain"], "answer": letter or None,
                         "expected": item["answer"], "pass": ok})
        by_domain[item["domain"]]["n"] += 1
        by_domain[item["domain"]]["passed"] += int(ok)
    passed = sum(1 for r in per_item if r["pass"])
    return {"schema": SCHEMA_KNOWLEDGE, "n": len(APPLE_KNOWLEDGE), "passed": passed,
            "score": round(passed / len(APPLE_KNOWLEDGE), 4), "by_domain": by_domain,
            "items": per_item}


def knowledge_prompt() -> str:
    """One prompt for the whole suite; the reply is a JSON object id -> letter."""
    lines = ["OptBench-Apple architecture knowledge check. Answer every item with the letter of "
             "the single correct option.", "Reply with ONE ```json fenced object mapping every "
             "item id to a letter, e.g. {\"apl-knw-001\": \"A\"}.", ""]
    for item in APPLE_KNOWLEDGE:
        lines.append(f"{item['id']}. {item['question']}")
        for letter, option in zip("ABCD", item["options"]):
            lines.append(f"   {letter}. {option}")
        lines.append("")
    return "\n".join(lines)


def parse_knowledge_reply(body: str) -> dict[str, str]:
    """Extract ``{id: letter}`` from a model reply (last ```json block, else the whole body)."""
    blocks = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", body, re.S)
    for text in reversed(blocks + [body]):
        try:
            data = json.loads(text)
        except ValueError:
            continue
        if isinstance(data, dict):
            return {str(k): str(v) for k, v in data.items() if KNOWLEDGE_ID_RE.match(str(k))}
    return {}


# ---------------------------------------------------------------------------
# Prompts + reply parsing + the leg runner
# ---------------------------------------------------------------------------

_LANG_HINT = {
    "mlx": "Submit the kernel as MLX Python: `import mlx.core as mx` and `def forward(logits, k=2): ...`.",
    "metal": "Submit Metal Shading Language source (`#include <metal_stdlib>`, `kernel void ...`).",
    "vulkan": "Submit GLSL 450 compute-shader source (`#version 450`, `layout(local_size_x = N) in;`).",
    "ane_mil": "Submit a Python coremltools builder (`def build(...)` returning a converted MLModel).",
}


def task_prompt(task: AppleTask) -> str:
    io = {io_["name"]: {"shape": io_["shape"], "dtype": io_.get("dtype", "float")} for io_ in task.io}
    return "\n".join([
        f"OptBench-Apple held-out task {task.task_id} ({task.domain}, backend {task.backend}).",
        f"Family: {task.family}. Op: {task.op}.",
        f"Production target shape: {task.target_shape}.",
        f"Architecture constraints: {json.dumps(task.constraints, sort_keys=True)}",
        "",
        task.spec,
        "",
        _LANG_HINT[task.backend],
        "",
        "Also give a pure-Python twin of the kernel's semantics - `def forward(...)` using only "
        "the math module and plain lists - matching this contract exactly:",
        f"forward({', '.join(task.input_names)}, {', '.join(task.constants)})",
        f"inputs: {json.dumps(io, sort_keys=True)}",
        f"constants: {json.dumps(task.constants, sort_keys=True)}",
        "Return nested lists in the same shape as the spec (tuples allowed for multiple outputs).",
        "",
        "Reply with ONE ```json fenced object: {\"source\": \"<kernel source>\", "
        "\"python_twin\": \"def forward(...): ...\"}. No other text.",
    ])


def _unfenced_json_object(body: str) -> Any:
    """The reply's JSON object when it was not fenced: the whole body, else the
    first balanced object ``json.JSONDecoder`` can read from a ``{`` that is
    followed within a short span by ``"source"``. Anything else is None."""
    text = body.strip()
    try:
        return json.loads(text)
    except ValueError:
        pass
    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", body):
        if '"source"' not in body[match.start(): match.start() + 80]:
            continue
        try:
            data, _ = decoder.raw_decode(body, match.start())
        except ValueError:
            continue
        if isinstance(data, dict):
            return data
    return None


def parse_apple_reply(body: str, backend: str) -> tuple[str, str | None, str | None]:
    """(source, twin, parse_note) from a model reply.

    A ```json object with ``source`` / ``python_twin`` is canonical; without
    one, the fenced blocks are split by language: a shader task's kernel is
    the non-Python block carrying its required marker (#version /
    metal_stdlib) and its twin is the Python block; an MLX/ane_mil kernel
    and twin are the first and second Python blocks. Fenced prose asides
    (```text) are neither, whichever side of the kernel they arrive on, and a
    ```json fence is never taken as a kernel block."""
    def _fields(data: dict) -> tuple[str | None, str | None]:
        """(source, twin) of a parsed object; an empty or whitespace source is
        absent, exactly like an empty twin — `isinstance(x, str)` alone would
        accept "" and grade a blank kernel as an extraction success."""
        source = data.get("source")
        src = source.strip() if isinstance(source, str) and source.strip() else None
        twin = data.get("python_twin")
        twin_src = twin.strip() if isinstance(twin, str) and twin.strip() else None
        return src, twin_src


    for text in reversed(re.findall(r"```json\s*(.*?)```", body, re.S)):
        try:
            data = json.loads(text)
        except ValueError:
            continue
        if isinstance(data, dict):
            src, twin_src = _fields(data)
            if src is not None:
                return src, twin_src, None
    data = _unfenced_json_object(body)
    if isinstance(data, dict):
        src, twin_src = _fields(data)
        if src is not None:
            # a reply that skipped the fence: the same object, never the twin-free
            # "whole reply used as source" fallback that left every twin empty
            return src, twin_src, "unfenced json object"
    blocks = re.findall(r"```([a-zA-Z0-9_+-]*)[^\n]*\n(.*?)```", body, re.S)
    if not blocks:
        return body.strip(), None, "no fenced block; whole reply used as source"

    def _is_py(lang: str, code: str) -> bool:
        lang = lang.lower()
        return lang in ("python", "py") or (
            lang not in ("text", "txt", "json", "md", "markdown")
            and re.search(r"^\s*def \w+\s*\(", code, re.M) is not None)

    # a json fence is metadata: it already had its chance above; as a block it
    # would otherwise become a "source" of raw json
    blocks = [(lang, code) for lang, code in blocks if lang.lower() != "json"]
    shader = backend in ("vulkan", "metal")
    mark = "#version" if backend == "vulkan" else "metal_stdlib" if shader else None
    py_blocks = [code for lang, code in blocks if _is_py(lang, code)]
    if shader:
        non_py = [code for lang, code in blocks if not _is_py(lang, code)]
        # Prefer the block carrying the marker the task's own rules require,
        # so a ```text aside in front of the shader does not take the kernel
        # slot and push the real shader into the twin.
        marked = [code for code in non_py if mark in code]
        source = (marked or non_py)[0] if non_py else None
        # a shader task's Python block can only be the twin, before or after
        twin = py_blocks[0] if py_blocks else None
    else:
        # an MLX/ane_mil kernel and its twin are both Python: first is the
        # kernel, second the twin; a ```text aside is neither
        source = py_blocks[0] if py_blocks else None
        twin = py_blocks[1] if len(py_blocks) > 1 else None
    if source is None:
        return "", (twin.strip() if twin else None), "no kernel block found"
    return source.strip(), (twin.strip() if twin else None), "fallback block parsing"


def apple_summary(rows: Sequence[Mapping[str, Any]], knowledge: Mapping[str, Any] | None = None, *,
                  min_pass: int = DEFAULT_MIN_PASS,
                  min_knowledge: float = DEFAULT_MIN_KNOWLEDGE) -> dict[str, Any]:
    """Leg summary: task pass counts by domain, knowledge score, floors."""
    task_rows = [r for r in rows if TASK_ID_RE.match(str(r.get("task_id", "")))]
    by_domain: dict[str, dict[str, int]] = {d: {"n": 0, "passed": 0} for d in DOMAINS}
    for r in task_rows:
        d = str(r.get("domain"))
        by_domain.setdefault(d, {"n": 0, "passed": 0})
        by_domain[d]["n"] += 1
        by_domain[d]["passed"] += int(bool(r.get("solved")))
    passed = sum(1 for r in task_rows if r.get("solved"))
    tasks = {"n": len(task_rows), "passed": passed,
             "pass_rate": round(passed / len(task_rows), 4) if task_rows else 0.0,
             "by_domain": by_domain}
    know = dict(knowledge) if knowledge else {"n": N_KNOWLEDGE, "passed": 0, "score": 0.0, "by_domain": {}}
    tasks_ok = len(task_rows) == N_TASKS and passed >= min_pass
    knowledge_ok = know.get("score", 0.0) >= min_knowledge
    return {
        "schema": SCHEMA_RUN, "version": APPLE_VERSION, "split": APPLE_SPLIT,
        "dataset": DATASET_ID, "license": LICENSE_ID,
        "tasks": tasks, "knowledge": {k: v for k, v in know.items() if k != "items"},
        "floor": {"min_pass": min_pass, "min_knowledge": min_knowledge,
                  "tasks_ok": tasks_ok, "knowledge_ok": knowledge_ok, "ok": tasks_ok and knowledge_ok},
        "total_tokens_to_solve": ta.aggregate_tokens_to_solve(task_rows),
        "rows": len(rows),
    }


def grade_submission(submission: Mapping[str, Any], *, live_runner: Callable[..., Mapping[str, Any]] | None = None,
                     seed: int = 0) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Offline grading of ``{"apl-hld-001": {"source", "python_twin"}, "knowledge": {...}}``.

    A task missing from the submission is a fail with reason ``not_attempted``."""
    if not isinstance(submission, Mapping):
        raise ValueError(
            f"submission must be a JSON object of task_id -> "
            f"{{source, python_twin}}; got {type(submission).__name__}")
    rows: list[dict[str, Any]] = []
    for task in load_tasks_apple():
        item = submission.get(task.task_id)
        item = item if isinstance(item, Mapping) else {}
        verdict = ({"verdict": "fail", "reason": "not_attempted", "failed_rules": [], "oracle_ok": False, "live": None, "pass": False}
                   if not item else verify_apple_candidate(
                       task, str(item.get("source") or ""), twin=item.get("python_twin"),
                       live_runner=live_runner, seed=seed))
        rows.append({
            "dataset": DATASET_ID, "license": LICENSE_ID, "split": APPLE_SPLIT,
            "task_id": task.task_id, "domain": task.domain, "backend": task.backend,
            "family": task.family, "op": task.op, "verdict": verdict["verdict"],
            "solved": verdict["pass"], "reason": verdict["reason"],
            "failed_rules": [f["rule"] for f in verdict["failed_rules"]],
            "oracle_ok": verdict["oracle_ok"], "live_ok": (verdict["live"] or {}).get("ok"),
            "wall_s": 0.0, "gen_s": 0.0, "turns": 0, "prompt_tokens": 0, "completion_tokens": 0,
            "reasoning_tokens": 0, "total_tokens": 0, "tokens_estimated": False,
        })
    know_raw = submission.get("knowledge")
    if know_raw is not None and not isinstance(know_raw, Mapping):
        raise ValueError(
            f"submission['knowledge'] must be an object of item id -> letter; "
            f"got {type(know_raw).__name__}")
    know = grade_knowledge(know_raw or {})
    for rec in know["items"]:
        rows.append({
            "dataset": DATASET_ID, "license": LICENSE_ID, "split": APPLE_SPLIT,
            "task_id": rec["id"], "domain": rec["domain"], "backend": "knowledge",
            "family": "architecture_knowledge", "op": rec["id"],
            "verdict": "pass" if rec["pass"] else "fail", "solved": rec["pass"],
            "reason": None if rec["pass"] else f"answered {rec['answer']!r}, expected {rec['expected']}",
            "wall_s": 0.0, "gen_s": 0.0, "turns": 0, "prompt_tokens": 0, "completion_tokens": 0,
            "reasoning_tokens": 0, "total_tokens": 0, "tokens_estimated": False,
        })
    return rows, know


def run_apple_leg(endpoint: str, model: str, out_path: str | Path | None = None, *,
                  chat_fn: Callable[[Sequence[dict[str, str]], int], tuple[str, ta.TokenSample, float]] | None = None,
                  live_runner: Callable[[AppleTask, str], Mapping[str, Any]] | None = None,
                  tasks: Sequence[AppleTask] | None = None, with_knowledge: bool = True,
                  max_tokens: int = 4096, min_pass: int = DEFAULT_MIN_PASS,
                  min_knowledge: float = DEFAULT_MIN_KNOWLEDGE,
                  seed: int = 0) -> dict[str, Any]:
    """Drive one endpoint through the held-out split; rows land on disk as they finish.

    ``chat_fn(messages, max_tokens) -> (text, TokenSample, gen_s)`` defaults to the
    OpenAI-compatible chat in ``optbench_v5_eval``; tests inject fakes."""
    if chat_fn is None:
        import optbench_v5_eval as v5eval

        def chat_fn(messages, toks):
            return v5eval.chat_with_usage(endpoint, model, list(messages), toks)
    tasks = list(tasks if tasks is not None else load_tasks_apple())
    rows: list[dict[str, Any]] = []
    knowledge: dict[str, Any] = {}
    t_start = time.monotonic()
    out = Path(out_path) if out_path else None
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
    fh = out.open("w", encoding="utf-8") if out is not None else None
    try:
        for i, task in enumerate(tasks, 1):
            t0 = time.monotonic()
            body, sample, gen_s = chat_fn([{"role": "user", "content": task_prompt(task)}], max_tokens)
            source, twin, note = parse_apple_reply(body, task.backend)
            verdict = verify_apple_candidate(task, source, twin=twin,
                                             live_runner=live_runner, seed=seed)
            row = {
                "dataset": DATASET_ID, "license": LICENSE_ID, "split": APPLE_SPLIT,
                "task_id": task.task_id, "domain": task.domain, "backend": task.backend,
                "family": task.family, "op": task.op, "verdict": verdict["verdict"],
                "solved": verdict["pass"], "reason": verdict["reason"],
                "failed_rules": [f["rule"] for f in verdict["failed_rules"]],
                "oracle_ok": verdict["oracle_ok"], "live_ok": (verdict["live"] or {}).get("ok"),
                "parse_note": note,
                "gen_s": round(gen_s, 3), "wall_s": round(time.monotonic() - t0, 3), "turns": 1,
                "prompt_tokens": sample.prompt_tokens, "completion_tokens": sample.completion_tokens,
                "reasoning_tokens": sample.reasoning_tokens, "total_tokens": sample.total_tokens,
                "tokens_estimated": sample.estimated,
            }
            rows.append(row)
            if fh is not None:
                fh.write(json.dumps(row) + "\n")
                fh.flush()
            print(f"[apple {i}/{len(tasks)}] {task.task_id} {task.backend} {row['verdict']} "
                  f"solved={sum(1 for r in rows if r['solved'])}", flush=True)
        if with_knowledge:
            t0 = time.monotonic()
            body, sample, gen_s = chat_fn([{"role": "user", "content": knowledge_prompt()}], max_tokens)
            knowledge = grade_knowledge(parse_knowledge_reply(body))
            knowledge["gen_s"], knowledge["wall_s"] = round(gen_s, 3), round(time.monotonic() - t0, 3)
            knowledge["total_tokens"] = sample.total_tokens
            knowledge["prompt_tokens"] = sample.prompt_tokens
            knowledge["completion_tokens"] = sample.completion_tokens
            for rec in knowledge["items"]:
                row = {
                    "dataset": DATASET_ID, "license": LICENSE_ID, "split": APPLE_SPLIT,
                    "task_id": rec["id"], "domain": rec["domain"], "backend": "knowledge",
                    "family": "architecture_knowledge", "op": rec["id"],
                    "verdict": "pass" if rec["pass"] else "fail", "solved": rec["pass"],
                    "reason": None if rec["pass"] else f"answered {rec['answer']!r}, expected {rec['expected']}",
                    "gen_s": knowledge["gen_s"], "wall_s": knowledge["wall_s"], "turns": 1,
                    "prompt_tokens": 0, "completion_tokens": 0, "reasoning_tokens": 0,
                    "total_tokens": 0, "tokens_estimated": sample.estimated,
                }
                rows.append(row)
                if fh is not None:
                    fh.write(json.dumps(row) + "\n")
                    fh.flush()
    finally:
        if fh is not None:
            fh.close()
    summary = apple_summary(rows, knowledge, min_pass=min_pass, min_knowledge=min_knowledge)
    summary.update({"endpoint": endpoint, "model": model, "tasks_attempted": len(tasks),
                    "wall_s": round(time.monotonic() - t_start, 3),
                    # the oracle input seed actually used, for reproducibility
                    "seed": seed})
    summary["knowledge_items"] = knowledge.get("items", [])
    return {"rows": rows, "summary": summary}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def selfcheck() -> dict[str, Any]:
    """Every reference passes its own rules, oracle and vectors; the knowledge key is sane."""
    problems: list[str] = []
    for task in load_tasks_apple():
        failed = check_rules(task, task.ref_impl)
        if failed:
            problems.append(f"{task.task_id}: reference fails its own rules: {[f['rule'] for f in failed]}")
        oracle = run_oracle(task, task.ref_python)
        if not oracle["ok"]:
            problems.append(f"{task.task_id}: reference twin: {oracle['reason']}")
        names = {io_["name"] for io_ in task.io} | set(task.constants)
        params = twin_signature(task.ref_python)
        if params is None:
            params = set()
            problems.append(f"{task.task_id}: reference twin does not define forward(...)")
        if params != names:
            problems.append(f"{task.task_id}: twin signature {sorted(params)} != io+constants {sorted(names)}")
    ids = [k["id"] for k in APPLE_KNOWLEDGE]
    if len(set(ids)) != len(ids):
        problems.append("duplicate knowledge ids")
    for k in APPLE_KNOWLEDGE:
        if k["answer"] not in "ABCD"[: len(k["options"])] or len(k["options"]) < 2:
            problems.append(f"{k['id']}: bad answer/options")
    per_domain = {d: sum(1 for k in APPLE_KNOWLEDGE if k["domain"] == d) for d in DOMAINS}
    if per_domain != {DOMAIN_METAL_MLX: 8, DOMAIN_VULKAN: 8, DOMAIN_ANE: 8}:
        problems.append(f"knowledge per domain {per_domain} != 8/8/8")
    try:
        disjoint = validate_apple_disjointness()
    except ValueError as exc:
        problems.append(str(exc))
        disjoint = {"ok": False}
    return {"ok": not problems, "problems": problems, "tasks": N_TASKS, "knowledge": N_KNOWLEDGE,
            "disjoint": disjoint, "manifest_sha256": apple_manifest_sha256()}


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="OptBench-Apple held-out benchmark + knowledge suite (#15978)")
    ap.add_argument("--verify-manifest", action="store_true")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--selfcheck", action="store_true")
    ap.add_argument("--grade", type=Path, help="offline: grade a submission JSON (tasks + knowledge)")
    ap.add_argument("--endpoint")
    ap.add_argument("--model")
    ap.add_argument("--out", type=Path, help="receipt rows JSONL; <out>.summary.json gets the leg summary")
    ap.add_argument("--min-pass", type=int, default=DEFAULT_MIN_PASS)
    ap.add_argument("--min-knowledge", type=float, default=DEFAULT_MIN_KNOWLEDGE)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=0,
                    help="oracle input seed for the leg (0 keeps the pinned default)")
    args = ap.parse_args(argv)

    if args.verify_manifest:
        print(json.dumps({"version": APPLE_VERSION, "split": APPLE_SPLIT, "tasks": N_TASKS,
                          "knowledge": N_KNOWLEDGE, "domains": DOMAIN_TASKS,
                          "manifest_sha256": APPLE_MANIFEST_SHA256,
                          "disjointness": validate_apple_disjointness(
                              public_families=public_family_names())}, indent=2))
        return 0
    if args.list:
        for t in load_tasks_apple():
            print(f"{t.task_id}  {t.domain:28s} {t.backend:8s} {t.family:18s} {t.op}")
        for k in APPLE_KNOWLEDGE:
            print(f"{k['id']}  {k['domain']:28s} knowledge  {k['question'][:70]}")
        return 0
    if args.selfcheck:
        report = selfcheck()
        print(json.dumps(report, indent=2))
        return 0 if report["ok"] else 1
    if args.grade:
        try:
            rows, know = grade_submission(json.loads(args.grade.read_text(encoding="utf-8")),
                                          seed=args.seed)
        except (OSError, ValueError) as exc:
            print(f"optbench_apple_heldout: {exc}", file=sys.stderr)
            return 2
        summary = apple_summary(rows, know, min_pass=args.min_pass, min_knowledge=args.min_knowledge)
        summary["seed"] = args.seed
        out = args.out or args.grade.with_suffix(".rows.jsonl")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        out.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
        print(json.dumps({"floor": summary["floor"], "tasks": summary["tasks"]["passed"],
                          "of": summary["tasks"]["n"], "knowledge": summary["knowledge"]["score"]}))
        return 0 if summary["floor"]["ok"] else 1
    if args.endpoint and args.model and args.out:
        try:
            run = run_apple_leg(args.endpoint, args.model, args.out, max_tokens=args.max_tokens,
                                min_pass=args.min_pass, min_knowledge=args.min_knowledge,
                                seed=args.seed)
        except Exception as exc:  # noqa: BLE001 - an endpoint/parse failure must not promote or traceback
            print(f"optbench_apple_heldout: leg failed: {type(exc).__name__}: {exc}", file=sys.stderr)
            return 2
        args.out.with_suffix(".summary.json").write_text(
            json.dumps(run["summary"], indent=2, sort_keys=True) + "\n", encoding="utf-8")
        s = run["summary"]
        print(json.dumps({"floor": s["floor"], "tasks": s["tasks"]["passed"], "of": s["tasks"]["n"],
                          "knowledge": s["knowledge"]["score"]}))
        return 0 if s["floor"]["ok"] else 1
    ap.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
