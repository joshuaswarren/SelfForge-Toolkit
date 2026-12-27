#!/usr/bin/env python3
"""Compile grid-local programs into one tied attention–ReLU residual block.

Based on LoopedWSP (arXiv:2612.41432, §2 and Appendix B): position-only
attention reads fixed offsets; two ReLUs snap affine predicates to bits;
residual updates clear transient registers before the block is reused.
This is an analytic compiler for supplied rules, not a trained model or a
reproduction of the paper's checkpoints. NumPy is the only dependency.
"""
from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
import math
from pathlib import Path

import numpy as np

LOOKUP_SCALE = 100.0
DENSE_TOKEN_LIMIT = 1024


@dataclass(frozen=True)
class Lookup:
    """Expose neighboring state fields as read-only ``name.field`` registers."""

    name: str
    offset: tuple[int, int]
    fields: tuple[str, ...]


@dataclass(frozen=True)
class Snap:
    """Add ``scale * (relu(z) - relu(z - 1))`` to a state field.

    ``z`` is the affine expression given by ``terms`` and ``bias``. All
    expressions in one loop read the same pre-update snapshot. For binary
    rules, aim for z <= -0.5 or z >= 1.5 as in the paper.
    """

    target: str
    terms: Mapping[str, float]
    bias: float
    scale: float = 1.0


@dataclass(frozen=True)
class Head:
    offset: tuple[int, int]
    query: np.ndarray
    key: np.ndarray
    source: tuple[int, ...]
    buffer_start: int


@dataclass(frozen=True)
class Block:
    """Row-vector weight convention; immutable position features are separate."""

    fields: tuple[str, ...]
    heads: tuple[Head, ...]
    w1: np.ndarray
    b1: np.ndarray
    w2: np.ndarray


@dataclass(frozen=True)
class _ExprGroup:
    """Deduplicated linear combination ``sum(coeff * view)`` feeding one or more snapped rules."""

    coeff_groups: tuple[tuple[float, tuple[tuple[int, int, int], ...]], ...]
    rules: tuple[tuple[float, tuple[tuple[int, float], ...]], ...]


@dataclass(frozen=True)
class _LoweredPlan:
    """Exact lowered representation of a compiled reset+snap Block for halo execution."""

    n_fields: int
    cleared_fields: tuple[int, ...]
    updated_fields: tuple[int, ...]
    clear_only_fields: tuple[int, ...]
    exprs: tuple[_ExprGroup, ...]
    max_dr: int
    max_dc: int
    # Batched GEMM representation for multi-expression blocks (e.g., maze_block):
    # active_inputs lists (dr, dc, field_idx) ordered so contiguous field runs at
    # the same (dr, dc) coalesce into single C-order slice copies.
    active_inputs: tuple[tuple[int, int, int], ...]
    w1_t: np.ndarray  # (n_snap_rules, len(active_inputs))
    b1_col: np.ndarray  # (n_snap_rules, 1)
    w2_t: np.ndarray  # (len(updated_fields), n_snap_rules)


def compile_block(fields: Sequence[str], lookups: Sequence[Lookup], updates: Sequence[Snap], *,
                  clear: Sequence[str] = (), lookup_scale: float = LOOKUP_SCALE) -> Block:
    """Compile local read/write rules, without inspecting any problem inputs.

    ``clear`` subtracts old contents of named state registers before
    applying their new increments (a parallel overwrite, not an extra
    layer). Lookup scratch is always cleared with the same two-ReLU reset.
    """
    fields = tuple(fields)
    if not fields or len(set(fields)) != len(fields) or any(not name or "." in name for name in fields):
        raise ValueError("state fields must be distinct nonempty simple names")
    if not np.isfinite(lookup_scale) or lookup_scale <= 0:
        raise ValueError("lookup_scale must be positive and finite")
    slots = {name: i for i, name in enumerate(fields)}
    state = dict(slots)
    heads = []
    used = set()
    for lookup in lookups:
        if (not lookup.name or "." in lookup.name or lookup.name in used or not lookup.fields
                or len(set(lookup.fields)) != len(lookup.fields)
                or len(lookup.offset) != 2 or any(type(x) is not int for x in lookup.offset)):
            raise ValueError("lookup names must be unique, with distinct fields and an integer row/column offset")
        used.add(lookup.name)
        # [1, r, c, r²+c²] -> Q = [2s(r+dr), 2s(c+dc), -s].
        # K = [r, c, r²+c²]. The omitted score term is constant per query.
        dr, dc = lookup.offset
        q = np.array([[2 * dr, 2 * dc, -1], [2, 0, 0], [0, 2, 0], [0, 0, 0]], dtype=np.float64)
        q *= lookup_scale * np.sqrt(3)
        k = np.eye(4, dtype=np.float64)[:, 1:]
        heads.append(Head(lookup.offset, q, k, tuple(state[f] for f in lookup.fields), len(slots)))
        for field in lookup.fields:
            slots[f"{lookup.name}.{field}"] = len(slots)

    resets = [state[name] for name in dict.fromkeys(clear)] + list(range(len(state), len(slots)))
    width = 2 * (len(updates) + len(resets))
    w1, b1 = np.zeros((len(slots), width)), np.zeros(width)
    w2 = np.zeros((width, len(slots)))
    for i, rule in enumerate(updates):
        j = 2 * i
        for name, coeff in rule.terms.items():
            w1[slots[name], j:j + 2] = coeff
        b1[j:j + 2] = rule.bias, rule.bias - 1
        w2[j:j + 2, state[rule.target]] = rule.scale, -rule.scale
    for i, slot in enumerate(resets, len(updates)):
        j = 2 * i
        w1[slot, j:j + 2] = -1, 1
        w2[j:j + 2, slot] = 1, -1
    return Block(fields, tuple(heads), w1, b1, w2)


def _is_exact_pow2(val: float) -> bool:
    aval = abs(val)
    if aval == 0.0 or not math.isfinite(aval):
        return False
    mant, _ = math.frexp(aval)
    return mant == 0.5


@lru_cache(maxsize=64)
def _lower_block_cached(
    n_fields: int,
    heads_key: tuple[tuple[int, int, tuple[int, ...], int], ...],
    w1_shape: tuple[int, int],
    w1_bytes: bytes,
    b1_bytes: bytes,
    w2_bytes: bytes,
) -> _LoweredPlan | None:
    """Factor a Block's dense (w1, b1, w2) into exact zero-copy halo views + deduplicated snaps."""
    n_slots, width = w1_shape
    if width % 2 != 0:
        return None
    w1 = np.frombuffer(w1_bytes, dtype=np.float64).reshape(w1_shape)
    b1 = np.frombuffer(b1_bytes, dtype=np.float64)
    w2 = np.frombuffer(w2_bytes, dtype=np.float64).reshape((width, n_slots))

    # Map each slot to (field_idx, dr, dc); reject overlapping head writes or non-scratch writes.
    slot_map: dict[int, tuple[int, int, int]] = {f: (f, 0, 0) for f in range(n_fields)}
    max_dr = 0
    max_dc = 0
    for dr, dc, source, buf_start in heads_key:
        max_dr = max(max_dr, abs(dr))
        max_dc = max(max_dc, abs(dc))
        for off, f_idx in enumerate(source):
            slot = buf_start + off
            if slot < n_fields or slot >= n_slots or slot in slot_map or not (0 <= f_idx < n_fields):
                return None
            slot_map[slot] = (f_idx, dr, dc)

    resets: set[int] = set()
    expr_order: list[bytes] = []
    expr_terms: dict[bytes, tuple[tuple[int, float], ...]] = {}
    expr_biases: dict[bytes, dict[float, dict[int, float]]] = {}

    for j in range(0, width, 2):
        c0 = w1[:, j]
        c1 = w1[:, j + 1]
        r0 = w2[j]
        r1 = w2[j + 1]
        bj0, bj1 = float(b1[j]), float(b1[j + 1])

        # Exact reset pair: relu(-x_s) - relu(x_s) == -x_s
        if bj0 == 0.0 and bj1 == 0.0:
            nz0 = np.flatnonzero(c0)
            nz1 = np.flatnonzero(c1)
            if (len(nz0) == 1 and len(nz1) == 1 and nz0[0] == nz1[0]
                    and c0[nz0[0]] == -1.0 and c1[nz1[0]] == 1.0):
                s = int(nz0[0])
                wnz0 = np.flatnonzero(r0)
                wnz1 = np.flatnonzero(r1)
                if (len(wnz0) == 1 and len(wnz1) == 1 and wnz0[0] == s and wnz1[0] == s
                        and r0[s] == 1.0 and r1[s] == -1.0 and s not in resets):
                    resets.add(s)
                    continue

        # Exact snap pair: (relu(z) - relu(z - 1)) * w2[j]
        if bj1 != bj0 - 1.0 or not np.array_equal(c0, c1) or not np.array_equal(r0, -r1):
            return None
        targets_nz = np.flatnonzero(r0)
        if any(int(t) >= n_fields for t in targets_nz):
            return None
        if len(targets_nz) == 0:
            continue

        terms_nz = np.flatnonzero(c0)
        if any(int(s) not in slot_map for s in terms_nz):
            return None
        col_key = c0.tobytes()
        if col_key not in expr_terms:
            expr_order.append(col_key)
            expr_terms[col_key] = tuple((int(s), float(c0[s])) for s in terms_nz)
            expr_biases[col_key] = {}
        bias_targets = expr_biases[col_key].setdefault(bj0, {})
        for t in targets_nz:
            ti = int(t)
            bias_targets[ti] = bias_targets.get(ti, 0.0) + float(r0[ti])

    # Every scratch slot >= n_fields must be cleared every loop so halo views are exact.
    if any(s not in resets for s in range(n_fields, n_slots)):
        return None

    cleared_set = {s for s in resets if s < n_fields}
    updated_set: set[int] = set()
    exprs: list[_ExprGroup] = []
    dedup_rules: list[tuple[tuple[tuple[int, int, int, float], ...], float, tuple[tuple[int, float], ...]]] = []
    active_input_set: set[tuple[int, int, int]] = set()

    for col_key in expr_order:
        pow2_buckets: dict[float, list[tuple[int, int, int]]] = {}
        pow2_order: list[float] = []
        general: list[tuple[float, tuple[tuple[int, int, int], ...]]] = []
        rule_terms: list[tuple[int, int, int, float]] = []
        for slot, coeff in expr_terms[col_key]:
            f_idx, dr, dc = slot_map[slot]
            active_input_set.add((dr, dc, f_idx))
            rule_terms.append((dr, dc, f_idx, coeff))
            entry = (f_idx, dr, dc)
            if _is_exact_pow2(coeff):
                if coeff not in pow2_buckets:
                    pow2_order.append(coeff)
                    pow2_buckets[coeff] = []
                pow2_buckets[coeff].append(entry)
            else:
                general.append((coeff, (entry,)))
        coeff_groups = tuple(
            [(c, tuple(pow2_buckets[c])) for c in pow2_order] + general
        )
        rules_list = []
        for bias, tmap in expr_biases[col_key].items():
            non_zero = tuple((t, sc) for t, sc in tmap.items() if sc != 0.0)
            if non_zero:
                rules_list.append((bias, non_zero))
                dedup_rules.append((tuple(rule_terms), bias, non_zero))
                for t, _ in non_zero:
                    updated_set.add(t)
        if rules_list:
            exprs.append(_ExprGroup(coeff_groups=coeff_groups, rules=tuple(rules_list)))

    updated_fields = tuple(sorted(updated_set))
    updated_pos = {f: i for i, f in enumerate(updated_fields)}
    active_inputs = tuple(sorted(active_input_set))
    input_pos = {key: i for i, key in enumerate(active_inputs)}

    n_rules = len(dedup_rules)
    w1_t = np.zeros((n_rules, len(active_inputs)), dtype=np.float64)
    b1_col = np.zeros((n_rules, 1), dtype=np.float64)
    w2_t = np.zeros((len(updated_fields), n_rules), dtype=np.float64)
    for k, (rule_terms, bias, targets) in enumerate(dedup_rules):
        for dr, dc, f_idx, coeff in rule_terms:
            w1_t[k, input_pos[(dr, dc, f_idx)]] += coeff
        b1_col[k, 0] = bias
        for t, sc in targets:
            w2_t[updated_pos[t], k] += sc

    return _LoweredPlan(
        n_fields=n_fields,
        cleared_fields=tuple(sorted(cleared_set)),
        updated_fields=updated_fields,
        clear_only_fields=tuple(sorted(cleared_set - updated_set)),
        exprs=tuple(exprs),
        max_dr=max_dr,
        max_dc=max_dc,
        active_inputs=active_inputs,
        w1_t=w1_t,
        b1_col=b1_col,
        w2_t=w2_t,
    )


def _lower_block(block: Block) -> _LoweredPlan | None:
    if block.w1.dtype != np.float64 or block.b1.dtype != np.float64 or block.w2.dtype != np.float64:
        return None
    heads_key = tuple((h.offset[0], h.offset[1], tuple(h.source), h.buffer_start) for h in block.heads)
    return _lower_block_cached(
        len(block.fields),
        heads_key,
        block.w1.shape,
        np.ascontiguousarray(block.w1).tobytes(),
        np.ascontiguousarray(block.b1).tobytes(),
        np.ascontiguousarray(block.w2).tobytes(),
    )


def _run_lowered_gemm(plan: _LoweredPlan, x: np.ndarray, loops: int) -> np.ndarray:
    """Field-major zero-halo gathers + batched deduplicated snap GEMM (minimal ufunc dispatch)."""
    rows, cols, d = x.shape
    n = rows * cols
    pad_r = min(plan.max_dr, rows)
    pad_c = min(plan.max_dc, cols)
    padded = np.zeros((d, rows + 2 * pad_r, cols + 2 * pad_c), dtype=np.float64)
    state = padded[:, pad_r:pad_r + rows, pad_c:pad_c + cols]
    for f in range(d):
        state[f] = x[:, :, f]

    m = len(plan.active_inputs)
    k_rules = plan.w1_t.shape[0]
    n_upd = len(plan.updated_fields)

    feat = np.zeros((m, n), dtype=np.float64)
    feat_3d = feat.reshape((m, rows, cols))
    dynamic_set = set(plan.updated_fields) | set(plan.cleared_fields)

    # Coalesce contiguous field runs sharing the same (dr, dc) offset into single slice copies.
    # Static fields (never updated or cleared) are populated once before the loop.
    static_copies: list[tuple[int, int, int, int, int, int]] = []
    dyn_copies: list[tuple[int, int, int, int, int, int]] = []

    i = 0
    while i < m:
        dr, dc, f0 = plan.active_inputs[i]
        if abs(dr) >= rows or abs(dc) >= cols:
            i += 1
            continue
        is_dyn = f0 in dynamic_set
        j = i + 1
        while j < m:
            dr2, dc2, f2 = plan.active_inputs[j]
            if dr2 == dr and dc2 == dc and f2 == f0 + (j - i) and (f2 in dynamic_set) == is_dyn:
                j += 1
            else:
                break
        item = (i, j, f0, f0 + (j - i), pad_r + dr, pad_c + dc)
        (dyn_copies if is_dyn else static_copies).append(item)
        i = j

    for dst0, dst1, f0, f1, r0, c0 in static_copies:
        if dst1 - dst0 == 1:
            feat_3d[dst0] = padded[f0, r0:r0 + rows, c0:c0 + cols]
        else:
            feat_3d[dst0:dst1] = padded[f0:f1, r0:r0 + rows, c0:c0 + cols]

    # Prebind destination/source views for dynamic copies so inner loop does pure assignments.
    bound_dyn = []
    for dst0, dst1, f0, f1, r0, c0 in dyn_copies:
        if dst1 - dst0 == 1:
            bound_dyn.append((feat_3d[dst0], padded[f0, r0:r0 + rows, c0:c0 + cols]))
        else:
            bound_dyn.append((feat_3d[dst0:dst1], padded[f0:f1, r0:r0 + rows, c0:c0 + cols]))

    z_buf = np.empty((k_rules, n), dtype=np.float64)
    u1_buf = np.empty((k_rules, n), dtype=np.float64)
    delta_buf = np.empty((n_upd, n), dtype=np.float64)
    delta_3d = delta_buf.reshape((n_upd, rows, cols))

    cleared_set = set(plan.cleared_fields)
    upd_pos = {f: idx for idx, f in enumerate(plan.updated_fields)}
    cleared_upd_fields = [f for f in plan.updated_fields if f in cleared_set]
    accum_upd_fields = [f for f in plan.updated_fields if f not in cleared_set]

    # Coalesce contiguous state commit runs when delta order matches field order.
    bound_commits: list[tuple[bool, np.ndarray, np.ndarray]] = []
    for is_clear, flist in ((True, cleared_upd_fields), (False, accum_upd_fields)):
        pos_list = [upd_pos[f] for f in flist]
        idx = 0
        while idx < len(flist):
            end = idx + 1
            while end < len(flist) and flist[end] == flist[end - 1] + 1 and pos_list[end] == pos_list[end - 1] + 1:
                end += 1
            if end - idx == 1:
                bound_commits.append((is_clear, state[flist[idx]], delta_3d[pos_list[idx]]))
            else:
                bound_commits.append((is_clear, state[flist[idx]:flist[end - 1] + 1], delta_3d[pos_list[idx]:pos_list[end - 1] + 1]))
            idx = end

    clear_only_views = tuple(state[f] for f in plan.clear_only_fields)
    w1_t = plan.w1_t
    b1_col = plan.b1_col
    b1_col_m1 = b1_col - 1.0
    w2_t = plan.w2_t

    np_matmul = np.matmul
    np_add = np.add
    np_max = np.maximum
    np_min = np.minimum
    np_sub = np.subtract

    for _ in range(loops):
        for dst, src in bound_dyn:
            dst[...] = src
        np_matmul(w1_t, feat, out=z_buf)
        # relu(u + b) - relu(u + (b - 1)): the second term must be u plus the
        # precomputed bias pair value, matching the dense row's own addition —
        # (u + b) - 1 diverges from u + (b - 1) at the 2**53 boundary (u=2**53,
        # b=1: dense rounds u+1 to u and the pair cancels; the shifted-subtract
        # form yields 1).
        np_add(z_buf, b1_col_m1, out=u1_buf)
        np_max(u1_buf, 0.0, out=u1_buf)
        np_add(z_buf, b1_col, out=z_buf)
        np_max(z_buf, 0.0, out=z_buf)
        np_sub(z_buf, u1_buf, out=z_buf)
        np_matmul(w2_t, z_buf, out=delta_buf)
        for view in clear_only_views:
            view.fill(0.0)
        for is_clear, s_view, d_view in bound_commits:
            if is_clear:
                s_view[...] = d_view
            else:
                np_add(s_view, d_view, out=s_view)

    out = np.empty((rows, cols, d), dtype=np.float64)
    for f in range(d):
        out[:, :, f] = state[f]
    return out


def _run_lowered_stencil(plan: _LoweredPlan, x: np.ndarray, loops: int) -> np.ndarray:
    """Direct zero-halo stencil evaluation for compact 1-2 expression blocks (zero matmul overhead)."""
    rows, cols, d = x.shape
    pad_r = min(plan.max_dr, rows)
    pad_c = min(plan.max_dc, cols)
    padded = np.zeros((d, rows + 2 * pad_r, cols + 2 * pad_c), dtype=np.float64)
    state = padded[:, pad_r:pad_r + rows, pad_c:pad_c + cols]
    for f in range(d):
        state[f] = x[:, :, f]

    bound_exprs = []
    for expr in plan.exprs:
        bound_groups = []
        for coeff, terms in expr.coeff_groups:
            views = tuple(
                padded[f, pad_r + dr:pad_r + dr + rows, pad_c + dc:pad_c + dc + cols]
                for f, dr, dc in terms
                if abs(dr) < rows and abs(dc) < cols
            )
            if views:
                bound_groups.append((coeff, views))
        bound_exprs.append((tuple(bound_groups), expr.rules))

    u_buf = np.empty((rows, cols), dtype=np.float64)
    tmp_buf = np.empty((rows, cols), dtype=np.float64)
    z_buf = np.empty((rows, cols), dtype=np.float64)
    deltas = {f: np.empty((rows, cols), dtype=np.float64) for f in plan.updated_fields}
    cleared_updated = tuple(f for f in plan.updated_fields if f in plan.cleared_fields)
    accum_updated = tuple(f for f in plan.updated_fields if f not in plan.cleared_fields)
    clear_only = plan.clear_only_fields

    np_add = np.add
    np_sub = np.subtract
    np_mul = np.multiply
    np_neg = np.negative
    np_max = np.maximum
    np_min = np.minimum

    for _ in range(loops):
        written: set[int] = set()
        for bound_groups, rules in bound_exprs:
            has_u = False
            for coeff, views in bound_groups:
                if len(views) == 1:
                    v0 = views[0]
                    if not has_u:
                        if coeff == 1.0:
                            u_buf[...] = v0
                        elif coeff == -1.0:
                            np_neg(v0, out=u_buf)
                        else:
                            np_mul(v0, coeff, out=u_buf)
                        has_u = True
                    else:
                        if coeff == 1.0:
                            np_add(u_buf, v0, out=u_buf)
                        elif coeff == -1.0:
                            np_sub(u_buf, v0, out=u_buf)
                        else:
                            np_mul(v0, coeff, out=tmp_buf)
                            np_add(u_buf, tmp_buf, out=u_buf)
                else:
                    if not has_u and coeff == 1.0:
                        np_add(views[0], views[1], out=u_buf)
                        for v in views[2:]:
                            np_add(u_buf, v, out=u_buf)
                        has_u = True
                    else:
                        np_add(views[0], views[1], out=tmp_buf)
                        for v in views[2:]:
                            np_add(tmp_buf, v, out=tmp_buf)
                        if coeff == 1.0:
                            np_add(u_buf, tmp_buf, out=u_buf)
                        elif coeff == -1.0:
                            if not has_u:
                                np_neg(tmp_buf, out=u_buf)
                                has_u = True
                            else:
                                np_sub(u_buf, tmp_buf, out=u_buf)
                        else:
                            if not has_u:
                                np_mul(tmp_buf, coeff, out=u_buf)
                                has_u = True
                            else:
                                tmp_buf *= coeff
                                np_add(u_buf, tmp_buf, out=u_buf)

            if not has_u:
                u_buf.fill(0.0)

            for bias, targets in rules:
                # u + (b - 1), not (u + b) - 1: same boundary-order reason as above.
                np_add(u_buf, bias - 1.0, out=tmp_buf)
                np_max(tmp_buf, 0.0, out=tmp_buf)
                if bias == 0.0:
                    np_max(u_buf, 0.0, out=z_buf)
                else:
                    np_add(u_buf, bias, out=z_buf)
                    np_max(z_buf, 0.0, out=z_buf)
                np_sub(z_buf, tmp_buf, out=z_buf)
                for target, scale in targets:
                    dst = deltas[target]
                    if target not in written:
                        written.add(target)
                        if scale == 1.0:
                            dst[...] = z_buf
                        elif scale == -1.0:
                            np_neg(z_buf, out=dst)
                        else:
                            np_mul(z_buf, scale, out=dst)
                    else:
                        if scale == 1.0:
                            np_add(dst, z_buf, out=dst)
                        elif scale == -1.0:
                            np_sub(dst, z_buf, out=dst)
                        else:
                            np_mul(z_buf, scale, out=tmp_buf)
                            np_add(dst, tmp_buf, out=dst)

        for f in clear_only:
            state[f].fill(0.0)
        for f in cleared_updated:
            state[f][...] = deltas[f]
        for f in accum_updated:
            np_add(state[f], deltas[f], out=state[f])

    out = np.empty((rows, cols, d), dtype=np.float64)
    for f in range(d):
        out[:, :, f] = state[f]
    return out


def _lookup_plan(block: Block, rows: int, cols: int, backend: str):
    r, c = np.indices((rows, cols)).reshape(2, -1)
    n = len(r)
    if backend == "dense" and n > DENSE_TOKEN_LIMIT:
        raise ValueError(f"dense reference is limited to {DENSE_TOKEN_LIMIT} tokens; use sparse lookup")
    positions = None
    if backend == "dense" and block.heads:
        positions = np.column_stack((np.ones(n), r, c, r * r + c * c))
    plans = []
    for head in block.heads:
        dr, dc = head.offset
        rr, cc = r + dr, c + dc
        valid = (rr >= 0) & (rr < rows) & (cc >= 0) & (cc < cols)
        if positions is None:
            plan = np.where(valid, rr * cols + cc, n)  # a zero-valued sentinel row
        else:
            score = ((positions @ head.query) @ (positions @ head.key).T) / np.sqrt(3)
            score -= score.max(axis=1, keepdims=True)
            weights = np.exp(score)
            weights /= weights.sum(axis=1, keepdims=True)
            weights[~valid] = 0  # outside the board: no neighbor, not nearest border cell
            plan = weights
        plans.append(plan)
    return plans


def _slice_plans(block: Block, rows: int, cols: int):
    plans = []
    for head in block.heads:
        dr, dc = head.offset
        if abs(dr) >= rows or abs(dc) >= cols:
            plans.append(None)
        else:
            src_r = slice(max(0, dr), rows + min(0, dr))
            dst_r = slice(max(0, -dr), rows - max(0, dr))
            src_c = slice(max(0, dc), cols + min(0, dc))
            dst_c = slice(max(0, -dc), cols - max(0, dc))
            plans.append((dst_r, dst_c, src_r, src_c))
    return plans


def run(block: Block, inputs: np.ndarray, loops: int, *, backend: str = "sparse") -> np.ndarray:
    """Embed [rows, cols, fields], repeat the tied block and return state only.

    Dense is an FP64 paper-form softmax reference. Sparse lowers geometric
    lookup to exact offset views and factors compiled reset+snap updates
    without changing the loop count or discrete-program state. Use sparse for
    discrete programs with snapping margins, not as a replacement for
    arbitrary learned attention or bit-exact soft state. Both backends define
    missing neighbors to have zero-valued fields.
    """
    x = np.asarray(inputs, dtype=np.float64)
    if x.ndim != 3 or x.shape[-1] != len(block.fields) or min(x.shape[:2]) < 1:
        raise ValueError("expected nonempty [rows, cols, state fields] input")
    if type(loops) is not int or loops < 0 or backend not in {"dense", "sparse"}:
        raise ValueError("choose nonnegative integer loops and dense or sparse backend")
    rows, cols, d = x.shape
    if loops == 0:
        return x.copy()
    if backend == "sparse":
        plan = _lower_block(block)
        if plan is not None:
            if len(plan.exprs) <= 2 or plan.w1_t.shape[0] == 0:
                return _run_lowered_stencil(plan, x, loops)
            return _run_lowered_gemm(plan, x, loops)
        # General fallback for arbitrary non-compiled Blocks: 2D slice shifts + standard MLP.
        total_dim = block.w1.shape[0]
        grid = np.zeros((rows, cols, total_dim), dtype=np.float64)
        grid[:, :, :d] = x
        hidden = grid.reshape(rows * cols, total_dim)
        splans = _slice_plans(block, rows, cols)
        for _ in range(loops):
            for head, sp in zip(block.heads, splans):
                if sp is None:
                    continue
                dst_r, dst_c, src_r, src_c = sp
                start = head.buffer_start
                vals = grid[src_r, src_c, list(head.source)]
                grid[dst_r, dst_c, start:start + len(head.source)] += vals
            hidden += np.maximum(hidden @ block.w1 + block.b1, 0.0) @ block.w2
        return grid[:, :, :d].copy()

    n = rows * cols
    hidden = np.zeros((n, block.w1.shape[0]))
    hidden[:, :d] = x.reshape(n, d)
    plans = _lookup_plan(block, rows, cols, backend)
    for _ in range(loops):
        for head, plan in zip(block.heads, plans):
            values = hidden[:, head.source]
            copied = plan @ values
            start = head.buffer_start
            hidden[:, start:start + len(head.source)] += copied
        hidden += np.maximum(hidden @ block.w1 + block.b1, 0.0) @ block.w2
    return hidden[:, :d].reshape(x.shape)


_DIRECTIONS = (("down", (1, 0)), ("left", (0, -1)), ("right", (0, 1)), ("up", (-1, 0)))
_OPPOSITE = {"down": "up", "up": "down", "left": "right", "right": "left"}
_MAZE_FIELDS = ("wall", "start", "goal", "seen", "path", *(f"go_{name}" for name, _ in _DIRECTIONS))
_ALPHABET = "# SGo"


def maze_block() -> Block:
    """Compile a shortest-path wave, first-arrival pointers and path tracing.

    This demo uses a simpler rule than the paper's modulo-three maze: a
    cell writes its pointer once, at first discovery, to the first already
    seen neighbor in a fixed direction order. Each such pointer drops the
    BFS depth, so a second wave follows exactly one shortest path.
    """
    lookups = []
    rules = []
    earlier = {}
    for name, delta in _DIRECTIONS:
        incoming = f"go_{_OPPOSITE[name]}"
        lookups.append(Lookup(name, delta, ("seen", "path", incoming)))
        seen = f"{name}.seen"
        first = {"wall": -2, "seen": -2, seen: 2, **earlier}
        rules.append(Snap("seen", first, -0.5))
        rules.append(Snap(f"go_{name}", first, -0.5))
        earlier[seen] = -2
        rules.append(Snap("path", {f"{name}.path": 2, f"{name}.{incoming}": 2, "path": -2}, -2.5))
    return compile_block(_MAZE_FIELDS, lookups, rules)


def maze_embedding(lines: Sequence[str]) -> np.ndarray:
    """Tokenize a rectangular '# SG' board; no graph search in the tokenizer."""
    if not lines or not lines[0] or any(len(row) != len(lines[0]) for row in lines):
        raise ValueError("maze must be a nonempty rectangle")
    grid = np.array([list(line) for line in lines])
    if not np.isin(grid, list("# SG")).all() or (grid == "S").sum() != 1 or (grid == "G").sum() != 1:
        raise ValueError("maze needs only '# SG' symbols and exactly one S and G")
    x = np.zeros((*grid.shape, len(_MAZE_FIELDS)))
    x[:, :, :5] = np.stack((grid == "#", grid == "S", grid == "G", grid == "G", grid == "S"), axis=-1)
    return x


def maze_readout(state: np.ndarray) -> tuple[str, ...]:
    """Linear readout plus argmax; path-marked open cells print 'o'."""
    w = np.zeros((len(_MAZE_FIELDS), len(_ALPHABET)))
    w[0, 0], w[1, 2], w[2, 3], w[4, 4] = 3, 3, 3, 2
    labels = (state @ w + np.array([0, 1, 0, 0, 0])).argmax(axis=-1)
    return tuple("".join(_ALPHABET[i] for i in row) for row in labels)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("maze", type=Path, help="text grid with #, spaces, S and G")
    parser.add_argument("--backend", choices=("dense", "sparse"), default="sparse")
    parser.add_argument("--loops", type=int, help="default: twice the number of cells")
    parser.add_argument("--check-fixed-point", action="store_true", help="check readout at R, 2R and 4R")
    args = parser.parse_args(argv)
    try:
        x = maze_embedding(args.maze.read_text(encoding="utf-8").splitlines())
        block = maze_block()
        loops = 2 * x.shape[0] * x.shape[1] if args.loops is None else args.loops
        answer = maze_readout(run(block, x, loops, backend=args.backend))
        if args.check_fixed_point:
            for factor in (2, 4):
                if maze_readout(run(block, x, factor * loops, backend=args.backend)) != answer:
                    parser.error("maze readout does not agree at R, 2R and 4R")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print("\n".join(answer))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
