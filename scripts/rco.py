"""RCO mixed-precision allocation (arXiv:2605.00649), independent of the weight codec.

Keep small allocation logits on CPU in float64. The supplied codec runs on each
weight's device. Costs count payload bits, not container headers or scale tables.
"""
from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

_DENSE_MAX_WIDTH = 262_144
_DENSE_MAX_CELLS = 4_000_000


def _project(vector: Tensor, normal: Tensor) -> None:
    squared_norm = normal.square().sum()
    if not (torch.isfinite(squared_norm) and squared_norm > 0):
        raise ArithmeticError("the RCO budget has no usable normal")
    vector.sub_(normal * ((vector * normal).sum() / squared_norm))


@dataclass(frozen=True)
class _DenseWindow:
    base: int
    stride: int
    width: int
    size: int
    # (k, dst_slice, src_slice, count, dst_step, dst_start, dst_stop)
    slices: tuple[tuple[int, slice, slice, int, int, int, int], ...]


@dataclass(frozen=True)
class _DensePlan:
    order: tuple[int, ...]
    u_bits: tuple[int, ...]
    u_target: int
    windows: tuple[_DenseWindow, ...]
    max_width: int
    total_cells: int
    k_scalars: tuple[np.generic, ...]
    choice_dtype: type[np.unsignedinteger]
    uniform_binary: tuple[int, int] | None  # (k_lo, k_hi) when K == 2 and all reduced sizes == 1


@dataclass(frozen=True)
class _SparsePlan:
    order: tuple[int, ...]
    u_sizes: tuple[int, ...]
    u_bits: tuple[int, ...]
    u_target: int
    # (lo, hi, suffix_gcd)
    bounds: tuple[tuple[int, int, int], ...]


def _measure_order(
    raw_us: list[int],
    order: tuple[int, ...],
    u_high: int,
    u_target: int,
    total_max: int,
) -> tuple[int, int, list[tuple[int, int, int, int, int]]]:
    """Compute exact CRT front/suffix-GCD lattice bounds for one item permutation.

    At step i, any cost c reachable from items 0..i and able to reach u_target
    using items i+1..n-1 satisfies c == 0 (mod F_i) and c == u_target (mod G_i),
    where F_i = gcd(us[0..i]) and G_i = gcd(us[i+1..n-1]). Because gcd(*us) == 1,
    gcd(F_i, G_i) == 1, so valid states form a single arithmetic progression with
    stride F_i * G_i.
    """
    n = len(order)
    us = [raw_us[i] for i in order]
    prefix_gcd = [0] * n
    g = 0
    for i, s in enumerate(us):
        g = math.gcd(g, s)
        prefix_gcd[i] = g
    suffix_gcd = [0] * n
    g = 0
    for i in range(n - 1, -1, -1):
        suffix_gcd[i] = g
        g = math.gcd(g, us[i])

    prefix = 0
    suffix = total_max
    total_cells = 0
    max_width = 1
    ranges: list[tuple[int, int, int, int, int]] = []
    for i, s in enumerate(us):
        span = s * u_high
        prefix += span
        suffix -= span
        lo = max(0, u_target - suffix)
        hi = min(u_target, prefix)
        if i == n - 1:
            stride = 1
            base = u_target
            top = u_target
        else:
            fi, gi = prefix_gcd[i], suffix_gcd[i]
            stride = fi * gi
            rem = ((u_target % gi) * pow(fi, -1, gi) % gi) * fi if gi > 1 else 0
            base = lo + (rem - lo) % stride
            top = hi - (hi - rem) % stride
        if base > top:
            raise ValueError("no discrete assignment meets the exact budget")
        width = (top - base) // stride + 1
        total_cells += width
        if width > max_width:
            max_width = width
        ranges.append((base, stride, width, s, suffix_gcd[i]))
    return total_cells, max_width, ranges


def _build_knapsack_plan(
    sizes: tuple[int, ...],
    bits: tuple[int, ...],
    budget: int,
) -> _DensePlan | _SparsePlan:
    """Factor out exact GCD/shift structure, pick the tightest lattice order, and verify feasibility."""
    low = min(bits)
    db = [b - low for b in bits]
    g_size = math.gcd(*sizes)
    g_bit = math.gcd(*(d for d in db if d))
    step_gcd = g_size * g_bit
    target_raw = budget - low * sum(sizes)
    if target_raw < 0 or target_raw % step_gcd != 0:
        raise ValueError("no discrete assignment meets the exact budget")

    raw_us = [s // g_size for s in sizes]
    u_bits = tuple(d // g_bit for d in db)
    u_target = target_raw // step_gcd
    u_high = max(u_bits)
    n = len(raw_us)
    total_max = sum(raw_us) * u_high

    # Uniform-size binary menu: every feasible solution selects exactly u_target
    # groups at the higher bit width. Feasibility is already guaranteed because
    # 0 < u_target < n.
    uniform_binary: tuple[int, int] | None = None
    if len(u_bits) == 2 and all(s == 1 for s in raw_us):
        uniform_binary = (u_bits.index(0), u_bits.index(1))

    counts = Counter(raw_us)
    candidates: list[tuple[int, ...]] = [tuple(range(n))]
    if len(counts) > 1:
        for cand in (
            tuple(sorted(range(n), key=lambda i: (counts[raw_us[i]] * raw_us[i], raw_us[i], i))),
            tuple(sorted(range(n), key=lambda i: (raw_us[i], counts[raw_us[i]], i))),
            tuple(sorted(range(n), key=lambda i: (-raw_us[i], -counts[raw_us[i]], i))),
        ):
            if cand not in candidates:
                candidates.append(cand)

    best_choice: tuple[int, int, tuple[int, ...], list[tuple[int, int, int, int, int]]] | None = None
    for order in candidates:
        total_cells, max_width, ranges = _measure_order(raw_us, order, u_high, u_target, total_max)
        if best_choice is None or (total_cells, max_width) < (best_choice[0], best_choice[1]):
            best_choice = (total_cells, max_width, order, ranges)
    assert best_choice is not None
    total_cells, max_width, order, ranges = best_choice

    if max_width > _DENSE_MAX_WIDTH or total_cells > _DENSE_MAX_CELLS:
        us = tuple(raw_us[i] for i in order)
        bounds = tuple((base, base + (width - 1) * stride, gi) for base, stride, width, _s, gi in ranges)
        # Verify exact discrete feasibility in reduced units before returning.
        frontier = {0}
        for s, (lo, hi, gi) in zip(us, bounds):
            nxt: set[int] = set()
            for spent in frontier:
                for b in u_bits:
                    c = spent + s * b
                    if lo <= c <= hi and (gi <= 1 or (u_target - c) % gi == 0):
                        nxt.add(c)
            if not nxt:
                raise ValueError("no discrete assignment meets the exact budget")
            frontier = nxt
        if u_target not in frontier:
            raise ValueError("no discrete assignment meets the exact budget")
        return _SparsePlan(order, us, u_bits, u_target, bounds)

    # Precompute exact strided slice transitions between consecutive lattices.
    prev_base, prev_stride, prev_w = 0, 1, 1
    windows: list[_DenseWindow] = []
    for base, stride, width, s, _gi in ranges:
        top = base + (width - 1) * stride
        step_gcd_s = math.gcd(prev_stride, stride)
        lcm_s = (prev_stride // step_gcd_s) * stride
        step_prev = lcm_s // prev_stride
        step_curr = lcm_s // stride
        inv_prev = pow(prev_stride // step_gcd_s, -1, stride // step_gcd_s) if stride > step_gcd_s else 0
        slices: list[tuple[int, slice, slice, int, int, int, int]] = []
        for k, b in enumerate(u_bits):
            delta = s * b
            rhs = base - prev_base - delta
            if rhs % step_gcd_s != 0:
                continue
            j_prev0 = ((rhs // step_gcd_s) * inv_prev) % step_prev
            c0 = prev_base + j_prev0 * prev_stride + delta
            if c0 < base:
                adv = (base - c0 + lcm_s - 1) // lcm_s
                j_prev0 += adv * step_prev
                c0 += adv * lcm_s
            if j_prev0 >= prev_w or c0 > top:
                continue
            j_curr0 = (c0 - base) // stride
            cnt = min((prev_w - 1 - j_prev0) // step_prev + 1, (width - 1 - j_curr0) // step_curr + 1)
            if cnt <= 0:
                continue
            dstop = j_curr0 + cnt * step_curr
            slices.append((
                k,
                slice(j_curr0, dstop, step_curr),
                slice(j_prev0, j_prev0 + cnt * step_prev, step_prev),
                cnt,
                step_curr,
                j_curr0,
                dstop,
            ))
        if not slices:
            raise ValueError("no discrete assignment meets the exact budget")
        windows.append(_DenseWindow(base, stride, width, s, tuple(slices)))
        prev_base, prev_stride, prev_w = base, stride, width

    # Exact reachability verification over the precomputed lattice slices.
    if uniform_binary is None:
        reach = np.ones(1, dtype=np.bool_)
        for win in windows:
            nxt_reach = np.zeros(win.width, dtype=np.bool_)
            for _k, dsl, ssl, _cnt, _dstep, _ds, _de in win.slices:
                nxt_reach[dsl] |= reach[ssl]
            reach = nxt_reach
        if not bool(reach[0]):
            raise ValueError("no discrete assignment meets the exact budget")

    choice_dtype: type[np.unsignedinteger] = (
        np.uint8 if len(u_bits) <= 256 else np.uint16 if len(u_bits) <= 65536 else np.uint32
    )
    k_scalars = tuple(choice_dtype(k) for k in range(len(u_bits)))
    return _DensePlan(
        order=order,
        u_bits=u_bits,
        u_target=u_target,
        windows=tuple(windows),
        max_width=max_width,
        total_cells=total_cells,
        k_scalars=k_scalars,
        choice_dtype=choice_dtype,
        uniform_binary=uniform_binary,
    )


def _solve_dense(plan: _DensePlan, scores_np: np.ndarray) -> list[int]:
    """Vectorized ping-pong DP over the CRT-compressed lattice."""
    if plan.uniform_binary is not None and np.isfinite(scores_np).all():
        k_lo, k_hi = plan.uniform_binary
        n = len(plan.order)
        m = plan.u_target
        with np.errstate(over="ignore"):
            gain = scores_np[:, k_hi] - scores_np[:, k_lo]
        if np.isfinite(gain).all():
            pivot = np.partition(gain, n - m)[n - m]
            above = np.flatnonzero(gain > pivot)
            ties = np.flatnonzero(gain == pivot)[: m - above.size]
            res = [k_lo] * n
            for idx in above.tolist():
                res[idx] = k_hi
            for idx in ties.tolist():
                res[idx] = k_hi
            return res

    max_w = plan.max_width
    dp_cur = np.empty(max_w, dtype=np.float64)
    dp_nxt = np.empty(max_w, dtype=np.float64)
    cand = np.empty(max_w, dtype=np.float64)
    mask_buf = np.empty(max_w, dtype=np.bool_)
    dp_cur[0] = 0.0

    choices_flat = np.empty(plan.total_cells, dtype=plan.choice_dtype)
    offsets = [0] * len(plan.windows)
    k_scalars = plan.k_scalars
    pos = 0

    for idx_pos, win in enumerate(plan.windows):
        offsets[idx_pos] = pos
        w = win.width
        ch = choices_flat[pos : pos + w]
        pos += w
        row = scores_np[plan.order[idx_pos]]
        b_view = dp_nxt[:w]
        first = True
        for k, dsl, ssl, cnt, dstep, ds, de in win.slices:
            rk = float(row[k])
            if first and dstep == 1 and math.isfinite(rk):
                if ds > 0:
                    b_view[:ds] = -np.inf
                if de < w:
                    b_view[de:] = -np.inf
                np.add(dp_cur[ssl], rk, out=b_view[dsl])
                ch[dsl] = k_scalars[k]
                first = False
            else:
                if first:
                    b_view.fill(-np.inf)
                    first = False
                c_view = cand[:cnt]
                np.add(dp_cur[ssl], rk, out=c_view)
                b_sl = b_view[dsl]
                m_view = mask_buf[:cnt]
                np.greater(c_view, b_sl, out=m_view)
                np.copyto(b_sl, c_view, where=m_view)
                np.copyto(ch[dsl], k_scalars[k], where=m_view)
        dp_cur, dp_nxt = dp_nxt, dp_cur

    if not (float(dp_cur[0]) > -math.inf):
        raise ValueError("no discrete assignment meets the exact budget")

    cost = plan.u_target
    res = [0] * len(plan.order)
    u_bits = plan.u_bits
    for idx_pos in range(len(plan.windows) - 1, -1, -1):
        win = plan.windows[idx_pos]
        k = int(choices_flat[offsets[idx_pos] + (cost - win.base) // win.stride])
        res[plan.order[idx_pos]] = k
        cost -= win.size * u_bits[k]
    return res


def _solve_sparse(plan: _SparsePlan, scores_np: np.ndarray) -> list[int]:
    """Exact GCD- and suffix-residue-pruned sparse fallback for huge coprime domains."""
    u_bits = plan.u_bits
    u_target = plan.u_target
    frontier: dict[int, float] = {0: 0.0}
    history: list[dict[int, int]] = []
    for idx_pos, (s, (lo, hi, gi)) in enumerate(zip(plan.u_sizes, plan.bounds)):
        row = scores_np[plan.order[idx_pos]].tolist()
        best: dict[int, float] = {}
        choices: dict[int, int] = {}
        for spent, score in frontier.items():
            for k, b in enumerate(u_bits):
                cost = spent + s * b
                if lo <= cost <= hi and (gi <= 1 or (u_target - cost) % gi == 0):
                    value = score + row[k]
                    if value > best.get(cost, -math.inf):
                        best[cost] = value
                        choices[cost] = k
        if not best:
            raise ValueError("no discrete assignment meets the exact budget")
        history.append(choices)
        frontier = best

    if u_target not in history[-1]:
        raise ValueError("no discrete assignment meets the exact budget")
    cost = u_target
    res = [0] * len(plan.order)
    for idx_pos in range(len(plan.order) - 1, -1, -1):
        k = history[idx_pos][cost]
        res[plan.order[idx_pos]] = k
        cost -= plan.u_sizes[idx_pos] * u_bits[k]
    return res


class RCO:
    """One shared bit-width menu, one group per tensor, one exact integer bit budget."""

    def __init__(self, sizes: Sequence[int], bits: Sequence[int], budget: int, *, lr: float = 0.01):
        if not sizes or any(type(n) is not int or n <= 0 for n in sizes):
            raise ValueError("expected positive integer group sizes")
        if len(set(bits)) < 2 or len(set(bits)) != len(bits) or any(type(b) is not int or b < 0 for b in bits):
            raise ValueError("expected at least two distinct nonnegative integer costs")
        total = sum(sizes)
        if type(budget) is not int or not min(bits) * total < budget < max(bits) * total:
            raise ValueError("expected an integer budget strictly inside the cost range")
        if not math.isfinite(lr) or lr <= 0:
            raise ValueError("expected a finite positive learning rate")
        self.sizes = tuple(sizes)
        self.bits = tuple(bits)
        self.budget = budget
        self._cost = torch.tensor(bits, dtype=torch.float64)
        self._size = torch.tensor(sizes, dtype=torch.float64)[:, None]
        self._cost_np = np.asarray(bits, dtype=np.float64)
        self._size_np = np.asarray(sizes, dtype=np.float64)
        self.logits = torch.nn.Parameter(torch.zeros(len(sizes), len(bits), dtype=torch.float64))
        self._plan = _build_knapsack_plan(self.sizes, self.bits, self.budget)
        self._retract()
        self.optimizer = torch.optim.Adam([self.logits], lr=lr)

    def _indices(self, scores: Tensor) -> list[int]:
        """Exact multiple-choice knapsack over the precomputed CRT-compressed cost lattice."""
        if scores.ndim != 2 or scores.shape != (len(self.sizes), len(self.bits)):
            raise ValueError(
                f"expected scores of shape {(len(self.sizes), len(self.bits))}, got {tuple(scores.shape)}"
            )
        scores_np = scores.detach().to(device="cpu", dtype=torch.float64).numpy()
        if isinstance(self._plan, _DensePlan):
            return _solve_dense(self._plan, scores_np)
        return _solve_sparse(self._plan, scores_np)

    def assignment(self) -> list[int]:
        """Return the deterministic export costs in input order."""
        return [self.bits[i] for i in self._indices(self.logits)]

    def _normal(self) -> Tensor:
        p = self.logits.softmax(-1)
        return self._size * p * (self._cost - (p * self._cost).sum(-1, keepdim=True))

    def _retract_shift_cpu(self, lo: float, hi: float, tol: float) -> float:
        """Safeguarded Newton-bisection on the monotone expected-cost root in float64."""
        logits = self.logits.detach().numpy()
        cost = self._cost_np
        size = self._size_np
        budget = float(self.budget)
        shift = 0.0
        prev_abs_err: float | None = None
        newton_streak = 0
        for _ in range(128):
            z = logits + shift * cost
            z -= z.max(axis=1, keepdims=True)
            probs = np.exp(z)
            probs /= probs.sum(axis=1, keepdims=True)
            mean_c = probs @ cost
            error = float(size @ mean_c) - budget
            abs_err = abs(error)
            if abs_err <= tol:
                return shift
            if error < 0.0:
                lo = shift
            else:
                hi = shift
            diff = cost - mean_c[:, None]
            var_c = (probs * (diff * diff)).sum(axis=1)
            deriv = float(size @ var_c)
            if (
                deriv > 0.0
                and math.isfinite(deriv)
                and (prev_abs_err is None or abs_err <= 0.5 * prev_abs_err or newton_streak < 2)
            ):
                cand = shift - error / deriv
                if lo < cand < hi:
                    shift = cand
                    prev_abs_err = abs_err
                    newton_streak += 1
                    continue
            shift = 0.5 * (lo + hi)
            prev_abs_err = abs_err
            newton_streak = 0
        raise ArithmeticError("could not retract logits to the requested budget")

    def _retract_shift_torch(self, lo: float, hi: float, tol: float) -> float:
        """Device-generic safeguarded Newton-bisection for non-CPU logits."""
        cost = self._cost.to(self.logits.device)
        size = self._size[:, 0].to(self.logits.device)
        budget = float(self.budget)
        shift = 0.0
        prev_abs_err: float | None = None
        newton_streak = 0
        for _ in range(128):
            probs = (self.logits + shift * cost).softmax(-1)
            mean_c = (probs * cost).sum(-1)
            error = float((size * mean_c).sum()) - budget
            abs_err = abs(error)
            if abs_err <= tol:
                return shift
            if error < 0.0:
                lo = shift
            else:
                hi = shift
            diff = cost - mean_c[:, None]
            var_c = (probs * diff.square()).sum(-1)
            deriv = float((size * var_c).sum())
            if (
                deriv > 0.0
                and math.isfinite(deriv)
                and (prev_abs_err is None or abs_err <= 0.5 * prev_abs_err or newton_streak < 2)
            ):
                cand = shift - error / deriv
                if lo < cand < hi:
                    shift = cand
                    prev_abs_err = abs_err
                    newton_streak += 1
                    continue
            shift = 0.5 * (lo + hi)
            prev_abs_err = abs_err
            newton_streak = 0
        raise ArithmeticError("could not retract logits to the requested budget")

    @torch.no_grad()
    def _retract(self) -> None:
        # Integer costs differ by at least one. These shifts dominate even the widest logit gap.
        tol = self.budget * 1e-13
        if self.logits.device.type == "cpu" and self.logits.dtype == torch.float64:
            logits_np = self.logits.detach().numpy()
            hi = float(logits_np.max() - logits_np.min()) + 64.0
            if not math.isfinite(hi):
                raise ArithmeticError("could not retract logits to the requested budget")
            shift = self._retract_shift_cpu(-hi, hi, tol)
            self.logits.add_(self._cost, alpha=shift)
        else:
            hi = float(self.logits.max() - self.logits.min()) + 64.0
            if not math.isfinite(hi):
                raise ArithmeticError("could not retract logits to the requested budget")
            shift = self._retract_shift_torch(-hi, hi, tol)
            self.logits.add_(self._cost.to(self.logits.device), alpha=shift)

    def step(self, loss: Tensor) -> None:
        """Project the loss gradient, take an Adam step, retract, then transport the first moment."""
        if loss.ndim or not torch.isfinite(loss) or not loss.requires_grad:
            raise ValueError("expected a finite differentiable scalar loss")
        grad, = torch.autograd.grad(loss, self.logits)
        if not torch.isfinite(grad).all():
            raise ValueError("nonfinite compression gradient")
        with torch.no_grad():
            self.logits.grad = grad.clone()
            _project(self.logits.grad, self._normal())
            self.optimizer.step()
            self._retract()
            _project(self.optimizer.state[self.logits]["exp_avg"], self._normal())

    def compress(self, weights: Sequence[Tensor], codec: Callable[[Tensor, int], Tensor], *,
                 temperature: float = 0, generator: torch.Generator | None = None) -> list[Tensor]:
        """Apply an exact-budget choice with a straight-through gradient through the soft allocation.

        codec(weight, cost) returns a dequantized candidate of the same shape. Use
        torch.no_grad() for export to evaluate only the selected candidate per group.
        """
        if tuple(w.numel() for w in weights) != self.sizes:
            raise ValueError("weight sizes do not match the RCO groups")
        if not math.isfinite(temperature) or temperature < 0:
            raise ValueError("expected a finite nonnegative temperature")
        scores = self.logits
        if temperature:
            noise = torch.empty_like(scores).exponential_(generator=generator).log_()
            scores = scores - temperature * noise
        indices = self._indices(scores)

        def candidate(weight, bit):
            result = codec(weight, bit)
            if result.shape != weight.shape:
                raise ValueError("the codec must preserve the weight shape")
            return result

        if not torch.is_grad_enabled():
            return [candidate(w, self.bits[i]) for w, i in zip(weights, indices)]
        soft = scores.softmax(-1)
        gates = soft - soft.detach()
        gates[range(len(weights)), indices] += 1
        return [sum(g * candidate(w, b) for g, b in zip(row.to(w), self.bits)) for w, row in zip(weights, gates)]
