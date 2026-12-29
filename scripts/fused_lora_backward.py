"""BF16 low-rank autograd, fused FP32 factor accumulation, frozen FP8 blocks.

W is frozen. A and B are FP32 optimizer leaves, A/B GEMM operands are BF16.
CUDA fuses both factor GEMMs and their accumulation epilogue, without forming
B @ A or doing a separate add of each full factor gradient per microbatch.
Long reductions use a bounded split-M workspace. FP8 is E4M3FN *storage*, not
native FP8 arithmetic: dequantize 128×128 tiles inside the BF16 GEMM in both
the linear forward and input backward (including on Ampere).

Outside GradientWindow PyTorch receives ordinary factor gradients. The opt-in
window publishes FP32 buffers to .grad once, after all microbatches; use it
only in a single-device, single-stream loop with ordinary loss.backward().
It is not a replacement for DDP reducers, factor grad hooks, or autograd.grad.
No CUDA dependencies are needed for the CPU reference path.
"""
from __future__ import annotations

from contextlib import nullcontext
from contextvars import ContextVar
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch.autograd.function import once_differentiable
from torch.utils.checkpoint import checkpoint

try:
    import triton as tr
    import triton.language as tl
except ImportError:
    tr = tl = None

BLOCK = 128
_WINDOW = ContextVar("fused_lora_gradient_window", default=None)

if tr is not None:
    @tr.jit
    def _factor_epilogue(DA, DB, val, r, w, tile_a, R: tl.constexpr,
                         IN_FEATURES: tl.constexpr, OUT_FEATURES: tl.constexpr, ADD: tl.constexpr, scale):
        value = val * scale
        if tile_a:
            offset = r[:, None] * IN_FEATURES + w[None, :]
            mask = (r[:, None] < R) & (w[None, :] < IN_FEATURES)
            if ADD:
                value += tl.load(DA + offset, mask, 0.0)
            tl.store(DA + offset, value, mask)
        else:
            offset = w[None, :] * R + r[:, None]  # dB.T tile -> row-major dB
            mask = (r[:, None] < R) & (w[None, :] < OUT_FEATURES)
            if ADD:
                value += tl.load(DB + offset, mask, 0.0)
            tl.store(DB + offset, value, mask)

    @tr.jit(do_not_specialize=["M", "CHUNK"])
    def _factor_kernel(X, DY, Z, DZ, DA, DB, P, M, R: tl.constexpr, IN_FEATURES: tl.constexpr,
                       OUT_FEATURES: tl.constexpr, NT_A: tl.constexpr, N_W: tl.constexpr,
                       N_TILES: tl.constexpr, PARTS: tl.constexpr,
                       CHUNK, TR: tl.constexpr, TW: tl.constexpr, TM: tl.constexpr,
                       ADD: tl.constexpr, scale):
        tile = tl.program_id(0)
        part = tl.program_id(1)
        r = tile // N_W * TR + tl.arange(0, TR)
        col = tile % N_W
        tile_a = col < NT_A
        w = tl.where(tile_a, col, col - NT_A) * TW + tl.arange(0, TW)
        rn = tl.arange(0, TM)
        acc = tl.full((TR, TW), 0.0, tl.float32)
        # Exactly one CTA owns each tile per split. FP32 partials are reduced
        # in fixed split order; accumulation never races via atomics.
        for start in range(part * CHUNK, tl.minimum((part + 1) * CHUNK, M), TM):
            m = start + rn
            if tile_a:
                left = tl.load(DZ + m[None, :] * R + r[:, None], (r[:, None] < R) & (m[None, :] < M), 0)
                right = tl.load(X + m[:, None] * IN_FEATURES + w[None, :],
                                (m[:, None] < M) & (w[None, :] < IN_FEATURES), 0)
            else:
                left = tl.load(Z + m[None, :] * R + r[:, None], (r[:, None] < R) & (m[None, :] < M), 0)
                right = tl.load(DY + m[:, None] * OUT_FEATURES + w[None, :],
                                (m[:, None] < M) & (w[None, :] < OUT_FEATURES), 0)
            acc = tl.dot(left, right, acc)
        if PARTS == 1:
            _factor_epilogue(DA, DB, acc, r, w, tile_a, R, IN_FEATURES, OUT_FEATURES, ADD, scale)
        else:
            idx = (part * N_TILES + tile) * TR * TW + tl.arange(0, TR)[:, None] * TW + tl.arange(0, TW)[None, :]
            tl.store(P + idx, acc)

    @tr.jit
    def _reduce_factor_kernel(P, DA, DB, R: tl.constexpr, IN_FEATURES: tl.constexpr, OUT_FEATURES: tl.constexpr,
                              NT_A: tl.constexpr, N_W: tl.constexpr, N_TILES: tl.constexpr, PARTS: tl.constexpr,
                              TR: tl.constexpr, TW: tl.constexpr, ADD: tl.constexpr, scale):
        tile = tl.program_id(0)
        r = tile // N_W * TR + tl.arange(0, TR)
        col = tile % N_W
        tile_a = col < NT_A
        w = tl.where(tile_a, col, col - NT_A) * TW + tl.arange(0, TW)
        idx = tile * TR * TW + tl.arange(0, TR)[:, None] * TW + tl.arange(0, TW)[None, :]
        acc = tl.full((TR, TW), 0.0, tl.float32)
        for part in tl.static_range(PARTS):
            acc += tl.load(P + idx + part * N_TILES * TR * TW)
        _factor_epilogue(DA, DB, acc, r, w, tile_a, R, IN_FEATURES, OUT_FEATURES, ADD, scale)

    @tr.jit
    def _e4m3fn(raw):
        # Decode via integer bits rather than relying on an FP8 conversion
        # instruction or Triton FP8 pointer type on SM80.
        u = raw.to(tl.int32)
        exp = (u >> 3) & 15
        mant = u & 7
        normal = (((exp + 120) << 23) | (mant << 20)).to(tl.float32, bitcast=True)
        mag = tl.where(exp == 0, mant.to(tl.float32) * 0.001953125, normal)
        mag = tl.where((exp == 15) & (mant == 7), float("nan"), mag)
        return tl.where((u & 128) != 0, -mag, mag)

    @tr.jit(do_not_specialize=["M"])
    def _fp8_kernel(X, W, S, Y, M, IC: tl.constexpr, OC: tl.constexpr,
                    RED: tl.constexpr, COL: tl.constexpr, NS: tl.constexpr,
                    TRANSPOSE: tl.constexpr, SCALAR: tl.constexpr,
                    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
        mi, ni = tl.program_id(0), tl.program_id(1)
        m = mi * BM + tl.arange(0, BM)
        n = ni * BN + tl.arange(0, BN)
        k0 = tl.arange(0, BK)
        acc = tl.full((BM, BN), 0.0, tl.float32)
        for start in range(0, RED, BK):
            k = start + k0
            x = tl.load(X + m[:, None] * RED + k[None, :], (m[:, None] < M) & (k[None, :] < RED), 0)
            if TRANSPOSE:
                raw = tl.load(W + k[:, None] * IC + n[None, :], (k[:, None] < OC) & (n[None, :] < IC), 0)
                index = (start // 128) * NS + (ni * BN // 128)
            else:
                raw = tl.load(W + n[None, :] * IC + k[:, None], (k[:, None] < IC) & (n[None, :] < OC), 0)
                index = (ni * BN // 128) * NS + (start // 128)
            scale = tl.load(S if SCALAR else S + index)
            w = (_e4m3fn(raw) * scale).to(tl.bfloat16)
            acc = tl.dot(x, w, acc)
        tl.store(Y + m[:, None] * COL + n[None, :], acc, (m[:, None] < M) & (n[None, :] < COL))


def _cuda_require(x):
    if tr is None or torch.cuda.get_device_capability(x.device)[0] < 8:
        raise RuntimeError("fused LoRA requires Triton and a CUDA device with native BF16 (SM80 or newer)")


def factor_gradients(x, dy, z, dz, ga, gb, scale, *, add=False, backend="auto"):
    """Write/accumulate dA and dB, without scaling or upcasting full activations on CUDA."""
    if backend == "torch" or (backend == "auto" and not x.is_cuda):
        if not add:
            ga.zero_()
            gb.zero_()
        ga.addmm_(dz.T.float(), x.float(), alpha=scale)
        gb.addmm_(dy.T.float(), z.float(), alpha=scale)
        return
    if x.is_cuda:
        _cuda_require(x)
    elif backend != "triton" or tr is None:
        raise RuntimeError("Triton CPU use is only for explicit interpreter tests")
    m, i = x.shape
    o, r = gb.shape
    tile_r, tile_w, tile_m = min(32, max(16, tr.next_power_of_2(r))), 64, 32
    a_tiles = tr.cdiv(i, tile_w)
    width_tiles = a_tiles + tr.cdiv(o, tile_w)
    tiles = tr.cdiv(r, tile_r) * width_tiles
    parts = min(4, tr.cdiv(m, 1024))
    chunk = tr.cdiv(m, parts * tile_m) * tile_m
    scratch = torch.empty((parts, tiles, tile_r, tile_w), dtype=torch.float32,
                          device=x.device) if parts > 1 else ga
    with torch.cuda.device(x.device) if x.is_cuda else nullcontext():
        _factor_kernel[(tiles, parts)](x, dy, z, dz, ga, gb, scratch, m, r, i, o, a_tiles, width_tiles, tiles,
                                       parts, chunk, tile_r, tile_w, tile_m, add, scale, num_warps=4)
        if parts > 1:
            _reduce_factor_kernel[(tiles,)](scratch, ga, gb, r, i, o, a_tiles, width_tiles, tiles,
                                            parts, tile_r, tile_w, add, scale, num_warps=4)


def dequantize_e4m3(codes, scales):
    """Eager reference; not used for CUDA GEMMs on the fused path."""
    if scales.numel() != 1:
        rows = torch.arange(codes.shape[0], device=codes.device) // BLOCK
        cols = torch.arange(codes.shape[1], device=codes.device) // BLOCK
        scales = scales[rows[:, None], cols[None, :]]
    return (codes.float() * scales).to(torch.bfloat16)


def _fp8_mm(x, codes, scales, *, transpose, backend):
    if backend == "torch" or (backend == "auto" and not x.is_cuda):
        weight = dequantize_e4m3(codes, scales)
        return F.linear(x, weight.T if transpose else weight)
    if x.is_cuda:
        _cuda_require(x)
    elif tr is None:
        raise RuntimeError("Triton is required for interpreter tests")
    o, i = codes.shape
    red, col = (o, i) if transpose else (i, o)
    bm, bn, bk = 32, 64, 32
    y = torch.empty((x.shape[0], col), dtype=torch.bfloat16, device=x.device)
    with torch.cuda.device(x.device) if x.is_cuda else nullcontext():
        _fp8_kernel[(tr.cdiv(x.shape[0], bm), tr.cdiv(col, bn))](
            x.contiguous(), codes.view(torch.uint8), scales, y, x.shape[0], i, o, red, col, tr.cdiv(i, BLOCK),
            transpose, scales.numel() == 1, bm, bn, bk, num_warps=4,
        )
    return y


class _FrozenFP8(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, codes, scales, backend):
        ctx.backend = backend
        ctx.save_for_backward(codes, scales)
        y = _fp8_mm(x.reshape(-1, x.shape[-1]), codes, scales, transpose=False, backend=backend)
        return y.reshape(*x.shape[:-1], codes.shape[0])

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        codes, scales = ctx.saved_tensors
        dx = _fp8_mm(grad.reshape(-1, grad.shape[-1]), codes, scales, transpose=True, backend=ctx.backend)
        return dx.reshape(*grad.shape[:-1], codes.shape[1]), None, None, None


def frozen_fp8_linear(x, codes, scales, *, backend="auto"):
    """Contiguous immutable E4M3FN weights, FP32 scalar or [ceil(out/128), ceil(in/128)] scales."""
    shape = tuple((size + BLOCK - 1) // BLOCK for size in codes.shape)
    if (x.dtype != torch.bfloat16 or codes.dtype != torch.float8_e4m3fn or scales.dtype != torch.float32
            or codes.requires_grad or scales.requires_grad or codes.ndim != 2 or not codes.is_contiguous()
            or not scales.is_contiguous() or codes.shape[1] != x.shape[-1]
            or (scales.numel() != 1 and tuple(scales.shape) != shape) or x.device != codes.device
            or x.device != scales.device):
        raise ValueError("frozen FP8 linear expects contiguous E4M3FN weights and matching FP32 128² block scales")
    return _FrozenFP8.apply(x, codes, scales, backend)


@dataclass
class _Slot:
    a: torch.Tensor
    b: torch.Tensor
    da: torch.Tensor | None = None
    db: torch.Tensor | None = None


class GradientWindow:
    """One optimizer window for local fused factors. Publish gradients on clean exit only."""

    def __init__(self, factors):
        self.factors = tuple(factors)
        self.slots = {}
        self.active = False

    def __enter__(self):
        if self.active or _WINDOW.get() is not None:
            raise RuntimeError("fused gradient windows cannot overlap")
        leaves = [p for pair in self.factors for p in pair]
        if not leaves or any(p.grad is not None or not p.is_leaf or p.dtype != torch.float32 or
                             p.device != leaves[0].device or not p.requires_grad for p in leaves):
            raise ValueError("clear gradients first; a window expects trainable FP32 leaves on one device")
        if len({id(p) for p in leaves}) != len(leaves):
            raise ValueError("a factor pair can be reused, but declare each leaf once per window")
        self.stream = torch.cuda.current_stream(leaves[0].device) if leaves[0].is_cuda else None
        self.slots = {(id(a), id(b)): _Slot(a, b) for a, b in self.factors}
        self.active = True
        self.token = _WINDOW.set(self)
        return self

    def __exit__(self, typ, _error, _tb):
        _WINDOW.reset(self.token)
        self.active = False
        if typ is None:
            if any(slot.a.grad is not None or slot.b.grad is not None for slot in self.slots.values()):
                raise RuntimeError("fused factors also received ordinary gradients in this window")
            for slot in self.slots.values():
                slot.a.grad, slot.b.grad = slot.da, slot.db
        self.slots.clear()

    def buffers(self, key):
        if not self.active:
            raise RuntimeError("fused backward must run in its active gradient window and CUDA stream")
        slot = self.slots[key]
        if slot.a.is_cuda and torch.cuda.current_stream(slot.a.device) != self.stream:
            raise RuntimeError("fused backward must run in its active gradient window and CUDA stream")
        add = slot.da is not None
        if not add:
            slot.da, slot.db = torch.empty_like(slot.a), torch.empty_like(slot.b)
        return slot.da, slot.db, add


class _LoRA(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, base, a, b, scale, recompute, window, backend):
        x2 = x.reshape(-1, a.shape[1]).contiguous()
        ab, bb = a.to(torch.bfloat16), b.to(torch.bfloat16)
        z = F.linear(x2, ab)
        ctx.save_for_backward(x2, a, b, z if not recompute else None)
        # Checkpoint replay/saved-tensor hooks may unpack new Python wrappers.
        # Route gradients by the optimizer leaves registered at forward time.
        ctx.window_key = (id(a), id(b)) if window is not None else None
        ctx.scale, ctx.window, ctx.backend, ctx.xshape = scale, window, backend, x.shape
        return torch.addmm(base.reshape(-1, b.shape[0]), z, bb.T, alpha=scale).reshape_as(base)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        x, a, b, z = ctx.saved_tensors
        need_x, need_base, need_a, need_b, *_ = ctx.needs_input_grad
        dy = grad.reshape(-1, b.shape[0]).contiguous()
        dz = F.linear(dy, b.to(torch.bfloat16).T).contiguous() if need_a or need_x or need_b else None
        dx = (torch.addmm(x.new_empty(()), dz, a.to(torch.bfloat16), beta=0, alpha=ctx.scale)
              .reshape(ctx.xshape) if need_x else None)
        da = db = None
        if need_a or need_b:
            if z is None:
                z = F.linear(x, a.to(torch.bfloat16))
            if ctx.window is not None:
                ga, gb, add = ctx.window.buffers(ctx.window_key)
            else:
                ga, gb, add = torch.empty_like(a), torch.empty_like(b), False
            factor_gradients(x, dy, z, dz, ga, gb, ctx.scale, add=add, backend=ctx.backend)
            if ctx.window is None:
                da, db = ga if need_a else None, gb if need_b else None
        return dx, grad if need_base else None, da, db, None, None, None, None


def fused_lora_add(x, base, a, b, scale, *, recompute_rank=False, backend="auto"):
    """Add a low-rank adapter to a BF16 projection on the same device."""
    if (x.dtype != torch.bfloat16 or base.dtype != torch.bfloat16 or a.dtype != torch.float32
            or b.dtype != torch.float32 or not a.is_contiguous() or not b.is_contiguous()
            or x.shape[:-1] != base.shape[:-1] or a.shape != (b.shape[1], x.shape[-1])
            or b.shape[0] != base.shape[-1]):
        raise ValueError("fused LoRA expects shaped BF16 activations and contiguous FP32 factors")
    window = _WINDOW.get()
    if window is not None and (id(a), id(b)) not in window.slots:
        window = None
    return _LoRA.apply(x, base, a, b, scale, recompute_rank, window, backend)


def checkpoint_block(block, *args, enabled=True, **kwargs):
    """Checkpoint a selected activation-heavy block, preserving dropout RNG.

    Non-reentrant replay works when the input is from frozen embeddings but
    the block has LoRA leaves. The replay only reconstructs saved tensors;
    the custom backward still accumulates each microbatch once.
    """
    if enabled and torch.is_grad_enabled():
        return checkpoint(block, *args, use_reentrant=False, preserve_rng_state=True, **kwargs)
    return block(*args, **kwargs)
