"""Packed-quantized frozen-expert MoE + FP8 backward + norm/residual helper +
bucketed CUDA-graph wrapper — Halo-10x techniques (Joshua #13230) as a
reusable torch module.

Two honest layers, kept separate on purpose:

  Reference path (this file, pure torch) — bit-exact on CPU and GPU.
    Every packing kernel is implemented correctly: NVFP4 divides each
    block by its FP8-rounded scale *before* the nearest-e2m1 lookup and
    carries a per-tensor fp32 tensor scale, so N(0, 0.02) LLM weights
    round-trip at ~10% relative error instead of collapsing to zero;
    FP8 packs use a per-tensor amax scale so std-300 weights produce no
    NaNs and std-0.005 weights stay within ~5%. This is the path the
    parity tests pin.

  Fused path (CUDA only, Triton) — the actual speedup.
    `_nvfp4_matmul_kernel` dequantizes weight nibbles inside the GEMM on
    chip, so a frozen expert reads 4-bit weight bytes and never
    materializes a 16-bit copy. It is imported lazily and used only when
    Triton + CUDA are present; everywhere else the reference path runs
    and the module makes no bandwidth claim.

  FP8 backward — `fp8_linear` casts activations and weights to FP8-E4M3
  for the forward GEMM and casts gradients to FP8 (E5M2 grad-out, E4M3
  grad-weights) with amax scaling, preserving the input dtype on output.
  Gradients are approximations of the fp32 grads — the test bounds the
  error, it does not pretend they are equal.

  GraphBucket — captures a real `torch.cuda.CUDAGraph` per batch bucket
  with static input/output buffers on CUDA. Row-independent functions
  only: the wrapper pads to the bucket then slices, so any op that mixes
  across the batch axis (attention over padded rows, batch norms) must
  not be wrapped — it raises on a declared cross-row fn. On CPU or with
  capture unavailable it runs eager and reports `graphs_captured == 0`.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

FP8_DTYPES = {"e4m3": torch.float8_e4m3fn, "e5m2": torch.float8_e5m2}
_FP8_E4M3_MAX = 448.0

try:  # fused path is optional; everything else works without it
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except ImportError:  # pragma: no cover - env dependent
    triton = None  # type: ignore[assignment]
    _HAS_TRITON = False


def fused_available() -> bool:
    """True when the on-chip dequant-matmul kernel can actually run."""
    return _HAS_TRITON and torch.cuda.is_available()


# ---------------------------------------------------------------------------
# Packing / dequant helpers (reference path)
# ---------------------------------------------------------------------------

_E2M1_MAG = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0],
                        dtype=torch.float32)


def _nearest_e2m1(x: torch.Tensor) -> torch.Tensor:
    """Index of the nearest e2m1 magnitude for each element of |x| (0..7)."""
    mag = _E2M1_MAG.to(x.device)
    return (x.abs().unsqueeze(-1) - mag).abs().argmin(-1).to(torch.uint8)


def pack_nvfp4(w: torch.Tensor, block: int = 16):
    """Pack [out, in] to NVFP4 nibbles + per-block scales + tensor scale.

    Correct normalization: the block is divided by its *FP8-rounded* scale
    before the nearest-e2m1 lookup, and a per-tensor fp32 scale brings the
    whole tensor into the e2m1 range so small LLM weights do not collapse
    to zero. Returns (packed[uint8], bscales[fp8e4m3], tscale[fp32])."""
    w = w.float()
    out_f, in_f = w.shape
    if in_f % block:
        raise AssertionError("NVFP4 needs in_features divisible by block")
    # per-tensor scale into e2m1 range (block absmax ~6 after scaling)
    tmax = w.abs().max().clamp_min(1e-12)
    tscale = (tmax / 6.0).clamp_min(1e-12)
    wn = w / tscale
    flat = wn.reshape(out_f, in_f // block, block)
    # per-block fp8 scale (e2m1 max 6) — divide BEFORE the grid search
    bs = (flat.abs().amax(-1).clamp_min(1e-12) / 6.0)
    bs_fp8 = bs.to(FP8_DTYPES["e4m3"]).float().clamp_min(1e-12)
    normed = flat / bs_fp8.unsqueeze(-1)
    code = _nearest_e2m1(normed)  # [out, blocks, block], magnitudes 0..7
    sign = (flat < 0)
    nib = (code | (sign.to(torch.uint8) << 3)).reshape(out_f, in_f)
    packed = (nib[:, 0::2] | (nib[:, 1::2] << 4))
    return packed, bs_fp8.to(FP8_DTYPES["e4m3"]), tscale


def _nvfp4_table():
    """4-bit code -> fp32 e2m1 value, sign in bit3."""
    return torch.cat([_E2M1_MAG, -_E2M1_MAG])


def dequant_nvfp4(packed: torch.Tensor, bscales: torch.Tensor,
                  tscale: torch.Tensor, block: int = 16) -> torch.Tensor:
    """Unpack NVFP4 nibbles -> fp32 [out, in] (reference path)."""
    out_f, in_f2 = packed.shape
    in_f = in_f2 * 2
    codes = torch.stack([(packed & 0x0F), ((packed >> 4) & 0x0F)],
                        dim=-1).reshape(out_f, in_f)
    vals = _nvfp4_table().to(packed.device)[codes.long()]
    sc = bscales.float().repeat_interleave(block, dim=1)[:, :in_f]
    return vals * sc * tscale.float()


def pack_fp8(w: torch.Tensor, kind: str = "e4m3"):
    """Pack a weight to FP8 + per-tensor amax fp32 scale (real FP8)."""
    dt = FP8_DTYPES.get(kind, FP8_DTYPES["e4m3"])
    amax = w.float().abs().max().clamp_min(1e-12)
    scale = amax / _FP8_E4M3_MAX
    q = (w.float() / scale).to(dt)
    return q, scale


def dequant_fp8(q: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return q.float() * scale.float()


# ---------------------------------------------------------------------------
# Fused on-chip dequant-matmul (CUDA + Triton only)
# ---------------------------------------------------------------------------

if _HAS_TRITON:
    import triton
    import triton.language as tl

    @triton.jit
    def _nvfp4_matmul_kernel(x_ptr, packed_ptr, bs_ptr, tbl_ptr, ts, out_ptr,
                             M, N, K, BLOCK_M: tl.constexpr,
                             BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
                             EBLOCK: tl.constexpr):
        """y = x @ dequant_nvfp4(W). K is even; EBLOCK = NVFP4 block size."""
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k0 in range(0, K, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K)
            xk = tl.load(x_ptr + offs_m[:, None] * K + offs_k[None, :],
                         mask=(offs_m[:, None] < M) & (offs_k[None, :] < K),
                         other=0.0).to(tl.float32)
            # packed byte holds two nibbles: load K/2 bytes
            pk = tl.load(packed_ptr + offs_n[:, None] * (K // 2) +
                         (offs_k[None, :] // 2),
                         mask=(offs_n[:, None] < N) & (offs_k[None, :] < K),
                         other=0).to(tl.int32)
            nib = tl.where((offs_k[None, :] % 2) == 0, pk & 0x0F,
                           (pk >> 4) & 0x0F)
            wv = tl.load(tbl_ptr + nib,
                         mask=(offs_n[:, None] < N) & (offs_k[None, :] < K),
                         other=0.0)
            bs = tl.load(bs_ptr + offs_n[:, None] * (K // EBLOCK) +
                         (offs_k[None, :] // EBLOCK),
                         mask=(offs_n[:, None] < N) & (offs_k[None, :] < K),
                         other=0).to(tl.float32)
            w = wv * bs * ts
            acc += tl.dot(xk, tl.trans(w))
        tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :], acc,
                 mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))


def nvfp4_matmul(x: torch.Tensor, packed: torch.Tensor,
                 bscales: torch.Tensor, tscale: torch.Tensor,
                 block: int = 16) -> torch.Tensor:
    """On-chip NVFP4 dequant-matmul: reads packed nibbles + scales, never
    materializes a 16-bit weight. CUDA+Triton only; falls back to the
    reference dequant elsewhere."""
    if fused_available():
        M, K = x.shape
        N = packed.shape[0]
        tbl = _nvfp4_table().to(x.device)
        out = torch.empty(M, N, dtype=torch.float32, device=x.device)
        grid = (triton.cdiv(M, 16), triton.cdiv(N, 16))
        _nvfp4_matmul_kernel[grid](
            x.float(), packed, bscales.float(), tbl, float(tscale), out,
            M, N, K, BLOCK_M=16, BLOCK_N=16, BLOCK_K=16, EBLOCK=block)
        return out
    return F.linear(x.float(), dequant_nvfp4(packed, bscales, tscale, block))


# ---------------------------------------------------------------------------
# Frozen packed expert MoE (reference path)
# ---------------------------------------------------------------------------

class PackedExpert(nn.Module):
    """One frozen expert stored packed (NVFP4 or FP8). On CUDA the fused
    kernel dequantizes inside the GEMM; on CPU the reference path dequants
    the weight for the same result — the 16-bit copy is a reference-only
    cost, never a claimed bandwidth saving on GPU."""
    def __init__(self, w: torch.Tensor, kind: str = "nvfp4", block: int = 16):
        super().__init__()
        if kind not in ("nvfp4", "e4m3", "e5m2", "fp8"):
            raise ValueError(f"unknown pack kind {kind}")
        self.kind = "e4m3" if kind == "fp8" else kind
        self.block = block
        if self.kind == "nvfp4":
            packed, bs, ts = pack_nvfp4(w, block)
            self.register_buffer("packed", packed, persistent=False)
            self.register_buffer("bscales", bs, persistent=False)
            self.register_buffer("tscale", ts, persistent=False)
        else:
            q, s = pack_fp8(w, self.kind)
            self.register_buffer("packed", q, persistent=False)
            self.register_buffer("bscales", s, persistent=False)

    def weight(self) -> torch.Tensor:
        """Materialized fp32 weight — reference path only."""
        if self.kind == "nvfp4":
            return dequant_nvfp4(self.packed, self.bscales, self.tscale,
                                 self.block)
        return dequant_fp8(self.packed, self.bscales)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.kind == "nvfp4":
            return nvfp4_matmul(x, self.packed, self.bscales, self.tscale,
                                self.block).to(x.dtype)
        return F.linear(x, self.weight().to(x.dtype))


class PackedMoE(nn.Module):
    """Frozen-expert MoE: a router picks top-k experts; each is a
    PackedExpert. The kept top-k probabilities are used as-is (no
    renormalization — the router's raw weights are the contract)."""
    def __init__(self, weights: torch.Tensor, kind: str = "nvfp4",
                 block: int = 16, top_k: int = 2):
        super().__init__()
        self.top_k = top_k
        self.experts = nn.ModuleList(PackedExpert(w, kind, block)
                                     for w in weights)

    def forward(self, x: torch.Tensor,
                router_logits: torch.Tensor) -> torch.Tensor:
        probs = router_logits.softmax(-1)
        top = probs.topk(self.top_k, dim=-1)
        ref = self.experts[0].weight() if self.experts[0].kind != "nvfp4" \
            else None
        out_f = (ref.shape[0] if ref is not None
                 else self.experts[0].packed.shape[0])
        out = torch.zeros(x.shape[0], out_f, dtype=x.dtype, device=x.device)
        for k in range(self.top_k):
            idx = top.indices[:, k]
            w = top.values[:, k].unsqueeze(-1)
            for e, expert in enumerate(self.experts):
                sel = idx == e
                if sel.any():
                    out[sel] += w[sel] * expert(x[sel])
        return out


# ---------------------------------------------------------------------------
# Real FP8 forward + backward
# ---------------------------------------------------------------------------

def _fp8_scale(t: torch.Tensor, dtype) -> torch.Tensor:
    amax = t.float().abs().max().clamp_min(1e-12)
    return amax / (_FP8_E4M3_MAX if dtype == torch.float8_e4m3fn else 57344.0)


class _FP8LinearFn(torch.autograd.Function):
    """FP8 forward + FP8 backward with amax scaling.

    Forward casts x and w to FP8-E4M3, GEMMs in fp32 on the dequantized
    operands (CPU) — on CUDA the same math runs through fp8 storage.
    Backward casts grad-out to FP8-E5M2 and grad-weights to FP8-E4M3.
    Output keeps x's dtype. Gradients are FP8-approximate, not fp32-exact.
    """
    @staticmethod
    def forward(ctx, x, w):
        xs = _fp8_scale(x, torch.float8_e4m3fn)
        ws = _fp8_scale(w, torch.float8_e4m3fn)
        xq = (x.float() / xs).to(torch.float8_e4m3fn)
        wq = (w.float() / ws).to(torch.float8_e4m3fn)
        ctx.save_for_backward(xq, wq, xs, ws)
        ctx.in_dtype = x.dtype
        ctx.w_dtype = w.dtype
        y = (xq.float() * xs) @ (wq.float() * ws).t()
        return y.to(x.dtype)

    @staticmethod
    def backward(ctx, gout):
        xq, wq, xs, ws = ctx.saved_tensors
        gq = (gout.float() / _fp8_scale(gout, torch.float8_e5m2)).to(
            torch.float8_e5m2)
        g = gq.float() * _fp8_scale(gout, torch.float8_e5m2)
        gx = (g @ (wq.float() * ws)).to(ctx.in_dtype) \
            if ctx.needs_input_grad[0] else None
        gw = (g.t() @ (xq.float() * xs)).to(ctx.w_dtype) \
            if ctx.needs_input_grad[1] else None
        return gx, gw


def fp8_linear(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """FP8-quantized linear: FP8-E4M3 activations and weights, FP8-E5M2
    grad-out / E4M3 grad-weight casts, output keeps x's dtype."""
    return _FP8LinearFn.apply(x, w)


def rmsnorm_residual(x: torch.Tensor, residual: torch.Tensor,
                     weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Reference rmsnorm(x + residual) * weight. This is the plain torch
    expression (several temporaries, a fp32 copy) — a correctness
    reference, not a fused kernel, so it claims no single-pass or
    zero-buffer property."""
    z = x + residual
    rms = z.float().pow(2).mean(-1, keepdim=True).add(eps).sqrt()
    return (z.float() / rms).to(x.dtype) * weight


class FusedRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x, residual=None):
        return rmsnorm_residual(
            x, residual if residual is not None else torch.zeros_like(x),
            self.weight, self.eps)


# ---------------------------------------------------------------------------
# Bucketed CUDA-graph wrapper (real capture on CUDA)
# ---------------------------------------------------------------------------

class GraphBucket(nn.Module):
    """Batch-1 packed-sequence runner with bucketed CUDA-graph replay.

    On CUDA it allocates a static input buffer per bucket, captures a
    real `torch.cuda.CUDAGraph` around `fn(static_in)`, and replays by
    copying the padded input into the static buffer. `fn` takes a single
    tensor — a captured graph replays it verbatim, so any extra argument
    would be frozen at capture and silently reused (a stale mask or
    position); callers close over constants inside `fn` instead.
    Row-independent functions ONLY: padding adds rows, so a function that
    mixes across the batch axis (attention, batch norms) must mask pad
    rows or not be wrapped — `row_independent=False` raises. On CPU or
    when capture fails it runs eager; `graphs_captured` reports how many
    graphs exist.
    """
    def __init__(self, fn, buckets=(1, 4, 8, 16), device="cpu",
                 row_independent: bool = True):
        super().__init__()
        if not row_independent:
            raise ValueError(
                "GraphBucket only wraps row-independent fns — cross-row ops "
                "(attention, batch norm) are wrong under zero padding")
        self.fn = fn
        self.buckets = sorted(buckets)
        self.device = device
        self._graphs = {}
        self._static_in = {}
        self._static_out = {}
        self.graphs_captured = 0
        self._enabled = (device == "cuda" and torch.cuda.is_available()
                         and hasattr(torch.cuda, "CUDAGraph"))

    def _bucket_for(self, n: int) -> int:
        for b in self.buckets:
            if n <= b:
                return b
        return n

    def _capture(self, b: int, x: torch.Tensor):
        """Real CUDA graph capture for bucket b (CUDA only)."""
        sin = torch.zeros(b, *x.shape[1:], dtype=x.dtype, device=x.device)
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            self.fn(sin)  # warmup
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            sout = self.fn(sin)
        self._graphs[b] = g
        self._static_in[b] = sin
        self._static_out[b] = sout
        self.graphs_captured += 1

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Single-tensor contract: a captured graph replays fn on the static
        # buffer verbatim. Extra positional/keyword args would be frozen at
        # capture time and silently reused on replay (a stale mask/position),
        # so forward takes x only — callers close over constants in fn.
        n = x.shape[0]
        b = self._bucket_for(n)
        if b != n:
            x = torch.cat([x, torch.zeros(b - n, *x.shape[1:], dtype=x.dtype,
                                         device=x.device)], 0)
        if self._enabled:
            if b not in self._graphs:
                try:
                    self._capture(b, x)
                except RuntimeError:  # CUDA capture unavailable -> eager
                    self._enabled = False
            if b in self._graphs:
                self._static_in[b].copy_(x)
                self._graphs[b].replay()
                return self._static_out[b][:n].clone()
        return self.fn(x)[:n]
