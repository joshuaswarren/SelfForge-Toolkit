"""Training primitives and a separate OPT-IN approximate FP8 SqrtV AdamW.

Exact section: loss slicing, activation recomputation, checkpoint planning,
and lossless FP32 storage as BF16 high bits plus INT16 remainder bits.
CPU tests verify specific shapes and dtypes, not universal GPU bit parity.
Shape-dependent GEMM and reduction algorithms can change rounding: on
the CPU fixtures the scored-row logits and weight/hidden gradients
match bitwise, while the mean loss and bias gradient match to a tight
tolerance because the full and sliced reductions use different shapes.
The batch planner does not execute fused kernels or promise GPU speedups.

Approximate section: FP8SqrtVAdamW quantizes first moments and square roots
of second moments. It requires allow_approximate=True. This changes training
trajectories. No convergence, speed, or VRAM-halving claim is made.
"""
from __future__ import annotations

import gc
import math
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

_IGNORE = -100
_SMALL_TENSOR_MAX = 262_144  # small-tensor planning threshold


# ---------------------------------------------------------------------------
# 1. Scored-position-only LM-head slicing


def scored_lm_head_loss(
    hidden: torch.Tensor,
    lm_weight: torch.Tensor,
    labels: torch.Tensor,
    bias: torch.Tensor | None = None,
    ignore_index: int = _IGNORE,
) -> torch.Tensor:
    """Cross-entropy over scored positions only.

    ``hidden`` is ``[B, T, H]`` (or ``[T, H]``), ``labels`` is aligned to
    positions and already shifted by the caller. Rows whose label is
    ``ignore_index`` never reach the GEMM; kept rows compute the same
    logits as the full projection — bitwise, tested on the fixture shapes
    (with and without a bias).
    The scalar mean need not be bitwise-stable against ``full_lm_head_loss``:
    the full path reduces over a padded row set. Tests bound that
    floating-point difference and pin the per-row losses
    and gradients bitwise. With no scored position the loss is 0, with
    zero gradients; the full projection's mean over nothing is NaN there.
    """
    flat_hidden = hidden.reshape(-1, hidden.size(-1))
    flat_labels = labels.reshape(-1)
    mask = flat_labels != ignore_index
    logits = F.linear(flat_hidden[mask], lm_weight, bias).float()
    if not mask.any():
        return logits.sum()  # sum of no rows: 0, still connected to every input
    return F.cross_entropy(logits, flat_labels[mask], ignore_index=ignore_index)


def full_lm_head_loss(
    hidden: torch.Tensor,
    lm_weight: torch.Tensor,
    labels: torch.Tensor,
    bias: torch.Tensor | None = None,
    ignore_index: int = _IGNORE,
) -> torch.Tensor:
    """The unoptimized reference: full projection, masked loss."""
    logits = F.linear(hidden, lm_weight, bias).float()
    return F.cross_entropy(logits.view(-1, logits.size(-1)), labels.view(-1), ignore_index=ignore_index)


# ---------------------------------------------------------------------------
# 2. MLP-down-first selective projection caching


class CheckpointedSwiGLU(nn.Module):
    """SwiGLU MLP ``down(silu(gate(x)) * up(x))`` with down-first caching:

    the ``T x d_ff`` down-projection input is the only activation kept
    between the gate/up GEMMs and the backward pass; non-reentrant
    checkpointing replays the identical kernels to recompute it, so
    CPU fixture forward values and gradients match eager bitwise.
    This is a memory/compute trade, not an approximate formula.
    """

    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.w_gate = nn.Parameter(torch.empty(d_model, d_ff))
        self.w_up = nn.Parameter(torch.empty(d_model, d_ff))
        self.w_down = nn.Parameter(torch.empty(d_ff, d_model))
        for w in (self.w_gate, self.w_up, self.w_down):
            nn.init.kaiming_uniform_(w, a=math.sqrt(5))

    def _gate_up(self, x: torch.Tensor) -> torch.Tensor:
        return F.silu(x @ self.w_gate) * (x @ self.w_up)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = checkpoint(self._gate_up, x, use_reentrant=False)
        return a @ self.w_down

    def eager(self, x: torch.Tensor) -> torch.Tensor:
        return self._gate_up(x) @ self.w_down


@dataclass(frozen=True)
class CheckpointCandidate:
    """One probed activation tensor: what caching it costs and what
    recomputing it costs."""

    name: str
    bytes_saved: int  # activation bytes NOT kept when recomputed
    recompute_s: float  # measured recompute time for backward


def plan_projection_cache(
    candidates: list[CheckpointCandidate],
    recompute_budget_s: float,
) -> list[CheckpointCandidate]:
    """Greedy probed planner, MLP-down-first.

    Selects the tensors to *recompute* (not cache) inside
    ``recompute_budget_s``, using a greedy heuristic, not a global optimum: sort by
    bytes/recompute-second descending, ``down`` first on ties and as the
    first candidate evaluated when its ratio ties another's — the down
    projection's recompute is one GEMM against the largest saved
    intermediate, so it normally wins the ordering anyway.
    """
    def key(c: CheckpointCandidate) -> tuple[float, int]:
        is_down = "down" in c.name
        return (c.bytes_saved / max(c.recompute_s, 1e-12), 1 if is_down else 0)

    plan: list[CheckpointCandidate] = []
    spent = 0.0
    for c in sorted(candidates, key=key, reverse=True):
        if spent + c.recompute_s <= recompute_budget_s:
            plan.append(c)
            spent += c.recompute_s
    return plan


# ---------------------------------------------------------------------------
# 3. Deferred grad-clip handoff + warmup freeze + SM120/121 batching


def total_grad_norm(grads: list[torch.Tensor], norm_type: float = 2.0) -> torch.Tensor:
    """The same total norm ``clip_grad_norm_`` computes (norm_type 2.0)."""
    if not grads:
        return torch.tensor(0.0)
    return torch.norm(torch.stack([g.norm(norm_type) for g in grads]), norm_type)


class DeferredClipAdamW:
    """AdamW with the clip folded into the step.

    ``clip_grad_norm_`` + ``torch.optim.AdamW`` visits every gradient
    twice: once to scale, once to consume. This class computes the total
    norm first, then multiplies each gradient by the clip coefficient
    before the AdamW update. This pure torch reference does not fuse GPU
    kernels. CPU fixture parameter updates match the stock optimizer.
    A parameter with no gradient (an idle expert) is skipped, and its bias
    correction counts only its own steps, as in the stock optimizer.
    """

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8,
                 weight_decay=0.01, max_norm=1.0):
        self.params = list(params)
        self.lr, self.eps, self.wd, self.max_norm = lr, eps, weight_decay, max_norm
        self.b1, self.b2 = betas
        self.steps = [0] * len(self.params)
        self.m = [torch.zeros_like(p) for p in self.params]
        self.v = [torch.zeros_like(p) for p in self.params]
        self.last_scale: float | None = None

    @torch.no_grad()
    def step(self) -> torch.Tensor:
        total = total_grad_norm([p.grad for p in self.params if p.grad is not None])
        # keep the coefficient in float32 tensor math — clip_grad_norm_'s
        # own formulation; Python-float division lands on a different ULP.
        scale = (self.max_norm / (total + 1e-6)).clamp(max=1.0)
        self.last_scale = float(scale)
        for i, p in enumerate(self.params):
            if p.grad is None:
                continue
            self.steps[i] += 1
            bc1 = 1 - self.b1 ** self.steps[i]
            bc2 = 1 - self.b2 ** self.steps[i]
            step_size = self.lr / bc1
            g = p.grad * scale
            self.m[i].lerp_(g, 1 - self.b1)  # torch.optim.AdamW's own op
            self.v[i].mul_(self.b2).addcmul_(g, g, value=1 - self.b2)
            denom = (self.v[i].sqrt() / math.sqrt(bc2)).add_(self.eps)
            p.mul_(1 - self.lr * self.wd)
            p.addcdiv_(self.m[i], denom, value=-step_size)
        return total


def plan_small_tensor_batches(
    numels: list[int], threshold: int = _SMALL_TENSOR_MAX,
) -> list[list[int]]:
    """Plan small-tensor groups for a future SM120/121 batching backend.

    Every tensor under ``threshold`` elements is a batch candidate;
    first-fit packing keeps each group's total under ``threshold``.
    Returns index groups only; no kernel is launched. Tests compare
    independent stock AdamW updates using grouped and ungrouped tensors.
    """
    groups: list[list[int]] = []
    sizes: list[int] = []
    for i, n in enumerate(numels):
        if n >= threshold:
            continue  # large tensors take their own launch
        for g, s in enumerate(sizes):
            if s + n <= threshold:
                groups[g].append(i)
                sizes[g] = s + n
                break
        else:
            groups.append([i])
            sizes.append(n)
    return groups


_freeze_state = {"done": False}


def freeze_after_warmup(step: int) -> bool:
    """Call ``gc.freeze()`` once after warmup step 1.

    Warmup allocates the run's transient working set (autograd meta,
    fused-plan tables); freezing moves it to the permanent generation so
    the collector stops re-scanning it every step.
    """
    if step >= 1 and not _freeze_state["done"]:
        _freeze_state["done"] = True
        gc.freeze()
        return True
    return False


def _reset_freeze_state() -> None:  # test seam
    _freeze_state["done"] = False


# ---------------------------------------------------------------------------
# 4. Role-aware FP8 E4M3 AdamW + safetensors CPU BF16 shadow

_FP8 = torch.float8_e4m3fn
_FP8_MAX = 448.0

_BF16_ONLY_PATTERNS = (
    "embed", "wte", "lm_head",  # embeddings
    # MoE routing. The dots keep a dense MLP's gate_proj eligible.
    "router", "expert_gate", ".gate.", "mlp.gate_weight",
    "lora_a", "lora_b", "lora_",  # adapters
)


def fp8_adamw_role(name: str, param: torch.Tensor) -> bool:
    """Whether ``param`` gets FP8-E4M3 optimizer state.

    Admitted: hidden weights with 2+ dimensions. Left BF16: every 1D
    tensor (norms, biases), embeddings, router/gating tensors and LoRA
    factors — their optimizer state is small or numerically fragile, so
    halving it buys nothing worth the error.
    """
    if param.ndim < 2 or param.dtype != torch.bfloat16:
        return False
    lowered = name.lower()
    return not any(pat in lowered for pat in _BF16_ONLY_PATTERNS)


class FP8Momentum:
    """One optimizer-state tensor stored as e4m3 + fp32 scale.

    Quantize on write, dequantize on read. E4M3 carries a 3-bit
    mantissa: normal values have about 6.3% relative error; subnormals can have
    larger relative error. This is why the
    role predicate keeps it away from small/numerically sensitive state.
    This is an approximation — the tests bound it; they do not claim
    bitwise equality.
    """

    def __init__(self, codes: torch.Tensor | None = None, scale: torch.Tensor | None = None):
        self.codes = codes
        self.scale = scale

    @staticmethod
    def _pack(t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        t = t.float()
        amax = t.abs().max().clamp_min(1e-12)
        scale = amax / _FP8_MAX
        q = (t / scale).clamp(-_FP8_MAX, _FP8_MAX).to(_FP8)
        return q, scale.to(torch.float32)

    def write(self, t: torch.Tensor) -> None:
        self.codes, self.scale = self._pack(t)

    def read(self, out_dtype: torch.dtype = torch.float32) -> torch.Tensor:
        if self.codes is None or self.scale is None:
            raise ValueError("empty FP8Momentum")
        return (self.codes.to(torch.float32) * self.scale).to(out_dtype)

    @property
    def storage_bytes(self) -> int:
        """1 byte per element + one fp32 scalar — vs 2 bytes for BF16."""
        return self.codes.numel() + 4 if self.codes is not None else 0


class SafetensorsShadow:
    """Zero-copy CPU BF16 shadow of the master weights.

    ``write`` stores tensors as BF16 safetensors; ``tensor`` reads them
    back through ``safe_open``'s memory-mapped view — the process never
    materializes a second CPU copy, and the read is bitwise identical to
    what was written (same dtype, same layout).
    """

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._handle = None

    def write(self, tensors: dict[str, torch.Tensor]) -> None:
        from safetensors.torch import save_file

        self.close()
        save_file({k: t.detach().cpu().to(torch.bfloat16).contiguous() for k, t in tensors.items()}, str(self.path))

    def _open(self):
        if self._handle is None:
            from safetensors import safe_open

            self._handle = safe_open(str(self.path), framework="pt", device="cpu")
        return self._handle

    def tensor(self, name: str) -> torch.Tensor:
        return self._open().get_tensor(name)

    def names(self) -> list[str]:
        return list(self._open().keys())

    def close(self) -> None:
        self._handle = None


class RemainderMaster:
    """Lossless FP32 bit split, not a reduction from four bytes per element.

    The BF16 member contains truncated high bits, not rounded BF16 weights.
    Restore FP32 before arithmetic; use normal BF16 conversion for compute.
    """

    def __init__(self, value: torch.Tensor):
        if value.dtype != torch.float32:
            raise ValueError("master must be FP32")
        bits = value.detach().contiguous().view(torch.int32)
        self.high = (bits >> 16).to(torch.int16).view(torch.bfloat16)
        self.low = bits.to(torch.int16)

    def restore(self) -> torch.Tensor:
        high = self.high.view(torch.int16).to(torch.int32) << 16
        low = self.low.to(torch.int32) & 65535
        return (high | low).view(torch.float32)


class FP8SqrtVAdamW(torch.optim.Optimizer):
    """OPT-IN approximate AdamW with FP8 momentum and sqrt(second moment).

    Eligible BF16 hidden matrices use FP8 E4M3 scaled state. Other roles use
    unquantized state in parameter dtype. Names must identify embeddings,
    routers and adapters; custom naming must exclude those roles explicitly.
    Each quantization has absolute error <= scale/1024 + abs(value)/16 for
    finite representable inputs, plus FP32 rounding. Relative error alone
    is unbounded near zero. Repeated updates can accumulate larger errors.
    """

    def __init__(self, named_params, *, allow_approximate=False, lr=1e-3,
                 betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01):
        if allow_approximate is not True:  # a truthy "false" from a config is not consent
            raise ValueError("FP8 state is approximate; set allow_approximate=True")
        settings = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        self._check_settings(settings)
        pairs = list(named_params)
        self.roles = {id(p): fp8_adamw_role(n, p) for n, p in pairs}
        super().__init__([p for _, p in pairs], settings)

    @staticmethod
    def _check_settings(group) -> None:
        lr, eps, weight_decay = group["lr"], group["eps"], group["weight_decay"]
        if (not all(math.isfinite(x) for x in (lr, eps, weight_decay))
                or lr < 0 or eps <= 0 or weight_decay < 0
                or not all(0 <= b < 1 for b in group["betas"])):
            raise ValueError("invalid optimizer settings")

    def state_dict(self):
        """Plain tensors and scalars only, so ``weights_only=True`` can load it."""
        saved = super().state_dict()
        saved["state"] = {
            index: {key: {"codes": value.codes, "scale": value.scale} if isinstance(value, FP8Momentum) else value
                    for key, value in state.items()}
            for index, state in saved["state"].items()
        }
        return saved

    def load_state_dict(self, state_dict) -> None:
        indices = [i for group in state_dict["param_groups"] for i in group["params"]]
        params = [p for group in self.param_groups for p in group["params"]]
        states = [(p, state_dict["state"].get(i, {})) for i, p in zip(indices, params)]
        if any(state and ("sqrt_v" in state) != self.roles[id(p)] for p, state in states):
            raise ValueError("saved state does not match this parameter's FP8 role")
        super().load_state_dict(state_dict)
        # The base class casts float state to the parameter's dtype, which would
        # round the FP32 scale to BF16: rebuild the FP8 state from what was saved.
        for p, state in states:
            for key, value in state.items():
                if isinstance(value, dict):
                    self.state[p][key] = FP8Momentum(value["codes"].to(p.device), value["scale"].to(p.device))

    @torch.no_grad()
    def step(self, closure=None):
        for group in self.param_groups:
            self._check_settings(group)
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            b1, b2 = group["betas"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                if p.grad.is_sparse:
                    raise ValueError("sparse gradients are unsupported")
                state = self.state[p]
                quantized = self.roles[id(p)]
                if not state:
                    state["step"] = 0
                    state["exp_avg"] = FP8Momentum() if quantized else torch.zeros_like(p)
                    state["sqrt_v" if quantized else "exp_avg_sq"] = (
                        FP8Momentum() if quantized else torch.zeros_like(p)
                    )
                    if quantized:
                        state["exp_avg"].write(torch.zeros_like(p))
                        state["sqrt_v"].write(torch.zeros_like(p))
                state["step"] += 1
                m = state["exp_avg"].read() if quantized else state["exp_avg"]
                v = state["sqrt_v"].read().square() if quantized else state["exp_avg_sq"]
                grad = p.grad.float() if quantized else p.grad
                m.lerp_(grad, 1 - b1)
                v.mul_(b2).addcmul_(grad, grad, value=1 - b2)
                denom = v.sqrt().div_(math.sqrt(1 - b2 ** state["step"])).add_(group["eps"])
                p.mul_(1 - group["lr"] * group["weight_decay"])
                p.addcdiv_(m, denom, value=-group["lr"] / (1 - b1 ** state["step"]))
                if quantized:
                    state["exp_avg"].write(m)
                    state["sqrt_v"].write(v.sqrt())
        return loss


def probe_checkpoint(name, activation, recompute, repeats=5):
    """Measure recompute latency; CUDA measurements include synchronization.

    The caller supplies a side-effect-free operation and representative input.
    Memory is the activation size, not a measured allocator peak reduction.
    """
    import time

    if repeats < 1:
        raise ValueError("repeats must be positive")
    recompute()
    if activation.is_cuda:
        torch.cuda.synchronize(activation.device)
    start = time.perf_counter()
    for _ in range(repeats):
        recompute()
    if activation.is_cuda:
        torch.cuda.synchronize(activation.device)
    elapsed = (time.perf_counter() - start) / repeats
    return CheckpointCandidate(name, activation.numel() * activation.element_size(), elapsed)
