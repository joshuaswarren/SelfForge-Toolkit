#!/usr/bin/env python3
"""Device-selectable PyTorch QLoRA and GRPO training-step micro-benchmark.

Runs a fixed-seed tiny-model QLoRA step and a GRPO step on the requested
PyTorch device (e.g. ``cpu``, ``cuda:0``, ``hip:0``, ``mps``) and writes a
schema-validated JSON receipt with commit provenance, device status, PyTorch
version, median step time, tokens/sec, peak memory, per-step loss, and any
unsupported or CPU-fallback ops.

Modes:
  --device <dev>       Run both micro-benchmarks on <dev> and emit receipt.
  --check <path>       Validate a receipt against the schema and acceptance gate.
  --negative-control   Run an honest CPU receipt plus planted silent-CPU-fallback
                       and diverged-loss receipts through the gate.
"""

from __future__ import annotations

import argparse
import copy
import datetime as dt
import json
import math
import platform
import re
import resource
import statistics
import subprocess
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import jsonschema
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils._python_dispatch import TorchDispatchMode

ROOT = Path(__file__).resolve().parents[1]
SCHEMA_PATH = ROOT / "specs" / "training_step_microbench_receipt.schema.json"
RECEIPT_SCHEMA_ID = "selfforge-training-step-microbench/1"
NEGATIVE_CONTROL_SCHEMA_ID = "selfforge-training-step-microbench-negative-control/1"

EXIT_OK = 0
EXIT_GATE_FAILED = 1
EXIT_UNAVAILABLE_DEVICE = 2

# 16-level NF4 codebook (Dettmers et al., 2023).
NF4_CODEBOOK: tuple[float, ...] = (
    -1.0,
    -0.6961928009986877,
    -0.5250730514526367,
    -0.39491748809814453,
    -0.28444138169288635,
    -0.18477343022823334,
    -0.09105003625154495,
    0.0,
    0.07958029955625534,
    0.16093020141124725,
    0.24611230194568634,
    0.33791524171829224,
    0.44070982933044434,
    0.5626170039176941,
    0.7229568362236023,
    1.0,
)

CPU_FALLBACK_WARNING_RE = re.compile(
    r"(fall(?:ing)?\s+back\s+to\s+cpu|cpu\s+fallback|not\s+currently\s+implemented)",
    re.IGNORECASE,
)
OP_NAME_IN_WARNING_RE = re.compile(r"['\"]([a-zA-Z0-9_]+::[a-zA-Z0-9_.]+)['\"]")


def load_schema() -> dict[str, Any]:
    return json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))


def _git_info() -> tuple[str, bool]:
    sha = "0" * 40
    dirty = False
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(ROOT),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        if re.fullmatch(r"[0-9a-f]{40}", out):
            sha = out
        status = subprocess.check_output(
            ["git", "status", "--porcelain"],
            cwd=str(ROOT),
            stderr=subprocess.DEVNULL,
            text=True,
        )
        dirty = bool(status.strip())
    except (OSError, subprocess.SubprocessError):
        pass
    return sha, dirty


def resolve_device(requested: str) -> tuple[dict[str, Any], torch.device | None, str | None]:
    """Parse and probe a requested PyTorch device without falling back to CPU."""
    raw = requested.strip()
    if not raw or raw.count(":") > 1:
        info = {
            "requested": requested or "<empty>",
            "resolved": None,
            "backend": "unknown",
            "available": False,
            "device_name": None,
        }
        return info, None, f"malformed device specification '{requested}'"

    parts = raw.split(":")
    kind = parts[0].lower()
    idx = 0
    if len(parts) == 2:
        if not parts[1].isdigit():
            info = {
                "requested": raw,
                "resolved": None,
                "backend": kind if kind in {"cpu", "cuda", "hip", "mps", "xpu"} else "unknown",
                "available": False,
                "device_name": None,
            }
            return info, None, f"invalid device index in '{raw}'"
        idx = int(parts[1])

    if kind == "cpu":
        if idx != 0:
            return (
                {"requested": raw, "resolved": None, "backend": "cpu", "available": False, "device_name": None},
                None,
                f"cpu device index {idx} is unsupported",
            )
        name = platform.processor() or platform.machine() or "cpu"
        return (
            {"requested": raw, "resolved": "cpu", "backend": "cpu", "available": True, "device_name": name},
            torch.device("cpu"),
            None,
        )

    if kind in {"cuda", "hip"}:
        hip_ver = getattr(torch.version, "hip", None)
        if kind == "hip" and not hip_ver:
            return (
                {"requested": raw, "resolved": None, "backend": "hip", "available": False, "device_name": None},
                None,
                "PyTorch build has no HIP/ROCm runtime (torch.version.hip is None)",
            )
        backend = "hip" if (kind == "hip" or hip_ver) else "cuda"
        if not torch.cuda.is_available():
            return (
                {"requested": raw, "resolved": None, "backend": backend, "available": False, "device_name": None},
                None,
                f"{backend} runtime is unavailable (torch.cuda.is_available() is False)",
            )
        count = torch.cuda.device_count()
        if idx >= count:
            return (
                {"requested": raw, "resolved": None, "backend": backend, "available": False, "device_name": None},
                None,
                f"{backend} device index {idx} out of range (device_count={count})",
            )
        resolved = f"cuda:{idx}"
        dev = torch.device("cuda", idx)
        try:
            probe = torch.zeros(1, device=dev)
            torch.cuda.synchronize(dev)
            if probe.device.type != "cuda":
                raise RuntimeError(f"probe tensor landed on {probe.device}")
            name = torch.cuda.get_device_name(idx)
        except Exception as exc:  # noqa: BLE001
            return (
                {"requested": raw, "resolved": None, "backend": backend, "available": False, "device_name": None},
                None,
                f"{backend} device probe failed: {exc}",
            )
        return (
            {"requested": raw, "resolved": resolved, "backend": backend, "available": True, "device_name": name},
            dev,
            None,
        )

    if kind == "mps":
        mps_ok = hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
        if idx != 0 or not mps_ok:
            return (
                {"requested": raw, "resolved": None, "backend": "mps", "available": False, "device_name": None},
                None,
                f"MPS device '{raw}' is unavailable",
            )
        dev = torch.device("mps", 0)
        try:
            probe = torch.zeros(1, device=dev)
            torch.mps.synchronize()
            if probe.device.type != "mps":
                raise RuntimeError(f"probe tensor landed on {probe.device}")
        except Exception as exc:  # noqa: BLE001
            return (
                {"requested": raw, "resolved": None, "backend": "mps", "available": False, "device_name": None},
                None,
                f"MPS device probe failed: {exc}",
            )
        return (
            {"requested": raw, "resolved": "mps:0", "backend": "mps", "available": True, "device_name": "Apple MPS"},
            dev,
            None,
        )

    if kind == "xpu":
        xpu_mod = getattr(torch, "xpu", None)
        xpu_ok = xpu_mod is not None and xpu_mod.is_available() and idx < xpu_mod.device_count()
        if not xpu_ok:
            return (
                {"requested": raw, "resolved": None, "backend": "xpu", "available": False, "device_name": None},
                None,
                f"XPU device '{raw}' is unavailable",
            )
        dev = torch.device("xpu", idx)
        try:
            probe = torch.zeros(1, device=dev)
            xpu_mod.synchronize(dev)
            if probe.device.type != "xpu":
                raise RuntimeError(f"probe tensor landed on {probe.device}")
            name = xpu_mod.get_device_name(idx)
        except Exception as exc:  # noqa: BLE001
            return (
                {"requested": raw, "resolved": None, "backend": "xpu", "available": False, "device_name": None},
                None,
                f"XPU device probe failed: {exc}",
            )
        return (
            {"requested": raw, "resolved": f"xpu:{idx}", "backend": "xpu", "available": True, "device_name": name},
            dev,
            None,
        )

    return (
        {"requested": raw, "resolved": None, "backend": "unknown", "available": False, "device_name": None},
        None,
        f"unsupported device '{raw}'",
    )


def synchronize_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "xpu":
        torch.xpu.synchronize(device)


def reset_peak_memory(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    elif device.type == "xpu":
        torch.xpu.reset_peak_memory_stats(device)


def read_peak_memory(device: torch.device) -> tuple[int, str]:
    if device.type == "cuda":
        return int(torch.cuda.max_memory_allocated(device)), "cuda_max_memory_allocated_bytes"
    if device.type == "mps":
        return int(torch.mps.current_allocated_memory()), "mps_current_allocated_bytes"
    if device.type == "xpu":
        return int(torch.xpu.max_memory_allocated(device)), "xpu_max_memory_allocated_bytes"
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # Linux reports ru_maxrss in KiB; macOS reports bytes.
    rss_bytes = int(ru) if sys.platform == "darwin" else int(ru) * 1024
    return rss_bytes, "process_max_rss_bytes"


def _iter_nonscalar_tensors(obj: Any):
    if isinstance(obj, torch.Tensor):
        if obj.ndim > 0:
            yield obj
    elif isinstance(obj, (tuple, list)):
        for item in obj:
            yield from _iter_nonscalar_tensors(item)
    elif isinstance(obj, dict):
        for item in obj.values():
            yield from _iter_nonscalar_tensors(item)


class OpDeviceAuditor:
    """Audits ATen dispatch and warnings for CPU fallbacks and unsupported ops."""

    def __init__(self, target_device: torch.device) -> None:
        self.target_device = target_device
        self.observed_op_count = 0
        self.observed_devices: set[str] = set()
        self.cpu_fallback_ops: set[str] = set()
        self.unsupported_ops: set[str] = set()
        self._warn_ctx: warnings.catch_warnings | None = None
        self._warn_list: list[warnings.WarningMessage] = []
        self._mode: _AuditDispatchMode | None = None

    def __enter__(self) -> OpDeviceAuditor:
        self._warn_ctx = warnings.catch_warnings(record=True)
        self._warn_list = self._warn_ctx.__enter__()
        warnings.simplefilter("always")
        self._mode = _AuditDispatchMode(self)
        self._mode.__enter__()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if self._mode is not None:
            self._mode.__exit__(exc_type, exc_val, exc_tb)
            self._mode = None
        if self._warn_ctx is not None:
            self._warn_ctx.__exit__(exc_type, exc_val, exc_tb)
            self._warn_ctx = None
        self._scan_warnings()

    def _scan_warnings(self) -> None:
        if self.target_device.type == "cpu":
            return
        for rec in self._warn_list:
            msg = str(rec.message)
            if CPU_FALLBACK_WARNING_RE.search(msg):
                match = OP_NAME_IN_WARNING_RE.search(msg)
                self.cpu_fallback_ops.add(match.group(1) if match else f"warning:{msg[:80]}")

    def observed_device_summary(self) -> str:
        if not self.observed_devices:
            return str(self.target_device)
        if self.target_device.type != "cpu" and any(d == "cpu" or d.startswith("cpu:") for d in self.observed_devices):
            return "cpu"
        target_str = str(self.target_device)
        if target_str in self.observed_devices:
            return target_str
        return sorted(self.observed_devices)[0]


class _AuditDispatchMode(TorchDispatchMode):
    def __init__(self, auditor: OpDeviceAuditor) -> None:
        super().__init__()
        self._auditor = auditor

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        op_name = str(func)
        if op_name.startswith("profiler."):
            return func(*args, **kwargs)

        self._auditor.observed_op_count += 1
        target_type = self._auditor.target_device.type
        in_devices = {str(t.device) for t in _iter_nonscalar_tensors((args, kwargs))}
        self._auditor.observed_devices.update(in_devices)

        try:
            out = func(*args, **kwargs)
        except NotImplementedError:
            self._auditor.unsupported_ops.add(op_name)
            raise
        except RuntimeError as exc:
            low = str(exc).lower()
            if "not implemented" in low or "unsupported" in low:
                self._auditor.unsupported_ops.add(op_name)
            raise

        out_devices = {str(t.device) for t in _iter_nonscalar_tensors(out)}
        self._auditor.observed_devices.update(out_devices)
        if target_type != "cpu" and op_name != "aten._local_scalar_dense.default":
            all_devs = in_devices | out_devices
            if any(d == "cpu" or d.startswith("cpu:") for d in all_devs):
                self._auditor.cpu_fallback_ops.add(op_name)
        return out


class QLoRALinear(nn.Module):
    """Frozen 4-bit NF4 blockwise-quantized base weight with trainable LoRA A/B."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        rank: int = 4,
        alpha: float = 8.0,
        block_size: int = 32,
        device: torch.device,
    ) -> None:
        super().__init__()
        if (in_features * out_features) % block_size != 0 or block_size % 2 != 0:
            raise ValueError("weight size must be divisible by an even block_size")
        self.in_features = in_features
        self.out_features = out_features
        self.block_size = block_size
        self.scaling = alpha / float(rank)

        codebook = torch.tensor(NF4_CODEBOOK, dtype=torch.float32, device=device)
        base_w = torch.randn(out_features, in_features, dtype=torch.float32, device=device) * (1.0 / math.sqrt(in_features))
        blocks = base_w.reshape(-1, block_size)
        absmax = blocks.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
        normed = blocks / absmax
        idx = (normed.unsqueeze(-1) - codebook).abs().argmin(dim=-1).to(torch.uint8)
        packed = ((idx[:, 0::2] << 4) | idx[:, 1::2]).contiguous()

        self.register_buffer("nf4_codebook", codebook)
        self.register_buffer("packed_weight", packed)
        self.register_buffer("absmax", absmax)

        self.lora_A = nn.Parameter(
            torch.randn(rank, in_features, dtype=torch.float32, device=device) * (1.0 / math.sqrt(in_features))
        )
        # Small non-zero B exercises gradients through both A and B from step 1.
        self.lora_B = nn.Parameter(
            torch.randn(out_features, rank, dtype=torch.float32, device=device) * (0.05 / math.sqrt(rank))
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hi = (self.packed_weight >> 4).to(torch.int64)
        lo = (self.packed_weight & 0x0F).to(torch.int64)
        unpacked = torch.stack((hi, lo), dim=-1).reshape(-1, self.block_size)
        w = (self.nf4_codebook[unpacked] * self.absmax).reshape(self.out_features, self.in_features)
        base = F.linear(x, w)
        lora = F.linear(F.linear(x, self.lora_A), self.lora_B) * self.scaling
        return base + lora


class TinyTransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, *, rank: int, device: torch.device) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.register_buffer("norm1_w", torch.ones(d_model, dtype=torch.float32, device=device))
        self.register_buffer("norm2_w", torch.ones(d_model, dtype=torch.float32, device=device))
        self.q_proj = QLoRALinear(d_model, d_model, rank=rank, device=device)
        self.k_proj = QLoRALinear(d_model, d_model, rank=rank, device=device)
        self.v_proj = QLoRALinear(d_model, d_model, rank=rank, device=device)
        self.o_proj = QLoRALinear(d_model, d_model, rank=rank, device=device)
        self.up_proj = QLoRALinear(d_model, d_ff, rank=rank, device=device)
        self.down_proj = QLoRALinear(d_ff, d_model, rank=rank, device=device)

    @staticmethod
    def _rms_norm(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * w

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, dim = x.shape
        h = self._rms_norm(x, self.norm1_w)
        q = self.q_proj(h).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        attn = attn.transpose(1, 2).contiguous().view(bsz, seq_len, dim)
        x = x + self.o_proj(attn)
        h2 = self._rms_norm(x, self.norm2_w)
        return x + self.down_proj(F.silu(self.up_proj(h2)))


class TinyQLoRALM(nn.Module):
    """Tiny causal LM with frozen NF4 base weights and trainable LoRA adapters."""

    def __init__(
        self,
        *,
        vocab_size: int = 256,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        d_ff: int = 128,
        lora_rank: int = 4,
        device: torch.device,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.register_buffer(
            "embed_w",
            torch.randn(vocab_size, d_model, dtype=torch.float32, device=device) * (1.0 / math.sqrt(d_model)),
        )
        self.register_buffer("final_norm_w", torch.ones(d_model, dtype=torch.float32, device=device))
        self.register_buffer(
            "lm_head_w",
            torch.randn(vocab_size, d_model, dtype=torch.float32, device=device) * (1.0 / math.sqrt(d_model)),
        )
        self.blocks = nn.ModuleList(
            [TinyTransformerBlock(d_model, n_heads, d_ff, rank=lora_rank, device=device) for _ in range(n_layers)]
        )

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = F.embedding(input_ids, self.embed_w)
        for block in self.blocks:
            x = block(x)
        x = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * self.final_norm_w
        return F.linear(x, self.lm_head_w)


def _seed_all(seed: int, device: torch.device) -> None:
    torch.manual_seed(seed)
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def qlora_train_step(model: TinyQLoRALM, optimizer: torch.optim.Optimizer, input_ids: torch.Tensor) -> torch.Tensor:
    optimizer.zero_grad(set_to_none=True)
    logits = model(input_ids)
    loss = F.cross_entropy(logits[:, :-1, :].reshape(-1, model.vocab_size), input_ids[:, 1:].reshape(-1))
    loss.backward()
    optimizer.step()
    return loss.detach()


def _sequence_log_probs(model: TinyQLoRALM, input_ids: torch.Tensor) -> torch.Tensor:
    logits = model(input_ids)[:, :-1, :]
    log_probs = F.log_softmax(logits, dim=-1)
    targets = input_ids[:, 1:].unsqueeze(-1)
    return torch.gather(log_probs, dim=-1, index=targets).squeeze(-1)


def grpo_train_step(
    policy: TinyQLoRALM,
    optimizer: torch.optim.Optimizer,
    sequences: torch.Tensor,
    completion_mask: torch.Tensor,
    old_logp: torch.Tensor,
    ref_logp: torch.Tensor,
    advantages: torch.Tensor,
    *,
    clip_eps: float = 0.2,
    kl_beta: float = 0.04,
) -> torch.Tensor:
    optimizer.zero_grad(set_to_none=True)
    policy_logp = _sequence_log_probs(policy, sequences)
    log_ratio = (policy_logp - old_logp).clamp(-20.0, 20.0)
    ratio = torch.exp(log_ratio)
    clipped = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
    pg_loss = -torch.minimum(ratio * advantages, clipped * advantages)
    ref_diff = (ref_logp - policy_logp).clamp(-20.0, 20.0)
    kl = torch.exp(ref_diff) - ref_diff - 1.0
    denom = completion_mask.sum().clamp_min(1.0)
    loss = ((pg_loss + kl_beta * kl) * completion_mask).sum() / denom
    loss.backward()
    optimizer.step()
    return loss.detach()


def check_loss_divergence(workload_name: str, per_step_loss: list[Any]) -> tuple[bool, str | None]:
    """Return (diverged, reason) for a workload's per-step loss trajectory."""
    if not per_step_loss:
        return True, f"{workload_name}: empty per_step_loss"
    values: list[float] = []
    for idx, val in enumerate(per_step_loss):
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
            return True, f"{workload_name}: non-finite loss at step {idx} ({val!r})"
        values.append(float(val))

    if workload_name == "qlora":
        for idx, v in enumerate(values):
            if v < 0.0 or v > 50.0:
                return True, f"qlora: diverged loss {v:.6g} at step {idx} (outside [0, 50])"
        ceiling = values[0] * 1.5 + 1.0
        if max(values) > ceiling:
            return True, f"qlora: diverged loss peak {max(values):.6g} exceeds ceiling {ceiling:.6g}"
        if values[-1] > values[0] + 0.5:
            return True, f"qlora: diverged final loss {values[-1]:.6g} > initial {values[0]:.6g} + 0.5"
        return False, None

    if workload_name == "grpo":
        for idx, v in enumerate(values):
            if abs(v) > 20.0:
                return True, f"grpo: diverged loss {v:.6g} at step {idx} (|loss| > 20)"
        span = max(values) - min(values)
        if span > 10.0:
            return True, f"grpo: diverged loss span {span:.6g} > 10"
        if values[-1] > values[0] + 2.0:
            return True, f"grpo: diverged final loss {values[-1]:.6g} > initial {values[0]:.6g} + 2.0"
        return False, None

    return True, f"unknown workload '{workload_name}'"


def _verify_tensors_on_device(model: nn.Module, optimizer: torch.optim.Optimizer, device: torch.device) -> list[str]:
    if device.type == "cpu":
        return []
    mismatches: list[str] = []
    for name, param in model.named_parameters():
        if param.device.type != device.type:
            mismatches.append(f"param:{name}@{param.device}")
        if param.grad is not None and param.grad.device.type != device.type:
            mismatches.append(f"grad:{name}@{param.grad.device}")
    for name, buf in model.named_buffers():
        if buf.ndim > 0 and buf.device.type != device.type:
            mismatches.append(f"buffer:{name}@{buf.device}")
    for state in optimizer.state.values():
        for k, v in state.items():
            if isinstance(v, torch.Tensor) and v.ndim > 0 and v.device.type != device.type:
                mismatches.append(f"opt:{k}@{v.device}")
    return mismatches


def _run_workload(
    name: str,
    device: torch.device,
    *,
    seed: int,
    steps: int,
    warmup_steps: int,
    tokens_per_step: int,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    step_fn,
) -> dict[str, Any]:
    auditor = OpDeviceAuditor(device)
    step_times_ms: list[float] = []
    per_step_loss: list[float] = []
    error_msg: str | None = None
    peak_mem_bytes: int | None = None
    mem_metric = read_peak_memory(device)[1]
    extra_fallbacks: set[str] = set()

    try:
        # Run warmup; audit ops on the first warmup step (or step 0 when warmup_steps == 0)
        # so timed steps avoid Python dispatch hook overhead while exercising identical ops.
        for w_idx in range(warmup_steps):
            if w_idx == 0:
                with auditor:
                    _ = step_fn()
            else:
                _ = step_fn()
            synchronize_device(device)

        reset_peak_memory(device)
        for s_idx in range(steps):
            synchronize_device(device)
            t0 = time.perf_counter()
            if warmup_steps == 0 and s_idx == 0:
                with auditor:
                    loss_tensor = step_fn()
            else:
                with warnings.catch_warnings(record=True) as step_warns:
                    warnings.simplefilter("always")
                    loss_tensor = step_fn()
                if device.type != "cpu":
                    for rec in step_warns:
                        msg = str(rec.message)
                        if CPU_FALLBACK_WARNING_RE.search(msg):
                            match = OP_NAME_IN_WARNING_RE.search(msg)
                            extra_fallbacks.add(match.group(1) if match else f"warning:{msg[:80]}")
            synchronize_device(device)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            step_times_ms.append(round(elapsed_ms, 6))
            per_step_loss.append(float(loss_tensor.item()))
            extra_fallbacks.update(_verify_tensors_on_device(model, optimizer, device))

        peak_mem_bytes, mem_metric = read_peak_memory(device)
    except Exception as exc:  # noqa: BLE001
        error_msg = f"{type(exc).__name__}: {exc}"

    cpu_fallback_ops = sorted(auditor.cpu_fallback_ops | extra_fallbacks)
    unsupported_ops = sorted(auditor.unsupported_ops)
    executed_device = auditor.observed_device_summary() if auditor.observed_op_count > 0 else None

    if error_msg is not None:
        return {
            "status": "fail",
            "steps": steps,
            "warmup_steps": warmup_steps,
            "tokens_per_step": tokens_per_step,
            "median_step_time_ms": None,
            "step_times_ms": step_times_ms,
            "tokens_per_second": None,
            "peak_memory_bytes": peak_mem_bytes,
            "memory_metric": mem_metric,
            "per_step_loss": [v for v in per_step_loss if math.isfinite(v)],
            "loss_initial": per_step_loss[0] if per_step_loss and math.isfinite(per_step_loss[0]) else None,
            "loss_final": per_step_loss[-1] if per_step_loss and math.isfinite(per_step_loss[-1]) else None,
            "loss_diverged": True,
            "unsupported_ops": unsupported_ops,
            "cpu_fallback_ops": cpu_fallback_ops,
            "executed_device": executed_device,
            "observed_op_count": auditor.observed_op_count,
            "error": error_msg,
        }

    median_ms = float(statistics.median(step_times_ms))
    tps = float(tokens_per_step) / (median_ms / 1000.0) if median_ms > 0 else 0.0
    diverged, div_reason = check_loss_divergence(name, per_step_loss)
    clean_losses = [round(v, 8) for v in per_step_loss if math.isfinite(v)]
    status = "pass"
    if diverged or unsupported_ops or cpu_fallback_ops or auditor.observed_op_count < 1:
        status = "fail"
        if div_reason and error_msg is None:
            error_msg = div_reason

    return {
        "status": status,
        "steps": steps,
        "warmup_steps": warmup_steps,
        "tokens_per_step": tokens_per_step,
        "median_step_time_ms": round(median_ms, 6),
        "step_times_ms": step_times_ms,
        "tokens_per_second": round(tps, 4),
        "peak_memory_bytes": peak_mem_bytes,
        "memory_metric": mem_metric,
        "per_step_loss": clean_losses,
        "loss_initial": clean_losses[0] if clean_losses else None,
        "loss_final": clean_losses[-1] if clean_losses else None,
        "loss_diverged": diverged,
        "unsupported_ops": unsupported_ops,
        "cpu_fallback_ops": cpu_fallback_ops,
        "executed_device": executed_device,
        "observed_op_count": auditor.observed_op_count,
        "error": error_msg,
    }


def _run_qlora_workload(device: torch.device, *, seed: int, steps: int, warmup_steps: int) -> dict[str, Any]:
    _seed_all(seed, device)
    batch_size, seq_len = 4, 32
    model = TinyQLoRALM(device=device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=1e-3)
    # Generate synthetic token ids on CPU with fixed seed, then move once to target device
    # so input tokens are identical across backends (CPU / CUDA / HIP / MPS).
    gen = torch.Generator(device="cpu").manual_seed(seed + 1)
    input_ids = torch.randint(0, model.vocab_size, (batch_size, seq_len), generator=gen).to(device)
    return _run_workload(
        "qlora",
        device,
        seed=seed,
        steps=steps,
        warmup_steps=warmup_steps,
        tokens_per_step=batch_size * (seq_len - 1),
        model=model,
        optimizer=optimizer,
        step_fn=lambda: qlora_train_step(model, optimizer, input_ids),
    )


def _run_grpo_workload(device: torch.device, *, seed: int, steps: int, warmup_steps: int) -> dict[str, Any]:
    _seed_all(seed + 1000, device)
    num_prompts, group_size = 2, 4
    prompt_len, completion_len = 8, 16
    seq_len = prompt_len + completion_len
    batch_size = num_prompts * group_size

    policy = TinyQLoRALM(device=device)
    ref_model = copy.deepcopy(policy).eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    trainable = [p for p in policy.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=5e-4)

    gen = torch.Generator(device="cpu").manual_seed(seed + 1001)
    sequences = torch.randint(0, policy.vocab_size, (batch_size, seq_len), generator=gen).to(device)
    completion_mask = torch.zeros(batch_size, seq_len - 1, dtype=torch.float32, device=device)
    completion_mask[:, prompt_len - 1 :] = 1.0

    rewards = torch.tensor([[0.0, 0.25, 0.75, 1.0], [1.0, 0.5, 0.0, 0.25]], dtype=torch.float32, device=device)
    mean_r = rewards.mean(dim=-1, keepdim=True)
    std_r = rewards.std(dim=-1, keepdim=True, unbiased=False).clamp_min(1e-6)
    advantages = ((rewards - mean_r) / std_r).reshape(batch_size, 1)

    with torch.no_grad():
        ref_logp = _sequence_log_probs(ref_model, sequences).detach()
        old_logp = _sequence_log_probs(policy, sequences).detach()

    return _run_workload(
        "grpo",
        device,
        seed=seed,
        steps=steps,
        warmup_steps=warmup_steps,
        tokens_per_step=batch_size * completion_len,
        model=policy,
        optimizer=optimizer,
        step_fn=lambda: grpo_train_step(policy, optimizer, sequences, completion_mask, old_logp, ref_logp, advantages),
    )


def run_benchmark(*, device: str, seed: int = 42, steps: int = 3, warmup_steps: int = 1) -> dict[str, Any]:
    """Run QLoRA and GRPO micro-benchmarks on ``device`` and return a schema-validated receipt."""
    if steps < 1:
        raise ValueError("steps must be >= 1")
    if warmup_steps < 0:
        raise ValueError("warmup_steps must be >= 0")

    recorded_at = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    tested_commit, git_dirty = _git_info()
    device_info, torch_device, dev_error = resolve_device(device)

    base_receipt: dict[str, Any] = {
        "schema": RECEIPT_SCHEMA_ID,
        "recorded_at": recorded_at,
        "tested_commit": tested_commit,
        "git_dirty": git_dirty,
        "device": device_info["requested"],
        "device_info": device_info,
        "pytorch_version": torch.__version__,
        "hip_version": getattr(torch.version, "hip", None),
        "cuda_version": getattr(torch.version, "cuda", None),
        "seed": seed,
        "verdict": "FAIL",
        "failure_reasons": [],
        "unsupported_ops": [],
        "cpu_fallback_ops": [],
        "workloads": {"qlora": None, "grpo": None},
    }

    if torch_device is None:
        base_receipt["failure_reasons"] = [f"unavailable device '{device}': {dev_error}"]
        validate_schema(base_receipt)
        return base_receipt

    qlora = _run_qlora_workload(torch_device, seed=seed, steps=steps, warmup_steps=warmup_steps)
    grpo = _run_grpo_workload(torch_device, seed=seed, steps=steps, warmup_steps=warmup_steps)

    unsupported_union = sorted(set(qlora["unsupported_ops"]) | set(grpo["unsupported_ops"]))
    fallback_union = sorted(set(qlora["cpu_fallback_ops"]) | set(grpo["cpu_fallback_ops"]))

    reasons: list[str] = []
    for w_name, w in (("qlora", qlora), ("grpo", grpo)):
        if w["status"] != "pass":
            reasons.append(w["error"] or f"{w_name} workload failed")
        if w["unsupported_ops"]:
            reasons.append(f"{w_name}: unsupported ops {w['unsupported_ops']}")
        if w["cpu_fallback_ops"]:
            reasons.append(f"{w_name}: CPU fallback ops {w['cpu_fallback_ops']}")
        if w["loss_diverged"]:
            reasons.append(f"{w_name}: loss diverged")
        if device_info["backend"] != "cpu" and (w["executed_device"] or "").startswith("cpu"):
            reasons.append(f"{w_name}: silent CPU fallback (executed_device={w['executed_device']})")

    base_receipt["workloads"] = {"qlora": qlora, "grpo": grpo}
    base_receipt["unsupported_ops"] = unsupported_union
    base_receipt["cpu_fallback_ops"] = fallback_union
    base_receipt["failure_reasons"] = reasons
    base_receipt["verdict"] = "PASS" if not reasons else "FAIL"
    validate_schema(base_receipt)
    return base_receipt


def validate_schema(receipt: dict[str, Any]) -> None:
    schema = load_schema()
    jsonschema.validate(receipt, schema, cls=jsonschema.Draft202012Validator)


def _check_workload_gate(name: str, w: dict[str, Any], backend: str, resolved: str | None) -> list[str]:
    reasons: list[str] = []
    if w["status"] != "pass":
        reasons.append(f"{name}: status is {w['status']!r}, expected 'pass'")
    if w["observed_op_count"] < 1:
        reasons.append(f"{name}: observed_op_count is 0")
    if w["unsupported_ops"]:
        reasons.append(f"{name}: unsupported ops present: {w['unsupported_ops']}")
    if w["cpu_fallback_ops"]:
        reasons.append(f"{name}: silent CPU fallback ops present: {w['cpu_fallback_ops']}")

    exec_dev = w.get("executed_device") or ""
    if not exec_dev:
        reasons.append(f"{name}: missing executed_device")
    elif backend != "cpu" and (exec_dev == "cpu" or exec_dev.startswith("cpu:")):
        reasons.append(f"{name}: silent CPU fallback (executed_device={exec_dev!r} for backend={backend!r})")
    elif resolved is not None and exec_dev.split(":")[0] != resolved.split(":")[0]:
        reasons.append(f"{name}: device mismatch (executed_device={exec_dev!r}, resolved={resolved!r})")

    times = w["step_times_ms"]
    if len(times) != w["steps"] or any(not math.isfinite(float(t)) or float(t) <= 0 for t in times):
        reasons.append(f"{name}: invalid step_times_ms")
    else:
        expected_median = float(statistics.median(times))
        med = w["median_step_time_ms"]
        if med is None or not math.isfinite(float(med)) or not math.isclose(float(med), expected_median, rel_tol=1e-4, abs_tol=1e-4):
            reasons.append(f"{name}: median_step_time_ms ({med}) disagrees with step_times_ms median ({expected_median})")
        else:
            expected_tps = float(w["tokens_per_step"]) / (expected_median / 1000.0)
            tps = w["tokens_per_second"]
            if tps is None or not math.isfinite(float(tps)) or not math.isclose(float(tps), expected_tps, rel_tol=1e-2, abs_tol=1e-2):
                reasons.append(f"{name}: tokens_per_second ({tps}) disagrees with timing ({expected_tps:.4f})")

    losses = w["per_step_loss"]
    if len(losses) != w["steps"]:
        reasons.append(f"{name}: len(per_step_loss)={len(losses)} != steps={w['steps']}")
    diverged, div_reason = check_loss_divergence(name, losses)
    if diverged:
        reasons.append(div_reason or f"{name}: diverged loss")
    elif w["loss_diverged"]:
        reasons.append(f"{name}: loss_diverged flag is true")
    else:
        if w["loss_initial"] is None or not math.isclose(float(w["loss_initial"]), float(losses[0]), rel_tol=1e-6, abs_tol=1e-6):
            reasons.append(f"{name}: loss_initial mismatch")
        if w["loss_final"] is None or not math.isclose(float(w["loss_final"]), float(losses[-1]), rel_tol=1e-6, abs_tol=1e-6):
            reasons.append(f"{name}: loss_final mismatch")
    return reasons


def evaluate_receipt(receipt: dict[str, Any]) -> tuple[bool, list[str]]:
    """Gate a receipt using JSON Schema plus cross-field integrity and divergence checks."""
    reasons: list[str] = []
    validator = jsonschema.Draft202012Validator(load_schema())
    for err in sorted(validator.iter_errors(receipt), key=lambda e: list(e.absolute_path)):
        path = ".".join(str(p) for p in err.absolute_path) or "<root>"
        reasons.append(f"schema:{path}: {err.message}")

    if not isinstance(receipt, dict):
        return False, reasons or ["receipt must be a JSON object"]

    if receipt.get("verdict") != "PASS":
        reasons.append(f"verdict is {receipt.get('verdict')!r}, expected 'PASS'")

    dev_info = receipt.get("device_info")
    if not isinstance(dev_info, dict) or not dev_info.get("available"):
        reasons.append("device_info.available is not true")

    workloads = receipt.get("workloads")
    if not isinstance(workloads, dict):
        reasons.append("missing workloads object")
        return False, reasons

    backend = dev_info.get("backend", "unknown") if isinstance(dev_info, dict) else "unknown"
    resolved = dev_info.get("resolved") if isinstance(dev_info, dict) else None

    union_unsup: set[str] = set()
    union_fb: set[str] = set()
    for name in ("qlora", "grpo"):
        w = workloads.get(name)
        if not isinstance(w, dict):
            reasons.append(f"missing workload '{name}'")
            continue
        union_unsup.update(w.get("unsupported_ops") or [])
        union_fb.update(w.get("cpu_fallback_ops") or [])
        reasons.extend(_check_workload_gate(name, w, backend, resolved))

    if sorted(union_unsup) != sorted(receipt.get("unsupported_ops") or []):
        reasons.append("top-level unsupported_ops disagrees with workloads union")
    if sorted(union_fb) != sorted(receipt.get("cpu_fallback_ops") or []):
        reasons.append("top-level cpu_fallback_ops disagrees with workloads union")
    if receipt.get("unsupported_ops"):
        reasons.append(f"top-level unsupported_ops non-empty: {receipt['unsupported_ops']}")
    if receipt.get("cpu_fallback_ops"):
        reasons.append(f"top-level cpu_fallback_ops non-empty: {receipt['cpu_fallback_ops']}")

    return len(reasons) == 0, reasons


def run_negative_control(*, seed: int = 42, steps: int = 3, warmup_steps: int = 1) -> dict[str, Any]:
    """Feed one honest receipt, one silent-CPU-fallback receipt, and one diverged-loss receipt to the gate."""
    honest = run_benchmark(device="cpu", seed=seed, steps=steps, warmup_steps=warmup_steps)

    silent_fallback = copy.deepcopy(honest)
    silent_fallback["device"] = "cuda:0"
    silent_fallback["device_info"] = {
        "requested": "cuda:0",
        "resolved": "cuda:0",
        "backend": "cuda",
        "available": True,
        "device_name": "negative-control-synthetic-gpu",
    }
    silent_fallback["workloads"]["qlora"]["executed_device"] = "cpu"
    silent_fallback["workloads"]["qlora"]["cpu_fallback_ops"] = ["aten.index.Tensor"]
    silent_fallback["workloads"]["grpo"]["executed_device"] = "cuda:0"
    silent_fallback["cpu_fallback_ops"] = ["aten.index.Tensor"]

    diverged_loss = copy.deepcopy(honest)
    bad_losses = [round(5.5 * (4.0**i), 4) for i in range(steps)]
    if len(bad_losses) == 1:
        bad_losses = [142.7]
    diverged_loss["workloads"]["qlora"]["per_step_loss"] = bad_losses
    diverged_loss["workloads"]["qlora"]["loss_initial"] = bad_losses[0]
    diverged_loss["workloads"]["qlora"]["loss_final"] = bad_losses[-1]
    diverged_loss["workloads"]["qlora"]["loss_diverged"] = False

    honest_ok, honest_reasons = evaluate_receipt(honest)
    fb_ok, fb_reasons = evaluate_receipt(silent_fallback)
    div_ok, div_reasons = evaluate_receipt(diverged_loss)

    passed = honest_ok and (not fb_ok) and (not div_ok)
    return {
        "schema": NEGATIVE_CONTROL_SCHEMA_ID,
        "passed": passed,
        "controls": {
            "honest": {"expected": "accept", "accepted": honest_ok, "reasons": honest_reasons},
            "silent_cpu_fallback": {"expected": "reject", "accepted": fb_ok, "reasons": fb_reasons},
            "diverged_loss": {"expected": "reject", "accepted": div_ok, "reasons": div_reasons},
        },
    }


def _load_strict_json(path: Path) -> Any:
    def _reject_constant(token: str) -> Any:
        raise ValueError(f"non-standard JSON constant not allowed: {token}")

    return json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject_constant)


def _write_json(path: Path | None, payload: dict[str, Any]) -> None:
    text = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Device-selectable PyTorch QLoRA and GRPO training-step micro-benchmark.",
    )
    parser.add_argument("--device", default="cpu", help="Target PyTorch device (e.g. cpu, cuda:0, hip:0, mps).")
    parser.add_argument("--seed", type=int, default=42, help="Fixed random seed (default: 42).")
    parser.add_argument("--steps", type=int, default=3, help="Measured steps per workload (default: 3).")
    parser.add_argument("--warmup-steps", type=int, default=1, help="Warmup steps per workload (default: 1).")
    parser.add_argument("--out", type=Path, default=None, help="Output path for the JSON receipt or report.")
    parser.add_argument("--check", type=Path, default=None, help="Validate an existing JSON receipt through the gate.")
    parser.add_argument(
        "--negative-control",
        action="store_true",
        help="Run honest, silent-CPU-fallback, and diverged-loss controls through the gate.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    if args.check is not None:
        try:
            receipt = _load_strict_json(args.check)
        except Exception as exc:  # noqa: BLE001
            sys.stderr.write(f"FAIL: could not parse strict JSON receipt {args.check}: {exc}\n")
            return EXIT_GATE_FAILED
        ok, reasons = evaluate_receipt(receipt)
        if not ok:
            sys.stderr.write("FAIL: receipt rejected by gate:\n" + "\n".join(f"  - {r}" for r in reasons) + "\n")
            return EXIT_GATE_FAILED
        sys.stdout.write(f"PASS: {args.check} accepted by schema and gate\n")
        return EXIT_OK

    if args.negative_control:
        report = run_negative_control(seed=args.seed, steps=args.steps, warmup_steps=args.warmup_steps)
        _write_json(args.out, report)
        return EXIT_OK if report["passed"] else EXIT_GATE_FAILED

    receipt = run_benchmark(device=args.device, seed=args.seed, steps=args.steps, warmup_steps=args.warmup_steps)
    _write_json(args.out, receipt)

    if not receipt["device_info"]["available"]:
        sys.stderr.write(f"ERROR: {receipt['failure_reasons'][0]}\n")
        return EXIT_UNAVAILABLE_DEVICE

    ok, reasons = evaluate_receipt(receipt)
    if not ok:
        sys.stderr.write("FAIL: benchmark receipt failed gate:\n" + "\n".join(f"  - {r}" for r in reasons) + "\n")
        return EXIT_GATE_FAILED
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
