#!/usr/bin/env python3
"""Full-Vocab On-Policy Distillation (OPD) for Free: Hidden-State Transport + Blockwise Exact KL.

Implements Brandon Amos's "Full-vocab OPD for free!" (Dec 16, 2026;
https://bamos.github.io/2026/12/16/full-vocab-opd), combining:

1. **Hidden-State Transport** (KDFlow / DeepSeek-V4 / Mistral Large 4 / Beam):
   Teacher nodes transmit compact pre-LM-head hidden states H_T [N, d_T]
   (optionally compacted to active trainable tokens only) plus an integrity-
   checked reference to the frozen teacher LM head W_T [V, d_T], instead of
   full-vocabulary logits [N, V]. Cuts wire/IPC payload by V / d_T
   (~60-121x for Qwen4-35B-A3B at V = 248,320).

2. **Blockwise Exact Full-Vocab Divergence** (Beam Algorithm 1 + FlashAttention-
   style recomputed backward):
   Computes exact full-vocabulary Reverse KL, Forward KL, or Generalized
   Jensen-Shannon Divergence (JSD; Agarwal et al., ICLR 2024) over all V
   tokens without ever materializing [N, V] logits, log-probs, or gradients:
     - Token chunking over blocks of size C reduces peak logit memory from
       O(N * V) to O(C * V) (or O(C * B) with ``tile_projection=True``).
     - Two-pass online softmax statistics (Milakov & Gimelshein, 2018) over
       vocabulary tiles of size B avoid [C, V] log_softmax buffers.
     - Analytic recomputed backward reuses saved per-token softmax statistics
       (m_S, lam_S, m_T, lam_T) and per-token KL terms from forward, requiring
       only a single tiled vocabulary pass and zero saved [N, V] / [C, V]
       activations across forward -> backward.

3. **Zero-Logit-Materialization DPG + OPD Fusion** for SelfForge Gen-5:
   Provides ``blockwise_per_example_logp`` and ``opd_delight_combined_loss``
   so Delightful Policy Gradient (``scripts/delight.py``) and Full-Vocab OPD
   can train together directly from backbone hidden states without ever
   allocating [B, T, V] logit tensors.

Usage (parity + Qwen4 V=248,320 memory benchmark):
    python3 scripts/full_vocab_opd.py bench --n-tokens 256 --vocab-size 248320
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import struct
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

VALID_DIVERGENCES = ("reverse_kl", "forward_kl", "jsd")
PACKET_MAGIC = b"SFOPD01\x00"

_DTYPE_NAME_TO_TORCH: dict[str, torch.dtype] = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
    "float64": torch.float64,
}
_TORCH_TO_DTYPE_NAME: dict[torch.dtype, str] = {
    v: k for k, v in _DTYPE_NAME_TO_TORCH.items()
}


@dataclass(frozen=True)
class OPDConfig:
    """Configuration for Full-Vocab Blockwise OPD."""

    divergence: str = "reverse_kl"          # "reverse_kl" | "forward_kl" | "jsd"
    jsd_beta: float = 0.5                   # GKD mixture beta in (0, 1): m = beta*q + (1-beta)*p
    token_chunk_size: int = 128             # C in Algorithm 1: O(C * V) logit buffer
    vocab_tile_size: int = 32768            # B in Algorithm 1: online softmax / KL tile
    tile_projection: bool = False           # True -> project W[V_b] per tile for O(C * B) memory
    student_temperature: float = 1.0        # tau_S > 0
    teacher_temperature: float = 1.0        # tau_T > 0
    student_softcap: float | None = None    # c_S > 0: c_S * tanh(a_S / c_S)
    teacher_softcap: float | None = None    # c_T > 0: c_T * tanh(a_T / c_T)
    opd_weight: float = 1.0                 # weight when combined with DPG / RL loss
    transport_dtype: str = "bfloat16"       # wire dtype for TeacherHiddenPacket

    def validate(self) -> None:
        if self.divergence not in VALID_DIVERGENCES:
            raise ValueError(
                f"divergence must be one of {VALID_DIVERGENCES}, got {self.divergence!r}"
            )
        if not (0.0 < self.jsd_beta < 1.0):
            raise ValueError(f"jsd_beta must be in (0, 1), got {self.jsd_beta}")
        if self.token_chunk_size <= 0:
            raise ValueError(f"token_chunk_size must be > 0, got {self.token_chunk_size}")
        if self.vocab_tile_size <= 0:
            raise ValueError(f"vocab_tile_size must be > 0, got {self.vocab_tile_size}")
        # json.loads admits NaN/Infinity literals and both slip past a bare
        # <= 0 comparison (NaN compares false): an inf temperature turns the
        # scaled logits uniform, a NaN one poisons every divergence. The
        # scaling fields must be finite as well as positive.
        for _name in ("student_temperature", "teacher_temperature"):
            _v = getattr(self, _name)
            if not math.isfinite(_v) or _v <= 0.0:
                raise ValueError(f"{_name} must be a finite number > 0, got {_v!r}")
        for _name in ("student_softcap", "teacher_softcap"):
            _v = getattr(self, _name)
            if _v is not None and (not math.isfinite(_v) or _v <= 0.0):
                raise ValueError(f"{_name} must be a finite number > 0 or None, got {_v!r}")
        if self.transport_dtype not in _DTYPE_NAME_TO_TORCH:
            raise ValueError(
                f"transport_dtype must be one of {tuple(_DTYPE_NAME_TO_TORCH)}, "
                f"got {self.transport_dtype!r}"
            )


# ---------------------------------------------------------------------------
# Pillar 1: Hidden-State Transport
# ---------------------------------------------------------------------------


def _tensor_raw_bytes(t: torch.Tensor) -> bytes:
    """Return raw little-endian byte buffer of a contiguous CPU tensor without pickle."""
    t_cpu = t.detach().cpu().contiguous()
    if t_cpu.numel() == 0:
        return b""
    return bytes(t_cpu.view(torch.uint8).numpy().tobytes())


def _tensor_from_raw_bytes(
    raw: bytes, shape: Sequence[int], dtype: torch.dtype
) -> torch.Tensor:
    """Reconstruct a tensor from raw bytes without pickle or untyped_storage UB."""
    shape_tuple = tuple(int(s) for s in shape)
    numel = math.prod(shape_tuple) if shape_tuple else 1
    elem_size = torch.tensor([], dtype=dtype).element_size()
    expected = numel * elem_size
    if len(raw) != expected:
        raise ValueError(
            f"Raw tensor payload length mismatch: expected {expected} bytes "
            f"for shape {shape_tuple} dtype {dtype}, got {len(raw)}"
        )
    if expected == 0:
        return torch.empty(shape_tuple, dtype=dtype)
    buf = torch.frombuffer(bytearray(raw), dtype=torch.uint8)
    return buf.view(dtype).reshape(shape_tuple).clone()


def compute_lm_head_sha256(
    weight: torch.Tensor, bias: torch.Tensor | None = None
) -> str:
    """Deterministic SHA-256 fingerprint of a frozen LM head (shape, dtype, bytes)."""
    h = hashlib.sha256()
    w_cpu = weight.detach().cpu().contiguous()
    h.update(f"w:{tuple(w_cpu.shape)}:{w_cpu.dtype}:".encode("utf-8"))
    # Hash in bounded row chunks so 248k x 4096 heads do not spike RAM.
    row_step = 4096
    for r0 in range(0, w_cpu.shape[0], row_step):
        chunk = w_cpu[r0 : r0 + row_step].view(torch.uint8)
        h.update(chunk.numpy().tobytes())
    if bias is not None:
        b_cpu = bias.detach().cpu().contiguous()
        h.update(f"b:{tuple(b_cpu.shape)}:{b_cpu.dtype}:".encode("utf-8"))
        h.update(b_cpu.view(torch.uint8).numpy().tobytes())
    else:
        h.update(b"b:none")
    return h.hexdigest()


@dataclass(frozen=True)
class LMHeadRef:
    """Immutable descriptor tying transported hidden states to a frozen teacher LM head."""

    vocab_size: int
    hidden_size: int
    has_bias: bool
    head_sha256: str
    head_id: str = ""
    softcap: float | None = None
    temperature: float = 1.0

    @classmethod
    def from_weights(
        cls,
        weight: torch.Tensor,
        bias: torch.Tensor | None = None,
        *,
        head_id: str = "",
        softcap: float | None = None,
        temperature: float = 1.0,
    ) -> "LMHeadRef":
        if weight.ndim != 2:
            raise ValueError(f"LM head weight must be 2D [V, d], got {tuple(weight.shape)}")
        if bias is not None and (bias.ndim != 1 or bias.shape[0] != weight.shape[0]):
            raise ValueError(
                f"LM head bias must be 1D [V={weight.shape[0]}], got {tuple(bias.shape)}"
            )
        return cls(
            vocab_size=int(weight.shape[0]),
            hidden_size=int(weight.shape[1]),
            has_bias=bias is not None,
            head_sha256=compute_lm_head_sha256(weight, bias),
            head_id=head_id,
            softcap=softcap,
            temperature=float(temperature),
        )

    @classmethod
    def from_module(
        cls,
        lm_head: nn.Module,
        *,
        head_id: str = "",
        softcap: float | None = None,
        temperature: float = 1.0,
    ) -> "LMHeadRef":
        weight = getattr(lm_head, "weight", None)
        if weight is None:
            raise ValueError("lm_head module has no .weight attribute")
        bias = getattr(lm_head, "bias", None)
        return cls.from_weights(
            weight, bias, head_id=head_id, softcap=softcap, temperature=temperature
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "LMHeadRef":
        ref = cls(
            vocab_size=int(data["vocab_size"]),
            hidden_size=int(data["hidden_size"]),
            has_bias=bool(data["has_bias"]),
            head_sha256=str(data["head_sha256"]),
            head_id=str(data.get("head_id", "")),
            softcap=None if data.get("softcap") is None else float(data["softcap"]),
            temperature=float(data.get("temperature", 1.0)),
        )
        if not math.isfinite(ref.temperature) or ref.temperature <= 0.0:
            raise ValueError(
                f"head reference temperature must be a finite number > 0, "
                f"got {ref.temperature!r}")
        if ref.softcap is not None and (not math.isfinite(ref.softcap) or ref.softcap <= 0.0):
            raise ValueError(
                f"head reference softcap must be a finite number > 0 or None, "
                f"got {ref.softcap!r}")
        return ref

    def verify_matches(self, expected: "LMHeadRef") -> None:
        if self.vocab_size != expected.vocab_size or self.hidden_size != expected.hidden_size:
            raise ValueError(
                f"Teacher LM head shape mismatch: packet expects "
                f"({self.vocab_size}, {self.hidden_size}) vs local "
                f"({expected.vocab_size}, {expected.hidden_size})"
            )
        if self.head_sha256 != expected.head_sha256:
            raise ValueError(
                f"Teacher LM head SHA-256 mismatch: packet={self.head_sha256[:12]} "
                f"vs local={expected.head_sha256[:12]}"
            )
        if self.softcap != expected.softcap or self.temperature != expected.temperature:
            raise ValueError(
                f"Teacher LM head scaling mismatch: packet=(softcap={self.softcap}, "
                f"T={self.temperature}) vs local=(softcap={expected.softcap}, "
                f"T={expected.temperature})"
            )


class FrozenTeacherDriftError(RuntimeError):
    """A teacher module drifted after the frozen-teacher pin (WB #276)."""


class FrozenTeacherInvariant:
    """Pin a teacher module at bind time; verify it never drifts (WB #276).

    The credit-assignment contract requires the teacher to be the same
    function for the whole distillation: a swapped checkpoint, an optimizer
    step that leaked into teacher params, or a ``train()`` flip re-arming
    dropout silently rewrites every downstream advantage. Bind captures
    a chunked SHA-256 over every parameter (same machinery as
    ``compute_lm_head_sha256``) and refuses modules that are trainable or
    in train mode; ``verify()`` re-checks all three and raises
    ``FrozenTeacherDriftError`` on any drift.
    """

    def __init__(self, module: nn.Module, *, name: str = "teacher") -> None:
        self.name = str(name)
        self.param_count, self.sha256 = self._pin(module)

    def _pin(self, module: nn.Module) -> tuple[int, str]:
        if module.training:
            raise ValueError(f"{self.name}: bind requires eval mode")
        bad = [n for n, p in module.named_parameters() if p.requires_grad]
        if bad:
            raise ValueError(
                f"{self.name}: frozen teachers may not require grad: {bad[:4]}"
            )
        params = [p.detach() for p in module.parameters()]
        if not params:
            raise ValueError(f"{self.name}: module has no parameters to pin")
        return sum(p.numel() for p in params), self._fingerprint(params)

    @staticmethod
    def _fingerprint(params: Sequence[torch.Tensor]) -> str:
        h = hashlib.sha256()
        for i, p in enumerate(params):
            cpu = p.cpu().contiguous()
            h.update(f"{i}:{tuple(cpu.shape)}:{cpu.dtype}:".encode("utf-8"))
            h.update(cpu.reshape(-1).view(torch.uint8).numpy().tobytes())
        return h.hexdigest()

    def verify(self, module: nn.Module) -> None:
        """Re-check the pin; raises FrozenTeacherDriftError on any drift."""
        if module.training:
            raise FrozenTeacherDriftError(f"{self.name}: module flipped to train mode")
        bad = [n for n, p in module.named_parameters() if p.requires_grad]
        if bad:
            raise FrozenTeacherDriftError(
                f"{self.name}: requires_grad re-enabled on {bad[:4]}"
            )
        params = [p.detach() for p in module.parameters()]
        if sum(p.numel() for p in params) != self.param_count:
            raise FrozenTeacherDriftError(f"{self.name}: parameter count changed")
        if self._fingerprint(params) != self.sha256:
            raise FrozenTeacherDriftError(f"{self.name}: parameter bytes drifted")


@dataclass
class TeacherHiddenPacket:
    """Compact hidden-state payload sent from teacher node to trainer node.

    When ``active_indices`` is not None, ``hidden_states`` holds ONLY the
    compacted trainable rows ``[N_active, d_T]`` corresponding to flattened
    indices in ``original_shape`` (stripping prompt and padding tokens off
    the wire).
    """

    hidden_states: torch.Tensor              # [N_sent, d_T] on CPU, contiguous
    head_ref: LMHeadRef
    original_shape: tuple[int, ...]          # (N,) or (B, T) before flattening/compaction
    active_indices: torch.Tensor | None = None  # [N_sent] int32 flat indices when compacted
    seq_ids: tuple[str, ...] = ()

    @property
    def n_total_tokens(self) -> int:
        return int(math.prod(self.original_shape)) if self.original_shape else 0

    @property
    def n_sent_tokens(self) -> int:
        return int(self.hidden_states.shape[0])

    @property
    def hidden_size(self) -> int:
        return int(self.hidden_states.shape[1])

    @property
    def payload_bytes(self) -> int:
        h_bytes = self.hidden_states.numel() * self.hidden_states.element_size()
        idx_bytes = (
            self.active_indices.numel() * self.active_indices.element_size()
            if self.active_indices is not None
            else 0
        )
        return int(h_bytes + idx_bytes)


def transport_stats(
    n_tokens: int,
    hidden_size: int,
    vocab_size: int,
    *,
    logit_dtype_bytes: int = 2,
    hidden_dtype_bytes: int = 2,
    active_tokens: int | None = None,
) -> dict[str, float | int]:
    """Compare wire/IPC payload of naive [N, V] logits vs [N_active, d_T] hidden states."""
    if n_tokens <= 0 or hidden_size <= 0 or vocab_size <= 0:
        raise ValueError("n_tokens, hidden_size, and vocab_size must be positive")
    sent = n_tokens if active_tokens is None else int(active_tokens)
    if sent < 0 or sent > n_tokens:
        raise ValueError(f"active_tokens ({sent}) must be in [0, {n_tokens}]")

    naive_bytes = int(n_tokens) * int(vocab_size) * int(logit_dtype_bytes)
    hidden_bytes = sent * int(hidden_size) * int(hidden_dtype_bytes)
    index_bytes = (sent * 4) if (active_tokens is not None and sent < n_tokens) else 0
    total_hidden_bytes = hidden_bytes + index_bytes
    ratio = (naive_bytes / total_hidden_bytes) if total_hidden_bytes > 0 else float("inf")
    dense_ratio = (vocab_size * logit_dtype_bytes) / (hidden_size * hidden_dtype_bytes)
    return {
        "n_tokens": int(n_tokens),
        "active_tokens": int(sent),
        "hidden_size": int(hidden_size),
        "vocab_size": int(vocab_size),
        "naive_logit_bytes": naive_bytes,
        "hidden_state_bytes": total_hidden_bytes,
        "naive_logit_mib": naive_bytes / (1024.0 ** 2),
        "hidden_state_mib": total_hidden_bytes / (1024.0 ** 2),
        "dense_compression_ratio": float(dense_ratio),
        "effective_compression_ratio": float(ratio),
    }


def pack_teacher_hidden(
    hidden_states: torch.Tensor,
    head_ref: LMHeadRef,
    *,
    trainable_mask: torch.Tensor | None = None,
    dtype: torch.dtype | str | None = torch.bfloat16,
    seq_ids: Sequence[str] = (),
) -> TeacherHiddenPacket:
    """Pack teacher pre-LM-head hidden states [N, d_T] or [B, T, d_T] for transport."""
    if hidden_states.ndim not in (2, 3):
        raise ValueError(
            f"hidden_states must be 2D [N, d] or 3D [B, T, d], got {tuple(hidden_states.shape)}"
        )
    if hidden_states.shape[-1] != head_ref.hidden_size:
        raise ValueError(
            f"hidden_states last dim ({hidden_states.shape[-1]}) != "
            f"head_ref.hidden_size ({head_ref.hidden_size})"
        )
    if isinstance(dtype, str):
        if dtype not in _DTYPE_NAME_TO_TORCH:
            raise ValueError(f"Unsupported transport dtype {dtype!r}")
        wire_dtype = _DTYPE_NAME_TO_TORCH[dtype]
    elif dtype is None:
        wire_dtype = hidden_states.dtype
    else:
        wire_dtype = dtype

    orig_shape = tuple(int(s) for s in hidden_states.shape[:-1])
    flat = hidden_states.detach().reshape(-1, head_ref.hidden_size)

    active_indices: torch.Tensor | None = None
    if trainable_mask is not None:
        mask_flat = trainable_mask.detach().reshape(-1).bool()
        if mask_flat.shape[0] != flat.shape[0]:
            raise ValueError(
                f"trainable_mask numel ({mask_flat.shape[0]}) != "
                f"hidden_states tokens ({flat.shape[0]})"
            )
        idx = torch.nonzero(mask_flat, as_tuple=False).squeeze(-1)
        flat = flat.index_select(0, idx)
        active_indices = idx.to(device="cpu", dtype=torch.int32).contiguous()

    packed = flat.to(device="cpu", dtype=wire_dtype).contiguous()
    return TeacherHiddenPacket(
        hidden_states=packed,
        head_ref=head_ref,
        original_shape=orig_shape,
        active_indices=active_indices,
        seq_ids=tuple(str(s) for s in seq_ids),
    )


def unpack_teacher_hidden(
    packet: TeacherHiddenPacket,
    *,
    expected_head_ref: LMHeadRef | None = None,
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
    scatter_dense: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Validate and move a ``TeacherHiddenPacket`` onto the trainer device.

    Returns ``(hidden_states, active_indices)``.
    - If ``scatter_dense=False`` (default): returns compacted ``[N_active, d_T]``
      and ``active_indices`` (or dense ``[*original_shape, d_T]`` and ``None``
      when the packet was not mask-compacted).
    - If ``scatter_dense=True``: scatters compacted rows back into a zero-filled
      ``[*original_shape, d_T]`` tensor and returns ``(dense, active_indices)``.
    """
    if expected_head_ref is not None:
        packet.head_ref.verify_matches(expected_head_ref)

    h = packet.hidden_states
    if dtype is not None or device is not None:
        h = h.to(device=device, dtype=dtype)
    idx = (
        packet.active_indices.to(device=device, dtype=torch.long)
        if packet.active_indices is not None
        else None
    )

    if idx is None:
        return h.reshape(*packet.original_shape, packet.hidden_size), None

    if not scatter_dense:
        return h, idx

    total = packet.n_total_tokens
    dense = torch.zeros((total, packet.hidden_size), device=h.device, dtype=h.dtype)
    if idx.numel() > 0:
        dense.index_copy_(0, idx, h)
    return dense.reshape(*packet.original_shape, packet.hidden_size), idx


def serialize_hidden_packet(packet: TeacherHiddenPacket) -> bytes:
    """Serialize a ``TeacherHiddenPacket`` to a pickle-free, SHA-256-checked binary frame."""
    dtype_name = _TORCH_TO_DTYPE_NAME.get(packet.hidden_states.dtype)
    if dtype_name is None:
        raise ValueError(f"Unsupported tensor dtype for wire framing: {packet.hidden_states.dtype}")

    h_bytes = _tensor_raw_bytes(packet.hidden_states)
    idx_bytes = (
        _tensor_raw_bytes(packet.active_indices.to(torch.int32))
        if packet.active_indices is not None
        else b""
    )
    payload = h_bytes + idx_bytes
    payload_sha = hashlib.sha256(payload).hexdigest()

    meta = {
        "version": 1,
        "dtype": dtype_name,
        "hidden_shape": list(packet.hidden_states.shape),
        "original_shape": list(packet.original_shape),
        "has_active_indices": packet.active_indices is not None,
        "h_nbytes": len(h_bytes),
        "idx_nbytes": len(idx_bytes),
        "payload_sha256": payload_sha,
        "head_ref": packet.head_ref.to_dict(),
        "seq_ids": list(packet.seq_ids),
    }
    meta_bytes = json.dumps(meta, separators=(",", ":"), sort_keys=True).encode("utf-8")
    return PACKET_MAGIC + struct.pack("<I", len(meta_bytes)) + meta_bytes + payload


def deserialize_hidden_packet(buf: bytes) -> TeacherHiddenPacket:
    """Deserialize and integrity-verify a framed ``TeacherHiddenPacket``."""
    header_len = len(PACKET_MAGIC) + 4
    if len(buf) < header_len or buf[: len(PACKET_MAGIC)] != PACKET_MAGIC:
        raise ValueError("Invalid TeacherHiddenPacket magic header")
    (meta_len,) = struct.unpack("<I", buf[len(PACKET_MAGIC) : header_len])
    meta_end = header_len + meta_len
    if meta_end > len(buf):
        raise ValueError("Truncated TeacherHiddenPacket metadata header")

    meta = json.loads(buf[header_len:meta_end].decode("utf-8"))
    if meta.get("version") != 1:
        raise ValueError(f"Unsupported TeacherHiddenPacket version: {meta.get('version')}")

    payload = buf[meta_end:]
    expected_sha = meta["payload_sha256"]
    actual_sha = hashlib.sha256(payload).hexdigest()
    if actual_sha != expected_sha:
        raise ValueError(
            f"TeacherHiddenPacket SHA-256 mismatch: expected {expected_sha[:12]}, "
            f"got {actual_sha[:12]}"
        )

    h_nbytes = int(meta["h_nbytes"])
    idx_nbytes = int(meta["idx_nbytes"])
    if h_nbytes + idx_nbytes != len(payload):
        raise ValueError("TeacherHiddenPacket payload byte count mismatch")

    dtype = _DTYPE_NAME_TO_TORCH[meta["dtype"]]
    h_tensor = _tensor_from_raw_bytes(payload[:h_nbytes], meta["hidden_shape"], dtype)
    active_indices: torch.Tensor | None = None
    if meta["has_active_indices"]:
        n_idx = int(meta["hidden_shape"][0])
        active_indices = _tensor_from_raw_bytes(
            payload[h_nbytes : h_nbytes + idx_nbytes], (n_idx,), torch.int32
        )

    return TeacherHiddenPacket(
        hidden_states=h_tensor,
        head_ref=LMHeadRef.from_dict(meta["head_ref"]),
        original_shape=tuple(int(x) for x in meta["original_shape"]),
        active_indices=active_indices,
        seq_ids=tuple(str(s) for s in meta.get("seq_ids", ())),
    )


def chunk_hidden_packet(
    packet: TeacherHiddenPacket, max_chunk_bytes: int = 16 * 1024 * 1024
) -> list[dict[str, Any]]:
    """Split a serialized hidden packet into bounded-size streaming transport frames."""
    if max_chunk_bytes <= 0:
        raise ValueError(f"max_chunk_bytes must be > 0, got {max_chunk_bytes}")
    raw = serialize_hidden_packet(packet)
    total_sha = hashlib.sha256(raw).hexdigest()
    n_chunks = max(1, math.ceil(len(raw) / max_chunk_bytes))
    frames: list[dict[str, Any]] = []
    for i in range(n_chunks):
        chunk = raw[i * max_chunk_bytes : (i + 1) * max_chunk_bytes]
        frames.append(
            {
                "chunk_index": i,
                "num_chunks": n_chunks,
                "total_bytes": len(raw),
                "total_sha256": total_sha,
                "chunk_sha256": hashlib.sha256(chunk).hexdigest(),
                "data": chunk,
            }
        )
    return frames


def reassemble_hidden_packets(frames: Sequence[dict[str, Any]]) -> TeacherHiddenPacket:
    """Reassemble and verify streamed transport frames back into a ``TeacherHiddenPacket``."""
    if not frames:
        raise ValueError("Cannot reassemble empty frame sequence")
    ordered = sorted(frames, key=lambda f: int(f["chunk_index"]))
    num_chunks = int(ordered[0]["num_chunks"])
    total_sha = str(ordered[0]["total_sha256"])
    total_bytes = int(ordered[0]["total_bytes"])
    if len(ordered) != num_chunks:
        raise ValueError(f"Expected {num_chunks} chunks, received {len(ordered)}")

    parts: list[bytes] = []
    for expected_idx, f in enumerate(ordered):
        if int(f["chunk_index"]) != expected_idx:
            raise ValueError(f"Missing or duplicate chunk_index {expected_idx}")
        if str(f["total_sha256"]) != total_sha or int(f["num_chunks"]) != num_chunks:
            raise ValueError("Mismatched stream metadata across chunks")
        chunk = bytes(f["data"])
        if hashlib.sha256(chunk).hexdigest() != str(f["chunk_sha256"]):
            raise ValueError(f"Corrupted chunk payload at index {expected_idx}")
        parts.append(chunk)

    raw = b"".join(parts)
    if len(raw) != total_bytes or hashlib.sha256(raw).hexdigest() != total_sha:
        raise ValueError("Reassembled stream failed total length/SHA-256 check")
    return deserialize_hidden_packet(raw)


# ---------------------------------------------------------------------------
# Pillar 2: Blockwise Exact Full-Vocab Divergence (Forward + Recomputed Backward)
# ---------------------------------------------------------------------------


def _apply_softcap_and_temp(
    raw: torch.Tensor, softcap: float | None, temperature: float
) -> torch.Tensor:
    out = raw
    if softcap is not None:
        out = softcap * torch.tanh(out / softcap)
    if temperature != 1.0:
        out = out / temperature
    return out


def _softcap_temp_grad_scale(
    raw: torch.Tensor, softcap: float | None, temperature: float
) -> torch.Tensor | float:
    scale: torch.Tensor | float = 1.0 / temperature
    if softcap is not None:
        th = torch.tanh(raw / softcap)
        scale = (1.0 - th * th) * scale
    return scale


def _same_tensor(a: torch.Tensor, b: torch.Tensor) -> bool:
    return (
        a.device == b.device
        and a.dtype == b.dtype
        and a.shape == b.shape
        and a.stride() == b.stride()
        and a.storage_offset() == b.storage_offset()
        and a.untyped_storage().data_ptr() == b.untyped_storage().data_ptr()
    )


def _same_optional_tensor(a: torch.Tensor | None, b: torch.Tensor | None) -> bool:
    if a is None or b is None:
        return a is None and b is None
    return _same_tensor(a, b)


def _project_chunk(
    h_chunk: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None
) -> torch.Tensor:
    h_w = h_chunk if h_chunk.dtype == weight.dtype else h_chunk.to(weight.dtype)
    b_w = None if bias is None else (bias if bias.dtype == weight.dtype else bias.to(weight.dtype))
    return F.linear(h_w, weight, b_w)


def _to_work_dtype(x: torch.Tensor, work_dtype: torch.dtype) -> torch.Tensor:
    return x if x.dtype == work_dtype else x.to(work_dtype)


def _online_softmax_stats_from_logits(
    z_raw: torch.Tensor,
    *,
    vocab_tile_size: int,
    softcap: float | None,
    temperature: float,
    work_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Milakov & Gimelshein (2018) online softmax stats (m, lambda) over vocab tiles."""
    c, vocab = z_raw.shape
    device = z_raw.device
    m = torch.empty((c,), dtype=work_dtype, device=device)
    s = torch.empty((c,), dtype=work_dtype, device=device)
    for v0 in range(0, vocab, vocab_tile_size):
        v1 = min(v0 + vocab_tile_size, vocab)
        u = _apply_softcap_and_temp(
            _to_work_dtype(z_raw[:, v0:v1], work_dtype), softcap, temperature
        )
        tile_max = u.max(dim=-1).values
        if v0 == 0:
            m = tile_max
            s = torch.exp(u - m.unsqueeze(-1)).sum(dim=-1)
        else:
            m_new = torch.maximum(m, tile_max)
            s = s * torch.exp(m - m_new) + torch.exp(u - m_new.unsqueeze(-1)).sum(dim=-1)
            m = m_new
    return m, torch.log(s)


def _online_softmax_stats_tiled_proj(
    h_chunk: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    *,
    vocab_tile_size: int,
    softcap: float | None,
    temperature: float,
    work_dtype: torch.dtype,
    targets: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """O(C * B) softmax stats and optional target scores from the same tiles."""
    c = h_chunk.shape[0]
    vocab = weight.shape[0]
    device = h_chunk.device
    h_w = h_chunk if h_chunk.dtype == weight.dtype else h_chunk.to(weight.dtype)
    b_w = None if bias is None else (bias if bias.dtype == weight.dtype else bias.to(weight.dtype))
    m = torch.empty((c,), dtype=work_dtype, device=device)
    s = torch.empty((c,), dtype=work_dtype, device=device)
    target_u = torch.zeros_like(m) if targets is not None else None
    for v0 in range(0, vocab, vocab_tile_size):
        v1 = min(v0 + vocab_tile_size, vocab)
        b_tile = None if b_w is None else b_w[v0:v1]
        a_tile = _project_chunk(h_w, weight[v0:v1], b_tile)
        u = _apply_softcap_and_temp(_to_work_dtype(a_tile, work_dtype), softcap, temperature)
        if targets is not None:
            # Use the projected score, not a separate dot product: low-precision
            # products and a separately added bias can round differently.
            local = targets - v0
            inside = (local >= 0) & (local < v1 - v0)
            col = local.clamp(0, v1 - v0 - 1).unsqueeze(-1)
            target_u = torch.where(inside, u.gather(-1, col).squeeze(-1), target_u)
        tile_max = u.max(dim=-1).values
        if v0 == 0:
            m = tile_max
            s = torch.exp(u - m.unsqueeze(-1)).sum(dim=-1)
        else:
            m_new = torch.maximum(m, tile_max)
            s = s * torch.exp(m - m_new) + torch.exp(u - m_new.unsqueeze(-1)).sum(dim=-1)
            m = m_new
    return m, torch.log(s), target_u


def _online_softmax_stats_shared_pair(
    h_cat_w: torch.Tensor,
    c_len: int,
    weight: torch.Tensor,
    bias_w: torch.Tensor | None,
    *,
    vocab_tile_size: int,
    student_softcap: float | None,
    student_temperature: float,
    teacher_softcap: float | None,
    teacher_temperature: float,
    work_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute student and teacher softmax stats in one pass over a shared LM head."""
    vocab = weight.shape[0]
    device = h_cat_w.device
    m_s = torch.empty((c_len,), dtype=work_dtype, device=device)
    z_s = torch.empty((c_len,), dtype=work_dtype, device=device)
    m_t = torch.empty((c_len,), dtype=work_dtype, device=device)
    z_t = torch.empty((c_len,), dtype=work_dtype, device=device)
    for v0 in range(0, vocab, vocab_tile_size):
        v1 = min(v0 + vocab_tile_size, vocab)
        b_tile = None if bias_w is None else bias_w[v0:v1]
        a_cat = F.linear(h_cat_w, weight[v0:v1], b_tile)
        u_s = _apply_softcap_and_temp(
            _to_work_dtype(a_cat[:c_len], work_dtype), student_softcap, student_temperature
        )
        u_t = _apply_softcap_and_temp(
            _to_work_dtype(a_cat[c_len:], work_dtype), teacher_softcap, teacher_temperature
        )
        del a_cat
        tile_max_s = u_s.max(dim=-1).values
        tile_max_t = u_t.max(dim=-1).values
        if v0 == 0:
            m_s = tile_max_s
            m_t = tile_max_t
            z_s = torch.exp(u_s - m_s.unsqueeze(-1)).sum(dim=-1)
            z_t = torch.exp(u_t - m_t.unsqueeze(-1)).sum(dim=-1)
        else:
            m_s_new = torch.maximum(m_s, tile_max_s)
            m_t_new = torch.maximum(m_t, tile_max_t)
            z_s = z_s * torch.exp(m_s - m_s_new) + torch.exp(u_s - m_s_new.unsqueeze(-1)).sum(dim=-1)
            z_t = z_t * torch.exp(m_t - m_t_new) + torch.exp(u_t - m_t_new.unsqueeze(-1)).sum(dim=-1)
            m_s = m_s_new
            m_t = m_t_new
        del u_s, u_t
    return m_s, torch.log(z_s), m_t, torch.log(z_t)


def _online_kl_single_pass(
    *,
    c_len: int,
    vocab: int,
    vocab_tile_size: int,
    divergence: str,
    tile_projection: bool,
    shared_head: bool,
    h_s_w: torch.Tensor,
    h_t_w: torch.Tensor,
    h_cat_w: torch.Tensor | None,
    student_weight: torch.Tensor,
    student_bias_w: torch.Tensor | None,
    teacher_weight: torch.Tensor,
    teacher_bias_w: torch.Tensor | None,
    z_s_c: torch.Tensor | None,
    z_t_c: torch.Tensor | None,
    student_softcap: float | None,
    student_temperature: float,
    teacher_softcap: float | None,
    teacher_temperature: float,
    work_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact shift-invariant single-pass online KL over vocab tiles.

    Maintains shifted normalizers ``(m_s, Z_s)``, ``(m_t, Z_t)`` and the
    shifted unnormalized KL sum:
      reverse_kl: ``A_s = sum_v exp(u_{s,v} - m_s) * ((u_{s,v} - m_s) - (u_{t,v} - m_t))``
      forward_kl: ``A_t = sum_v exp(u_{t,v} - m_t) * ((u_{t,v} - m_t) - (u_{s,v} - m_s))``
    When maxima update to ``(m_s', m_t')`` with ``d_s = m_s - m_s' <= 0`` and
    ``d_t = m_t - m_t' <= 0``, the previous accumulator rescales exactly as
    ``exp(d_s) * (A_s + Z_s * (d_s - d_t))`` (and symmetrically for forward_kl).
    Final KL is ``A_s / Z_s + log(Z_t) - log(Z_s)`` (reverse) or
    ``A_t / Z_t + log(Z_s) - log(Z_t)`` (forward), using a single LM-head pass.
    """
    device = h_s_w.device
    m_s = torch.empty((c_len,), dtype=work_dtype, device=device)
    z_s = torch.empty((c_len,), dtype=work_dtype, device=device)
    m_t = torch.empty((c_len,), dtype=work_dtype, device=device)
    z_t = torch.empty((c_len,), dtype=work_dtype, device=device)
    acc = torch.empty((c_len,), dtype=work_dtype, device=device)
    is_reverse = divergence == "reverse_kl"

    for v0 in range(0, vocab, vocab_tile_size):
        v1 = min(v0 + vocab_tile_size, vocab)
        if tile_projection:
            if shared_head:
                b_tile = None if student_bias_w is None else student_bias_w[v0:v1]
                a_cat = F.linear(h_cat_w, student_weight[v0:v1], b_tile)
                a_s = _to_work_dtype(a_cat[:c_len], work_dtype)
                a_t = _to_work_dtype(a_cat[c_len:], work_dtype)
                del a_cat
            else:
                a_s = _to_work_dtype(
                    F.linear(
                        h_s_w,
                        student_weight[v0:v1],
                        None if student_bias_w is None else student_bias_w[v0:v1],
                    ),
                    work_dtype,
                )
                a_t = _to_work_dtype(
                    F.linear(
                        h_t_w,
                        teacher_weight[v0:v1],
                        None if teacher_bias_w is None else teacher_bias_w[v0:v1],
                    ),
                    work_dtype,
                )
        else:
            a_s = _to_work_dtype(z_s_c[:, v0:v1], work_dtype)
            a_t = _to_work_dtype(z_t_c[:, v0:v1], work_dtype)

        u_s = _apply_softcap_and_temp(a_s, student_softcap, student_temperature)
        u_t = _apply_softcap_and_temp(a_t, teacher_softcap, teacher_temperature)
        del a_s, a_t

        tile_max_s = u_s.max(dim=-1).values
        tile_max_t = u_t.max(dim=-1).values
        if v0 == 0:
            m_s = tile_max_s
            m_t = tile_max_t
            ds_tile = u_s - m_s.unsqueeze(-1)
            dt_tile = u_t - m_t.unsqueeze(-1)
            del u_s, u_t
            if is_reverse:
                z_t = torch.exp(dt_tile).sum(dim=-1)
                exp_s = torch.exp(ds_tile)
                z_s = exp_s.sum(dim=-1)
                ds_tile.sub_(dt_tile)
                del dt_tile
                acc = exp_s.mul_(ds_tile).sum(dim=-1)
                del exp_s, ds_tile
            else:
                z_s = torch.exp(ds_tile).sum(dim=-1)
                exp_t = torch.exp(dt_tile)
                z_t = exp_t.sum(dim=-1)
                dt_tile.sub_(ds_tile)
                del ds_tile
                acc = exp_t.mul_(dt_tile).sum(dim=-1)
                del exp_t, dt_tile
        else:
            m_s_new = torch.maximum(m_s, tile_max_s)
            m_t_new = torch.maximum(m_t, tile_max_t)
            d_s = m_s - m_s_new
            d_t = m_t - m_t_new
            scale_s = torch.exp(d_s)
            scale_t = torch.exp(d_t)
            ds_tile = u_s - m_s_new.unsqueeze(-1)
            dt_tile = u_t - m_t_new.unsqueeze(-1)
            del u_s, u_t
            if is_reverse:
                z_t_tile = torch.exp(dt_tile).sum(dim=-1)
                exp_s = torch.exp(ds_tile)
                z_s_tile = exp_s.sum(dim=-1)
                ds_tile.sub_(dt_tile)
                del dt_tile
                acc_tile = exp_s.mul_(ds_tile).sum(dim=-1)
                del exp_s, ds_tile
                acc = scale_s * (acc + z_s * (d_s - d_t)) + acc_tile
            else:
                z_s_tile = torch.exp(ds_tile).sum(dim=-1)
                exp_t = torch.exp(dt_tile)
                z_t_tile = exp_t.sum(dim=-1)
                dt_tile.sub_(ds_tile)
                del ds_tile
                acc_tile = exp_t.mul_(dt_tile).sum(dim=-1)
                del exp_t, dt_tile
                acc = scale_t * (acc + z_t * (d_t - d_s)) + acc_tile
            z_s = z_s * scale_s + z_s_tile
            z_t = z_t * scale_t + z_t_tile
            m_s = m_s_new
            m_t = m_t_new

    lam_s = torch.log(z_s)
    lam_t = torch.log(z_t)
    if is_reverse:
        k_chunk = (acc / z_s) + (lam_t - lam_s)
    else:
        k_chunk = (acc / z_t) + (lam_s - lam_t)
    return k_chunk, m_s, lam_s, m_t, lam_t


class _BlockwiseOPDFunction(torch.autograd.Function):
    """Exact blockwise full-vocab OPD forward + FlashAttention-style recomputed backward.

    Never materializes [N, V] logits, log-probs, or gradients.
    """

    @staticmethod
    def forward(
        ctx,
        student_hidden: torch.Tensor,
        teacher_hidden: torch.Tensor,
        student_weight: torch.Tensor,
        student_bias: torch.Tensor | None,
        teacher_weight: torch.Tensor,
        teacher_bias: torch.Tensor | None,
        divergence: str,
        jsd_beta: float,
        token_chunk_size: int,
        vocab_tile_size: int,
        tile_projection: bool,
        student_temperature: float,
        teacher_temperature: float,
        student_softcap: float | None,
        teacher_softcap: float | None,
    ) -> torch.Tensor:
        n_tokens = student_hidden.shape[0]
        vocab = student_weight.shape[0]
        device = student_hidden.device
        work_dtype = (
            torch.float64
            if student_hidden.dtype == torch.float64
            else torch.float32
        )

        k_out = torch.zeros((n_tokens,), dtype=work_dtype, device=device)
        m_s_all = torch.empty((n_tokens,), dtype=work_dtype, device=device)
        lam_s_all = torch.empty((n_tokens,), dtype=work_dtype, device=device)
        m_t_all = torch.empty((n_tokens,), dtype=work_dtype, device=device)
        lam_t_all = torch.empty((n_tokens,), dtype=work_dtype, device=device)
        # Auxiliary saved per-token term for backward:
        #   reverse_kl -> K_i = D_KL(p || q)
        #   jsd        -> K_{p||m, i} = D_KL(p || m)
        #   forward_kl -> unused (zero)
        aux_all = torch.zeros((n_tokens,), dtype=work_dtype, device=device)

        log_beta = math.log(jsd_beta) if divergence == "jsd" else 0.0
        log_1m_beta = math.log(1.0 - jsd_beta) if divergence == "jsd" else 0.0
        shared_head = _same_tensor(student_weight, teacher_weight) and _same_optional_tensor(
            student_bias, teacher_bias
        )
        ws_dtype = student_weight.dtype
        wt_dtype = teacher_weight.dtype
        student_bias_w = (
            None
            if student_bias is None
            else (student_bias if student_bias.dtype == ws_dtype else student_bias.to(ws_dtype))
        )
        teacher_bias_w = (
            student_bias_w
            if shared_head
            else (
                None
                if teacher_bias is None
                else (
                    teacher_bias
                    if teacher_bias.dtype == wt_dtype
                    else teacher_bias.to(wt_dtype)
                )
            )
        )

        with torch.no_grad():
            for i0 in range(0, n_tokens, token_chunk_size):
                i1 = min(i0 + token_chunk_size, n_tokens)
                c_len = i1 - i0
                h_s_c = student_hidden[i0:i1]
                h_t_c = teacher_hidden[i0:i1]
                h_s_w = h_s_c if h_s_c.dtype == ws_dtype else h_s_c.to(ws_dtype)
                h_t_w = h_t_c if h_t_c.dtype == wt_dtype else h_t_c.to(wt_dtype)
                h_cat_w = torch.cat((h_s_w, h_t_w), dim=0) if shared_head else None

                if tile_projection:
                    z_s_c = None
                    z_t_c = None
                elif shared_head:
                    z_cat = F.linear(h_cat_w, student_weight, student_bias_w)
                    z_s_c = z_cat[:c_len]
                    z_t_c = z_cat[c_len:]
                    del z_cat
                else:
                    z_s_c = F.linear(h_s_w, student_weight, student_bias_w)
                    z_t_c = F.linear(h_t_w, teacher_weight, teacher_bias_w)

                if divergence in ("reverse_kl", "forward_kl"):
                    k_chunk, m_s, lam_s, m_t, lam_t = _online_kl_single_pass(
                        c_len=c_len,
                        vocab=vocab,
                        vocab_tile_size=vocab_tile_size,
                        divergence=divergence,
                        tile_projection=tile_projection,
                        shared_head=shared_head,
                        h_s_w=h_s_w,
                        h_t_w=h_t_w,
                        h_cat_w=h_cat_w,
                        student_weight=student_weight,
                        student_bias_w=student_bias_w,
                        teacher_weight=teacher_weight,
                        teacher_bias_w=teacher_bias_w,
                        z_s_c=z_s_c,
                        z_t_c=z_t_c,
                        student_softcap=student_softcap,
                        student_temperature=student_temperature,
                        teacher_softcap=teacher_softcap,
                        teacher_temperature=teacher_temperature,
                        work_dtype=work_dtype,
                    )
                    m_s_all[i0:i1] = m_s
                    lam_s_all[i0:i1] = lam_s
                    m_t_all[i0:i1] = m_t
                    lam_t_all[i0:i1] = lam_t
                    k_out[i0:i1] = k_chunk
                    if divergence == "reverse_kl":
                        aux_all[i0:i1] = k_chunk
                    del z_s_c, z_t_c
                    continue

                # Generalized JSD requires exact normalized log_p and log_q for log_m.
                if tile_projection:
                    if shared_head:
                        m_s, lam_s, m_t, lam_t = _online_softmax_stats_shared_pair(
                            h_cat_w,
                            c_len,
                            student_weight,
                            student_bias_w,
                            vocab_tile_size=vocab_tile_size,
                            student_softcap=student_softcap,
                            student_temperature=student_temperature,
                            teacher_softcap=teacher_softcap,
                            teacher_temperature=teacher_temperature,
                            work_dtype=work_dtype,
                        )
                    else:
                        m_s, lam_s, _ = _online_softmax_stats_tiled_proj(
                            h_s_w, student_weight, student_bias_w,
                            vocab_tile_size=vocab_tile_size,
                            softcap=student_softcap,
                            temperature=student_temperature,
                            work_dtype=work_dtype,
                        )
                        m_t, lam_t, _ = _online_softmax_stats_tiled_proj(
                            h_t_w, teacher_weight, teacher_bias_w,
                            vocab_tile_size=vocab_tile_size,
                            softcap=teacher_softcap,
                            temperature=teacher_temperature,
                            work_dtype=work_dtype,
                        )
                else:
                    m_s, lam_s = _online_softmax_stats_from_logits(
                        z_s_c,
                        vocab_tile_size=vocab_tile_size,
                        softcap=student_softcap,
                        temperature=student_temperature,
                        work_dtype=work_dtype,
                    )
                    m_t, lam_t = _online_softmax_stats_from_logits(
                        z_t_c,
                        vocab_tile_size=vocab_tile_size,
                        softcap=teacher_softcap,
                        temperature=teacher_temperature,
                        work_dtype=work_dtype,
                    )

                m_s_all[i0:i1] = m_s
                lam_s_all[i0:i1] = lam_s
                m_t_all[i0:i1] = m_t
                lam_t_all[i0:i1] = lam_t

                m_s_col = m_s.unsqueeze(-1)
                lam_s_col = lam_s.unsqueeze(-1)
                m_t_col = m_t.unsqueeze(-1)
                lam_t_col = lam_t.unsqueeze(-1)

                k_chunk = torch.zeros((c_len,), dtype=work_dtype, device=device)
                aux_chunk = torch.zeros((c_len,), dtype=work_dtype, device=device)

                for v0 in range(0, vocab, vocab_tile_size):
                    v1 = min(v0 + vocab_tile_size, vocab)
                    if tile_projection:
                        if shared_head:
                            b_tile = None if student_bias_w is None else student_bias_w[v0:v1]
                            a_cat = F.linear(h_cat_w, student_weight[v0:v1], b_tile)
                            a_s = _to_work_dtype(a_cat[:c_len], work_dtype)
                            a_t = _to_work_dtype(a_cat[c_len:], work_dtype)
                            del a_cat
                        else:
                            a_s = _to_work_dtype(
                                F.linear(
                                    h_s_w,
                                    student_weight[v0:v1],
                                    None if student_bias_w is None else student_bias_w[v0:v1],
                                ),
                                work_dtype,
                            )
                            a_t = _to_work_dtype(
                                F.linear(
                                    h_t_w,
                                    teacher_weight[v0:v1],
                                    None if teacher_bias_w is None else teacher_bias_w[v0:v1],
                                ),
                                work_dtype,
                            )
                    else:
                        a_s = _to_work_dtype(z_s_c[:, v0:v1], work_dtype)
                        a_t = _to_work_dtype(z_t_c[:, v0:v1], work_dtype)

                    u_s = _apply_softcap_and_temp(a_s, student_softcap, student_temperature)
                    u_t = _apply_softcap_and_temp(a_t, teacher_softcap, teacher_temperature)
                    del a_s, a_t

                    log_p = (u_s - m_s_col) - lam_s_col
                    log_q = (u_t - m_t_col) - lam_t_col
                    del u_s, u_t

                    p = torch.exp(log_p)
                    q = torch.exp(log_q)
                    log_m = torch.logaddexp(log_beta + log_q, log_1m_beta + log_p)
                    k_pm = (p * (log_p - log_m)).sum(dim=-1)
                    k_qm = (q * (log_q - log_m)).sum(dim=-1)
                    aux_chunk = aux_chunk + k_pm
                    k_chunk = k_chunk + jsd_beta * k_qm + (1.0 - jsd_beta) * k_pm

                k_out[i0:i1] = k_chunk
                aux_all[i0:i1] = aux_chunk

                # Immediately release chunk logit buffers.
                del z_s_c, z_t_c

        ctx.save_for_backward(
            student_hidden,
            teacher_hidden,
            student_weight,
            student_bias if student_bias is not None else torch.empty(0, device=device),
            teacher_weight,
            teacher_bias if teacher_bias is not None else torch.empty(0, device=device),
            m_s_all,
            lam_s_all,
            m_t_all,
            lam_t_all,
            aux_all,
        )
        ctx.has_student_bias = student_bias is not None
        ctx.has_teacher_bias = teacher_bias is not None
        ctx.divergence = divergence
        ctx.jsd_beta = jsd_beta
        ctx.token_chunk_size = token_chunk_size
        ctx.vocab_tile_size = vocab_tile_size
        ctx.tile_projection = tile_projection
        ctx.student_temperature = student_temperature
        ctx.teacher_temperature = teacher_temperature
        ctx.student_softcap = student_softcap
        ctx.teacher_softcap = teacher_softcap
        ctx.work_dtype = work_dtype

        return k_out

    @staticmethod
    def backward(ctx, grad_k: torch.Tensor):
        (
            student_hidden,
            teacher_hidden,
            student_weight,
            student_bias_saved,
            teacher_weight,
            teacher_bias_saved,
            m_s_all,
            lam_s_all,
            m_t_all,
            lam_t_all,
            aux_all,
        ) = ctx.saved_tensors
        student_bias = student_bias_saved if ctx.has_student_bias else None
        teacher_bias = teacher_bias_saved if ctx.has_teacher_bias else None

        need_h = ctx.needs_input_grad[0]
        need_w = ctx.needs_input_grad[2]
        need_b = ctx.has_student_bias and ctx.needs_input_grad[3]

        n_tokens = student_hidden.shape[0]
        vocab = student_weight.shape[0]
        device = student_hidden.device
        work_dtype = ctx.work_dtype
        divergence = ctx.divergence
        jsd_beta = ctx.jsd_beta
        log_beta = math.log(jsd_beta) if divergence == "jsd" else 0.0
        log_1m_beta = math.log(1.0 - jsd_beta) if divergence == "jsd" else 0.0

        grad_h = (
            torch.zeros(student_hidden.shape, dtype=work_dtype, device=device)
            if need_h
            else None
        )
        grad_w = (
            torch.zeros(student_weight.shape, dtype=work_dtype, device=device)
            if need_w
            else None
        )
        grad_b = (
            torch.zeros(student_bias.shape, dtype=work_dtype, device=device)
            if need_b
            else None
        )

        if not (need_h or need_w or need_b):
            return (None,) * 15

        grad_k_work = grad_k.to(work_dtype)
        w_dtype = student_weight.dtype
        wt_dtype = teacher_weight.dtype
        shared_head = _same_tensor(student_weight, teacher_weight) and _same_optional_tensor(
            student_bias, teacher_bias
        )
        student_bias_w = (
            None
            if student_bias is None
            else (student_bias if student_bias.dtype == w_dtype else student_bias.to(w_dtype))
        )
        teacher_bias_w = (
            student_bias_w
            if shared_head
            else (
                None
                if teacher_bias is None
                else (
                    teacher_bias
                    if teacher_bias.dtype == wt_dtype
                    else teacher_bias.to(wt_dtype)
                )
            )
        )
        same_work_w = w_dtype == work_dtype

        with torch.no_grad():
            for i0 in range(0, n_tokens, ctx.token_chunk_size):
                i1 = min(i0 + ctx.token_chunk_size, n_tokens)
                gk_c = grad_k_work[i0:i1]
                if not torch.any(gk_c != 0):
                    continue

                c_len = i1 - i0
                h_s_c = student_hidden[i0:i1]
                h_t_c = teacher_hidden[i0:i1]
                h_s_w = h_s_c if h_s_c.dtype == w_dtype else h_s_c.to(w_dtype)
                h_t_w = h_t_c if h_t_c.dtype == wt_dtype else h_t_c.to(wt_dtype)
                h_cat_w = torch.cat((h_s_w, h_t_w), dim=0) if shared_head else None

                if ctx.tile_projection:
                    z_s_c = None
                    z_t_c = None
                elif shared_head:
                    z_cat = F.linear(h_cat_w, student_weight, student_bias_w)
                    z_s_c = z_cat[:c_len]
                    z_t_c = z_cat[c_len:]
                    del z_cat
                else:
                    z_s_c = F.linear(h_s_w, student_weight, student_bias_w)
                    z_t_c = F.linear(h_t_w, teacher_weight, teacher_bias_w)

                m_s_col = m_s_all[i0:i1].unsqueeze(-1)
                lam_s_col = lam_s_all[i0:i1].unsqueeze(-1)
                m_t_col = m_t_all[i0:i1].unsqueeze(-1)
                lam_t_col = lam_t_all[i0:i1].unsqueeze(-1)
                aux_col = aux_all[i0:i1].unsqueeze(-1)
                gk_col = gk_c.unsqueeze(-1)

                dh_c = (
                    torch.zeros(h_s_c.shape, dtype=work_dtype, device=device)
                    if need_h
                    else None
                )

                for v0 in range(0, vocab, ctx.vocab_tile_size):
                    v1 = min(v0 + ctx.vocab_tile_size, vocab)
                    w_s_tile = student_weight[v0:v1]

                    if ctx.tile_projection:
                        if shared_head:
                            b_tile = None if student_bias_w is None else student_bias_w[v0:v1]
                            a_cat = F.linear(h_cat_w, w_s_tile, b_tile)
                            a_s = _to_work_dtype(a_cat[:c_len], work_dtype)
                            a_t = _to_work_dtype(a_cat[c_len:], work_dtype)
                            del a_cat
                        else:
                            a_s = _to_work_dtype(
                                F.linear(
                                    h_s_w,
                                    w_s_tile,
                                    None if student_bias_w is None else student_bias_w[v0:v1],
                                ),
                                work_dtype,
                            )
                            a_t = _to_work_dtype(
                                F.linear(
                                    h_t_w,
                                    teacher_weight[v0:v1],
                                    None if teacher_bias_w is None else teacher_bias_w[v0:v1],
                                ),
                                work_dtype,
                            )
                    else:
                        a_s = _to_work_dtype(z_s_c[:, v0:v1], work_dtype)
                        a_t = _to_work_dtype(z_t_c[:, v0:v1], work_dtype)

                    u_s = _apply_softcap_and_temp(
                        a_s, ctx.student_softcap, ctx.student_temperature
                    )
                    u_t = _apply_softcap_and_temp(
                        a_t, ctx.teacher_softcap, ctx.teacher_temperature
                    )

                    log_p = (u_s - m_s_col) - lam_s_col
                    log_q = (u_t - m_t_col) - lam_t_col
                    p = torch.exp(log_p)

                    if divergence == "reverse_kl":
                        # dK_i / du_{S,v} = p_v * (log p_v - log q_v - K_i)
                        log_p.sub_(log_q).sub_(aux_col)
                        g_u = p.mul_(log_p).mul_(gk_col)
                    elif divergence == "forward_kl":
                        # dK_i / du_{S,v} = p_v - q_v
                        g_u = p.sub_(torch.exp(log_q)).mul_(gk_col)
                    else:  # jsd
                        # dJSD_i / du_{S,v} = (1 - beta) * p_v * (log p_v - log m_v - K_{p||m, i})
                        log_m = torch.logaddexp(log_beta + log_q, log_1m_beta + log_p)
                        log_p.sub_(log_m).sub_(aux_col)
                        g_u = p.mul_(log_p).mul_(gk_col * (1.0 - jsd_beta))

                    g_a = g_u * _softcap_temp_grad_scale(
                        a_s, ctx.student_softcap, ctx.student_temperature
                    )

                    if need_b:
                        grad_b[v0:v1] += g_a.sum(dim=0)

                    # Avoid casting full W_S tiles to fp32 when W_S is bf16/fp16.
                    g_a_mat = g_a if same_work_w else g_a.to(w_dtype)
                    if need_h:
                        if same_work_w:
                            dh_c.addmm_(g_a_mat, w_s_tile)
                        else:
                            dh_c += (g_a_mat @ w_s_tile).to(work_dtype)
                    if need_w:
                        if same_work_w:
                            grad_w[v0:v1].addmm_(g_a_mat.transpose(0, 1), h_s_w)
                        else:
                            grad_w[v0:v1] += (g_a_mat.transpose(0, 1) @ h_s_w).to(work_dtype)

                if need_h:
                    grad_h[i0:i1] = dh_c

                del z_s_c, z_t_c

        out_h = grad_h.to(student_hidden.dtype) if grad_h is not None else None
        out_w = grad_w.to(student_weight.dtype) if grad_w is not None else None
        out_b = grad_b.to(student_bias.dtype) if grad_b is not None else None
        return (
            out_h, None, out_w, out_b, None, None,
            None, None, None, None, None, None, None, None, None,
        )


def blockwise_opd_per_token_loss(
    student_hidden: torch.Tensor,
    teacher_hidden: torch.Tensor,
    student_weight: torch.Tensor,
    teacher_weight: torch.Tensor,
    *,
    student_bias: torch.Tensor | None = None,
    teacher_bias: torch.Tensor | None = None,
    config: OPDConfig = OPDConfig(),
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute exact full-vocab per-token OPD divergence without [N, V] materialization.

    Accepts ``student_hidden`` of shape ``[N, d_S]`` or ``[B, T, d_S]`` and
    ``teacher_hidden`` of shape ``[N, d_T]`` or ``[B, T, d_T]`` (``d_S`` and
    ``d_T`` may differ; vocabulary size ``V`` must match).

    When ``mask`` is provided, only active (``mask != 0``) tokens are projected
    through the LM heads, saving both compute and memory on prompt/padding rows.
    """
    config.validate()

    if student_hidden.ndim not in (2, 3):
        raise ValueError(
            f"student_hidden must be 2D or 3D, got {tuple(student_hidden.shape)}"
        )
    if teacher_hidden.shape[:-1] != student_hidden.shape[:-1]:
        raise ValueError(
            f"Leading shapes must match: student={tuple(student_hidden.shape[:-1])} "
            f"vs teacher={tuple(teacher_hidden.shape[:-1])}"
        )
    if student_weight.ndim != 2 or teacher_weight.ndim != 2:
        raise ValueError("student_weight and teacher_weight must be 2D [V, d]")
    if student_weight.shape[0] != teacher_weight.shape[0]:
        raise ValueError(
            f"Vocab size mismatch: student={student_weight.shape[0]} "
            f"vs teacher={teacher_weight.shape[0]}"
        )
    if student_weight.shape[1] != student_hidden.shape[-1]:
        raise ValueError(
            f"student_hidden dim ({student_hidden.shape[-1]}) != "
            f"student_weight dim ({student_weight.shape[1]})"
        )
    if teacher_weight.shape[1] != teacher_hidden.shape[-1]:
        raise ValueError(
            f"teacher_hidden dim ({teacher_hidden.shape[-1]}) != "
            f"teacher_weight dim ({teacher_weight.shape[1]})"
        )

    lead_shape = student_hidden.shape[:-1]
    h_s_flat = student_hidden.reshape(-1, student_hidden.shape[-1])
    # Teacher is frozen by definition of OPD: detach to guarantee zero graph retention.
    h_t_flat = teacher_hidden.detach().reshape(-1, teacher_hidden.shape[-1])
    w_t = teacher_weight.detach()
    b_t = teacher_bias.detach() if teacher_bias is not None else None
    n_total = h_s_flat.shape[0]
    work_dtype = torch.float64 if student_hidden.dtype == torch.float64 else torch.float32

    if n_total == 0:
        return (h_s_flat.sum() * 0.0).to(work_dtype).expand(lead_shape)

    if mask is not None:
        mask_flat = mask.reshape(-1).bool()
        if mask_flat.shape[0] != n_total:
            raise ValueError(
                f"mask numel ({mask_flat.shape[0]}) != token count ({n_total})"
            )
        active_idx = torch.nonzero(mask_flat, as_tuple=False).squeeze(-1)
        if active_idx.numel() == 0:
            zero = (h_s_flat[:1].sum() * 0.0).to(work_dtype)
            return zero.expand(n_total).reshape(lead_shape)
        active_k = _BlockwiseOPDFunction.apply(
            h_s_flat.index_select(0, active_idx),
            h_t_flat.index_select(0, active_idx),
            student_weight,
            student_bias,
            w_t,
            b_t,
            config.divergence,
            config.jsd_beta,
            config.token_chunk_size,
            config.vocab_tile_size,
            config.tile_projection,
            config.student_temperature,
            config.teacher_temperature,
            config.student_softcap,
            config.teacher_softcap,
        )
        out_flat = torch.zeros((n_total,), dtype=active_k.dtype, device=active_k.device)
        out_flat = out_flat.index_copy(0, active_idx, active_k)
        return out_flat.reshape(lead_shape)

    out_flat = _BlockwiseOPDFunction.apply(
        h_s_flat,
        h_t_flat,
        student_weight,
        student_bias,
        w_t,
        b_t,
        config.divergence,
        config.jsd_beta,
        config.token_chunk_size,
        config.vocab_tile_size,
        config.tile_projection,
        config.student_temperature,
        config.teacher_temperature,
        config.student_softcap,
        config.teacher_softcap,
    )
    return out_flat.reshape(lead_shape)


def blockwise_opd_loss(
    student_hidden: torch.Tensor,
    teacher_hidden: torch.Tensor,
    student_weight: torch.Tensor,
    teacher_weight: torch.Tensor,
    *,
    student_bias: torch.Tensor | None = None,
    teacher_bias: torch.Tensor | None = None,
    config: OPDConfig = OPDConfig(),
    mask: torch.Tensor | None = None,
    weights: torch.Tensor | None = None,
    reduction: str = "mean",
) -> torch.Tensor:
    """Reduced full-vocab blockwise OPD loss supporting masking & token weights."""
    if reduction not in ("mean", "sum", "none"):
        raise ValueError(f"reduction must be 'mean', 'sum', or 'none', got {reduction!r}")

    per_tok = blockwise_opd_per_token_loss(
        student_hidden,
        teacher_hidden,
        student_weight,
        teacher_weight,
        student_bias=student_bias,
        teacher_bias=teacher_bias,
        config=config,
        mask=mask,
    )
    if weights is not None:
        per_tok = per_tok * weights.to(per_tok.dtype)

    if reduction == "none":
        return per_tok
    if reduction == "sum":
        return per_tok.sum()

    # reduction == "mean"
    if mask is not None:
        denom = mask.to(per_tok.dtype).sum().clamp(min=1.0)
        return per_tok.sum() / denom
    return per_tok.mean()


def naive_full_vocab_opd_per_token_loss(
    student_hidden: torch.Tensor,
    teacher_hidden: torch.Tensor,
    student_weight: torch.Tensor,
    teacher_weight: torch.Tensor,
    *,
    student_bias: torch.Tensor | None = None,
    teacher_bias: torch.Tensor | None = None,
    config: OPDConfig = OPDConfig(),
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Reference materialized [N, V] full-vocab OPD loss (for parity tests & benchmarks)."""
    config.validate()
    work_dtype = torch.float64 if student_hidden.dtype == torch.float64 else torch.float32
    lead_shape = student_hidden.shape[:-1]
    h_s = student_hidden.reshape(-1, student_hidden.shape[-1])
    h_t = teacher_hidden.detach().reshape(-1, teacher_hidden.shape[-1])

    z_s = _project_chunk(h_s, student_weight, student_bias).to(work_dtype)
    with torch.no_grad():
        z_t = _project_chunk(
            h_t,
            teacher_weight.detach(),
            teacher_bias.detach() if teacher_bias is not None else None,
        ).to(work_dtype)

    u_s = _apply_softcap_and_temp(z_s, config.student_softcap, config.student_temperature)
    u_t = _apply_softcap_and_temp(z_t, config.teacher_softcap, config.teacher_temperature)

    log_p = F.log_softmax(u_s, dim=-1)
    log_q = F.log_softmax(u_t, dim=-1)

    if config.divergence == "reverse_kl":
        p = torch.exp(log_p)
        k = (p * (log_p - log_q)).sum(dim=-1)
    elif config.divergence == "forward_kl":
        q = torch.exp(log_q)
        k = (q * (log_q - log_p)).sum(dim=-1)
    else:
        p = torch.exp(log_p)
        q = torch.exp(log_q)
        log_m = torch.logaddexp(
            math.log(config.jsd_beta) + log_q,
            math.log(1.0 - config.jsd_beta) + log_p,
        )
        k = (
            config.jsd_beta * (q * (log_q - log_m)).sum(dim=-1)
            + (1.0 - config.jsd_beta) * (p * (log_p - log_m)).sum(dim=-1)
        )

    if mask is not None:
        k = k * mask.reshape(-1).to(k.dtype)
    return k.reshape(lead_shape)


# ---------------------------------------------------------------------------
# Zero-Logit-Materialization Target Log-Prob (for DPG + Full-Vocab OPD fusion)
# ---------------------------------------------------------------------------


class _BlockwiseTargetLogpFunction(torch.autograd.Function):
    """Exact target-token log p(y_i | h_i) computed blockwise without [N, V] logits."""

    @staticmethod
    def forward(
        ctx,
        hidden: torch.Tensor,
        targets: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        token_chunk_size: int,
        vocab_tile_size: int,
        tile_projection: bool,
        temperature: float,
        softcap: float | None,
    ) -> torch.Tensor:
        n_tokens = hidden.shape[0]
        device = hidden.device
        work_dtype = torch.float64 if hidden.dtype == torch.float64 else torch.float32

        logp_out = torch.zeros((n_tokens,), dtype=work_dtype, device=device)
        m_all = torch.empty((n_tokens,), dtype=work_dtype, device=device)
        lam_all = torch.empty((n_tokens,), dtype=work_dtype, device=device)

        with torch.no_grad():
            for i0 in range(0, n_tokens, token_chunk_size):
                i1 = min(i0 + token_chunk_size, n_tokens)
                h_c = hidden[i0:i1]
                tgt_c = targets[i0:i1]

                if tile_projection:
                    m, lam, u_tgt = _online_softmax_stats_tiled_proj(
                        h_c, weight, bias,
                        vocab_tile_size=vocab_tile_size,
                        softcap=softcap,
                        temperature=temperature,
                        work_dtype=work_dtype,
                        targets=tgt_c,
                    )
                else:
                    z_c = _project_chunk(h_c, weight, bias)
                    m, lam = _online_softmax_stats_from_logits(
                        z_c,
                        vocab_tile_size=vocab_tile_size,
                        softcap=softcap,
                        temperature=temperature,
                        work_dtype=work_dtype,
                    )
                    a_tgt = z_c.gather(-1, tgt_c.unsqueeze(-1)).squeeze(-1).to(work_dtype)
                    u_tgt = _apply_softcap_and_temp(a_tgt, softcap, temperature)
                    del z_c

                logp_out[i0:i1] = (u_tgt - m) - lam
                m_all[i0:i1] = m
                lam_all[i0:i1] = lam

        ctx.save_for_backward(
            hidden,
            targets,
            weight,
            bias if bias is not None else torch.empty(0, device=device),
            m_all,
            lam_all,
        )
        ctx.has_bias = bias is not None
        ctx.token_chunk_size = token_chunk_size
        ctx.vocab_tile_size = vocab_tile_size
        ctx.tile_projection = tile_projection
        ctx.temperature = temperature
        ctx.softcap = softcap
        ctx.work_dtype = work_dtype
        return logp_out

    @staticmethod
    def backward(ctx, grad_logp: torch.Tensor):
        hidden, targets, weight, bias_saved, m_all, lam_all = ctx.saved_tensors
        bias = bias_saved if ctx.has_bias else None

        need_h = ctx.needs_input_grad[0]
        need_w = ctx.needs_input_grad[2]
        need_b = ctx.has_bias and ctx.needs_input_grad[3]
        if not (need_h or need_w or need_b):
            return (None,) * 9

        n_tokens = hidden.shape[0]
        vocab = weight.shape[0]
        device = hidden.device
        work_dtype = ctx.work_dtype
        w_dtype = weight.dtype
        gl_work = grad_logp.to(work_dtype)

        grad_h = (
            torch.zeros(hidden.shape, dtype=work_dtype, device=device)
            if need_h
            else None
        )
        grad_w = (
            torch.zeros(weight.shape, dtype=work_dtype, device=device)
            if need_w
            else None
        )
        grad_b = (
            torch.zeros(bias.shape, dtype=work_dtype, device=device)
            if need_b
            else None
        )

        with torch.no_grad():
            for i0 in range(0, n_tokens, ctx.token_chunk_size):
                i1 = min(i0 + ctx.token_chunk_size, n_tokens)
                gl_c = gl_work[i0:i1]
                if not torch.any(gl_c != 0):
                    continue

                h_c = hidden[i0:i1]
                h_w = h_c if h_c.dtype == w_dtype else h_c.to(w_dtype)
                tgt_c = targets[i0:i1]
                m_col = m_all[i0:i1].unsqueeze(-1)
                lam_col = lam_all[i0:i1].unsqueeze(-1)
                gl_col = gl_c.unsqueeze(-1)

                z_c = None if ctx.tile_projection else _project_chunk(h_c, weight, bias)
                dh_c = (
                    torch.zeros(h_c.shape, dtype=work_dtype, device=device)
                    if need_h
                    else None
                )

                for v0 in range(0, vocab, ctx.vocab_tile_size):
                    v1 = min(v0 + ctx.vocab_tile_size, vocab)
                    w_tile = weight[v0:v1]
                    if ctx.tile_projection:
                        a_tile = _project_chunk(
                            h_c,
                            w_tile,
                            None if bias is None else bias[v0:v1],
                        ).to(work_dtype)
                    else:
                        a_tile = z_c[:, v0:v1].to(work_dtype).contiguous()

                    u_tile = _apply_softcap_and_temp(a_tile, ctx.softcap, ctx.temperature)
                    p_tile = torch.exp((u_tile - m_col) - lam_col)

                    # d log p(y_i) / d u_{i, v} = 1[v == y_i] - p_{i, v}
                    g_u = -gl_col * p_tile
                    in_tile = (tgt_c >= v0) & (tgt_c < v1)
                    if torch.any(in_tile):
                        row_idx = torch.nonzero(in_tile, as_tuple=False).squeeze(-1)
                        col_idx = tgt_c.index_select(0, row_idx) - v0
                        g_u[row_idx, col_idx] = g_u[row_idx, col_idx] + gl_c.index_select(
                            0, row_idx
                        )

                    g_a = g_u * _softcap_temp_grad_scale(
                        a_tile, ctx.softcap, ctx.temperature
                    )
                    if need_b:
                        grad_b[v0:v1] += g_a.sum(dim=0)
                    g_a_mat = g_a if g_a.dtype == w_dtype else g_a.to(w_dtype)
                    if need_h:
                        dh_c += (g_a_mat @ w_tile).to(work_dtype)
                    if need_w:
                        grad_w[v0:v1] += (g_a_mat.transpose(0, 1) @ h_w).to(work_dtype)

                if need_h:
                    grad_h[i0:i1] = dh_c
                del z_c

        out_h = grad_h.to(hidden.dtype) if grad_h is not None else None
        out_w = grad_w.to(weight.dtype) if grad_w is not None else None
        out_b = grad_b.to(bias.dtype) if grad_b is not None else None
        return (out_h, None, out_w, out_b, None, None, None, None, None)


def blockwise_target_logp(
    student_hidden: torch.Tensor,
    labels: torch.Tensor,
    student_weight: torch.Tensor,
    student_bias: torch.Tensor | None = None,
    *,
    config: OPDConfig = OPDConfig(),
) -> torch.Tensor:
    """Log-probability ``[B, T-1]`` of each labeled next token, 0 where the label is ``-100``.

    Works from ``student_hidden`` ``[B, T, d_S]`` and ``student_weight``
    ``[V, d_S]`` without materializing ``[B, T, V]`` logits.
    """
    config.validate()
    if student_hidden.ndim != 3:
        raise ValueError(
            f"student_hidden must be 3D [B, T, d], got {tuple(student_hidden.shape)}"
        )
    bsz, seq_len, d_model = student_hidden.shape
    if labels.shape != (bsz, seq_len):
        raise ValueError(
            f"labels shape {tuple(labels.shape)} != ({bsz}, {seq_len})"
        )
    h_shift = student_hidden[:, :-1, :].reshape(-1, d_model)
    tgt_shift = labels[:, 1:].reshape(-1)
    active_idx = torch.nonzero(tgt_shift != -100, as_tuple=False).squeeze(-1)
    work_dtype = torch.float64 if student_hidden.dtype == torch.float64 else torch.float32

    if active_idx.numel() == 0:
        return (student_hidden[:1, :1, :1].sum() * 0.0).to(work_dtype).expand(bsz, seq_len - 1)

    targets = tgt_shift.index_select(0, active_idx).long()
    if ((targets < 0) | (targets >= student_weight.shape[0])).any():
        raise ValueError("active labels must be token IDs in the student vocabulary")
    active_lp = _BlockwiseTargetLogpFunction.apply(
        h_shift.index_select(0, active_idx),
        targets,
        student_weight,
        student_bias,
        config.token_chunk_size,
        config.vocab_tile_size,
        config.tile_projection,
        config.student_temperature,
        config.student_softcap,
    )
    tok_lp = torch.zeros((bsz * (seq_len - 1),), dtype=active_lp.dtype, device=active_lp.device)
    return tok_lp.index_copy(0, active_idx, active_lp).reshape(bsz, seq_len - 1)


def blockwise_per_example_logp(
    student_hidden: torch.Tensor,
    labels: torch.Tensor,
    student_weight: torch.Tensor,
    student_bias: torch.Tensor | None = None,
    *,
    config: OPDConfig = OPDConfig(),
) -> torch.Tensor:
    """Drop-in hidden-state equivalent of ``delight.per_example_logp(logits, labels)``:
    the mean of :func:`blockwise_target_logp` over each example's labeled tokens.
    """
    tok_lp = blockwise_target_logp(
        student_hidden, labels, student_weight, student_bias, config=config)
    denom = (labels[:, 1:] != -100).to(tok_lp.dtype).sum(dim=-1).clamp(min=1.0)
    return tok_lp.sum(dim=-1) / denom


# ---------------------------------------------------------------------------
# Pillar 3: SelfForge Gen-5 DPG + Full-Vocab OPD Fusion & Trainer Integration
# ---------------------------------------------------------------------------


def opd_delight_combined_loss(
    student_hidden: torch.Tensor,
    teacher_hidden: torch.Tensor,
    student_weight: torch.Tensor,
    teacher_weight: torch.Tensor,
    *,
    labels: torch.Tensor | None = None,
    advantages: torch.Tensor | None = None,
    student_bias: torch.Tensor | None = None,
    teacher_bias: torch.Tensor | None = None,
    opd_config: OPDConfig = OPDConfig(),
    delight_config: Any | None = None,
    mask: torch.Tensor | None = None,
    dpg_weight: float = 1.0,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Combined SelfForge Gen-5 loss: Delightful Policy Gradient + Full-Vocab Blockwise OPD.

    Both terms run directly on backbone hidden states — zero ``[B, T, V]``
    logit tensors are ever materialized.

    - If ``advantages is None`` or ``dpg_weight == 0.0``: pure Full-Vocab OPD.
    - If ``advantages`` and ``labels`` are provided: computes
      ``dpg_weight * dg_pg_loss(mean_logp, advantages, delight_config)
      + opd_config.opd_weight * blockwise_opd_loss(...)`` using causal next-token
      alignment (positions ``[:, :-1]`` predicting ``labels[:, 1:] != -100``).
    """
    from delight import DelightConfig, delight_diagnostics, dg_pg_loss

    if labels is not None and student_hidden.ndim == 3:
        # Causal LM shift: hidden[:, :-1] predicts labels[:, 1:]
        h_s_opd = student_hidden[:, :-1, :]
        h_t_opd = teacher_hidden[:, :-1, :] if teacher_hidden.shape[1] == student_hidden.shape[1] else teacher_hidden
        opd_mask = (labels[:, 1:] != -100) if mask is None else mask
    else:
        h_s_opd = student_hidden
        h_t_opd = teacher_hidden
        opd_mask = mask

    opd_val = blockwise_opd_loss(
        h_s_opd,
        h_t_opd,
        student_weight,
        teacher_weight,
        student_bias=student_bias,
        teacher_bias=teacher_bias,
        config=opd_config,
        mask=opd_mask,
        reduction="mean",
    )

    active_tokens = (
        int(opd_mask.bool().sum().item())
        if opd_mask is not None
        else int(math.prod(h_s_opd.shape[:-1]))
    )
    metrics: dict[str, Any] = {
        "opd_loss": float(opd_val.detach().item()),
        "opd_weight": float(opd_config.opd_weight),
        "divergence": opd_config.divergence,
        "active_tokens": active_tokens,
    }

    if advantages is None or dpg_weight == 0.0:
        total = opd_config.opd_weight * opd_val
        metrics["dpg_loss"] = 0.0
        metrics["total_loss"] = float(total.detach().item())
        return total, metrics

    if labels is None:
        raise ValueError("labels must be provided when combining DPG with Full-Vocab OPD")

    dg_cfg = delight_config if delight_config is not None else DelightConfig()
    mean_logp = blockwise_per_example_logp(
        student_hidden,
        labels,
        student_weight,
        student_bias,
        config=opd_config,
    )
    dpg_val = dg_pg_loss(mean_logp, advantages, dg_cfg)
    total = dpg_weight * dpg_val + opd_config.opd_weight * opd_val

    metrics["dpg_loss"] = float(dpg_val.detach().item())
    metrics["dpg_weight"] = float(dpg_weight)
    metrics["total_loss"] = float(total.detach().item())
    metrics["delight"] = delight_diagnostics(mean_logp.detach(), advantages, dg_cfg)
    return total, metrics


def extract_lm_head(model: nn.Module) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Return ``(weight, bias)`` of a causal LM's output head across HF/PEFT wrappers."""
    get_out = getattr(model, "get_output_embeddings", None)
    if callable(get_out):
        head = get_out()
        if head is not None and hasattr(head, "weight"):
            return head.weight, getattr(head, "bias", None)
    for attr in ("lm_head", "head", "output"):
        head = getattr(model, attr, None)
        if head is not None and hasattr(head, "weight"):
            return head.weight, getattr(head, "bias", None)
    base = getattr(model, "base_model", None)
    if base is not None and base is not model:
        return extract_lm_head(base)
    raise ValueError(f"Could not locate LM head on model of type {type(model).__name__}")


def forward_last_hidden_state(model: nn.Module, **model_inputs) -> torch.Tensor:
    """Run a model's transformer backbone and return final hidden states [B, T, d]
    WITHOUT invoking ``lm_head`` (avoiding [B, T, V] logit allocation).
    """
    if hasattr(model, "forward_hidden") and callable(model.forward_hidden):
        return model.forward_hidden(**model_inputs)

    # Unwrap PEFT / wrapper layers to locate the transformer backbone directly.
    candidates: list[nn.Module] = []
    cur: Any = model
    for _ in range(4):
        if cur is None:
            break
        candidates.append(cur)
        for name in ("base_model", "model", "language_model", "transformer"):
            nxt = getattr(cur, name, None)
            if isinstance(nxt, nn.Module) and nxt is not cur:
                candidates.append(nxt)
        cur = getattr(cur, "base_model", None)

    # Prefer a submodule named language_model / model / transformer that lacks lm_head.
    for mod in candidates:
        for attr in ("language_model", "model", "transformer"):
            sub = getattr(mod, attr, None)
            if isinstance(sub, nn.Module) and not hasattr(sub, "lm_head"):
                out = sub(**model_inputs)
                if isinstance(out, torch.Tensor):
                    return out
                if hasattr(out, "last_hidden_state") and out.last_hidden_state is not None:
                    return out.last_hidden_state
                if isinstance(out, tuple) and len(out) > 0 and isinstance(out[0], torch.Tensor):
                    return out[0]

    # Last resort: request hidden_states from the outer model (only when backbone
    # cannot be called separately).
    out = model(**model_inputs, output_hidden_states=True)
    if hasattr(out, "hidden_states") and out.hidden_states is not None:
        return out.hidden_states[-1]
    raise ValueError(
        f"Model {type(model).__name__} did not expose backbone hidden states"
    )


class OPDPacketDataset(torch.utils.data.Dataset):
    """Memory-efficient Dataset pairing tokenized rows with lazy ``.sfopd`` packets.

    Keeps teacher hidden states in compact wire dtype (e.g. ``bfloat16``) until
    ``__getitem__`` rather than expanding them into Python/Arrow float lists.
    """

    def __init__(
        self,
        rows: Sequence[dict[str, Any]],
        packet_sources: Sequence[Path | TeacherHiddenPacket],
        *,
        expected_head_ref: LMHeadRef | None = None,
    ):
        if len(rows) != len(packet_sources):
            raise ValueError(
                f"rows ({len(rows)}) and packet_sources ({len(packet_sources)}) length mismatch"
            )
        self.rows = [dict(r) for r in rows]
        self.packet_sources = list(packet_sources)
        self.expected_head_ref = expected_head_ref

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = dict(self.rows[idx])
        src = self.packet_sources[idx]
        pkt = (
            src
            if isinstance(src, TeacherHiddenPacket)
            else deserialize_hidden_packet(Path(src).read_bytes())
        )
        h_t, _ = unpack_teacher_hidden(
            pkt, expected_head_ref=self.expected_head_ref, scatter_dense=True
        )
        if h_t.ndim == 3 and h_t.shape[0] == 1:
            h_t = h_t[0]
        seq_len = len(row["input_ids"])
        if h_t.shape[0] < seq_len:
            raise ValueError(
                f"Teacher hidden packet has {h_t.shape[0]} tokens, fewer than row seq_len {seq_len}"
            )
        row["teacher_hidden"] = h_t[:seq_len]
        return row


class OPDPadCollator:
    """Pad input_ids/attention_mask/labels plus optional ``adv`` and ``teacher_hidden``."""

    def __init__(self, pad_id: int):
        self.pad_id = int(pad_id)

    def __call__(self, feats: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        maxlen = max(len(f["input_ids"]) for f in feats)
        batch: dict[str, list[Any]] = {
            "input_ids": [],
            "attention_mask": [],
            "labels": [],
        }
        adv: list[float] = []
        has_th = "teacher_hidden" in feats[0]
        th_list: list[torch.Tensor] = []

        for f in feats:
            n = maxlen - len(f["input_ids"])
            batch["input_ids"].append(list(f["input_ids"]) + [self.pad_id] * n)
            batch["attention_mask"].append(list(f["attention_mask"]) + [0] * n)
            batch["labels"].append(list(f["labels"]) + [-100] * n)
            if "adv" in f:
                adv.append(float(f["adv"]))
            if has_th:
                th = torch.as_tensor(f["teacher_hidden"])
                if n > 0:
                    pad_rows = torch.zeros((n, th.shape[-1]), dtype=th.dtype)
                    th = torch.cat([th, pad_rows], dim=0)
                th_list.append(th)

        out = {k: torch.tensor(v) for k, v in batch.items()}
        if adv:
            out["adv"] = torch.tensor(adv, dtype=torch.float32)
        if th_list:
            out["teacher_hidden"] = torch.stack(th_list, dim=0)
        return out


def full_vocab_opd_trainer_cls():
    """Build a plain-transformers Trainer for Full-Vocab Blockwise OPD (+ optional DPG).

    Supports two teacher modes:
      1. **Hidden-state transport (async/distributed):** batch supplies
         ``teacher_hidden`` ``[B, T, d_T]`` unpacked from ``TeacherHiddenPacket``
         and trainer holds only the frozen ``teacher_lm_head`` ``(W_T, b_T)``.
      2. **In-process frozen teacher:** trainer runs ``teacher_model`` under
         ``torch.no_grad()`` to extract ``H_T`` on the fly.

    Deferred transformers import keeps core math & tests free of transformers.
    """
    from transformers import Trainer

    class FullVocabOPDTrainer(Trainer):
        def __init__(
            self,
            *args,
            opd: OPDConfig = OPDConfig(),
            teacher_lm_head: tuple[torch.Tensor, torch.Tensor | None] | nn.Module | None = None,
            teacher_model: nn.Module | None = None,
            delight: Any | None = None,
            dpg_weight: float = 1.0,
            **kwargs,
        ):
            super().__init__(*args, **kwargs)
            # compute_loss returns a per-batch mean. Trainer reads this flag from the model's
            # signature, and when it is true it does not divide by gradient_accumulation_steps.
            self.model_accepts_loss_kwargs = False
            opd.validate()
            self.opd_cfg = opd
            self.delight_cfg = delight
            self.dpg_weight = float(dpg_weight)
            self.teacher_model = teacher_model
            self.last_opd_metrics: dict[str, Any] = {}

            if teacher_lm_head is not None:
                if isinstance(teacher_lm_head, nn.Module):
                    w_t = teacher_lm_head.weight.detach()
                    b_t = (
                        teacher_lm_head.bias.detach()
                        if getattr(teacher_lm_head, "bias", None) is not None
                        else None
                    )
                    self.teacher_weight, self.teacher_bias = w_t, b_t
                else:
                    w_t, b_t = teacher_lm_head
                    self.teacher_weight = w_t.detach()
                    self.teacher_bias = b_t.detach() if b_t is not None else None
            elif teacher_model is not None:
                w_t, b_t = extract_lm_head(teacher_model)
                self.teacher_weight = w_t.detach()
                self.teacher_bias = b_t.detach() if b_t is not None else None
            else:
                raise ValueError(
                    "FullVocabOPDTrainer requires either teacher_lm_head or teacher_model"
                )

        def compute_loss(
            self, model, inputs, return_outputs=False, num_items_in_batch=None
        ):
            labels = inputs.get("labels")
            adv = inputs.pop("adv", None)
            teacher_hidden = inputs.pop("teacher_hidden", None)
            model_inputs = {
                k: v
                for k, v in inputs.items()
                if k not in ("labels", "adv", "teacher_hidden")
            }
            model_inputs["use_cache"] = False

            student_hidden = forward_last_hidden_state(model, **model_inputs)
            if teacher_hidden is None:
                if self.teacher_model is None:
                    raise ValueError(
                        "Batch has no 'teacher_hidden' and no teacher_model was supplied"
                    )
                with torch.no_grad():
                    teacher_hidden = forward_last_hidden_state(
                        self.teacher_model, **model_inputs
                    ).detach()
            else:
                teacher_hidden = teacher_hidden.to(device=student_hidden.device)

            w_s, b_s = extract_lm_head(model)
            w_t = self.teacher_weight.to(device=student_hidden.device)
            b_t = (
                self.teacher_bias.to(device=student_hidden.device)
                if self.teacher_bias is not None
                else None
            )

            use_adv = (
                adv.to(device=student_hidden.device, dtype=torch.float32)
                if (adv is not None and self.delight_cfg is not None)
                else None
            )
            loss, metrics = opd_delight_combined_loss(
                student_hidden,
                teacher_hidden,
                w_s,
                w_t,
                labels=labels,
                advantages=use_adv,
                student_bias=b_s,
                teacher_bias=b_t,
                opd_config=self.opd_cfg,
                delight_config=self.delight_cfg,
                dpg_weight=self.dpg_weight if use_adv is not None else 0.0,
            )
            self.last_opd_metrics = metrics
            return (loss, {"hidden_states": student_hidden, "metrics": metrics}) if return_outputs else loss

    return FullVocabOPDTrainer


def add_opd_args(ap: argparse.ArgumentParser) -> None:
    """CLI flags for Full-Vocab Blockwise OPD shared across SelfForge trainers."""
    ap.add_argument(
        "--opd",
        action="store_true",
        help="enable Full-Vocab Blockwise On-Policy Distillation (zero [N, V] materialization)",
    )
    ap.add_argument(
        "--opd-divergence",
        choices=VALID_DIVERGENCES,
        default="reverse_kl",
        help="full-vocab divergence objective (default: reverse_kl)",
    )
    ap.add_argument(
        "--opd-jsd-beta",
        type=float,
        default=0.5,
        help="generalized JSD mixture beta in (0, 1) (default: 0.5)",
    )
    ap.add_argument(
        "--opd-weight",
        type=float,
        default=1.0,
        help="weight on full-vocab OPD loss when combined with DPG/RL (default: 1.0)",
    )
    ap.add_argument(
        "--opd-token-chunk",
        type=int,
        default=128,
        help="token chunk size C controlling O(C * V) peak logit memory (default: 128)",
    )
    ap.add_argument(
        "--opd-vocab-tile",
        type=int,
        default=32768,
        help="vocabulary tile size B for online softmax & KL (default: 32768)",
    )
    ap.add_argument(
        "--opd-tile-projection",
        action="store_true",
        help="project LM head per vocab tile for O(C * B) ultra-low peak memory",
    )
    ap.add_argument(
        "--opd-temperature",
        type=float,
        default=1.0,
        help="shared distillation temperature applied to student & teacher logits",
    )
    ap.add_argument(
        "--opd-softcap",
        type=float,
        default=None,
        help="optional logit softcap c (c * tanh(z / c))",
    )
    ap.add_argument(
        "--opd-teacher-head",
        default=None,
        help="path to frozen teacher LM head (.pt / .safetensors) for hidden-state transport",
    )
    ap.add_argument(
        "--opd-teacher-packets",
        default=None,
        help="directory of serialized TeacherHiddenPacket (.sfopd) files matching corpus rows",
    )


def opd_config_from_args(args: argparse.Namespace) -> OPDConfig:
    cfg = OPDConfig(
        divergence=args.opd_divergence,
        jsd_beta=args.opd_jsd_beta,
        token_chunk_size=args.opd_token_chunk,
        vocab_tile_size=args.opd_vocab_tile,
        tile_projection=args.opd_tile_projection,
        student_temperature=args.opd_temperature,
        teacher_temperature=args.opd_temperature,
        student_softcap=args.opd_softcap,
        teacher_softcap=args.opd_softcap,
        opd_weight=args.opd_weight,
    )
    cfg.validate()
    return cfg


def load_frozen_teacher_head(
    path: Path,
) -> tuple[torch.Tensor, torch.Tensor | None, LMHeadRef]:
    """Load a frozen teacher LM head ``(weight, bias, LMHeadRef)`` from safetensors or .pt."""
    path = Path(path)
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file
        state = load_file(str(path), device="cpu")
    else:
        state = torch.load(str(path), map_location="cpu", weights_only=True)

    weight = state.get("weight")
    if weight is None:
        for k, v in state.items():
            if k.endswith("lm_head.weight") or k == "lm_head.weight":
                weight = v
                break
    if weight is None:
        raise ValueError(f"No LM head weight found in {path}")
    bias = state.get("bias")
    if bias is None:
        for k, v in state.items():
            if k.endswith("lm_head.bias") or k == "lm_head.bias":
                bias = v
                break
    weight = weight.detach()
    bias = bias.detach() if bias is not None else None
    return weight, bias, LMHeadRef.from_weights(weight, bias, head_id=path.name)


# ---------------------------------------------------------------------------
# Built-in Parity + Peak-Memory Benchmark CLI
# ---------------------------------------------------------------------------


def _measure_rss_peak_bytes(
    fn, exclude_tensors: Sequence[torch.Tensor] = ()
) -> tuple[Any, int, float]:
    """Measure peak live tensor bytes allocated inside ``fn()`` (CUDA or CPU)."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        base_alloc = int(torch.cuda.memory_allocated())
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        out = fn()
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        peak_delta = max(0, int(torch.cuda.max_memory_allocated()) - base_alloc)
        return out, peak_delta, dt

    return _measure_cpu_live_peak_bytes(fn, exclude_tensors=exclude_tensors)


def _measure_cpu_live_peak_bytes(
    fn, exclude_tensors: Sequence[torch.Tensor] = ()
) -> tuple[Any, int, float]:
    """Measure exact peak live PyTorch tensor bytes allocated inside ``fn()`` on CPU.

    Pre-existing storages in ``exclude_tensors`` (e.g. resident LM head weights
    ``W_S``/``W_T`` and input hidden states) are excluded so zero-copy views
    like ``W_S.T`` or ``W_S[v0:v1]`` are not miscounted as new allocations.
    """
    import weakref
    from torch.utils._python_dispatch import TorchDispatchMode

    excluded_ptrs = {
        int(t.untyped_storage().data_ptr())
        for t in exclude_tensors
        if isinstance(t, torch.Tensor) and t.untyped_storage().data_ptr() != 0
    }

    class _LivePeakTracker(TorchDispatchMode):
        def __init__(self) -> None:
            super().__init__()
            self.live_nbytes: dict[int, int] = {}
            self.finalizers: list[weakref.finalize] = []
            self.current_bytes: int = 0
            self.peak_bytes: int = 0
            self.total_allocated_bytes: int = 0

        def _on_free(self, ptr: int, nbytes: int) -> None:
            if ptr in self.live_nbytes:
                del self.live_nbytes[ptr]
                self.current_bytes = max(0, self.current_bytes - nbytes)

        def _track(self, obj: Any) -> None:
            if isinstance(obj, torch.Tensor):
                stor = obj.untyped_storage()
                ptr = int(stor.data_ptr())
                nbytes = int(stor.nbytes())
                if (
                    ptr != 0
                    and nbytes > 0
                    and ptr not in excluded_ptrs
                    and ptr not in self.live_nbytes
                ):
                    self.live_nbytes[ptr] = nbytes
                    self.current_bytes += nbytes
                    self.total_allocated_bytes += nbytes
                    if self.current_bytes > self.peak_bytes:
                        self.peak_bytes = self.current_bytes
                    self.finalizers.append(
                        weakref.finalize(obj, self._on_free, ptr, nbytes)
                    )
            elif isinstance(obj, (tuple, list)):
                for item in obj:
                    self._track(item)

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            out = func(*args, **kwargs)
            self._track(out)
            return out

    gc.collect()
    tracker = _LivePeakTracker()
    t0 = time.perf_counter()
    with tracker:
        out = fn()
    dt = time.perf_counter() - t0
    return out, int(tracker.peak_bytes), dt


def run_benchmark(
    *,
    n_tokens: int = 256,
    vocab_size: int = 248320,
    hidden_size: int = 32,
    token_chunk_size: int = 16,
    vocab_tile_size: int = 16384,
    divergence: str = "reverse_kl",
    run_naive: bool = True,
    seed: int = 10815,
    threads: int | None = None,
) -> dict[str, Any]:
    """Run exact math parity + peak tensor memory benchmark (default: Qwen4 V=248,320)."""
    if threads is not None and threads > 0:
        torch.set_num_threads(threads)
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    h_s0 = torch.randn(n_tokens, hidden_size, device=device, dtype=torch.float32) * 0.2
    h_t0 = torch.randn(n_tokens, hidden_size, device=device, dtype=torch.float32) * 0.2
    w_s = torch.randn(vocab_size, hidden_size, device=device, dtype=torch.float32) * 0.1
    w_t = torch.randn(vocab_size, hidden_size, device=device, dtype=torch.float32) * 0.1

    cfg_chunk = OPDConfig(
        divergence=divergence,
        token_chunk_size=token_chunk_size,
        vocab_tile_size=vocab_tile_size,
        tile_projection=False,
    )
    cfg_tiled = OPDConfig(
        divergence=divergence,
        token_chunk_size=token_chunk_size,
        vocab_tile_size=vocab_tile_size,
        tile_projection=True,
    )

    def _run_block(cfg: OPDConfig):
        h_s = h_s0.detach().clone().requires_grad_(True)
        def _step():
            loss = blockwise_opd_loss(h_s, h_t0, w_s, w_t, config=cfg)
            loss.backward()
            return float(loss.detach().item())
        loss_val, peak, dt = _measure_rss_peak_bytes(
            _step, exclude_tensors=(h_s, h_t0, w_s, w_t)
        )
        return (loss_val, h_s.grad.detach().clone()), peak, dt

    (b_loss, b_grad), b_peak, b_sec = _run_block(cfg_chunk)
    (t_loss, t_grad), t_peak, t_sec = _run_block(cfg_tiled)

    result: dict[str, Any] = {
        "device": str(device),
        "n_tokens": n_tokens,
        "vocab_size": vocab_size,
        "hidden_size": hidden_size,
        "token_chunk_size": token_chunk_size,
        "vocab_tile_size": vocab_tile_size,
        "divergence": divergence,
        "blockwise_ocv": {
            "loss": b_loss,
            "peak_bytes": b_peak,
            "peak_mib": b_peak / (1024.0 ** 2),
            "elapsed_sec": b_sec,
        },
        "blockwise_ocb": {
            "loss": t_loss,
            "peak_bytes": t_peak,
            "peak_mib": t_peak / (1024.0 ** 2),
            "elapsed_sec": t_sec,
        },
        "transport_qwen4_d2048": transport_stats(
            n_tokens=8192, hidden_size=2048, vocab_size=vocab_size,
            logit_dtype_bytes=2, hidden_dtype_bytes=2,
        ),
        "transport_qwen4_d4096": transport_stats(
            n_tokens=8192, hidden_size=4096, vocab_size=vocab_size,
            logit_dtype_bytes=2, hidden_dtype_bytes=2,
        ),
    }

    if run_naive:
        h_s = h_s0.detach().clone().requires_grad_(True)
        def _step_naive():
            loss = naive_full_vocab_opd_per_token_loss(
                h_s, h_t0, w_s, w_t, config=cfg_chunk
            ).mean()
            loss.backward()
            return float(loss.detach().item())

        n_loss, n_peak, n_sec = _measure_rss_peak_bytes(
            _step_naive, exclude_tensors=(h_s, h_t0, w_s, w_t)
        )
        n_grad = h_s.grad.detach().clone()
        result["naive"] = {
            "loss": n_loss,
            "peak_bytes": n_peak,
            "peak_mib": n_peak / (1024.0 ** 2),
            "elapsed_sec": n_sec,
        }
        result["parity_ocv_vs_naive"] = {
            "loss_abs_diff": abs(b_loss - n_loss),
            "grad_h_max_abs_diff": float((b_grad - n_grad).abs().max().item()),
            "peak_memory_reduction_x": (n_peak / b_peak) if b_peak > 0 else float("inf"),
        }
        result["parity_ocb_vs_naive"] = {
            "loss_abs_diff": abs(t_loss - n_loss),
            "grad_h_max_abs_diff": float((t_grad - n_grad).abs().max().item()),
            "peak_memory_reduction_x": (n_peak / t_peak) if t_peak > 0 else float("inf"),
        }

    return result


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Full-Vocab Blockwise OPD benchmark & transport utility"
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    bp = sub.add_parser("bench", help="run exact parity + peak memory benchmark")
    bp.add_argument("--n-tokens", type=int, default=256)
    bp.add_argument("--vocab-size", type=int, default=248320)
    bp.add_argument("--hidden-size", type=int, default=32)
    bp.add_argument("--token-chunk", type=int, default=16)
    bp.add_argument("--vocab-tile", type=int, default=16384)
    bp.add_argument("--divergence", choices=VALID_DIVERGENCES, default="reverse_kl")
    bp.add_argument("--skip-naive", action="store_true")
    bp.add_argument("--seed", type=int, default=10815)
    bp.add_argument("--threads", type=int, default=None)

    args = ap.parse_args(argv)
    if args.cmd == "bench":
        res = run_benchmark(
            n_tokens=args.n_tokens,
            vocab_size=args.vocab_size,
            hidden_size=args.hidden_size,
            token_chunk_size=args.token_chunk,
            vocab_tile_size=args.vocab_tile,
            divergence=args.divergence,
            run_naive=not args.skip_naive,
            seed=args.seed,
            threads=args.threads,
        )
        print(json.dumps(res, indent=2))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
