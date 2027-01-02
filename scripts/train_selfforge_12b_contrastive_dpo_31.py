#!/usr/bin/env python3
"""Goal G44: 31-pair contrastive DPO training script for SelfForge-12B pass@1 lift.

Reads ``configs/g44-selfforge-12b-contrastive-dpo-31.yaml``, enforces the exact
31-pair contract and OptBench/Canary holdout firewall, attaches surgical rank-6
``q_proj`` / ``o_proj`` LoRA adapters (explicitly excluding ``k_proj``), caches
frozen reference log-probabilities in a single pass (zero second 12B copy), and
emits PEFT-compatible adapter weights, a deterministic receipt, and ``SHA256SUMS``.

Usage:
    # Validate the G44 training config:
    python3 scripts/train_selfforge_12b_contrastive_dpo_31.py \
        --validate-config configs/g44-selfforge-12b-contrastive-dpo-31.yaml

    # Zero-download end-to-end 31-pair DPO smoke run on local hardware:
    python3 scripts/train_selfforge_12b_contrastive_dpo_31.py \
        --config configs/g44-selfforge-12b-contrastive-dpo-31.yaml \
        --smoke-stub --out out/g44-dpo31-smoke

    # Real SelfForge-12B training run on a harvested 31-pair dataset:
    python3 scripts/train_selfforge_12b_contrastive_dpo_31.py \
        --config configs/g44-selfforge-12b-contrastive-dpo-31.yaml \
        --model google/gemma-4-12B-it --dataset path/to/dpo31.jsonl \
        --out out/g44-dpo31-12b

    # Verify saved adapter checksums, finiteness, and q_proj/o_proj-only scope:
    python3 scripts/train_selfforge_12b_contrastive_dpo_31.py \
        --verify out/g44-dpo31-smoke
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import sys
import time
from pathlib import Path
from typing import Any

import yaml

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

import eval_artifacts  # noqa: E402
from preference_train import (  # noqa: E402
    _seq_logp,
    dpo_loss,
    encode_pair,
    pairs_from_rows,
    sha256_file,
)

CONFIG_SCHEMA = "selfforge-g44-contrastive-dpo-31/1"
RECEIPT_SCHEMA = "selfforge/g44-contrastive-dpo-31-train-receipt/v1"
TARGET_PAIR_COUNT = 31
GATE_REFUSAL_EXIT = 44

_DEFAULT_CONFIG = (
    Path(__file__).resolve().parents[1]
    / "configs"
    / "g44-selfforge-12b-contrastive-dpo-31.yaml"
)
_FORBIDDEN_ID_RE = re.compile(
    r"\b(?:v5-hld|v5-cfm|apl-hld|apl-knw|oa-cfm|canary)[-_]?\d+\b",
    re.IGNORECASE,
)


class GateRefusalError(ValueError):
    """Raised when a G44 contract, holdout, or integrity gate fails closed."""


def _is_finite_pos(val: Any) -> bool:
    return (
        isinstance(val, (int, float))
        and not isinstance(val, bool)
        and math.isfinite(val)
        and val > 0
    )


def _is_pos_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool) and val > 0


def load_config(path: Path) -> dict[str, Any]:
    """Load and validate a G44 31-pair contrastive DPO YAML/JSON config."""
    text = path.read_text(encoding="utf-8")
    cfg = yaml.safe_load(text)
    if not isinstance(cfg, dict):
        raise ValueError(f"{path}: config root must be a mapping")
    if cfg.get("schema") != CONFIG_SCHEMA:
        raise ValueError(f"{path}: expected schema {CONFIG_SCHEMA!r}, got {cfg.get('schema')!r}")
    if cfg.get("goal") != "G44":
        raise ValueError(f"{path}: expected goal 'G44', got {cfg.get('goal')!r}")

    base = cfg.get("base_model")
    if not isinstance(base, dict) or not str(base.get("repo", "")).strip():
        raise ValueError(f"{path}: base_model.repo must be a non-empty string")

    ds = cfg.get("dataset")
    if not isinstance(ds, dict) or ds.get("target_pair_count") != TARGET_PAIR_COUNT:
        raise ValueError(f"{path}: dataset.target_pair_count must be {TARGET_PAIR_COUNT}")

    lora = cfg.get("lora")
    if not isinstance(lora, dict):
        raise ValueError(f"{path}: lora section must be a mapping")
    if not _is_pos_int(lora.get("r")):
        raise ValueError(f"{path}: lora.r must be a positive integer")
    if not _is_finite_pos(lora.get("alpha")):
        raise ValueError(f"{path}: lora.alpha must be a finite positive number")
    targets = lora.get("target_modules")
    if (
        not isinstance(targets, list)
        or not targets
        or not all(isinstance(m, str) and m.strip() for m in targets)
    ):
        raise ValueError(f"{path}: lora.target_modules must be a non-empty list of strings")
    if "k_proj" in targets:
        raise ValueError(f"{path}: k_proj is forbidden in lora.target_modules for G44")

    tr = cfg.get("training")
    if not isinstance(tr, dict):
        raise ValueError(f"{path}: training section must be a mapping")
    if tr.get("objective") != "dpo":
        raise ValueError(f"{path}: training.objective must be 'dpo', got {tr.get('objective')!r}")
    if not _is_finite_pos(tr.get("beta")):
        raise ValueError(f"{path}: training.beta must be finite and positive")
    if not _is_finite_pos(tr.get("lr")):
        raise ValueError(f"{path}: training.lr must be finite and positive")
    for int_key in ("epochs", "grad_accum", "max_prompt", "max_completion"):
        if not _is_pos_int(tr.get(int_key)):
            raise ValueError(f"{path}: training.{int_key} must be a positive integer")
    return cfg


def _strict_json_loads(raw: str, where: str) -> Any:
    def _reject_const(token: str) -> None:
        raise GateRefusalError(f"{where}: non-finite JSON token {token!r}")

    try:
        return json.loads(raw, parse_constant=_reject_const)
    except GateRefusalError:
        raise
    except Exception as exc:
        raise GateRefusalError(f"{where}: invalid JSON ({exc})") from exc


def _load_raw_rows(path: Path) -> list[dict[str, Any]]:
    suffix = path.suffix.lower()
    text = path.read_text(encoding="utf-8")
    if suffix == ".jsonl":
        rows = [
            _strict_json_loads(line, f"{path}:{lineno}")
            for lineno, line in enumerate(text.splitlines(), 1)
            if line.strip()
        ]
    elif suffix == ".json":
        obj = _strict_json_loads(text, str(path))
        rows = obj.get("pairs") if isinstance(obj, dict) else obj
    elif suffix in (".yaml", ".yml"):
        obj = yaml.safe_load(text)
        rows = obj.get("pairs") if isinstance(obj, dict) else obj
    else:
        raise GateRefusalError(f"{path}: unsupported dataset extension {suffix!r}")

    if not isinstance(rows, list) or not all(isinstance(r, dict) for r in rows):
        raise GateRefusalError(f"{path}: dataset must contain a list of JSON objects")
    return rows


def _extract_row_text(pair: dict[str, Any]) -> str:
    prompt = pair["prompt"]
    if isinstance(prompt, list):
        p_txt = "\n".join(str(m.get("content", "")) for m in prompt)
    else:
        p_txt = str(prompt)
    return "\n".join((p_txt, pair["chosen"], pair["rejected"]))


def load_contrastive_31(
    path: Path,
    cfg: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load and validate an exact 31-pair public-split contrastive DPO dataset."""
    rows = _load_raw_rows(path)
    target_count = int(cfg["dataset"]["target_pair_count"])
    if len(rows) != target_count:
        raise GateRefusalError(
            f"{path}: expected exactly {target_count} contrastive pairs, got {len(rows)}"
        )

    pairs, skipped = pairs_from_rows(rows)
    if skipped or len(pairs) != target_count:
        raise GateRefusalError(
            f"{path}: {skipped} malformed rows; need {target_count} valid preference pairs"
        )

    forbidden_prefixes = tuple(
        str(p).lower() for p in cfg["dataset"].get("forbidden_task_prefixes", ())
    )
    forbidden_splits = {
        str(s).lower() for s in cfg["dataset"].get("forbidden_splits", ())
    }
    seen_pair_ids: set[str] = set()
    families: set[str] = set()
    task_ids: set[str] = set()

    for idx, (row, pair) in enumerate(zip(rows, pairs)):
        chosen = pair["chosen"].strip()
        rejected = pair["rejected"].strip()
        if not chosen or not rejected:
            raise GateRefusalError(f"{path}: row {idx} has empty chosen or rejected completion")
        if chosen == rejected:
            raise GateRefusalError(f"{path}: row {idx} has identical chosen and rejected text")

        pair_id = row.get("pair_id")
        if pair_id is not None:
            pid = str(pair_id).strip()
            if not pid or pid in seen_pair_ids:
                raise GateRefusalError(f"{path}: duplicate or empty pair_id {pair_id!r}")
            seen_pair_ids.add(pid)

        task_id = str(row.get("task_id", "")).strip()
        if task_id:
            low_tid = task_id.lower()
            if any(low_tid.startswith(pref) for pref in forbidden_prefixes):
                raise GateRefusalError(
                    f"{path}: row {idx} held-out/canary task_id refused: {task_id!r}"
                )
            task_ids.add(task_id)

        split = str(row.get("split", "")).strip().lower()
        if split and (
            split in forbidden_splits
            or any(tok in split for tok in ("heldout", "held_out", "held-out", "holdout", "canary", "confirm", "private"))
        ):
            raise GateRefusalError(f"{path}: row {idx} non-public split refused: {split!r}")

        blob = _extract_row_text(pair)
        match = _FORBIDDEN_ID_RE.search(blob)
        if match:
            raise GateRefusalError(
                f"{path}: row {idx} embeds forbidden holdout/canary ID {match.group(0)!r}"
            )

        fam = row.get("family")
        if isinstance(fam, str) and fam.strip():
            families.add(fam.strip())

    meta = {
        "path": str(path),
        "sha256": sha256_file(path),
        "pair_count": len(pairs),
        "unique_tasks": len(task_ids),
        "unique_families": len(families),
        "holdout_firewall_passed": True,
    }
    return pairs, meta


def build_synthetic_31_pairs() -> list[dict[str, Any]]:
    """Deterministic 31-pair public-split corpus for --smoke-stub verification."""
    rows: list[dict[str, Any]] = []
    ops = ("gemm", "rmsnorm", "softmax", "rope", "swiglu", "flash_attn", "layernorm", "gelu")
    for idx in range(1, TARGET_PAIR_COUNT + 1):
        op = ops[(idx - 1) % len(ops)]
        rows.append({
            "pair_id": f"g44-smoke-{idx:03d}",
            "task_id": f"v5-pub-smoke-{idx:03d}",
            "split": "public",
            "family": op,
            "prompt": f"Optimize {op} pass@1 kernel #{idx}: avoid redundant memory copy.",
            "chosen": f"def fast_{op}_{idx}(x): return fused_{op}(x)  # zero extra buffer",
            "rejected": f"def fast_{op}_{idx}(x): tmp = x.clone(); return slow_{op}(tmp)",
        })
    return rows


def resolve_device(requested: str) -> str:
    """Resolve 'auto' to the best available PyTorch accelerator (CUDA > MPS > CPU)."""
    import torch

    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return "mps"
    return "cpu"


def _build_lora_and_stub_classes():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class SurgicalLoRALinear(nn.Module):
        """Frozen Linear + trainable low-rank residual initialized to exact zero."""

        def __init__(self, base: nn.Linear, r: int, alpha: float) -> None:
            super().__init__()
            self.base = base
            for p in self.base.parameters():
                p.requires_grad = False
            self.r = r
            self.alpha = float(alpha)
            self.scaling = self.alpha / float(r)
            device = base.weight.device
            dtype = base.weight.dtype
            self.lora_A = nn.Parameter(torch.empty((r, base.in_features), device=device, dtype=dtype))
            self.lora_B = nn.Parameter(torch.zeros((base.out_features, r), device=device, dtype=dtype))
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            out = self.base(x)
            delta = F.linear(F.linear(x, self.lora_A), self.lora_B) * self.scaling
            return out + delta

    class _StubSelfAttention(nn.Module):
        def __init__(self, hidden: int, heads: int, kv_heads: int, head_dim: int) -> None:
            super().__init__()
            self.heads = heads
            self.kv_heads = kv_heads
            self.head_dim = head_dim
            self.q_proj = nn.Linear(hidden, heads * head_dim, bias=False)
            self.k_proj = nn.Linear(hidden, kv_heads * head_dim, bias=False)
            self.v_proj = nn.Linear(hidden, kv_heads * head_dim, bias=False)
            self.o_proj = nn.Linear(heads * head_dim, hidden, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            bsz, seqlen, _ = x.shape
            q = self.q_proj(x).view(bsz, seqlen, self.heads, self.head_dim).transpose(1, 2)
            k = self.k_proj(x).view(bsz, seqlen, self.kv_heads, self.head_dim).transpose(1, 2)
            v = self.v_proj(x).view(bsz, seqlen, self.kv_heads, self.head_dim).transpose(1, 2)
            if self.kv_heads != self.heads:
                rep = self.heads // self.kv_heads
                k = k.repeat_interleave(rep, dim=1)
                v = v.repeat_interleave(rep, dim=1)
            attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            merged = attn.transpose(1, 2).contiguous().view(bsz, seqlen, self.heads * self.head_dim)
            return self.o_proj(merged)

    class _StubMLP(nn.Module):
        def __init__(self, hidden: int, inter: int) -> None:
            super().__init__()
            self.gate_proj = nn.Linear(hidden, inter, bias=False)
            self.up_proj = nn.Linear(hidden, inter, bias=False)
            self.down_proj = nn.Linear(inter, hidden, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))

    class _StubBlock(nn.Module):
        def __init__(self, hidden: int, heads: int, kv_heads: int, head_dim: int, inter: int) -> None:
            super().__init__()
            self.input_layernorm = nn.RMSNorm(hidden)
            self.self_attn = _StubSelfAttention(hidden, heads, kv_heads, head_dim)
            self.post_attention_layernorm = nn.RMSNorm(hidden)
            self.mlp = _StubMLP(hidden, inter)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = x + self.self_attn(self.input_layernorm(x))
            return x + self.mlp(self.post_attention_layernorm(x))

    class _StubBackbone(nn.Module):
        def __init__(self, stub_cfg: dict[str, Any]) -> None:
            super().__init__()
            hidden = int(stub_cfg["hidden_size"])
            self.embed_tokens = nn.Embedding(int(stub_cfg["vocab_size"]), hidden)
            self.layers = nn.ModuleList([
                _StubBlock(
                    hidden=hidden,
                    heads=int(stub_cfg["num_heads"]),
                    kv_heads=int(stub_cfg["num_kv_heads"]),
                    head_dim=int(stub_cfg["head_dim"]),
                    inter=int(stub_cfg["intermediate_size"]),
                )
                for _ in range(int(stub_cfg["num_layers"]))
            ])
            self.norm = nn.RMSNorm(hidden)

        def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
            h = self.embed_tokens(input_ids)
            for layer in self.layers:
                h = layer(h)
            return self.norm(h)

    class _LogitsOut:
        def __init__(self, logits: torch.Tensor) -> None:
            self.logits = logits

    class TinyGemma12BStub(nn.Module):
        """Scaled-down Gemma-style decoder preserving exact self_attn module names."""

        is_mock_stub = True

        def __init__(self, stub_cfg: dict[str, Any]) -> None:
            super().__init__()
            self.model = _StubBackbone(stub_cfg)
            self.lm_head = nn.Linear(
                int(stub_cfg["hidden_size"]),
                int(stub_cfg["vocab_size"]),
                bias=False,
            )

        def forward(self, input_ids: torch.Tensor) -> _LogitsOut:
            return _LogitsOut(self.lm_head(self.model(input_ids)))

    return SurgicalLoRALinear, TinyGemma12BStub


class _ByteTokenizer:
    """Zero-download deterministic UTF-8 byte tokenizer for --smoke-stub."""

    eos_token_id = 0

    def __call__(self, text: str, add_special_tokens: bool = False) -> dict[str, list[int]]:
        # Reserve token id 0 for EOS; map UTF-8 bytes to [1..255].
        ids = [max(1, b) for b in text.encode("utf-8")]
        return {"input_ids": ids}

    def apply_chat_template(
        self,
        messages: list[dict[str, Any]],
        tokenize: bool = False,
        add_generation_prompt: bool = True,
    ) -> str:
        parts = [f"{m.get('role', 'user')}: {m.get('content', '')}" for m in messages]
        if add_generation_prompt:
            parts.append("assistant:")
        return "\n".join(parts)


def attach_surgical_lora(
    model: Any,
    target_modules: list[str],
    lora_r: int,
    lora_alpha: float,
) -> list[str]:
    """Freeze all base weights and wrap only target_modules Linear leaves."""
    import torch.nn as nn

    if "k_proj" in target_modules:
        raise GateRefusalError("k_proj is forbidden in G44 surgical LoRA targets")

    SurgicalLoRALinear, _ = _build_lora_and_stub_classes()
    for p in model.parameters():
        p.requires_grad = False

    targets = set(target_modules)
    attached: list[str] = []
    for full_name, module in list(model.named_modules()):
        if not isinstance(module, nn.Linear):
            continue
        leaf = full_name.rsplit(".", 1)[-1]
        if leaf not in targets:
            continue
        parent_name, _, attr = full_name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        setattr(parent, attr, SurgicalLoRALinear(module, r=lora_r, alpha=lora_alpha))
        attached.append(full_name)

    if not attached:
        raise GateRefusalError(
            f"No Linear modules matched target_modules={sorted(targets)}"
        )
    return attached


def frozen_weight_digests(model: Any) -> dict[str, str]:
    """Compute SHA-256 digests of every frozen parameter tensor."""
    digests: dict[str, str] = {}
    for name, param in model.named_parameters():
        if param.requires_grad:
            continue
        raw = param.detach().to("cpu").contiguous().numpy().tobytes()
        digests[name] = hashlib.sha256(raw).hexdigest()
    return digests


def collect_lora_state_dict(model: Any) -> dict[str, Any]:
    """Export LoRA A/B weights under PEFT-compatible keys."""
    state: dict[str, Any] = {}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if not (name.endswith(".lora_A") or name.endswith(".lora_B")):
            raise GateRefusalError(f"Unexpected trainable non-LoRA parameter: {name}")
        peft_key = f"base_model.{name}.weight"
        state[peft_key] = param.detach().to("cpu").contiguous()
    return state


def evaluate_pairwise(model: Any, encoded: list[dict[str, Any]], device: str) -> dict[str, Any]:
    """Evaluate policy log-prob preference accuracy and average margin on all pairs."""
    import torch

    margins: list[float] = []
    correct = 0
    was_training = model.training
    model.eval()
    with torch.no_grad():
        for enc in encoded:
            pol_c = _seq_logp(
                model, enc["prompt_ids"] + enc["chosen_ids"], len(enc["chosen_ids"]), device
            ).item()
            pol_r = _seq_logp(
                model, enc["prompt_ids"] + enc["rejected_ids"], len(enc["rejected_ids"]), device
            ).item()
            ref_c, ref_r = enc["ref_logps"]
            margin = (pol_c - ref_c) - (pol_r - ref_r)
            margins.append(margin)
            if margin > 0.0:
                correct += 1
    if was_training:
        model.train()
    return {
        "pair_count": len(encoded),
        "pairwise_acc": correct / len(encoded),
        "avg_margin": sum(margins) / len(margins),
    }


def _write_sha256sums(out_dir: Path, names: list[str]) -> Path:
    lines = [f"{sha256_file(out_dir / name)}  {name}" for name in sorted(names)]
    sums_path = out_dir / "SHA256SUMS"
    with eval_artifacts.atomic_text(sums_path) as fh:
        fh.write("\n".join(lines) + "\n")
    return sums_path


def run_training(
    *,
    cfg: dict[str, Any],
    config_path: Path,
    out_dir: Path,
    dataset_path: Path | None,
    model_override: str | None,
    smoke_stub: bool,
    device_override: str | None = None,
    epochs_override: int | None = None,
) -> int:
    """Execute the 31-pair contrastive DPO training run and write verified artifacts."""
    import torch
    from safetensors.torch import save_file

    seed = int(cfg.get("seed", 10815))
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    tr = cfg["training"]
    lora_cfg = cfg["lora"]
    target_modules = list(lora_cfg["target_modules"])
    lora_r = int(lora_cfg["r"])
    lora_alpha = float(lora_cfg["alpha"])
    beta = float(tr["beta"])
    grad_accum = int(tr["grad_accum"])
    max_prompt = int(tr["max_prompt"])
    max_completion = int(tr["max_completion"])
    device = resolve_device(device_override or str(tr.get("device", "auto")))

    if smoke_stub:
        stub_cfg = cfg["smoke_stub"]
        _, TinyGemma12BStub = _build_lora_and_stub_classes()
        model = TinyGemma12BStub(stub_cfg).to(device)
        tokenizer: Any = _ByteTokenizer()
        model_id = str(cfg["base_model"]["repo"])
        lr = float(stub_cfg.get("lr", 5e-3))
        epochs = int(epochs_override or stub_cfg.get("epochs", tr["epochs"]))
    else:
        if dataset_path is None:
            raise GateRefusalError("--dataset is required unless --smoke-stub is set")
        from transformers import AutoModelForCausalLM, AutoTokenizer

        model_id = model_override or str(cfg["base_model"]["repo"])
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        model = AutoModelForCausalLM.from_pretrained(model_id).to(device)
        lr = float(tr["lr"])
        epochs = int(epochs_override or tr["epochs"])

    out_dir.mkdir(parents=True, exist_ok=True)
    if dataset_path is not None:
        pairs, ds_meta = load_contrastive_31(dataset_path, cfg)
    else:
        synth_rows = build_synthetic_31_pairs()
        synth_path = out_dir / "smoke_contrastive_31.jsonl"
        with eval_artifacts.atomic_text(synth_path) as fh:
            for row in synth_rows:
                fh.write(json.dumps(row, allow_nan=False) + "\n")
        pairs, ds_meta = load_contrastive_31(synth_path, cfg)

    encoded: list[dict[str, Any]] = []
    for pair in pairs:
        enc = encode_pair(tokenizer, pair, max_prompt=max_prompt, max_completion=max_completion)
        if enc is None:
            raise GateRefusalError("Failed to encode one of the 31 contrastive pairs")
        encoded.append(enc)
    if len(encoded) != TARGET_PAIR_COUNT:
        raise GateRefusalError(f"Expected {TARGET_PAIR_COUNT} encoded pairs, got {len(encoded)}")

    attached = attach_surgical_lora(model, target_modules, lora_r=lora_r, lora_alpha=lora_alpha)
    before_frozen = frozen_weight_digests(model)

    # Because lora_B is zero-initialized, step-0 logits equal the frozen base reference.
    model.eval()
    with torch.no_grad():
        for enc in encoded:
            ref_c = _seq_logp(
                model, enc["prompt_ids"] + enc["chosen_ids"], len(enc["chosen_ids"]), device
            ).item()
            ref_r = _seq_logp(
                model, enc["prompt_ids"] + enc["rejected_ids"], len(enc["rejected_ids"]), device
            ).item()
            enc["ref_logps"] = (ref_c, ref_r)

    pre_eval = evaluate_pairwise(model, encoded, device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=lr)
    rng = random.Random(seed)

    history: list[dict[str, Any]] = []
    model.train()
    for epoch in range(epochs):
        order = list(range(len(encoded)))
        rng.shuffle(order)
        optimizer.zero_grad()
        losses: list[float] = []
        accs: list[float] = []
        margins: list[float] = []
        for step_idx, pair_idx in enumerate(order):
            enc = encoded[pair_idx]
            pol_c = _seq_logp(
                model, enc["prompt_ids"] + enc["chosen_ids"], len(enc["chosen_ids"]), device
            )
            pol_r = _seq_logp(
                model, enc["prompt_ids"] + enc["rejected_ids"], len(enc["rejected_ids"]), device
            )
            ref_c, ref_r = enc["ref_logps"]
            loss, metrics = dpo_loss(
                pol_c,
                pol_r,
                torch.as_tensor(ref_c, device=device),
                torch.as_tensor(ref_r, device=device),
                beta=beta,
            )
            loss_val = float(loss.item())
            if not math.isfinite(loss_val):
                raise GateRefusalError(f"Non-finite DPO loss at epoch {epoch} step {step_idx}")
            (loss / grad_accum).backward()
            losses.append(loss_val)
            accs.append(float(metrics["acc"]))
            margins.append(float(metrics["margin"]))
            if (step_idx + 1) % grad_accum == 0 or (step_idx + 1) == len(order):
                optimizer.step()
                optimizer.zero_grad()

        history.append({
            "epoch": epoch,
            "loss": sum(losses) / len(losses),
            "acc": sum(accs) / len(accs),
            "margin": sum(margins) / len(margins),
        })

    for name, param in model.named_parameters():
        if not param.requires_grad and param.grad is not None:
            raise GateRefusalError(f"Frozen parameter received gradient: {name}")
    after_frozen = frozen_weight_digests(model)
    if before_frozen != after_frozen:
        raise GateRefusalError("Frozen base weights mutated during surgical LoRA DPO training")

    post_eval = evaluate_pairwise(model, encoded, device)
    lora_state = collect_lora_state_dict(model)
    adapter_path = out_dir / "adapter_model.safetensors"
    save_file(lora_state, str(adapter_path))

    adapter_cfg = {
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "base_model_name_or_path": model_id,
        "r": lora_r,
        "lora_alpha": lora_alpha,
        "lora_dropout": float(lora_cfg.get("dropout", 0.0)),
        "target_modules": target_modules,
        "bias": "none",
    }
    with eval_artifacts.atomic_text(out_dir / "adapter_config.json") as fh:
        fh.write(json.dumps(adapter_cfg, indent=2, sort_keys=True, allow_nan=False) + "\n")

    receipt = {
        "schema": RECEIPT_SCHEMA,
        "goal": "G44",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "is_mock_stub": bool(smoke_stub),
        "device": device,
        "config": {
            "path": str(config_path),
            "sha256": sha256_file(config_path),
            "schema": cfg["schema"],
        },
        "base_model": {
            "repo": model_id,
            "revision": cfg["base_model"].get("revision"),
            "flagship_repo": cfg["base_model"].get("flagship_repo"),
        },
        "dataset": {
            **ds_meta,
            "target_pair_count": TARGET_PAIR_COUNT,
            "encoded_count": len(encoded),
        },
        "lora": {
            "r": lora_r,
            "alpha": lora_alpha,
            "target_modules": target_modules,
            "attached_modules": attached,
            "k_proj_excluded": all("k_proj" not in m for m in attached),
            "trainable_tensors": len(lora_state),
            "trainable_params": sum(t.numel() for t in lora_state.values()),
        },
        "frozen_weights_verified": True,
        "frozen_tensor_count": len(after_frozen),
        "training": {
            "objective": "dpo",
            "beta": beta,
            "lr": lr,
            "epochs": epochs,
            "grad_accum": grad_accum,
            "seed": seed,
            "initial_loss": history[0]["loss"],
            "final_loss": history[-1]["loss"],
            "loss_delta": history[-1]["loss"] - history[0]["loss"],
            "epoch_history": history,
        },
        "pre_eval": pre_eval,
        "post_eval": post_eval,
        "optbench_pass_at_1": {
            "measured": False,
            "status": "pending",
            "reason": (
                "Mock stub hardware smoke run; real 12B paired OptBench holdout eval pending."
                if smoke_stub
                else "Training completed; run paired OptBench holdout eval to record pass@1 lift."
            ),
        },
    }
    with eval_artifacts.atomic_text(out_dir / "train_receipt.json") as fh:
        fh.write(json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False) + "\n")

    artifact_names = [
        "adapter_config.json",
        "adapter_model.safetensors",
        "train_receipt.json",
    ]
    if (out_dir / "smoke_contrastive_31.jsonl").is_file():
        artifact_names.append("smoke_contrastive_31.jsonl")
    _write_sha256sums(out_dir, artifact_names)
    return 0


def verify_run_dir(run_dir: Path) -> list[str]:
    """Verify SHA256SUMS, LoRA scope (no k_proj), finiteness, and 31-pair receipt."""
    import torch
    from safetensors.torch import load_file

    errors: list[str] = []
    sums_path = run_dir / "SHA256SUMS"
    if not sums_path.is_file():
        return [f"Missing {sums_path}"]

    recorded: dict[str, str] = {}
    for line in sums_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            errors.append(f"Malformed SHA256SUMS line: {line!r}")
            continue
        digest, rel = parts[0].strip(), parts[1].strip()
        target = run_dir / rel
        if not target.is_file():
            errors.append(f"Missing checksummed file: {rel}")
            continue
        actual = sha256_file(target)
        if actual != digest:
            errors.append(f"Checksum mismatch for {rel}: expected {digest}, got {actual}")
        recorded[rel] = digest

    for required in ("adapter_config.json", "adapter_model.safetensors", "train_receipt.json"):
        if required not in recorded:
            errors.append(f"{required} not listed in SHA256SUMS")

    adapter_cfg_path = run_dir / "adapter_config.json"
    if adapter_cfg_path.is_file():
        acfg = json.loads(adapter_cfg_path.read_text(encoding="utf-8"))
        targets = acfg.get("target_modules", [])
        if "k_proj" in targets:
            errors.append("adapter_config.json includes forbidden k_proj")
        if not _is_pos_int(acfg.get("r")):
            errors.append(f"Invalid adapter rank r={acfg.get('r')!r}")

    adapter_path = run_dir / "adapter_model.safetensors"
    if adapter_path.is_file():
        tensors = load_file(str(adapter_path))
        if not tensors:
            errors.append("adapter_model.safetensors contains zero tensors")
        for key, tensor in tensors.items():
            if "k_proj" in key:
                errors.append(f"Forbidden k_proj tensor in adapter: {key}")
            if not torch.isfinite(tensor).all():
                errors.append(f"Non-finite values in adapter tensor: {key}")

    receipt_path = run_dir / "train_receipt.json"
    if receipt_path.is_file():
        rec = json.loads(receipt_path.read_text(encoding="utf-8"))
        if rec.get("schema") != RECEIPT_SCHEMA:
            errors.append(f"Unexpected receipt schema: {rec.get('schema')!r}")
        if rec.get("dataset", {}).get("pair_count") != TARGET_PAIR_COUNT:
            errors.append(f"Receipt pair_count != {TARGET_PAIR_COUNT}")
        if rec.get("frozen_weights_verified") is not True:
            errors.append("Receipt frozen_weights_verified is not True")
        if rec.get("lora", {}).get("k_proj_excluded") is not True:
            errors.append("Receipt lora.k_proj_excluded is not True")
        final_loss = rec.get("training", {}).get("final_loss")
        if not (isinstance(final_loss, (int, float)) and math.isfinite(final_loss)):
            errors.append(f"Receipt final_loss is not finite: {final_loss!r}")

    return errors


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Goal G44: 31-pair contrastive DPO training script for SelfForge-12B."
    )
    ap.add_argument(
        "--config",
        type=Path,
        default=_DEFAULT_CONFIG,
        help=f"Path to G44 DPO YAML config (default: {_DEFAULT_CONFIG.name})",
    )
    ap.add_argument("--validate-config", type=Path, default=None, help="Validate config and exit")
    ap.add_argument("--verify", type=Path, default=None, help="Verify a saved run directory")
    ap.add_argument("--dataset", type=Path, default=None, help="Path to 31-pair JSONL/JSON/YAML")
    ap.add_argument("--model", type=str, default=None, help="Override base model repo/path")
    ap.add_argument("--out", type=Path, default=None, help="Output directory for adapter & receipt")
    ap.add_argument("--device", type=str, default=None, help="Override device (auto|cpu|cuda|mps)")
    ap.add_argument("--epochs", type=int, default=None, help="Override training epochs")
    ap.add_argument(
        "--smoke-stub",
        action="store_true",
        help="Run end-to-end 31-pair DPO on scaled-down Gemma stub (zero weight download)",
    )
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.validate_config is not None:
        try:
            load_config(args.validate_config)
        except ValueError as exc:
            print(f"config refused: {exc}", file=sys.stderr)
            return GATE_REFUSAL_EXIT
        print(f"config ok: {args.validate_config}")
        return 0

    if args.verify is not None:
        errors = verify_run_dir(args.verify)
        if errors:
            for err in errors:
                print(f"verify failed: {err}", file=sys.stderr)
            return GATE_REFUSAL_EXIT
        print(f"verify ok: {args.verify}")
        return 0

    if args.out is None:
        print("error: --out is required for training", file=sys.stderr)
        return 2

    try:
        cfg = load_config(args.config)
        return run_training(
            cfg=cfg,
            config_path=args.config,
            out_dir=args.out,
            dataset_path=args.dataset,
            model_override=args.model,
            smoke_stub=args.smoke_stub,
            device_override=args.device,
            epochs_override=args.epochs,
        )
    except (GateRefusalError, ValueError) as exc:
        print(f"gate refused: {exc}", file=sys.stderr)
        return GATE_REFUSAL_EXIT


if __name__ == "__main__":
    raise SystemExit(main())
