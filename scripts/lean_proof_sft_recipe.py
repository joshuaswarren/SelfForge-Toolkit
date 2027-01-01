#!/usr/bin/env python3
"""G14: Verification-gated SFT training recipe validated on the Lean 4 holdout.

One runnable offline command that ties the G14 proof SFT exporter, holdout leak
guard, SFT trainer, and pinned Lean 4 holdout benchmark into a single
verification-gated training loop:

1. **Preflight** — validates the recipe config, the fixed held-out index
   (``specs/kernel/lean/benchmark_holdout.json``), the pinned Lean 4 toolchain,
   and any baseline holdout receipt BEFORE training starts.
2. **Stage 1 (Data Gate)** — exports fresh ``lean-spec-sft/1`` rows from a
   manifest (``--manifest``) or loads an existing dataset (``--dataset``),
   verifies every row's canonical kernel proof receipt, axiom allowlist, and
   source digest, and runs ``check_sft_holdout_leak`` so zero held-out theorems
   can ever reach the trainer.
3. **Stage 2 (SFT Training)** — trains on the verified proof SFT rows via:
   - ``qlora`` (default in config): invokes ``scripts/train_qlora.py`` with
     answer-only loss masking and the SelfForge overfit guard;
   - ``torch-sft``: self-contained CPU/GPU PyTorch byte-level causal LM SFT
     with assistant-only loss masking and checkpoint reload;
   - ``command``: runs an external trainer command (e.g. MLX ``train_mac.sh``)
     via ``--train-cmd`` without a shell.
4. **Stage 3 (Holdout Validation)** — scores the trained model against the fixed
   10-theorem Lean 4 holdout at trust level 0 via
   ``scripts/run_lean_holdout_benchmark.py`` (endpoint, prepared candidates dir,
   or fresh greedy rollouts from a ``torch-sft`` checkpoint).
5. **Stage 4 (Verification Gate)** — promotes only if the holdout run is
   ``COMPLETE`` (no errored or skipped theorems), meets ``min_pass_rate``, and
   does not regress below ``--baseline-receipt`` (when supplied). Writes a
   sealed ``lean-proof-sft-recipe/1`` receipt to ``<out>/recipe_receipt.json``.

Usage:
    python3 scripts/lean_proof_sft_recipe.py \\
        --model /path/to/base --trainer qlora \\
        --eval-endpoint http://127.0.0.1:8000/v1 --eval-model my-sft \\
        --out runs/lean-sft

    python3 scripts/lean_proof_sft_recipe.py \\
        --trainer torch-sft --out /tmp/lean-sft-cpu

Exit codes:
    0   PROMOTE — training succeeded and holdout validation cleared every gate.
    1   REJECT  — training ran, but holdout validation failed a gate.
    2   Configuration, CLI argument, or index/toolchain-version error.
    3   INCONCLUSIVE — pinned Lean toolchain unavailable (never a pass).
    44  REFUSED — data gate, leak guard, tampered baseline, or training failed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shlex
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

if __package__:
    from . import check_sft_holdout_leak as leak
    from . import export_lean_spec_sft as exporter
    from . import lean_kernel_spec_prover as verifier
    from . import run_lean_holdout_benchmark as bench
else:
    import check_sft_holdout_leak as leak
    import export_lean_spec_sft as exporter
    import lean_kernel_spec_prover as verifier
    import run_lean_holdout_benchmark as bench

SCHEMA = "lean-proof-sft-recipe/1"
CONFIG_SCHEMA = "lean-proof-sft-recipe-config/1"
DEFAULT_CONFIG = verifier.REPO_ROOT / "configs/lean-proof-sft-recipe.json"
TRAIN_QLORA = verifier.REPO_ROOT / "scripts/train_qlora.py"
TRAINERS = ("qlora", "torch-sft", "command")
REFUSE_CODE = 44


class RecipeConfigError(ValueError):
    """The recipe configuration or CLI invocation is invalid."""


class RefusedError(RuntimeError):
    """A preflight, data, baseline, or training gate refused the run."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _hash_directory(directory: Path) -> tuple[str, int]:
    """Deterministic SHA-256 over all files under ``directory``."""
    files = sorted(p for p in directory.rglob("*") if p.is_file())
    manifest = [
        [p.relative_to(directory).as_posix(), verifier._sha256_file(p)]
        for p in files
    ]
    digest = hashlib.sha256(
        json.dumps(manifest, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return digest, len(files)


def load_config(path: Path) -> dict[str, Any]:
    """Load and validate a ``lean-proof-sft-recipe-config/1`` JSON document."""
    try:
        cfg = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RecipeConfigError(f"cannot read recipe config {path}: {exc}") from exc
    if not isinstance(cfg, dict) or cfg.get("schema") != CONFIG_SCHEMA:
        raise RecipeConfigError(f"recipe config must have schema {CONFIG_SCHEMA!r}")
    dataset = cfg.get("dataset")
    training = cfg.get("training")
    validation = cfg.get("validation")
    if not all(isinstance(section, dict) for section in (dataset, training, validation)):
        raise RecipeConfigError("recipe config requires dataset, training, and validation objects")
    if dataset.get("schema") != "lean-spec-sft/1":
        raise RecipeConfigError("dataset.schema must be 'lean-spec-sft/1'")
    if dataset.get("require_kernel_receipt") is not True:
        raise RecipeConfigError("dataset.require_kernel_receipt must be true")
    if dataset.get("forbid_holdout_leak") is not True:
        raise RecipeConfigError("dataset.forbid_holdout_leak must be true")
    holdout_ref = dataset.get("holdout_index")
    if (not isinstance(holdout_ref, str)
            or verifier._repo_path(holdout_ref, verifier.REPO_ROOT).resolve()
            != exporter.BENCHMARK_HOLDOUT.resolve()):
        raise RecipeConfigError(
            "dataset.holdout_index must point to specs/kernel/lean/benchmark_holdout.json"
        )
    min_rows = dataset.get("min_rows")
    if type(min_rows) is not int or min_rows < 1:
        raise RecipeConfigError("dataset.min_rows must be a positive integer")
    if training.get("backend") not in TRAINERS:
        raise RecipeConfigError(f"training.backend must be one of {TRAINERS}")
    for key in ("seq_len", "lora_r", "lora_alpha", "seed", "acc_cap_window"):
        val = training.get(key)
        if type(val) is not int or val < 1:
            raise RecipeConfigError(f"training.{key} must be a positive integer")
    for key in ("epochs", "lr"):
        val = training.get(key)
        if not isinstance(val, (int, float)) or isinstance(val, bool) or val <= 0 or not math.isfinite(val):
            raise RecipeConfigError(f"training.{key} must be a positive finite number")
    min_pass = validation.get("min_pass_rate")
    if (not isinstance(min_pass, (int, float)) or isinstance(min_pass, bool)
            or not 0.0 <= float(min_pass) <= 1.0):
        raise RecipeConfigError("validation.min_pass_rate must be in [0.0, 1.0]")
    min_gain = validation.get("min_gain_pp", 0.0)
    if not isinstance(min_gain, (int, float)) or isinstance(min_gain, bool) or not math.isfinite(min_gain):
        raise RecipeConfigError("validation.min_gain_pp must be a finite number")
    return cfg


def _validate_proof_receipt(
    row: dict[str, Any],
    *,
    source_sha: str,
    holdout_index_sha256: str,
) -> list[str]:
    errors: list[str] = []
    receipt = row.get("proof_receipt")
    if not isinstance(receipt, dict):
        return ["missing proof_receipt object"]
    if receipt.get("schema") != "lean-spec-sft-proof-receipt/1":
        errors.append(f"unexpected proof_receipt schema {receipt.get('schema')!r}")
    if receipt.get("status") != "proved":
        errors.append(f"proof_receipt status is {receipt.get('status')!r}, expected 'proved'")
    if receipt.get("proof_id") != row.get("id"):
        errors.append("proof_receipt.proof_id does not match row id")
    if receipt.get("source_sha256") != source_sha:
        errors.append("proof_receipt.source_sha256 does not match source_sha256")
    if receipt.get("holdout_index_sha256") != holdout_index_sha256:
        errors.append("proof_receipt.holdout_index_sha256 does not match committed holdout index")
    tc = receipt.get("toolchain")
    if not isinstance(tc, dict) or tc.get("version") != exporter.LEAN_BUILD:
        errors.append("proof_receipt.toolchain.version does not match pinned Lean build")
    expected_sha = exporter._sha256(exporter._json_bytes(receipt))
    if row.get("proof_receipt_sha256") != expected_sha:
        errors.append("proof_receipt_sha256 mismatch (receipt tampered or drifted)")
    theorems = receipt.get("theorems")
    if not isinstance(theorems, dict) or not theorems:
        errors.append("proof_receipt.theorems must be a non-empty object")
    else:
        for name, item in theorems.items():
            if not isinstance(item, dict):
                errors.append(f"theorem {name!r} entry is not an object")
                continue
            if item.get("status") != "proved":
                errors.append(f"theorem {name!r} status is {item.get('status')!r}")
            axioms = item.get("axioms")
            if not isinstance(axioms, list) or not all(isinstance(a, str) for a in axioms):
                errors.append(f"theorem {name!r} axioms must be a list of strings")
            else:
                disallowed = sorted(set(axioms) - verifier.ALLOWED_AXIOMS)
                if disallowed:
                    errors.append(f"theorem {name!r} uses unapproved axiom(s): {', '.join(disallowed)}")
            stmt = item.get("statement")
            kstmt = item.get("kernel_statement")
            if (not isinstance(stmt, str) or not isinstance(kstmt, str)
                    or verifier.normalize_statement(stmt) != verifier.normalize_statement(kstmt)):
                errors.append(f"theorem {name!r} kernel_statement does not match pinned statement")
    return errors


def _validate_sft_row(
    row: Any,
    *,
    line_no: int,
    holdout_ids: set[str],
    holdout_statements: set[str],
    holdout_index_sha256: str,
    seen_ids: set[str],
    seen_sources: set[str],
) -> list[str]:
    prefix = f"line {line_no}"
    if not isinstance(row, dict):
        return [f"{prefix}: row must be a JSON object"]
    errors: list[str] = []
    if row.get("schema") != "lean-spec-sft/1":
        errors.append(f"{prefix}: schema must be 'lean-spec-sft/1'")
    if row.get("split") != "training":
        errors.append(f"{prefix}: split must be 'training', got {row.get('split')!r}")
    if row.get("lean_version") != exporter.LEAN_BUILD:
        errors.append(f"{prefix}: lean_version does not match pinned Lean build")
    row_id = row.get("id")
    if not isinstance(row_id, str) or not row_id.strip():
        errors.append(f"{prefix}: missing non-empty id")
    elif row_id in seen_ids:
        errors.append(f"{prefix}: duplicate row id {row_id!r}")
    else:
        seen_ids.add(row_id)

    messages = row.get("messages")
    assistant_text = ""
    if (not isinstance(messages, list) or len(messages) < 2
            or not all(isinstance(m, dict) and isinstance(m.get("content"), str) for m in messages)
            or messages[-1].get("role") != "assistant"
            or not messages[-1]["content"].strip()
            or not any(m.get("role") == "user" and m["content"].strip() for m in messages[:-1])):
        errors.append(f"{prefix}: messages must contain a user prompt ending with an assistant proof")
    else:
        assistant_text = messages[-1]["content"]

    source_sha = row.get("source_sha256")
    computed_sha = exporter._sha256(assistant_text.encode("utf-8")) if assistant_text else ""
    if not isinstance(source_sha, str) or source_sha != computed_sha:
        errors.append(f"{prefix}: source_sha256 does not match assistant completion bytes")
    elif source_sha in seen_sources:
        errors.append(f"{prefix}: duplicate source_sha256 {source_sha[:12]}")
    else:
        seen_sources.add(source_sha)

    for err in _validate_proof_receipt(
        row, source_sha=source_sha or "", holdout_index_sha256=holdout_index_sha256,
    ):
        errors.append(f"{prefix}: {err}")
    receipt = row.get("proof_receipt")
    theorems = receipt.get("theorems") if isinstance(receipt, dict) else None
    if assistant_text and isinstance(theorems, dict) and theorems:
        try:
            verifier.validate_lean_source(assistant_text, list(theorems))
            exporter._validate_payload(assistant_text, [{"name": n} for n in theorems])
        except verifier.SpecFormatError as exc:
            errors.append(f"{prefix}: static Lean proof check failed: {exc}")
    for found in leak.row_leaks(row, holdout_ids, holdout_statements):
        errors.append(f"{prefix}: holdout leak: {found}")
    return errors


def validate_sft_dataset(
    path: Path,
    *,
    holdout: dict[str, str],
    holdout_index_sha256: str,
    min_rows: int,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Verify every row's kernel proof receipt, deduplication, and holdout isolation."""
    holdout_ids = {exporter._key(name) for name in holdout}
    holdout_statements = {verifier.normalize_statement(text) for text in holdout.values()}
    rows: list[dict[str, Any]] = []
    errors: list[str] = []
    seen_ids: set[str] = set()
    seen_sources: set[str] = set()
    try:
        raw_lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        return [], [f"cannot read dataset {path}: {exc}"]
    for line_no, line in enumerate(raw_lines, start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            errors.append(f"line {line_no}: invalid JSON: {exc}")
            continue
        row_errors = _validate_sft_row(
            row,
            line_no=line_no,
            holdout_ids=holdout_ids,
            holdout_statements=holdout_statements,
            holdout_index_sha256=holdout_index_sha256,
            seen_ids=seen_ids,
            seen_sources=seen_sources,
        )
        errors.extend(row_errors)
        if not row_errors:
            rows.append(row)
    if len(rows) < min_rows:
        errors.append(f"dataset has {len(rows)} valid row(s), fewer than required min_rows={min_rows}")
    return rows, errors


def validate_baseline_receipt(
    path: Path,
    *,
    holdout_index_sha256: str,
    pinned_lean: dict[str, Any],
) -> dict[str, Any]:
    """Load and tamper-check a baseline ``lean-holdout-benchmark/1`` receipt."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RefusedError(f"cannot read baseline receipt {path}: {exc}") from exc
    if not isinstance(data, dict) or data.get("schema") != bench.SCHEMA:
        raise RefusedError(f"baseline receipt must have schema {bench.SCHEMA!r}")
    if data.get("payload_sha256") != verifier.payload_digest(data):
        raise RefusedError("baseline receipt payload_sha256 mismatch (tampered receipt)")
    holdout = data.get("holdout")
    if not isinstance(holdout, dict) or holdout.get("index_sha256") != holdout_index_sha256:
        raise RefusedError("baseline receipt holdout index_sha256 does not match current holdout")
    lean_meta = data.get("lean")
    if (not isinstance(lean_meta, dict)
            or lean_meta.get("pinned") != pinned_lean["version"]
            or lean_meta.get("archive_sha256") != pinned_lean["archive_sha256"]):
        raise RefusedError("baseline receipt Lean toolchain does not match pinned version")
    if data.get("verdict") != "COMPLETE":
        raise RefusedError(f"baseline receipt must be COMPLETE, got {data.get('verdict')!r}")
    if not isinstance(data.get("theorems"), list) or not data["theorems"]:
        raise RefusedError("baseline receipt has no per-theorem verdicts")
    return data


def build_qlora_command(
    *,
    model: str,
    dataset: Path,
    out_dir: Path,
    training: dict[str, Any],
) -> list[str]:
    """Build the argv to run ``scripts/train_qlora.py`` with recipe settings."""
    cmd = [
        sys.executable,
        str(TRAIN_QLORA),
        "--model", model,
        "--corpus", str(dataset),
        "--out", str(out_dir),
        "--seq-len", str(training["seq_len"]),
        "--epochs", str(training["epochs"]),
        "--lr", str(training["lr"]),
        "--lora-r", str(training["lora_r"]),
        "--lora-alpha", str(training["lora_alpha"]),
        "--lora-mode", str(training["lora_mode"]),
        "--seed", str(training["seed"]),
        "--token-acc-cap", str(training["token_acc_cap"]),
        "--acc-cap-window", str(training["acc_cap_window"]),
    ]
    if training.get("answer_only", True):
        cmd.append("--answer-only")
    return cmd


def _run_qlora_trainer(
    *, model: str, dataset: Path, train_dir: Path, training: dict[str, Any],
) -> dict[str, Any]:
    train_dir.mkdir(parents=True, exist_ok=True)
    cmd = build_qlora_command(model=model, dataset=dataset, out_dir=train_dir, training=training)
    proc = subprocess.run(cmd, check=False)
    adapter_dir = train_dir / "adapter"
    if proc.returncode != 0:
        return {
            "trainer": "qlora",
            "status": "FAILED",
            "exit_code": proc.returncode,
            "command": cmd,
            "artifact_dir": None,
            "artifact_sha256": None,
            "detail": f"train_qlora.py exited {proc.returncode}",
        }
    if not adapter_dir.is_dir():
        return {
            "trainer": "qlora",
            "status": "FAILED",
            "exit_code": proc.returncode,
            "command": cmd,
            "artifact_dir": None,
            "artifact_sha256": None,
            "detail": f"train_qlora.py produced no adapter directory at {adapter_dir}",
        }
    digest, n_files = _hash_directory(adapter_dir)
    if n_files == 0:
        return {
            "trainer": "qlora",
            "status": "FAILED",
            "exit_code": proc.returncode,
            "command": cmd,
            "artifact_dir": str(adapter_dir),
            "artifact_sha256": None,
            "detail": "train_qlora.py wrote an empty adapter directory",
        }
    return {
        "trainer": "qlora",
        "status": "PASS",
        "exit_code": 0,
        "command": cmd,
        "artifact_dir": verifier._display_path(adapter_dir, verifier.REPO_ROOT),
        "artifact_sha256": digest,
        "artifact_files": n_files,
    }


def _parse_command_argv(train_cmd: str, subs: dict[str, str]) -> list[str]:
    try:
        raw_argv = shlex.split(train_cmd)
    except ValueError as exc:
        raise RecipeConfigError(f"invalid --train-cmd quoting: {exc}") from exc
    if not raw_argv:
        raise RecipeConfigError("--train-cmd must not be empty")
    try:
        return [token.format(**subs) for token in raw_argv]
    except (KeyError, ValueError, IndexError) as exc:
        raise RecipeConfigError(f"invalid --train-cmd placeholder: {exc}") from exc


def _run_command_trainer(
    *,
    train_cmd: str,
    model: str | None,
    dataset: Path,
    train_dir: Path,
    training: dict[str, Any],
) -> dict[str, Any]:
    train_dir.mkdir(parents=True, exist_ok=True)
    subs = {
        "dataset": str(dataset),
        "out": str(train_dir),
        "model": model or "",
        "seed": str(training["seed"]),
        "epochs": str(training["epochs"]),
        "lr": str(training["lr"]),
    }
    argv = _parse_command_argv(train_cmd, subs)
    env = dict(os.environ)
    env.update({
        "SELFFORGE_SFT_DATASET": str(dataset),
        "SELFFORGE_SFT_OUT": str(train_dir),
        "SELFFORGE_SFT_MODEL": model or "",
        "SELFFORGE_SFT_SEED": str(training["seed"]),
        "SELFFORGE_SFT_EPOCHS": str(training["epochs"]),
        "SELFFORGE_SFT_LR": str(training["lr"]),
    })
    proc = subprocess.run(argv, env=env, check=False)
    if proc.returncode != 0:
        return {
            "trainer": "command",
            "status": "FAILED",
            "exit_code": proc.returncode,
            "command": argv,
            "artifact_dir": None,
            "artifact_sha256": None,
            "detail": f"trainer command exited {proc.returncode}",
        }
    digest, n_files = _hash_directory(train_dir)
    if n_files == 0:
        return {
            "trainer": "command",
            "status": "FAILED",
            "exit_code": 0,
            "command": argv,
            "artifact_dir": str(train_dir),
            "artifact_sha256": None,
            "detail": "trainer command produced no files in output directory",
        }
    return {
        "trainer": "command",
        "status": "PASS",
        "exit_code": 0,
        "command": argv,
        "artifact_dir": verifier._display_path(train_dir, verifier.REPO_ROOT),
        "artifact_sha256": digest,
        "artifact_files": n_files,
    }


# --- Self-contained CPU/GPU PyTorch byte-level causal LM SFT -----------------

_BOS_ID = 256
_EOS_ID = 257
_VOCAB_SIZE = 258
_TORCH_ARCH = {"d_model": 64, "n_heads": 4, "n_layers": 2, "ff_dim": 128}


def _build_byte_lm(max_seq_len: int):
    import torch
    import torch.nn as nn

    class _ByteCausalLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            d = _TORCH_ARCH["d_model"]
            self.max_seq_len = max_seq_len
            self.tok_emb = nn.Embedding(_VOCAB_SIZE, d)
            self.pos_emb = nn.Embedding(max_seq_len, d)
            layer = nn.TransformerEncoderLayer(
                d_model=d,
                nhead=_TORCH_ARCH["n_heads"],
                dim_feedforward=_TORCH_ARCH["ff_dim"],
                dropout=0.0,
                batch_first=True,
                norm_first=True,
            )
            self.blocks = nn.TransformerEncoder(
                layer, num_layers=_TORCH_ARCH["n_layers"], enable_nested_tensor=False,
            )
            self.norm = nn.LayerNorm(d)
            self.head = nn.Linear(d, _VOCAB_SIZE)

        def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
            seq_len = input_ids.shape[1]
            pos = torch.arange(seq_len, device=input_ids.device).unsqueeze(0)
            x = self.tok_emb(input_ids) + self.pos_emb(pos)
            mask = nn.Transformer.generate_square_subsequent_mask(seq_len, device=input_ids.device)
            x = self.blocks(x, mask=mask, is_causal=True)
            return self.head(self.norm(x))

    return _ByteCausalLM()


def _encode_sft_example(row: dict[str, Any], max_seq_len: int, answer_only: bool) -> tuple[list[int], list[int]]:
    msgs = row["messages"]
    prompt = "\n\n".join(m["content"] for m in msgs[:-1]) + "\n\n"
    completion = msgs[-1]["content"]
    prompt_ids = [_BOS_ID] + list(prompt.encode("utf-8"))
    comp_ids = list(completion.encode("utf-8")) + [_EOS_ID]
    full_ids = (prompt_ids + comp_ids)[:max_seq_len]
    prompt_cut = min(len(prompt_ids), len(full_ids))
    if answer_only:
        labels = [-100] * prompt_cut + full_ids[prompt_cut:]
    else:
        labels = list(full_ids)
    return full_ids, labels


def _run_torch_sft_trainer(
    *,
    rows: list[dict[str, Any]],
    train_dir: Path,
    training: dict[str, Any],
    init_checkpoint: str | None = None,
) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F

    train_dir.mkdir(parents=True, exist_ok=True)
    seed = int(training["seed"])
    max_seq_len = int(training["seq_len"])
    epochs = max(1, int(math.ceil(float(training["epochs"]))))
    lr = float(training["lr"])
    answer_only = bool(training.get("answer_only", True))

    torch.manual_seed(seed)
    examples = [_encode_sft_example(row, max_seq_len, answer_only) for row in rows]
    supervised_per_epoch = sum(sum(1 for t in labels[1:] if t != -100) for _, labels in examples)
    if supervised_per_epoch <= 0:
        return {
            "trainer": "torch-sft",
            "status": "FAILED",
            "exit_code": 1,
            "artifact_dir": None,
            "artifact_sha256": None,
            "detail": "zero supervised assistant tokens within seq_len",
        }

    model = _build_byte_lm(max_seq_len)
    if init_checkpoint:
        ckpt = torch.load(init_checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(ckpt["state_dict"])
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    initial_loss: float | None = None
    final_loss: float | None = None
    steps = 0
    for _ in range(epochs):
        for input_ids, labels in examples:
            if len(input_ids) < 2:
                continue
            inp = torch.tensor([input_ids[:-1]], dtype=torch.long)
            tgt = torch.tensor([labels[1:]], dtype=torch.long)
            if int((tgt != -100).sum().item()) == 0:
                continue
            optimizer.zero_grad(set_to_none=True)
            logits = model(inp)
            loss = F.cross_entropy(logits.reshape(-1, _VOCAB_SIZE), tgt.reshape(-1), ignore_index=-100)
            loss_val = float(loss.detach().item())
            if not math.isfinite(loss_val):
                return {
                    "trainer": "torch-sft",
                    "status": "FAILED",
                    "exit_code": 1,
                    "artifact_dir": None,
                    "artifact_sha256": None,
                    "detail": f"non-finite training loss at step {steps + 1}",
                }
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            if initial_loss is None:
                initial_loss = loss_val
            final_loss = loss_val
            steps += 1

    metrics = {
        "steps": steps,
        "epochs": epochs,
        "lr": lr,
        "seed": seed,
        "supervised_tokens": supervised_per_epoch * epochs,
        "initial_loss": round(initial_loss, 6) if initial_loss is not None else None,
        "final_loss": round(final_loss, 6) if final_loss is not None else None,
    }
    ckpt_path = train_dir / "model.pt"
    torch.save({"state_dict": model.state_dict(), "max_seq_len": max_seq_len, "arch": _TORCH_ARCH}, ckpt_path)
    verifier.write_json(train_dir / "train_metrics.json", metrics)
    digest, n_files = _hash_directory(train_dir)
    return {
        "trainer": "torch-sft",
        "status": "PASS",
        "exit_code": 0,
        "artifact_dir": verifier._display_path(train_dir, verifier.REPO_ROOT),
        "artifact_sha256": digest,
        "artifact_files": n_files,
        "checkpoint": verifier._display_path(ckpt_path, verifier.REPO_ROOT),
        "metrics": metrics,
    }


def _generate_torch_candidates(
    *, ckpt_path: Path, holdout: dict[str, str], out_dir: Path, max_new_tokens: int,
) -> Path:
    """Reload the saved ``torch-sft`` checkpoint and generate holdout candidates."""
    import torch

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    max_seq_len = int(ckpt["max_seq_len"])
    model = _build_byte_lm(max_seq_len)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    out_dir.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        for name, statement in holdout.items():
            prompt_bytes = (bench._prompt(name, statement) + "\n\n").encode("utf-8")
            prefix_cap = max(1, max_seq_len - max_new_tokens)
            ids = ([_BOS_ID] + list(prompt_bytes))[-prefix_cap:]
            generated: list[int] = []
            for _ in range(max_new_tokens):
                window = ids[-max_seq_len:]
                logits = model(torch.tensor([window], dtype=torch.long))
                next_id = int(torch.argmax(logits[0, -1]).item())
                if next_id == _EOS_ID:
                    break
                ids.append(next_id)
                if 0 <= next_id < 256:
                    generated.append(next_id)
            text = bytes(generated).decode("utf-8", errors="replace")
            (out_dir / f"{name}.lean").write_text(text, encoding="utf-8")
    return out_dir


def evaluate_gate(
    holdout_receipt: dict[str, Any],
    *,
    validation_cfg: dict[str, Any],
    baseline: dict[str, Any] | None,
    baseline_path: str | None,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Pure verification-gate decision over a holdout receipt and optional baseline."""
    reasons: list[str] = []
    if validation_cfg.get("require_complete", True) and holdout_receipt["verdict"] != "COMPLETE":
        reasons.append(
            f"holdout benchmark is {holdout_receipt['verdict']} "
            f"(error={holdout_receipt['n_error']}, skipped={holdout_receipt['n_skipped']})"
        )
    min_pass = float(validation_cfg["min_pass_rate"])
    cand_rate = float(holdout_receipt["pass_rate"])
    if cand_rate < min_pass:
        reasons.append(f"holdout pass_rate {cand_rate:.4f} is below required min_pass_rate {min_pass:.4f}")

    baseline_summary: dict[str, Any] | None = None
    if baseline is not None:
        base_rate = float(baseline["pass_rate"])
        delta_pp = round((cand_rate - base_rate) * 100.0, 4)
        min_gain_pp = float(validation_cfg.get("min_gain_pp", 0.0))
        base_by_name = {t["name"]: t["verdict"] for t in baseline["theorems"]}
        cand_by_name = {t["name"]: t["verdict"] for t in holdout_receipt["theorems"]}
        improved = sorted(
            n for n, v in cand_by_name.items() if v == "pass" and base_by_name.get(n) != "pass"
        )
        regressed = sorted(
            n for n, v in cand_by_name.items() if v != "pass" and base_by_name.get(n) == "pass"
        )
        baseline_summary = {
            "path": baseline_path,
            "payload_sha256": baseline["payload_sha256"],
            "pass_rate": base_rate,
            "n_pass": baseline["n_pass"],
            "delta_pp": delta_pp,
            "min_gain_pp": min_gain_pp,
            "improved": improved,
            "regressed": regressed,
        }
        if delta_pp < min_gain_pp:
            reasons.append(
                f"holdout delta {delta_pp:+.2f} pp vs baseline is below min_gain_pp {min_gain_pp:+.2f} pp"
            )

    promoted = not reasons
    gate = {
        "verdict": "PROMOTE" if promoted else "REJECT",
        "promoted": promoted,
        "min_pass_rate": min_pass,
        "require_complete": bool(validation_cfg.get("require_complete", True)),
        "reasons": reasons,
    }
    return gate, baseline_summary


def _write_receipt(out_dir: Path, receipt: dict[str, Any]) -> tuple[Path, dict[str, Any]]:
    sealed = verifier.with_payload_digest(receipt)
    path = out_dir / "recipe_receipt.json"
    verifier.write_json(path, sealed)
    return path, sealed


def _resolve_run_settings(
    cfg: dict[str, Any],
    *,
    trainer: str | None,
    model: str | None,
    train_cmd: str | None,
    eval_endpoint: str | None,
    eval_model: str | None,
    eval_candidates_dir: Path | None,
    epochs_override: float | None,
    lr_override: float | None,
    min_pass_rate_override: float | None,
    min_gain_pp_override: float | None,
    max_new_tokens: int,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    training_cfg = dict(cfg["training"])
    validation_cfg = dict(cfg["validation"])
    dataset_cfg = dict(cfg["dataset"])

    selected_trainer = trainer or training_cfg["backend"]
    if selected_trainer not in TRAINERS:
        raise RecipeConfigError(f"unknown trainer {selected_trainer!r}; choose one of {TRAINERS}")
    training_cfg["backend"] = selected_trainer
    if epochs_override is not None:
        if epochs_override <= 0 or not math.isfinite(epochs_override):
            raise RecipeConfigError("--epochs must be positive")
        training_cfg["epochs"] = epochs_override
    if lr_override is not None:
        if lr_override <= 0 or not math.isfinite(lr_override):
            raise RecipeConfigError("--lr must be positive")
        training_cfg["lr"] = lr_override
    if min_pass_rate_override is not None:
        if not 0.0 <= min_pass_rate_override <= 1.0:
            raise RecipeConfigError("--min-pass-rate must be in [0.0, 1.0]")
        validation_cfg["min_pass_rate"] = min_pass_rate_override
    if min_gain_pp_override is not None:
        if not math.isfinite(min_gain_pp_override):
            raise RecipeConfigError("--min-gain-pp must be finite")
        validation_cfg["min_gain_pp"] = min_gain_pp_override
    if max_new_tokens < 1:
        raise RecipeConfigError("--max-new-tokens must be positive")

    if selected_trainer == "qlora" and not model:
        raise RecipeConfigError("--model is required when --trainer qlora")
    if selected_trainer == "command":
        if not train_cmd:
            raise RecipeConfigError("--train-cmd is required when --trainer command")
        _parse_command_argv(
            train_cmd,
            {"dataset": "", "out": "", "model": "", "seed": "", "epochs": "", "lr": ""},
        )
    if selected_trainer in ("qlora", "command") and not (eval_endpoint or eval_candidates_dir):
        raise RecipeConfigError(
            f"--trainer {selected_trainer} requires --eval-endpoint (with --eval-model) "
            "or --eval-candidates-dir for holdout validation"
        )
    if eval_endpoint and not eval_model:
        raise RecipeConfigError("--eval-model is required with --eval-endpoint")
    return dataset_cfg, training_cfg, validation_cfg


def run_recipe(
    *,
    config_path: Path,
    dataset_path: Path | None,
    manifest_path: Path | None,
    trainer: str | None,
    model: str | None,
    train_cmd: str | None,
    eval_endpoint: str | None,
    eval_model: str | None,
    eval_candidates_dir: Path | None,
    api_key: str | None,
    baseline_receipt_path: Path | None,
    lean: str | None,
    out_dir: Path,
    epochs_override: float | None = None,
    lr_override: float | None = None,
    min_pass_rate_override: float | None = None,
    min_gain_pp_override: float | None = None,
    max_new_tokens: int = 256,
) -> tuple[dict[str, Any], int]:
    """Execute the full verification-gated Lean 4 proof SFT recipe."""
    started = _utc_now()
    started_perf = time.perf_counter()

    cfg = load_config(config_path)
    dataset_cfg, training_cfg, validation_cfg = _resolve_run_settings(
        cfg,
        trainer=trainer,
        model=model,
        train_cmd=train_cmd,
        eval_endpoint=eval_endpoint,
        eval_model=eval_model,
        eval_candidates_dir=eval_candidates_dir,
        epochs_override=epochs_override,
        lr_override=lr_override,
        min_pass_rate_override=min_pass_rate_override,
        min_gain_pp_override=min_gain_pp_override,
        max_new_tokens=max_new_tokens,
    )
    selected_trainer = training_cfg["backend"]

    # Preflight: holdout index + pinned Lean toolchain BEFORE spending any compute.
    holdout_index = verifier._repo_path(dataset_cfg["holdout_index"], verifier.REPO_ROOT)
    try:
        holdout = bench.load_holdout(holdout_index)
    except bench.BenchmarkConfigError as exc:
        raise RecipeConfigError(str(exc)) from exc
    holdout_index_sha = verifier._sha256_file(holdout_index)
    try:
        pinned_manifest, _ = verifier.load_manifest(verifier.DEFAULT_MANIFEST)
        lean_binary, lean_version = exporter._toolchain(lean)
    except verifier.LeanUnavailable as exc:
        print(f"lean-proof-sft-recipe: {exc}", file=sys.stderr)
        return {}, 3
    except (verifier.ToolchainMismatch, verifier.ManifestError) as exc:
        print(f"lean-proof-sft-recipe: {exc}", file=sys.stderr)
        return {}, 2

    out_dir.mkdir(parents=True, exist_ok=True)
    base_receipt_skeleton: dict[str, Any] = {
        "schema": SCHEMA,
        "goal": "G14",
        "track": cfg.get("track", "g14-lean-proof-sft"),
        "started_utc": started,
        "config": {
            "path": verifier._display_path(config_path, verifier.REPO_ROOT),
            "sha256": verifier._sha256_file(config_path),
            "training": training_cfg,
            "validation": validation_cfg,
        },
        "lean": {
            "version": lean_version,
            "pinned": pinned_manifest["lean"]["version"],
            "archive_sha256": pinned_manifest["lean"]["archive_sha256"],
        },
    }

    def _finish_refused(data_gate: dict[str, Any], training: dict[str, Any] | None, reasons: list[str]) -> tuple[dict[str, Any], int]:
        receipt = {
            **base_receipt_skeleton,
            "finished_utc": _utc_now(),
            "duration_ms": round((time.perf_counter() - started_perf) * 1000, 3),
            "data_gate": data_gate,
            "training": training,
            "validation": None,
            "gate": {"verdict": "REFUSED", "promoted": False, "reasons": reasons},
        }
        _, sealed = _write_receipt(out_dir, receipt)
        return sealed, REFUSE_CODE

    # Preflight baseline receipt (if provided) before running data export or training.
    baseline: dict[str, Any] | None = None
    baseline_display: str | None = None
    if baseline_receipt_path is not None:
        baseline_display = verifier._display_path(baseline_receipt_path, verifier.REPO_ROOT)
        try:
            baseline = validate_baseline_receipt(
                baseline_receipt_path,
                holdout_index_sha256=holdout_index_sha,
                pinned_lean=pinned_manifest["lean"],
            )
        except RefusedError as exc:
            return _finish_refused(
                {"status": "NOT_RUN", "reasons": [str(exc)]}, None, [str(exc)],
            )

    # Stage 1: Prepare + verify proof SFT dataset and holdout leak guard.
    if dataset_path is not None:
        source_mode = "dataset"
        active_dataset = dataset_path
    else:
        source_mode = "manifest"
        src_manifest = manifest_path or verifier._repo_path(dataset_cfg["manifest"], verifier.REPO_ROOT)
        active_dataset = out_dir / "proof_sft_train.jsonl"
        try:
            export_summary = exporter.export(src_manifest, active_dataset, lean=lean_binary)
        except (OSError, ValueError, verifier.LeanUnavailable, verifier.ToolchainMismatch) as exc:
            reason = f"proof SFT export failed: {exc}"
            return _finish_refused({"status": "REFUSED", "source_mode": source_mode, "reasons": [reason]}, None, [reason])
        if export_summary["rows"] < int(dataset_cfg["min_rows"]):
            reason = f"proof SFT export produced {export_summary['rows']} row(s), need >= {dataset_cfg['min_rows']}"
            return _finish_refused({"status": "REFUSED", "source_mode": source_mode, "reasons": [reason]}, None, [reason])

    rows, data_errors = validate_sft_dataset(
        active_dataset,
        holdout=holdout,
        holdout_index_sha256=holdout_index_sha,
        min_rows=int(dataset_cfg["min_rows"]),
    )
    dataset_sha = verifier._sha256_file(active_dataset) if active_dataset.is_file() else None
    data_gate: dict[str, Any] = {
        "status": "PASS" if not data_errors else "REFUSED",
        "source_mode": source_mode,
        "dataset_path": verifier._display_path(active_dataset, verifier.REPO_ROOT),
        "dataset_sha256": dataset_sha,
        "n_rows": len(rows),
        "holdout_index_sha256": holdout_index_sha,
        "leak_check": "clean" if not any("holdout leak" in e for e in data_errors) else "failed",
        "reasons": data_errors,
    }
    if data_errors:
        return _finish_refused(data_gate, None, data_errors)

    # Stage 2: SFT training on the verified proof SFT rows.
    train_dir = out_dir / "training"
    if selected_trainer == "qlora":
        train_result = _run_qlora_trainer(
            model=str(model), dataset=active_dataset, train_dir=train_dir, training=training_cfg,
        )
    elif selected_trainer == "command":
        train_result = _run_command_trainer(
            train_cmd=str(train_cmd), model=model, dataset=active_dataset,
            train_dir=train_dir, training=training_cfg,
        )
    else:
        train_result = _run_torch_sft_trainer(
            rows=rows, train_dir=train_dir, training=training_cfg, init_checkpoint=model,
        )
    if train_result["status"] != "PASS":
        reason = train_result.get("detail") or f"{selected_trainer} trainer failed"
        return _finish_refused(data_gate, train_result, [reason])

    # Stage 3: Validate trained model against the fixed Lean 4 benchmark holdout.
    candidates_dir = eval_candidates_dir
    if selected_trainer == "torch-sft" and eval_endpoint is None and candidates_dir is None:
        candidates_dir = _generate_torch_candidates(
            ckpt_path=train_dir / "model.pt",
            holdout=holdout,
            out_dir=out_dir / "candidates",
            max_new_tokens=max_new_tokens,
        )

    holdout_receipt, bench_rc = bench.run_benchmark(
        endpoint=eval_endpoint,
        model=eval_model,
        candidates_dir=candidates_dir,
        only=None,
        api_key=api_key,
        lean=lean_binary,
        request_timeout_s=float(validation_cfg["request_timeout_seconds"]),
        kernel_timeout_ms=int(validation_cfg["kernel_timeout_ms"]),
    )
    if not holdout_receipt:
        return {}, bench_rc
    holdout_receipt_path = out_dir / "holdout_receipt.json"
    verifier.write_json(holdout_receipt_path, holdout_receipt)

    # Stage 4: Verification gate & sealed recipe receipt.
    gate, baseline_summary = evaluate_gate(
        holdout_receipt,
        validation_cfg=validation_cfg,
        baseline=baseline,
        baseline_path=baseline_display,
    )
    receipt = {
        **base_receipt_skeleton,
        "finished_utc": _utc_now(),
        "duration_ms": round((time.perf_counter() - started_perf) * 1000, 3),
        "data_gate": data_gate,
        "training": train_result,
        "validation": {
            "holdout_receipt_path": verifier._display_path(holdout_receipt_path, verifier.REPO_ROOT),
            "holdout_receipt_sha256": verifier._sha256_file(holdout_receipt_path),
            "holdout_payload_sha256": holdout_receipt["payload_sha256"],
            "mode": holdout_receipt["mode"],
            "verdict": holdout_receipt["verdict"],
            "n_total": holdout_receipt["n_total"],
            "n_pass": holdout_receipt["n_pass"],
            "n_failed": holdout_receipt["n_failed"],
            "n_error": holdout_receipt["n_error"],
            "n_skipped": holdout_receipt["n_skipped"],
            "pass_rate": holdout_receipt["pass_rate"],
            "lean": holdout_receipt["lean"],
            "baseline": baseline_summary,
        },
        "gate": gate,
    }
    _, sealed = _write_receipt(out_dir, receipt)
    return sealed, 0 if gate["promoted"] else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="recipe config JSON path")
    src = parser.add_mutually_exclusive_group()
    src.add_argument("--dataset", type=Path, help="pre-exported lean-spec-sft/1 JSONL to train on")
    src.add_argument("--manifest", type=Path, help="Lean kernel-spec manifest to export proof SFT rows from")
    parser.add_argument("--trainer", choices=TRAINERS, help="override config training.backend")
    parser.add_argument("--model", help="base model path/name (required for qlora; optional init .pt for torch-sft)")
    parser.add_argument(
        "--train-cmd",
        help="trainer argv template for --trainer command (placeholders: {dataset} {out} {model} {seed} {epochs} {lr})",
    )
    parser.add_argument("--epochs", type=float, help="override training epochs")
    parser.add_argument("--lr", type=float, help="override training learning rate")
    parser.add_argument("--max-new-tokens", type=int, default=256, help="generation budget for torch-sft self-eval")

    ev = parser.add_mutually_exclusive_group()
    ev.add_argument("--eval-endpoint", help="OpenAI-compatible base URL serving the trained model for holdout eval")
    ev.add_argument("--eval-candidates-dir", type=Path, help="directory of <theorem>.lean candidates for holdout eval")
    parser.add_argument("--eval-model", help="model name for --eval-endpoint")
    parser.add_argument("--api-key-env", help="env var holding optional bearer token for --eval-endpoint")
    parser.add_argument("--baseline-receipt", type=Path, help="prior sealed lean-holdout-benchmark/1 receipt for non-regression")
    parser.add_argument("--min-pass-rate", type=float, help="override minimum holdout pass rate in [0, 1]")
    parser.add_argument("--min-gain-pp", type=float, help="override minimum percentage-point gain vs baseline")
    parser.add_argument("--lean", help="installed Lean 4.5.0 executable (not an elan shim)")
    parser.add_argument("--out", type=Path, required=True, help="output run directory")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    api_key = None
    if args.api_key_env:
        api_key = os.environ.get(args.api_key_env)
        if not api_key:
            print(
                f"lean-proof-sft-recipe: environment variable {args.api_key_env} is not set or empty",
                file=sys.stderr,
            )
            return 2
    try:
        config_path = verifier._repo_path(args.config, verifier.REPO_ROOT)
        dataset_path = verifier._repo_path(args.dataset, verifier.REPO_ROOT) if args.dataset else None
        manifest_path = verifier._repo_path(args.manifest, verifier.REPO_ROOT) if args.manifest else None
        eval_candidates = (
            verifier._repo_path(args.eval_candidates_dir, verifier.REPO_ROOT)
            if args.eval_candidates_dir else None
        )
        baseline_path = (
            verifier._repo_path(args.baseline_receipt, verifier.REPO_ROOT)
            if args.baseline_receipt else None
        )
        out_dir = verifier._repo_path(args.out, verifier.REPO_ROOT).resolve()
        receipt, code = run_recipe(
            config_path=config_path,
            dataset_path=dataset_path,
            manifest_path=manifest_path,
            trainer=args.trainer,
            model=args.model,
            train_cmd=args.train_cmd,
            eval_endpoint=args.eval_endpoint,
            eval_model=args.eval_model,
            eval_candidates_dir=eval_candidates,
            api_key=api_key,
            baseline_receipt_path=baseline_path,
            lean=args.lean,
            out_dir=out_dir,
            epochs_override=args.epochs,
            lr_override=args.lr,
            min_pass_rate_override=args.min_pass_rate,
            min_gain_pp_override=args.min_gain_pp,
            max_new_tokens=args.max_new_tokens,
        )
    except RecipeConfigError as exc:
        print(f"lean-proof-sft-recipe: {exc}", file=sys.stderr)
        return 2
    if receipt:
        val = receipt.get("validation") or {}
        print(json.dumps({
            "verdict": receipt["gate"]["verdict"],
            "promoted": receipt["gate"]["promoted"],
            "receipt": verifier._display_path(out_dir / "recipe_receipt.json", verifier.REPO_ROOT),
            "n_train_rows": (receipt.get("data_gate") or {}).get("n_rows"),
            "pass_rate": val.get("pass_rate"),
            "n_pass": val.get("n_pass"),
            "n_total": val.get("n_total"),
            "reasons": receipt["gate"]["reasons"],
            "payload_sha256": receipt["payload_sha256"],
        }, sort_keys=True))
    return code


if __name__ == "__main__":
    sys.exit(main())
