#!/usr/bin/env python3
"""Colab GPU Run 5 (Stage 3): Full SelfForge Gen-7 3-layer DFlash2 Speculator 3-Way Ablation.

Enhancements over Run 4 (`08_dflash2_train_r4.py`):
  - Saves atomic weight-only BF16 checkpoints EVERY 400 steps (`ckpt_{variant}_step{step:04d}.pt`)
    plus an atomic rolling resume bundle (`resume_{variant}.pt` with optimizer + RNG + curve)
    so incremental `colab download` keeps progress durable across any runtime interruption.
  - Writes `dflash2_progress_r5.json` after every 400-step checkpoint and after each arm finishes,
    plus appends per-100-step training metrics to `dflash2_train_log_r5.jsonl`.
  - Evaluates validation metrics at steps [0, 400, 800, 1200, 1600, 2000, 2400].
  - Supports `--resume` / `DFLASH_RESUME=1` to skip completed arms or resume mid-arm.
  - Allows `DFLASH_VERIFIER` / `DFLASH_TAP_LAYERS` env overrides (defaults match Run 4:
    `Qwen/Qwen3-1.7B` [2,14,25] on <36 GiB, `Qwen/Qwen3-8B` [2,18,33] on >=36 GiB).
  - Exact 3-way ablation on identical seed (42) & disjoint multi-domain corpus
    (wikitext-2 + gsm8k + selfforge_triton_r4 + CodeAlpaca, 3,200 train / 256 val, 0 overlap):
      * dpace_a05 (alpha=0.5, 2,400 steps)
      * uniform_ce (alpha=0.0 control, 2,400 steps)
      * dpace_a10 (alpha=1.0, 2,400 steps)
  - Simulated FP8 E4M3 block-128 draft quantization retention check honoring BF16 keep-list.
  - Saves winning BF16 checkpoint + per-variant finals + full SHA256 manifest + receipt JSON.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

OUT_DIR = Path(os.environ.get("DFLASH_OUT_DIR", "/content/out_r5"))
OUT_DIR.mkdir(parents=True, exist_ok=True)
CKPT_DIR = OUT_DIR / "dflash2_ckpts"
CKPT_DIR.mkdir(parents=True, exist_ok=True)

TOOLKIT = Path("/content/sf_scripts")
if TOOLKIT.exists():
    sys.path.insert(0, str(TOOLKIT))

import dflash2_speculator_recipe as d2  # noqa: E402


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1024 * 1024), b""):
            h.update(ch)
    return h.hexdigest()


def atomic_torch_save(obj: object, dest: Path) -> None:
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(dest)


def atomic_write_json(obj: object, dest: Path) -> None:
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(dest)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        return (
            xf
            * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
            * self.weight.float()
        ).to(x.dtype)


class DynamicConv(nn.Module):
    def __init__(self, dim: int, kernel_size: int = 2, group_size: int = 16):
        super().__init__()
        self.kernel_size = kernel_size
        self.group_size = group_size
        self.num_groups = max(1, dim // group_size)
        self.kernel_projection = nn.Linear(
            dim, self.num_groups * kernel_size, bias=False
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, s, d = x.shape
        k = torch.softmax(
            self.kernel_projection(x)
            .float()
            .view(b, s, self.num_groups, self.kernel_size),
            dim=-1,
        ).to(x.dtype)
        xg = x.view(b, s, self.num_groups, d // self.num_groups)
        out = xg * k[..., 0:1]
        if self.kernel_size > 1 and s > 1:
            x_prev = F.pad(xg[:, :-1], (0, 0, 0, 0, 1, 0))
            out = out + x_prev * k[..., 1:2]
        return out.view(b, s, d)


class DFlash2DraftBlock(nn.Module):
    def __init__(
        self, dim: int, num_heads: int = 8, mlp_dim: int = 6144, block_size: int = 8
    ):
        super().__init__()
        self.block_size = block_size
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.input_layernorm = RMSNorm(dim)
        self.attention_conv = DynamicConv(dim)
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.o_proj = nn.Linear(dim, dim, bias=False)
        self.post_attention_layernorm = RMSNorm(dim)
        self.mlp_conv = DynamicConv(dim)
        self.gate_proj = nn.Linear(dim, mlp_dim, bias=False)
        self.up_proj = nn.Linear(dim, mlp_dim, bias=False)
        self.down_proj = nn.Linear(mlp_dim, dim, bias=False)

    def forward(self, x: torch.Tensor, kv_ctx: torch.Tensor) -> torch.Tensor:
        b, s, d = x.shape
        h = self.attention_conv(self.input_layernorm(x))
        q = self.q_proj(h).view(b, s, self.num_heads, self.head_dim).transpose(1, 2)
        k = (
            self.k_proj(kv_ctx)
            .view(b, s, self.num_heads, self.head_dim)
            .transpose(1, 2)
        )
        v = (
            self.v_proj(kv_ctx)
            .view(b, s, self.num_heads, self.head_dim)
            .transpose(1, 2)
        )
        pos = torch.arange(s, device=x.device)
        anchor_of_q = (pos // self.block_size) * self.block_size
        mask = pos.unsqueeze(0) <= anchor_of_q.unsqueeze(1)
        attn = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=False)
        x = x + self.o_proj(attn.transpose(1, 2).contiguous().view(b, s, d))
        m = self.mlp_conv(self.post_attention_layernorm(x))
        return x + self.down_proj(F.silu(self.gate_proj(m)) * self.up_proj(m))


class DFlash2DraftModel(nn.Module):
    def __init__(
        self,
        verifier_dim: int,
        num_taps: int,
        draft_dim: int,
        vocab_size: int,
        num_layers: int,
        block_size: int,
        embed_tokens: nn.Module,
        lm_head: nn.Module,
        mlp_dim: int = 6144,
    ):
        super().__init__()
        self.block_size = block_size
        self.hidden_projection = nn.Linear(
            verifier_dim * num_taps, draft_dim, bias=False
        )
        self.hidden_norm = RMSNorm(draft_dim)
        self.mask_embed = nn.Parameter(torch.randn(1, 1, draft_dim) * 0.02)
        self.in_proj = (
            nn.Linear(verifier_dim, draft_dim, bias=False)
            if verifier_dim != draft_dim
            else nn.Identity()
        )
        self.layers = nn.ModuleList(
            [
                DFlash2DraftBlock(
                    draft_dim, num_heads=8, mlp_dim=mlp_dim, block_size=block_size
                )
                for _ in range(num_layers)
            ]
        )
        self.norm = RMSNorm(draft_dim)
        self.out_proj = (
            nn.Linear(draft_dim, verifier_dim, bias=False)
            if verifier_dim != draft_dim
            else nn.Identity()
        )
        self._embed = [embed_tokens]
        self._lm_head = [lm_head]

    def forward(self, tapped_hs: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
        b, s = input_ids.shape
        ctx = self.hidden_norm(self.hidden_projection(tapped_hs))
        is_anchor = (torch.arange(s, device=input_ids.device) % self.block_size) == 0
        with torch.no_grad():
            emb = self._embed[0](input_ids)
        emb_d = self.in_proj(emb)
        x = torch.where(
            is_anchor.view(1, s, 1),
            emb_d,
            self.mask_embed.to(emb_d.dtype).expand(b, s, -1),
        )
        for layer in self.layers:
            x = layer(x, ctx)
        h = self.out_proj(self.norm(x))
        return self._lm_head[0](h)


class MuonWithAdamW:
    def __init__(self, groups: list[dict]):
        self.muon_groups = [g for g in groups if g["algorithm"] == "muon"]
        for g in self.muon_groups:
            g["base_lr"] = g["lr"]
        adam_groups = [g for g in groups if g["algorithm"] == "adamw"]
        for g in adam_groups:
            g["base_lr"] = g["lr"]
        self.adam = torch.optim.AdamW(adam_groups) if adam_groups else None
        self.muon_state: dict[int, torch.Tensor] = {}

    def _param_key_list(self) -> list[int]:
        keys = []
        for g in self.muon_groups:
            for p in g["params"]:
                keys.append(id(p))
        return keys

    def state_dict(self) -> dict:
        muon_bufs = []
        for g in self.muon_groups:
            for p in g["params"]:
                buf = self.muon_state.get(id(p))
                muon_bufs.append(buf.cpu() if buf is not None else None)
        return {
            "muon_bufs": muon_bufs,
            "adam": self.adam.state_dict() if self.adam else None,
        }

    def load_state_dict(self, sd: dict) -> None:
        idx = 0
        for g in self.muon_groups:
            for p in g["params"]:
                buf = sd["muon_bufs"][idx]
                idx += 1
                if buf is not None:
                    self.muon_state[id(p)] = buf.to(device=p.device, dtype=p.dtype)
        if self.adam and sd.get("adam") is not None:
            self.adam.load_state_dict(sd["adam"])

    def set_lr_scale(self, scale: float) -> None:
        for g in self.muon_groups:
            g["lr"] = g["base_lr"] * scale
        if self.adam:
            for g in self.adam.param_groups:
                g["lr"] = g["base_lr"] * scale

    def zero_grad(self) -> None:
        for g in self.muon_groups:
            for p in g["params"]:
                p.grad = None
        if self.adam:
            self.adam.zero_grad(set_to_none=True)

    @staticmethod
    def _newton_schulz5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
        a, b, c = 3.4445, -4.7750, 2.0315
        X = G.bfloat16()
        if G.size(0) > G.size(1):
            X = X.T
        X = X / (X.norm() + 1e-7)
        for _ in range(steps):
            A = X @ X.T
            X = a * X + (b * A + c * (A @ A)) @ X
        if G.size(0) > G.size(1):
            X = X.T
        return X

    @torch.no_grad()
    def step(self) -> None:
        beta = 0.95
        for g in self.muon_groups:
            lr, wd = g["lr"], g["weight_decay"]
            for p in g["params"]:
                if p.grad is None:
                    continue
                buf = self.muon_state.get(id(p))
                if buf is None:
                    buf = torch.zeros_like(p.grad)
                buf.mul_(beta).add_(p.grad)
                self.muon_state[id(p)] = buf
                g_orth = self._newton_schulz5(buf).to(p.dtype)
                scale = max(1.0, p.shape[0] / p.shape[1]) ** 0.5
                p.mul_(1.0 - lr * wd)
                p.add_(g_orth, alpha=-lr * scale)
        if self.adam:
            self.adam.step()


RUN_IDENTITY_SCHEMA = "selfforge-gen7-dflash2-run-identity/1"


def dflash_run_identity(
    *,
    verifier_id: str,
    tap_layers: list[int],
    corpus_meta: dict,
    seq_len: int,
    n_train: int,
    n_val: int,
    batch: int,
    epochs: int,
    mlp_dim: int,
    ckpt_every: int,
    eval_every: int,
    block_size: int,
    draft_dim: int,
) -> dict:
    return {
        "schema": RUN_IDENTITY_SCHEMA,
        "verifier": verifier_id,
        "tap_layers": tap_layers,
        "corpus": corpus_meta,
        "seq_len": seq_len,
        "n_train": n_train,
        "n_val": n_val,
        "batch": batch,
        "epochs": epochs,
        "mlp_dim": mlp_dim,
        "ckpt_every": ckpt_every,
        "eval_every": eval_every,
        "block_size": block_size,
        "draft_dim": draft_dim,
    }


def progress_compatible_with_run(stored: dict, run_identity: dict) -> tuple[bool, str]:
    """Refuse resume when an on-disk progress file belongs to a different run."""
    if stored.get("run_identity") == run_identity:
        return True, ""
    if stored.get("run_identity"):
        return False, "run_identity mismatch"
    # shortcut: pre-identity progress only matched verifier (unsafe for epoch/corpus drift)
    return False, "legacy progress missing run_identity"


def can_resume_completed_variant(
    *,
    resume_progress_ok: bool,
    completed: dict | None,
    total_steps: int,
) -> bool:
    if not resume_progress_ok or not completed:
        return False
    return int(completed.get("steps", -1)) == int(total_steps)


def can_resume_mid_arm_checkpoint(
    *, resume_progress_ok: bool, resume_bundle_exists: bool
) -> bool:
    return resume_progress_ok and resume_bundle_exists


def ordered_token_splits_sha256(chunks: list[torch.Tensor]) -> str:
    """SHA-256 over ordered per-chunk digests (content-sensitive, count-only blind)."""
    h = hashlib.sha256()
    for chunk in chunks:
        h.update(hashlib.sha256(chunk.numpy().tobytes()).digest())
    return h.hexdigest()


def purge_variant_checkpoint_manifest(progress: dict, variant: str) -> None:
    """Drop stale per-arm manifest rows before a fresh re-run (e.g. bad final digest)."""
    progress["checkpoints"] = [
        e for e in progress.get("checkpoints", []) if e.get("variant") != variant
    ]
    progress.get("completed_variants", {}).pop(variant, None)


def resume_bundle_compatible(
    bundle: dict, run_identity: dict, arm_name: str
) -> tuple[bool, str]:
    stored = bundle.get("run_identity")
    if stored is None:
        return False, "resume bundle missing run_identity"
    if stored != run_identity:
        return False, "run_identity mismatch"
    bundle_arm = bundle.get("variant")
    if bundle_arm is None:
        return False, "resume bundle missing variant"
    if bundle_arm != arm_name:
        return False, "variant mismatch"
    return True, ""


def completed_final_ckpt_matches(final_path: Path, completed: dict) -> tuple[bool, str]:
    meta = completed.get("final_ckpt") or {}
    expect = meta.get("sha256")
    if not expect:
        return False, "completed missing final_ckpt.sha256"
    if not final_path.exists():
        return False, "final checkpoint missing"
    if sha256_file(final_path) != expect:
        return False, "final_ckpt sha256 mismatch"
    return True, ""


def must_purge_stale_completed_variant(
    *,
    resume: bool,
    completed: dict | None,
    final_path: Path,
    resume_progress_ok: bool,
    total_steps: int,
) -> bool:
    """Completed-arm resume refused (missing/mismatched final) → drop stale manifest rows."""
    if not resume or not completed:
        return False
    if not can_resume_completed_variant(
        resume_progress_ok=resume_progress_ok,
        completed=completed,
        total_steps=total_steps,
    ):
        return False
    if not final_path.exists():
        return True
    ck_ok, _ = completed_final_ckpt_matches(final_path, completed)
    return not ck_ok


def needs_fresh_step0_eval(*, loaded_resume: bool, eval_curve: list) -> bool:
    return not loaded_resume and not eval_curve


def build_corpus(
    tokenizer, seq_len: int, n_train: int, n_val: int
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    from datasets import load_dataset

    def _chunk_rows(
        texts_iter, need: int, skip_hashes: set[str]
    ) -> tuple[list[torch.Tensor], set[str]]:
        out: list[torch.Tensor] = []
        seen: set[str] = set()
        buf = ""
        for raw in texts_iter:
            t = (raw or "").strip()
            if len(t) < 24:
                continue
            buf += t + "\n"
            if len(buf) < seq_len * 5:
                continue
            toks = tokenizer(
                buf, return_tensors="pt", truncation=True, max_length=seq_len + 1
            )["input_ids"][0]
            buf = ""
            if toks.shape[0] < seq_len:
                continue
            chunk = toks[:seq_len]
            h = hashlib.sha256(chunk.numpy().tobytes()).hexdigest()
            if h in skip_hashes or h in seen:
                continue
            seen.add(h)
            out.append(chunk)
            if len(out) >= need:
                break
        return out, seen

    wt_tr = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    wt_va = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="validation")
    train_chunks, tr_h = _chunk_rows(
        (r["text"] for r in wt_tr), int(n_train * 0.45), set()
    )
    val_chunks, va_h = _chunk_rows((r["text"] for r in wt_va), int(n_val * 0.45), tr_h)
    sources = [f"wikitext-2:tr+{len(train_chunks)},va+{len(val_chunks)}"]

    try:
        gs_tr = load_dataset("openai/gsm8k", "main", split="train")
        gs_te = load_dataset("openai/gsm8k", "main", split="test")
        g_tr, g_tr_h = _chunk_rows(
            (f"Q: {r['question']}\nA: {r['answer']}" for r in gs_tr),
            int(n_train * 0.25),
            tr_h | va_h,
        )
        g_va, g_va_h = _chunk_rows(
            (f"Q: {r['question']}\nA: {r['answer']}" for r in gs_te),
            int(n_val * 0.25),
            tr_h | va_h | g_tr_h,
        )
        train_chunks.extend(g_tr)
        tr_h |= g_tr_h
        val_chunks.extend(g_va)
        va_h |= g_va_h
        sources.append(f"gsm8k:tr+{len(g_tr)},va+{len(g_va)}")
    except Exception as e:
        sources.append(f"gsm8k:ERR:{e!r}")

    triton_p = Path(
        os.environ.get("DFLASH_TRITON_CORPUS", "/content/data_r4/train.jsonl")
    )
    if triton_p.exists():
        rows = [
            json.loads(line)
            for line in triton_p.read_text().splitlines()
            if line.strip()
        ]
        t_tr, t_tr_h = _chunk_rows(
            (
                r["messages"][1]["content"] + "\n" + r["messages"][2]["content"]
                for r in rows
            ),
            int(n_train * 0.08),
            tr_h | va_h,
        )
        train_chunks.extend(t_tr)
        tr_h |= t_tr_h
        sources.append(f"selfforge_triton_r4:tr+{len(t_tr)}")

    try:
        ca = load_dataset("sahil2801/CodeAlpaca-20k", split="train")
        n_ca = len(ca)
        c_tr, c_tr_h = _chunk_rows(
            (
                f"# {r.get('instruction', '')}\n{r.get('output', '')}"
                for r in ca.select(range(min(15000, n_ca - 2000)))
            ),
            n_train - len(train_chunks),
            tr_h | va_h,
        )
        c_va, c_va_h = _chunk_rows(
            (
                f"# {r.get('instruction', '')}\n{r.get('output', '')}"
                for r in ca.select(range(n_ca - 2000, n_ca))
            ),
            n_val - len(val_chunks),
            tr_h | va_h | c_tr_h,
        )
        train_chunks.extend(c_tr)
        tr_h |= c_tr_h
        val_chunks.extend(c_va)
        va_h |= c_va_h
        sources.append(f"CodeAlpaca:tr+{len(c_tr)},va+{len(c_va)}")
    except Exception as e:
        sources.append(f"CodeAlpaca:ERR:{e!r}")

    if tr_h & va_h:
        raise RuntimeError(f"train/val overlap: {len(tr_h & va_h)}")
    if len(train_chunks) != n_train or len(val_chunks) != n_val:
        raise RuntimeError(
            f"Corpus count mismatch: got train={len(train_chunks)}/{n_train}, val={len(val_chunks)}/{n_val}"
        )
    return (
        torch.stack(train_chunks),
        torch.stack(val_chunks),
        {
            "sources": sources,
            "seq_len": seq_len,
            "train_unique_seqs": len(train_chunks),
            "val_unique_seqs": len(val_chunks),
            "exact_overlap_seqs": 0,
            "train_ordered_splits_sha256": ordered_token_splits_sha256(train_chunks),
            "val_ordered_splits_sha256": ordered_token_splits_sha256(val_chunks),
        },
    )


def simulate_block_quant(
    draft: DFlash2DraftModel, mode: str = "fp8_e4m3", block: int = 128
) -> int:
    q_count = 0
    with torch.no_grad():
        for name, p in draft.named_parameters():
            if d2.module_keeps_bf16(name) or p.ndim < 2:
                continue
            flat = p.float().reshape(-1)
            pad = (-flat.numel()) % block
            if pad:
                flat = F.pad(flat, (0, pad))
            blks = flat.view(-1, block)
            amax = blks.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12)
            if mode == "fp8_e4m3" and hasattr(torch, "float8_e4m3fn"):
                sc = amax / 448.0
                dq = (blks / sc).clamp(-448.0, 448.0).to(
                    torch.float8_e4m3fn
                ).float() * sc
            else:
                sc = amax / 127.0
                dq = torch.round(blks / sc).clamp(-127.0, 127.0) * sc
            dq = dq.reshape(-1)[: p.numel()].reshape(p.shape).to(p.dtype)
            p.copy_(dq)
            q_count += 1
    return q_count


def main() -> int:
    t0 = time.time()
    props = torch.cuda.get_device_properties(0)
    vram_gib = props.total_memory / (1024**3)
    sm = (props.major, props.minor)
    device = torch.device("cuda")

    default_verifier = "Qwen/Qwen3-1.7B" if vram_gib < 36 else "Qwen/Qwen3-8B"
    verifier_id = os.environ.get("DFLASH_VERIFIER", default_verifier)
    if "DFLASH_TAP_LAYERS" in os.environ:
        tap_layers = [
            int(x) for x in os.environ["DFLASH_TAP_LAYERS"].split(",") if x.strip()
        ]
    elif "1.7B" in verifier_id:
        tap_layers = [2, 14, 25]
    else:
        tap_layers = [2, 18, 33]

    seq_len = int(os.environ.get("DFLASH_SEQ_LEN", "256"))
    n_train = int(os.environ.get("DFLASH_N_TRAIN", "3200"))
    n_val = int(os.environ.get("DFLASH_N_VAL", "256"))
    batch = int(os.environ.get("DFLASH_BATCH", "4"))
    epochs = int(os.environ.get("DFLASH_EPOCHS", "3"))
    mlp_dim = int(os.environ.get("DFLASH_MLP_DIM", "6144"))
    ckpt_every = int(os.environ.get("DFLASH_CKPT_EVERY", "400"))
    eval_every = int(os.environ.get("DFLASH_EVAL_EVERY", "400"))
    resume = os.environ.get("DFLASH_RESUME", "1") == "1"

    print(
        f"GPU: {props.name} ({vram_gib:.1f} GiB, sm_{sm[0]}{sm[1]}) verifier={verifier_id} "
        f"taps={tap_layers} n_train={n_train} n_val={n_val} batch={batch} epochs={epochs} "
        f"mlp_dim={mlp_dim} ckpt_every={ckpt_every} eval_every={eval_every} resume={resume}",
        flush=True,
    )

    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(verifier_id, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        verifier_id, dtype=torch.bfloat16, device_map="cuda"
    )
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    num_hidden = (
        getattr(model.config, "num_hidden_layers", None)
        or model.config.text_config.num_hidden_layers
    )
    tap_layers = [t for t in tap_layers if t < num_hidden]
    v_dim = (
        getattr(model.config, "hidden_size", None)
        or model.config.text_config.hidden_size
    )
    vocab = (
        getattr(model.config, "vocab_size", None) or model.config.text_config.vocab_size
    )
    bs = 8
    draft_dim = min(v_dim, 2048)

    train_ids, val_ids, corpus_meta = build_corpus(tokenizer, seq_len, n_train, n_val)
    print(f"Corpus: {corpus_meta}", flush=True)

    train_log_jsonl = OUT_DIR / "dflash2_train_log_r5.jsonl"
    progress_path = OUT_DIR / "dflash2_progress_r5.json"

    run_identity = dflash_run_identity(
        verifier_id=verifier_id,
        tap_layers=tap_layers,
        corpus_meta=corpus_meta,
        seq_len=seq_len,
        n_train=n_train,
        n_val=n_val,
        batch=batch,
        epochs=epochs,
        mlp_dim=mlp_dim,
        ckpt_every=ckpt_every,
        eval_every=eval_every,
        block_size=bs,
        draft_dim=draft_dim,
    )
    progress: dict = {
        "schema": "selfforge-gen7-dflash2-progress/5",
        "run_identity": run_identity,
        "verifier": verifier_id,
        "tap_layers": tap_layers,
        "corpus": corpus_meta,
        "completed_variants": {},
        "checkpoints": [],
        "active": None,
        "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    resume_progress_ok = False
    if resume and progress_path.exists():
        try:
            old_p = json.loads(progress_path.read_text())
            ok, why = progress_compatible_with_run(old_p, run_identity)
            if ok:
                progress = old_p
                progress["run_identity"] = run_identity
                resume_progress_ok = True
                print(
                    f"Loaded existing progress: completed={list(progress.get('completed_variants', {}).keys())}",
                    flush=True,
                )
            else:
                print(
                    f"WARN refusing stale progress ({why}); starting fresh run config",
                    flush=True,
                )
        except Exception as e:
            print(f"WARN could not parse progress file: {e!r}", flush=True)

    def extract_taps(xb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            out = model(xb, output_hidden_states=True, use_cache=False)
            tapped = torch.cat([out.hidden_states[i + 1] for i in tap_layers], dim=-1)
            greedy = out.logits.argmax(dim=-1)
        return tapped, greedy

    def eval_draft(draft: DFlash2DraftModel, ids_all: torch.Tensor) -> dict:
        draft.eval()
        hits_top1, hits_top4, totals = [0] * bs, [0] * bs, [0] * bs
        accepted_sum, num_blocks, loss_sum, ce_sum, n_b = 0, 0, 0.0, 0.0, 0
        with torch.no_grad():
            for i in range(0, ids_all.shape[0], batch):
                xb = ids_all[i : i + batch].to(device)
                tapped, greedy = extract_taps(xb)
                logits = draft(tapped, xb)
                mask = torch.ones(xb.shape, device=device, dtype=torch.float32)
                mask[:, 0::bs] = 0.0
                pos = (
                    torch.arange(xb.shape[1], device=device).expand(xb.shape[0], -1)
                    % bs
                )
                loss, st = d2.dflash2_dpace_ce_loss(
                    logits.float(), greedy, mask, pos, block_size=bs, dpace_alpha=0.5
                )
                loss_sum += float(loss.item())
                ce_sum += float(st["ce_mean"])
                n_b += 1
                top4 = logits.topk(4, dim=-1).indices
                preds = top4[..., 0]
                match_blocks = (preds == greedy).view(
                    xb.shape[0], xb.shape[1] // bs, bs
                )[..., 1:]
                accepted_sum += int(
                    torch.cumprod(match_blocks.to(torch.int32), dim=-1).sum().item()
                )
                num_blocks += int(match_blocks.shape[0] * match_blocks.shape[1])
                for slot in range(1, bs):
                    ts = greedy[:, slot::bs]
                    hits_top1[slot] += int((top4[:, slot::bs, 0] == ts).sum().item())
                    hits_top4[slot] += int(
                        (top4[:, slot::bs, :] == ts.unsqueeze(-1))
                        .any(dim=-1)
                        .sum()
                        .item()
                    )
                    totals[slot] += int(ts.numel())
        return {
            "dpace_ce_loss": round(loss_sum / max(1, n_b), 4),
            "ce_mean": round(ce_sum / max(1, n_b), 4),
            "slot_top1": {
                str(s): round(hits_top1[s] / max(1, totals[s]), 4) for s in range(1, bs)
            },
            "slot_top4": {
                str(s): round(hits_top4[s] / max(1, totals[s]), 4) for s in range(1, bs)
            },
            "mean_top1_slots_1_to_7": round(
                sum(hits_top1[1:]) / max(1, sum(totals[1:])), 4
            ),
            "mean_top4_slots_1_to_7": round(
                sum(hits_top4[1:]) / max(1, sum(totals[1:])), 4
            ),
            "mean_accepted_prefix_per_7_draft": round(
                accepted_sum / max(1, num_blocks), 4
            ),
        }

    def save_weights_ckpt(
        draft: DFlash2DraftModel,
        name: str,
        alpha: float | None,
        step: int,
        dest: Path,
        extra: dict | None = None,
    ) -> dict:
        payload = {
            "state_dict": {k: v.detach().cpu() for k, v in draft.state_dict().items()},
            "variant": name,
            "dpace_alpha": alpha,
            "step": step,
            "verifier": verifier_id,
            "tap_layers": tap_layers,
            "draft_dim": draft_dim,
            "mlp_dim": mlp_dim,
            "block_size": bs,
        }
        if extra:
            payload.update(extra)
        atomic_torch_save(payload, dest)
        return {
            "variant": name,
            "step": step,
            "path": str(dest),
            "bytes": dest.stat().st_size,
            "sha256": sha256_file(dest),
            "saved_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }

    def make_draft() -> DFlash2DraftModel:
        torch.manual_seed(42)
        return DFlash2DraftModel(
            verifier_dim=v_dim,
            num_taps=len(tap_layers),
            draft_dim=draft_dim,
            vocab_size=vocab,
            num_layers=3,
            block_size=bs,
            embed_tokens=model.get_input_embeddings(),
            lm_head=model.get_output_embeddings(),
            mlp_dim=mlp_dim,
        ).to(device=device, dtype=torch.bfloat16)

    def run_variant(name: str, alpha: float | None) -> tuple[dict, DFlash2DraftModel]:
        vdir = CKPT_DIR / name
        vdir.mkdir(parents=True, exist_ok=True)
        final_path = CKPT_DIR / f"dflash2_3l_draft_r5_{name}_final.pt"
        resume_path = vdir / f"resume_{name}.pt"
        latest_path = vdir / f"latest_{name}.pt"

        draft = make_draft()
        groups = d2.muon_param_groups(
            draft.named_parameters(), muon_lr=3e-3, adamw_lr=6e-4
        )
        opt = MuonWithAdamW(groups)

        steps_per_ep = train_ids.shape[0] // batch
        total_steps = steps_per_ep * epochs
        warmup = max(20, int(0.05 * total_steps))

        def lr_scale(st_idx: int) -> float:
            if st_idx < warmup:
                return (st_idx + 1) / warmup
            prog = (st_idx - warmup) / max(1, total_steps - warmup)
            return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

        completed = progress.get("completed_variants", {}).get(name)
        if (
            resume
            and completed
            and can_resume_completed_variant(
                resume_progress_ok=resume_progress_ok,
                completed=completed,
                total_steps=total_steps,
            )
        ):
            ck_ok, ck_why = completed_final_ckpt_matches(final_path, completed)
            if ck_ok:
                print(
                    f"[{name}] RESUME skipping completed variant (loading {final_path})",
                    flush=True,
                )
                ck = torch.load(final_path, map_location=device, weights_only=False)
                draft.load_state_dict(ck["state_dict"])
                return completed, draft
            print(f"[{name}] REFUSE completed resume: {ck_why}", flush=True)
            purge_variant_checkpoint_manifest(progress, name)
        if resume and completed and final_path.exists() and not resume_progress_ok:
            print(
                f"[{name}] REFUSE completed resume: progress identity rejected",
                flush=True,
            )
        elif (
            resume
            and completed
            and final_path.exists()
            and completed.get("steps") != total_steps
        ):
            print(
                f"[{name}] REFUSE completed resume: stored steps={completed.get('steps')} "
                f"!= current total_steps={total_steps}",
                flush=True,
            )

        start_step = 0
        tokens_seen = 0
        elapsed_prior = 0.0
        log: list[dict] = []
        eval_curve: list[dict] = []
        loaded_resume = False

        if can_resume_mid_arm_checkpoint(
            resume_progress_ok=resume_progress_ok,
            resume_bundle_exists=resume_path.exists(),
        ):
            rk = torch.load(resume_path, map_location="cpu", weights_only=False)
            bundle_ok, bundle_why = resume_bundle_compatible(rk, run_identity, name)
            if bundle_ok:
                print(f"[{name}] RESUME loading {resume_path}", flush=True)
                draft.load_state_dict(
                    {k: v.to(device) for k, v in rk["state_dict"].items()}
                )
                opt.load_state_dict(rk["opt_state"])
                start_step = int(rk["step"])
                tokens_seen = int(rk["tokens_seen"])
                elapsed_prior = float(rk["elapsed_s"])
                log = list(rk["train_log"])
                eval_curve = list(rk["eval_curve"])
                loaded_resume = True
                print(
                    f"[{name}] RESUMED at step {start_step}/{total_steps} tokens={tokens_seen}",
                    flush=True,
                )
            else:
                print(
                    f"[{name}] IGNORE resume bundle ({bundle_why}): {resume_path.name}",
                    flush=True,
                )
        elif resume and resume_path.exists() and not resume_progress_ok:
            print(
                f"[{name}] IGNORE resume bundle (progress identity rejected): {resume_path.name}",
                flush=True,
            )

        if needs_fresh_step0_eval(loaded_resume=loaded_resume, eval_curve=eval_curve):
            step0 = eval_draft(draft, val_ids)
            eval_curve = [{"step": 0, **step0}]
            print(
                f"[{name}] EVAL@0: acc={step0['mean_accepted_prefix_per_7_draft']} top1={step0['mean_top1_slots_1_to_7']} ce={step0['ce_mean']}",
                flush=True,
            )

        t_tr = time.time()
        step = 0
        for ep in range(epochs):
            g = torch.Generator().manual_seed(2000 + ep)
            perm = torch.randperm(train_ids.shape[0], generator=g)
            for i in range(0, steps_per_ep * batch, batch):
                step += 1
                if step <= start_step:
                    continue
                xb = train_ids[perm[i : i + batch]].to(device)
                tapped, greedy = extract_taps(xb)
                opt.zero_grad()
                sc = lr_scale(step - 1)
                opt.set_lr_scale(sc)
                draft.train()
                logits = draft(tapped, xb)
                mask = torch.ones(xb.shape, device=device, dtype=torch.float32)
                mask[:, 0::bs] = 0.0
                if alpha is not None:
                    pos = (
                        torch.arange(xb.shape[1], device=device).expand(xb.shape[0], -1)
                        % bs
                    )
                    loss, stats = d2.dflash2_dpace_ce_loss(
                        logits.float(),
                        greedy,
                        mask,
                        pos,
                        block_size=bs,
                        dpace_alpha=alpha,
                    )
                    ce_mean = stats["ce_mean"]
                else:
                    safe = greedy.masked_fill(mask == 0, -100)
                    ce = d2.ce_per_position(logits.float(), safe) * mask
                    loss = ce.sum() / mask.sum().clamp_min(1.0)
                    ce_mean = float(loss.item())
                loss.backward()
                torch.nn.utils.clip_grad_norm_(draft.parameters(), 1.0)
                opt.step()
                tokens_seen += int(xb.numel())

                if step == 1 or step % 100 == 0 or step == total_steps:
                    rec = {
                        "variant": name,
                        "step": step,
                        "total_steps": total_steps,
                        "epoch": ep + 1,
                        "lr_scale": round(sc, 4),
                        "loss": round(float(loss.item()), 4),
                        "ce_mean": round(ce_mean, 4),
                        "elapsed_s": round(elapsed_prior + (time.time() - t_tr), 2),
                    }
                    log.append(
                        {
                            k: v
                            for k, v in rec.items()
                            if k not in ("variant", "total_steps", "elapsed_s")
                        }
                    )
                    with train_log_jsonl.open("a") as jf:
                        jf.write(json.dumps(rec) + "\n")
                    print(
                        f"[{name}] step {step}/{total_steps} lr_s={sc:.3f} loss={rec['loss']:.4f} ce_mean={rec['ce_mean']:.4f} t={rec['elapsed_s']:.0f}s",
                        flush=True,
                    )

                do_eval = (step % eval_every == 0) and (step < total_steps)
                do_ckpt = (step % ckpt_every == 0) and (step < total_steps)
                if do_eval:
                    ev = eval_draft(draft, val_ids)
                    eval_curve.append({"step": step, **ev})
                    print(
                        f"[{name}] EVAL@{step}: acc={ev['mean_accepted_prefix_per_7_draft']} "
                        f"top1={ev['mean_top1_slots_1_to_7']} top4={ev['mean_top4_slots_1_to_7']} ce={ev['ce_mean']}",
                        flush=True,
                    )
                if do_ckpt:
                    step_path = vdir / f"ckpt_{name}_step{step:04d}.pt"
                    ck_meta = save_weights_ckpt(
                        draft,
                        name,
                        alpha,
                        step,
                        step_path,
                        extra={"last_eval": eval_curve[-1] if eval_curve else None},
                    )
                    # Also maintain atomic rolling `latest` pointer copy
                    tmp_lat = latest_path.with_suffix(".pt.tmp")
                    shutil.copyfile(step_path, tmp_lat)
                    tmp_lat.replace(latest_path)
                    # Save resumable state (weights + optimizer + curve)
                    atomic_torch_save(
                        {
                            "variant": name,
                            "run_identity": run_identity,
                            "state_dict": {
                                k: v.detach().cpu()
                                for k, v in draft.state_dict().items()
                            },
                            "opt_state": opt.state_dict(),
                            "step": step,
                            "tokens_seen": tokens_seen,
                            "elapsed_s": elapsed_prior + (time.time() - t_tr),
                            "train_log": log,
                            "eval_curve": eval_curve,
                        },
                        resume_path,
                    )
                    progress["checkpoints"].append(ck_meta)
                    progress["active"] = {
                        "variant": name,
                        "step": step,
                        "total_steps": total_steps,
                        "last_eval": eval_curve[-1] if eval_curve else None,
                        "latest_ckpt": str(latest_path),
                        "step_ckpt": str(step_path),
                        "step_ckpt_sha256": ck_meta["sha256"],
                    }
                    progress["updated_utc"] = time.strftime(
                        "%Y-%m-%dT%H:%M:%SZ", time.gmtime()
                    )
                    atomic_write_json(progress, progress_path)
                    print(
                        f"[{name}] CKPT@{step}: {step_path.name} bytes={ck_meta['bytes']} sha256={ck_meta['sha256'][:16]}...",
                        flush=True,
                    )

        train_s = elapsed_prior + (time.time() - t_tr)
        fin = eval_draft(draft, val_ids)
        eval_curve.append({"step": total_steps, **fin})
        fin_meta = save_weights_ckpt(
            draft, name, alpha, total_steps, final_path, extra={"eval_final": fin}
        )
        progress["checkpoints"].append(fin_meta)
        result = {
            "name": name,
            "dpace_alpha": alpha,
            "steps": total_steps,
            "tokens_seen": tokens_seen,
            "train_elapsed_s": round(train_s, 2),
            "tokens_per_s": round(tokens_seen / max(1e-6, train_s), 1),
            "train_log": log,
            "eval_curve": eval_curve,
            "eval_final": fin,
            "total_params": sum(p.numel() for p in draft.parameters()),
            "final_ckpt": fin_meta,
        }
        progress["completed_variants"][name] = result
        progress["active"] = None
        progress["updated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        atomic_write_json(progress, progress_path)
        # Clean up large resume blob after arm finishes cleanly (keep all 400-step weight ckpts + final!)
        if resume_path.exists():
            resume_path.unlink()
        return result, draft

    runs: dict[str, dict] = {}
    best_name, best_acc, best_draft = None, -1.0, None
    best_ckpt_path = OUT_DIR / "dflash2_3l_draft_r5_best.pt"

    variants = [("dpace_a05", 0.5), ("uniform_ce", None), ("dpace_a10", 1.0)]
    if os.environ.get("DFLASH_VARIANTS"):
        allow = set(os.environ["DFLASH_VARIANTS"].split(","))
        variants = [v for v in variants if v[0] in allow]

    for vname, alpha in variants:
        res, dr = run_variant(vname, alpha)
        runs[vname] = res
        acc = res["eval_final"]["mean_accepted_prefix_per_7_draft"]
        print(
            f"DONE {vname}: acc={acc} top1={res['eval_final']['mean_top1_slots_1_to_7']} "
            f"top4={res['eval_final']['mean_top4_slots_1_to_7']} ce={res['eval_final']['ce_mean']}",
            flush=True,
        )
        if acc > best_acc:
            best_acc = acc
            best_name = vname
            save_weights_ckpt(
                dr,
                vname,
                alpha,
                res["steps"],
                best_ckpt_path,
                extra={"eval_final": res["eval_final"]},
            )
            if best_draft is not None:
                del best_draft
            best_draft = dr
        else:
            del dr
        torch.cuda.empty_cache()

    assert best_draft is not None and best_name is not None
    quant_mode = (
        "fp8_e4m3" if (sm[0] > 8 or (sm[0] == 8 and sm[1] >= 9)) else "int8_block128"
    )
    q_count = simulate_block_quant(best_draft, mode=quant_mode, block=128)
    eval_quant = eval_draft(best_draft, val_ids)
    del best_draft
    torch.cuda.empty_cache()

    receipt = {
        "schema": "selfforge-gen7-dflash2-colab-receipt/5",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "gpu": {
            "name": props.name,
            "vram_gib": round(vram_gib, 2),
            "sm": f"sm_{sm[0]}{sm[1]}",
        },
        "transformers_version": transformers.__version__,
        "corpus": corpus_meta,
        "verifier_used": verifier_id,
        "verifier_num_hidden_layers": num_hidden,
        "tap_layers_used": tap_layers,
        "draft_num_layers": 3,
        "draft_dim": draft_dim,
        "mlp_dim": mlp_dim,
        "schedule": {
            "epochs": epochs,
            "batch": batch,
            "ckpt_every": ckpt_every,
            "eval_every": eval_every,
            "lr_schedule": "warmup_cosine_10pct_floor",
            "muon_lr": 3e-3,
            "adamw_lr": 6e-4,
        },
        "variants": runs,
        "winner": best_name,
        "winner_accepted_prefix": best_acc,
        "block_quant_retention": {
            "mode": quant_mode,
            "block": 128,
            "quantized_param_tensors": q_count,
            "eval_after_quant": eval_quant,
            "accepted_prefix_delta": round(
                eval_quant["mean_accepted_prefix_per_7_draft"] - best_acc, 4
            ),
            "top1_delta_pp": round(
                (
                    eval_quant["mean_top1_slots_1_to_7"]
                    - runs[best_name]["eval_final"]["mean_top1_slots_1_to_7"]
                )
                * 100,
                2,
            ),
        },
        "ckpt_path": str(best_ckpt_path),
        "ckpt_bytes": best_ckpt_path.stat().st_size,
        "ckpt_sha256": sha256_file(best_ckpt_path),
        "checkpoint_manifest": progress["checkpoints"],
        "total_elapsed_s": round(time.time() - t0, 2),
    }
    receipt_path = OUT_DIR / "dflash2_colab_receipt_r5.json"
    atomic_write_json(receipt, receipt_path)
    print(
        json.dumps(
            {
                k: v
                for k, v in receipt.items()
                if k not in ("variants", "checkpoint_manifest")
            },
            indent=2,
        )
    )
    print(
        "VARIANT_SUMMARY:",
        json.dumps(
            {
                k: {
                    "steps": v["steps"],
                    "tokens_seen": v["tokens_seen"],
                    "elapsed_s": v["train_elapsed_s"],
                    "final": v["eval_final"],
                }
                for k, v in runs.items()
            },
            indent=2,
        ),
        flush=True,
    )
    print("STAGE3_COMPLETE_OK", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
