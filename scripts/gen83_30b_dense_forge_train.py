#!/usr/bin/env python3
"""Gen-8.3 SelfForge-30B-Dense Forge training job (runs on the Forge compute worker).

Uploaded verbatim by `darkhorse forge compute` as the job's ``train.py`` and run as
``python3 train.py`` with cwd ``.darkhorse-<job id>/``. Writes every artifact under
``checkpoints/`` (the worker syncs that directory back as ``checkpoints.tar`` under
``forge/runs/<job id>/``) and a full run receipt at ``checkpoints/run_receipt.json``.

Pipeline
--------
1. Download the pinned run config + corpus from this repository's branch on GitHub
   and re-verify the corpus SHA-256 recorded in the config (dataset provenance).
2. Download the base model at the pinned HF revision
   (``meta-models/Muse-Glimmer-1.5-30B``, Apache-2.0) — an exact commit, so the
   receipt's base-model revision is exact.
3. NF4 double-quantized QLoRA on the language-model projections, chat-template
   formatting with assistant-only loss masking, one epoch over the train split.
   A row whose answer span cannot be located is dropped and named in the receipt
   rather than trained on its prompt; no trainable rows left refuses the run.
   Muse-Glimmer-1.5 has a 202k vocab and a logit head with ``final_logit_softcapping``
   and ``output_multiplier``; the full-vocab CE does not fit an L4 alongside the
   adapter states, so training uses the Gen-7-r5-proven target-only chunked CE
   after a hard parity gate against the stock HF loss (|diff| <= 1e-2) on sample
   rows, trying both multiplier/softcap orders and keeping the winner.
4. Evaluate held-back val rows (token-weighted target CE), save the adapter
   checkpoint atomically.
5. Reload the saved adapter from disk fresh (the acceptance load), run one real
   greedy generation from a val prompt, and record prompt/output/SHA-256.
6. Write ``run_receipt.json`` with losses, checkpoint digests, generation record,
   environment versions, and the zero-metered-spend dispatch facts. Exit 0 only if
   every step above succeeded; a failed step exits nonzero with no half receipt.

The job is free-tier by policy (``free_only``, budget 0 USD, paid never allowed);
this script cannot spend money: it only reads public artifacts.
"""
from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import torch
import torch.utils.checkpoint  # noqa: F401 - ensure torch.utils.checkpoint resolves

# Set before the first CUDA call: on a 22 GiB L4 the allocator's default segmented
# reservation left ~380 MiB reserved-but-unallocated at the first training step.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

REPO_OWNER = "joshuaswarren"
REPO_NAME = "SelfForge-Toolkit"
REF = "g54/gen83-30b-dense-forge-run"
CONFIG_PATH = "configs/gen83-30b-dense-run.json"
CORPUS_PATH = "data/gen83_30b_dense_corpus.jsonl"

SEED = 10830
MAX_NEW_TOKENS = 128
CE_PARITY_GATE = 1e-2
TURN_CLOSE = "<|eot|>"

START = time.time()


def log(message: str) -> None:
    print(f"[gen83-30b {time.time() - START:8.1f}s] {message}", flush=True)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 22), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch_raw(path: str) -> bytes:
    url = f"https://raw.githubusercontent.com/{REPO_OWNER}/{REPO_NAME}/{REF}/{path}"
    log(f"GET {url}")
    last_error: Exception | None = None
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=120) as response:
                if response.status != 200:
                    raise RuntimeError(f"HTTP {response.status} for {url}")
                return response.read()
        except Exception as error:  # noqa: BLE001 - retry any network hiccup
            last_error = error
            if attempt == 3:
                break
            log(f"retry {attempt + 1}/3 after {error}")
            time.sleep(10 * (attempt + 1))
    raise RuntimeError(f"download failed for {url}: {last_error}")


def guarded_main() -> int:
    try:
        return main()
    except BaseException:  # noqa: BLE001 - the worker syncs checkpoints/ before teardown
        import traceback

        err = traceback.format_exc()
        print(err, flush=True)
        try:
            (Path.cwd() / "checkpoints").mkdir(parents=True, exist_ok=True)
            (Path.cwd() / "checkpoints" / "error.txt").write_text(err + "\n")
        except OSError:
            pass
        return 70


# ---- chat-template rendering (mirrors the base repo's jinja esc macro) ----


def template_escape(value: str) -> str:
    return (str(value)
            .replace("<|", "< |")
            .replace("<image>", "< image>")
            .replace("<video>", "< video>"))


def render_direct_chat(tok, messages: list[dict]) -> tuple[str, str]:
    """Render (prompt_text, full_text) exactly like the Gen-7 r5 Muse-Glimmer SFT job."""
    prompt_base = tok.apply_chat_template(
        messages[:-1], tokenize=False, add_generation_prompt=True, reasoning_effort="low",
    )
    full_text = tok.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=False, reasoning_effort="low",
    )
    prompt_text = prompt_base + " to=user<|message|>" if prompt_base.endswith("<|start|>assistant") else prompt_base
    if full_text.startswith(prompt_text):
        return prompt_text, full_text
    marker = "<|start|>assistant to=user<|message|>"
    index = full_text.rfind(marker)
    if index != -1:
        return full_text[: index + len(marker)], full_text
    return prompt_text, full_text


def probe_ce_losses(rows: list[dict], hf_loss_of, target_only_of, ids: list[str]) -> list[dict]:
    """Score the parity probe rows one at a time.

    Rows tokenize to different lengths and are never padded here, so they cannot be
    stacked into one batch (``torch.tensor`` refuses a ragged list); each row is
    scored on its own by both the stock HF loss and the target-only CE in both
    logit orders (softcap before or after ``output_multiplier``).
    """
    scored: list[dict] = []
    for index, row in enumerate(rows):
        scored.append({
            "id": ids[index],
            "target_tokens": int(row["n_train_tokens"]),
            "hf_ce": round(float(hf_loss_of(row)), 6),
            "target_only_mult_then_cap": round(float(target_only_of(row, False)), 6),
            "target_only_cap_then_mult": round(float(target_only_of(row, True)), 6),
        })
    return scored


def parity_decision(probe_rows: list[dict]) -> tuple[bool, float, float, float]:
    """Pick the logit order whose target-only CE tracks the HF loss most closely.

    Returns ``(cap_before_mult, gate_value, mean_hf, mean_target_only)``. The gate
    value is the worst per-row gap, so one bad row cannot hide behind two good ones.
    """
    mean_hf = sum(r["hf_ce"] for r in probe_rows) / len(probe_rows)
    mean_mult_then_cap = sum(r["target_only_mult_then_cap"] for r in probe_rows) / len(probe_rows)
    mean_cap_then_mult = sum(r["target_only_cap_then_mult"] for r in probe_rows) / len(probe_rows)
    diff_mult_then_cap = max(abs(r["target_only_mult_then_cap"] - r["hf_ce"]) for r in probe_rows)
    diff_cap_then_mult = max(abs(r["target_only_cap_then_mult"] - r["hf_ce"]) for r in probe_rows)
    if diff_cap_then_mult < diff_mult_then_cap:
        return True, diff_cap_then_mult, mean_hf, mean_cap_then_mult
    return False, diff_mult_then_cap, mean_hf, mean_mult_then_cap


def main() -> int:
    run_root = Path.cwd()
    forge_dir = run_root.name
    forge_job_id = forge_dir[len(".darkhorse-"):] if forge_dir.startswith(".darkhorse-") else forge_dir
    ckpt_dir = run_root / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = ckpt_dir / "train_metrics.jsonl"

    # ---- 1. pinned run config + verified corpus --------------------------
    config_bytes = fetch_raw(CONFIG_PATH)
    config = json.loads(config_bytes)
    corpus_bytes = fetch_raw(CORPUS_PATH)
    corpus_sha = sha256_bytes(corpus_bytes)
    want_sha = str(config["dataset"]["sha256"])
    if corpus_sha != want_sha:
        log(f"corpus sha256 mismatch: got {corpus_sha} want {want_sha}")
        return 3
    rows = [json.loads(line) for line in corpus_bytes.decode().splitlines() if line.strip()]
    train_rows = [r for r in rows if r["split"] == "train"]
    val_rows = [r for r in rows if r["split"] == "val"]
    log(f"config ok; corpus sha ok; rows train={len(train_rows)} val={len(val_rows)}")

    # ---- 2. dependencies at pinned minimums ------------------------------
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "--quiet",
         "transformers>=4.57,<6", "accelerate>=1.0", "peft>=0.17", "bitsandbytes>=0.48",
         "huggingface_hub>=0.36", "safetensors>=0.6"],
        check=True, timeout=1800,
    )
    import bitsandbytes as bnb  # noqa: PLC0415 - import after pinned install
    import peft  # noqa: PLC0415
    import transformers  # noqa: PLC0415
    from huggingface_hub import snapshot_download  # noqa: PLC0415
    log(f"versions torch={torch.__version__} transformers={transformers.__version__} "
        f"peft={peft.__version__} bitsandbytes={bnb.__version__}")

    # ---- 3. base model at the pinned revision ----------------------------
    base_repo = str(config["base_model"]["repo"])
    revision = str(config["base_model"]["revision"])
    local_dir = snapshot_download(
        base_repo, revision=revision,
        allow_patterns=["config.json", "model-*.safetensors", "model.safetensors.index.json",
                        "tokenizer.json", "tokenizer_config.json", "chat_template.jinja",
                        "generation_config.json", "processor_config.json"],
    )
    base_dir_path = Path(local_dir)
    base_config = json.loads((base_dir_path / "config.json").read_text())
    base_config_sha = sha256_file(base_dir_path / "config.json")
    log(f"base snapshot at {local_dir} model_type={base_config.get('model_type')}")

    torch.manual_seed(SEED)
    try:
        from transformers import AutoModelForImageTextToText as AutoModelClass
    except ImportError:  # older transformers fallback
        from transformers import AutoModelForCausalLM as AutoModelClass  # type: ignore[no-redef]
    from transformers import AutoTokenizer, BitsAndBytesConfig

    tokenizer = AutoTokenizer.from_pretrained(local_dir)
    if getattr(tokenizer, "chat_template", None) is None:
        template_file = base_dir_path / "chat_template.jinja"
        tokenizer.chat_template = template_file.read_text()
        log("chat template loaded from snapshot chat_template.jinja")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    # stop ids for the acceptance generation: generation_config eos + eot/eom
    stop_ids: list[int] = []
    generation_config_path = base_dir_path / "generation_config.json"
    if generation_config_path.is_file():
        gen_cfg = json.loads(generation_config_path.read_text())
        raw_eos = gen_cfg.get("eos_token_id")
        for value in (raw_eos if isinstance(raw_eos, list) else [raw_eos]):
            if value is not None and int(value) not in stop_ids:
                stop_ids.append(int(value))
    for name in ("eos_token", "<|eot|>", "<|eom|>"):
        token_id = tokenizer.convert_tokens_to_ids(name)
        if token_id is not None and token_id >= 0 and token_id not in stop_ids:
            stop_ids.append(token_id)
    log(f"stop_ids={stop_ids} pad_id={tokenizer.pad_token_id}")

    dtype = torch.bfloat16
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=dtype,
    )
    model = AutoModelClass.from_pretrained(
        local_dir, torch_dtype=dtype, quantization_config=bnb_config,
        device_map={"": 0}, low_cpu_mem_usage=True,
    )
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    log(f"loaded base on {gpu_name}")

    # ---- 4. tokenize with assistant-only masking -------------------------
    # The chat template renders `<|start|>assistant to=user<|message|>` before the
    # final answer and `<|eot|>` after it, and escapes caller text (``<|`` becomes
    # ``< |``), so the trainable tail is template_escape(answer) + "<|eot|>" at the
    # very end of the full render. The boundary is (length - len(tail)) whenever
    # that tail matches byte-for-byte; otherwise fall back to a last-occurrence
    # subsequence search, else train on all tokens and record the degraded mode.
    seq_len = int(config["training"]["seq_len"])
    masking_modes: set[str] = set()
    prefix_counter = [0]

    def tail_boundary(full_ids: list[int], answer: str) -> tuple[int, str]:
        tail_ids = tokenizer(template_escape(answer) + TURN_CLOSE, add_special_tokens=False).input_ids
        boundary = len(full_ids) - len(tail_ids)
        if boundary >= 1 and full_ids[boundary:] == tail_ids:
            return boundary, "assistant_tail"
        for start in range(len(full_ids) - len(tail_ids), 0, -1):
            if full_ids[start:start + len(tail_ids)] == tail_ids:
                return start, "assistant_span_search"
        return 0, "full_text"

    def encode(row: dict) -> dict:
        messages = row["messages"]
        prompt_text, full_text = render_direct_chat(tokenizer, messages)
        add_special = not (tokenizer.bos_token and full_text.startswith(tokenizer.bos_token))
        full_ids = tokenizer(full_text, add_special_tokens=add_special).input_ids
        prompt_ids = tokenizer(prompt_text, add_special_tokens=add_special).input_ids
        if full_ids[: len(prompt_ids)] == prompt_ids:
            prefix_counter[0] += 1
        if len(full_ids) > seq_len:  # keep the tail (the assistant answer), drop old context
            overflow = len(full_ids) - seq_len
            full_ids = full_ids[overflow:]
        boundary, mode = tail_boundary(full_ids, messages[-1]["content"])
        masking_modes.add(mode)
        labels = list(full_ids)
        for index in range(min(boundary, len(labels))):
            labels[index] = -100
        return {"id": row["id"], "input_ids": full_ids, "labels": labels, "mask_mode": mode,
                "n_train_tokens": sum(1 for label in labels if label != -100),
                "prompt_text": prompt_text}

    # A row whose answer span could not be located would train on the prompt
    # tokens too. Rather than silently do that, such rows are dropped and named
    # in the receipt; if nothing trainable is left, the run refuses (exit 4).
    train_enc_all = [encode(r) for r in train_rows]
    val_enc_all = [encode(r) for r in val_rows]
    full_text_rows = [e["id"] for e in train_enc_all + val_enc_all if e["mask_mode"] == "full_text"]
    train_enc = [e for e in train_enc_all if e["mask_mode"] != "full_text"]
    val_enc = [e for e in val_enc_all if e["mask_mode"] != "full_text"]
    if not train_enc or not val_enc:
        log(f"refused: {len(full_text_rows)} of {len(rows)} rows fell back to full-text masking; "
            "nothing trainable is left")
        return 4
    dropped = [e["id"] for e in train_enc if e["n_train_tokens"] == 0]
    target_tokens = sum(e["n_train_tokens"] for e in train_enc)
    log(f"encoded train={len(train_enc)}/{len(train_enc_all)} val={len(val_enc)}/{len(val_enc_all)} "
        f"masking={sorted(masking_modes)} full_text_rows_dropped={len(full_text_rows)} "
        f"prefix_match={prefix_counter[0]}/{len(rows)} zero-target-rows={len(dropped)} "
        f"train-target-tokens={target_tokens}")

    # ---- 5. LoRA attach ---------------------------------------------------
    from peft import LoraConfig, PeftModel, get_peft_model

    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    lora = LoraConfig(
        r=int(config["training"]["lora_r"]),
        lora_alpha=int(config["training"]["lora_alpha"]),
        lora_dropout=float(config["training"]["lora_dropout"]),
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=str(config["training"]["target_modules"]),
    )
    pmodel = get_peft_model(model, lora)
    pmodel.print_trainable_parameters()
    trainable = [p for p in pmodel.parameters() if p.requires_grad]

    def find_lm_backbone_and_head(wrapped):
        lm_head = None
        backbone = None
        if hasattr(wrapped, "get_output_embeddings"):
            try:
                lm_head = wrapped.get_output_embeddings()
            except Exception:  # noqa: BLE001 - fall through to the named-module search
                lm_head = None
        for name, mod in wrapped.named_modules():
            if backbone is None and name.endswith("model.language_model"):
                backbone = mod
            if lm_head is None and (name.endswith(".lm_head") or name == "lm_head"):
                lm_head = mod
        if backbone is None:
            for name, mod in wrapped.named_modules():
                if name.endswith("language_model"):
                    backbone = mod
                    break
        return backbone, lm_head

    backbone, lm_head = find_lm_backbone_and_head(pmodel)
    if backbone is None or lm_head is None:
        log("refused: cannot locate language_model backbone / lm_head for target-only CE")
        return 5
    # The loss closures below reach the model only through this dict: they live
    # until main() returns, and a directly captured module would survive the
    # release before the acceptance reload, keeping ~16 GiB on the GPU next to
    # the fresh base. ``live.clear()`` is that release.
    live = {"model": pmodel, "backbone": backbone, "lm_head": lm_head}
    del backbone, lm_head

    import torch.nn.functional as F  # noqa: PLC0415

    text_config = base_config.get("text_config") or {}
    softcap = text_config.get("final_logit_softcapping")
    softcap = float(softcap) if softcap is not None else None
    output_multiplier = text_config.get("output_multiplier")
    output_multiplier = float(output_multiplier) if output_multiplier is not None else None
    chunk_sz = int(config["training"].get("ce_chunk", 128))

    def chunk_ce(hidden_chunk, target_chunk, cap_before_mult: bool) -> torch.Tensor:
        logits = live["lm_head"](hidden_chunk).float()
        if cap_before_mult:
            if softcap is not None and softcap > 0:
                logits = torch.tanh(logits / softcap) * softcap
            if output_multiplier is not None and output_multiplier != 1.0:
                logits = logits * output_multiplier
        else:
            if output_multiplier is not None and output_multiplier != 1.0:
                logits = logits * output_multiplier
            if softcap is not None and softcap > 0:
                logits = torch.tanh(logits / softcap) * softcap
        return F.cross_entropy(logits, target_chunk, reduction="sum")

    def target_only_loss(input_ids, attention_mask, labels, cap_before_mult: bool) -> torch.Tensor:
        out = live["backbone"](input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
        hidden = out.last_hidden_state[:, :-1, :]
        shift_labels = labels[:, 1:]
        valid = shift_labels != -100
        if not valid.any():
            return hidden.sum() * 0.0
        h_sel = hidden[valid]
        t_sel = shift_labels[valid]
        n_tok = h_sel.shape[0]

        def sum_nll() -> torch.Tensor:
            if n_tok <= chunk_sz:
                return chunk_ce(h_sel, t_sel, cap_before_mult)
            total = h_sel.sum() * 0.0
            use_ckpt = torch.is_grad_enabled() and h_sel.requires_grad
            for start in range(0, n_tok, chunk_sz):
                hc = h_sel[start:start + chunk_sz]
                tc = t_sel[start:start + chunk_sz]
                if use_ckpt:
                    total = total + torch.utils.checkpoint.checkpoint(
                        chunk_ce, hc, tc, cap_before_mult, use_reentrant=False)
                else:
                    total = total + chunk_ce(hc, tc, cap_before_mult)
            return total

        return sum_nll() / n_tok

    def batch_loss(batch: list[dict]) -> torch.Tensor:
        input_ids = torch.tensor([b["input_ids"] for b in batch], device="cuda")
        labels = torch.tensor([b["labels"] for b in batch], device="cuda")
        attention = torch.ones_like(input_ids)
        return target_only_loss(input_ids, attention, labels, cap_before_mult)

    # ---- 6. hard CE parity gate: target-only CE vs the stock HF loss ------
    # Both losses are per-row means over the same target tokens, so the gate
    # compares them row by row (one forward per row; see probe_ce_losses).
    probe = train_enc[:3]

    def row_tensors(row: dict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        input_ids = torch.tensor([row["input_ids"]], device="cuda")
        return input_ids, torch.ones_like(input_ids), torch.tensor([row["labels"]], device="cuda")

    def hf_loss_of(row: dict) -> torch.Tensor:
        input_ids, attention, labels = row_tensors(row)
        return live["model"](input_ids=input_ids, attention_mask=attention, labels=labels).loss.detach().float()

    def target_only_of(row: dict, cap_first: bool) -> torch.Tensor:
        input_ids, attention, labels = row_tensors(row)
        return target_only_loss(input_ids, attention, labels, cap_first).detach().float()

    with torch.no_grad():
        probe_rows = probe_ce_losses(probe, hf_loss_of, target_only_of, [e["id"] for e in probe])
    cap_before_mult, parity_diff, hf_loss, to_loss = parity_decision(probe_rows)
    log(f"CE parity: target_only={to_loss:.6f} hf={hf_loss:.6f} worst_row_abs_diff={parity_diff:.6f} "
        f"cap_before_mult={cap_before_mult} softcap={softcap} output_multiplier={output_multiplier}")
    if parity_diff > CE_PARITY_GATE:
        log(f"refused: target-only CE parity {parity_diff:.6f} exceeds gate {CE_PARITY_GATE}")
        return 6
    parity_record = {
        "hf_ce_val": round(hf_loss, 6),
        "target_only_ce_val": round(to_loss, 6),
        "target_only_ce_parity_diff": round(parity_diff, 6),
        "cap_before_mult": cap_before_mult,
        "final_logit_softcapping": softcap,
        "output_multiplier": output_multiplier,
        "chunk_sz": chunk_sz,
        "gate": CE_PARITY_GATE,
        "probe_rows": [r["id"] for r in probe_rows],
        "probe_detail": probe_rows,
    }

    @torch.no_grad()
    def eval_val() -> tuple[float, int]:
        """Token-weighted target CE over the val rows (one row per forward)."""
        total_loss = 0.0
        total_tokens = 0
        for enc in val_enc:
            input_ids = torch.tensor([enc["input_ids"]], device="cuda")
            labels = torch.tensor([enc["labels"]], device="cuda")
            attention = torch.ones_like(input_ids)
            n_tok = int((labels != -100).sum())
            if n_tok == 0:
                continue
            loss = target_only_loss(input_ids, attention, labels, cap_before_mult)
            total_loss += float(loss.detach()) * n_tok
            total_tokens += n_tok
        return (total_loss / total_tokens if total_tokens else 0.0), total_tokens

    # ---- 6b. pre-training val baseline (the "before" of the before/after) --
    pmodel.eval()
    eval_before_loss, eval_before_tokens = eval_val()
    log(f"eval_before_loss={eval_before_loss:.4f} over {eval_before_tokens} target tokens")

    # ---- 7. train ---------------------------------------------------------
    optim = bnb.optim.PagedAdamW8bit(trainable, lr=float(config["training"]["lr"]),
                                     betas=(0.9, 0.95), weight_decay=0.01)
    accum = int(config["training"]["grad_accum"])
    epochs = int(config["training"]["epochs"])
    total_micro = epochs * len(train_enc)
    total_steps = max(1, math.ceil(total_micro / accum))
    warmup = max(4, int(0.08 * total_steps))
    lr_peak = float(config["training"]["lr"])

    def lr_at(step: int) -> float:
        if step < warmup:
            return lr_peak * (step + 1) / warmup
        progress = (step - warmup) / max(1, total_steps - warmup)
        return lr_peak * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress))))

    pmodel.train()
    torch.cuda.reset_peak_memory_stats()
    optimizer_steps = 0
    micro_index = 0
    accum_loss = 0.0
    curve: list[dict] = []
    order_rng = torch.Generator().manual_seed(SEED)
    order = torch.randperm(len(train_enc), generator=order_rng).tolist()
    t_train = time.time()
    log(f"training: micro={total_micro} steps={total_steps} warmup={warmup} "
        f"cap_before_mult={cap_before_mult} ce_chunk={chunk_sz}")
    # The last optimizer step holds the remainder when the micro-batch count is not
    # a multiple of the accumulation size; its gradient and logged loss are means
    # over that remainder, not over a full window (689 rows / 8 leaves one row).
    last_step_micro = total_micro % accum or accum
    step_micro = 0
    for _epoch in range(epochs):
        for start in range(len(order)):
            loss = batch_loss([train_enc[order[start]]])
            loss_value = float(loss.detach())
            if not math.isfinite(loss_value):
                raise RuntimeError(f"non-finite loss at micro {micro_index + 1}")
            scale = last_step_micro if total_micro - micro_index <= last_step_micro else accum
            (loss / scale).backward()
            del loss
            accum_loss += loss_value
            micro_index += 1
            step_micro += 1
            if micro_index % accum == 0 or micro_index == total_micro:
                lr_used = lr_at(optimizer_steps)
                for group in optim.param_groups:
                    group["lr"] = lr_used
                grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0).detach().float())
                optim.step()
                optim.zero_grad(set_to_none=True)
                optimizer_steps += 1
                entry = {"step": optimizer_steps, "micro": micro_index, "micro_in_step": step_micro,
                         "train_loss": round(accum_loss / step_micro, 6),
                         "grad_norm": round(grad_norm, 4),
                         "lr": round(lr_used, 9)}
                curve.append(entry)
                with metrics_path.open("a") as handle:
                    handle.write(json.dumps(entry, sort_keys=True) + "\n")
                if optimizer_steps % 10 == 0:
                    log(f"step {optimizer_steps}/{total_steps} loss={entry['train_loss']:.4f} "
                        f"peak_vram={torch.cuda.max_memory_allocated() / (1024 ** 3):.2f}GiB")
                accum_loss = 0.0
                step_micro = 0
    train_seconds = time.time() - t_train
    tail = curve[-10:] or curve
    final_train_loss = sum(e["train_loss"] for e in tail) / max(1, len(tail))
    peak_vram_gib = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2)
    log(f"train done in {train_seconds:.0f}s final_train_loss={final_train_loss:.4f} "
        f"peak_vram={peak_vram_gib}GiB")

    # ---- 8. post-training eval on the same val rows ------------------------
    pmodel.eval()
    eval_loss, eval_tokens = eval_val()
    log(f"eval_after_loss={eval_loss:.4f} over {eval_tokens} target tokens "
        f"(before={eval_before_loss:.4f})")

    # ---- 9. save checkpoint atomically -----------------------------------
    adapter_dir = ckpt_dir / "adapter"
    pmodel.save_pretrained(adapter_dir, safe_serialization=True)
    tokenizer.save_pretrained(adapter_dir)
    (adapter_dir / "gen83_run_config.json").write_bytes(config_bytes)
    files_sha = {}
    for path in sorted(adapter_dir.rglob("*")):
        if path.is_file() and path.stat().st_size > 0:
            files_sha[str(path.relative_to(ckpt_dir))] = sha256_file(path)
    (ckpt_dir / "files_sha256.json").write_text(json.dumps(files_sha, indent=2, sort_keys=True) + "\n")
    adapter_sha = files_sha.get("adapter/adapter_model.safetensors", "")
    log(f"checkpoint saved; adapter_model.safetensors sha256={adapter_sha}")

    # ---- 10. acceptance: reload fresh and run one real generation --------
    # Drop every reference into the trained model before loading a fresh base.
    # The loss closures reach it only through ``live`` (see above), so clearing
    # the dict plus ``del pmodel`` releases the whole text stack; without that
    # the fresh base would not fit an L4 next to the trained copy.
    live.clear()
    # ``model`` is the pre-PEFT handle on the same base object; it goes too.
    del pmodel, model, optim, trainable
    gc.collect()
    torch.cuda.empty_cache()
    log(f"freed trained model; GPU allocated={torch.cuda.memory_allocated() / (1024 ** 3):.2f}GiB")
    base_fresh = AutoModelClass.from_pretrained(
        local_dir, torch_dtype=dtype, quantization_config=bnb_config,
        device_map={"": 0}, low_cpu_mem_usage=True,
    )
    reloaded = PeftModel.from_pretrained(base_fresh, adapter_dir)
    reloaded.eval()
    gen_enc = val_enc[0]
    gen_row = next(r for r in val_rows if r["id"] == gen_enc["id"])
    gen_prompt_text = gen_enc["prompt_text"]
    prompt_ids = tokenizer(gen_prompt_text, add_special_tokens=False,
                           return_tensors="pt").input_ids.to("cuda")
    t_gen = time.time()
    with torch.no_grad():
        output_ids = reloaded.generate(
            input_ids=prompt_ids, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
            pad_token_id=tokenizer.pad_token_id, eos_token_id=stop_ids, use_cache=True,
        )
    gen_seconds = time.time() - t_gen
    new_ids = output_ids[0][prompt_ids.shape[1]:].tolist()
    output_text = tokenizer.decode(new_ids, skip_special_tokens=True)
    stopped = bool(any(token in new_ids for token in stop_ids))
    generation_record = {
        "val_row_id": gen_row["id"],
        "prompt": gen_row["messages"][0]["content"],
        "prompt_rendered_sha256": sha256_bytes(gen_prompt_text.encode()),
        "output_text": output_text,
        "output_sha256": sha256_bytes(output_text.encode()),
        "new_token_count": len(new_ids),
        "max_new_tokens": MAX_NEW_TOKENS,
        "greedy": True,
        "stopped_on_stop_id": stopped,
        "stop_ids": stop_ids,
        "seconds": round(gen_seconds, 2),
    }
    log(f"generation ok ({len(new_ids)} tokens in {gen_seconds:.1f}s, stopped={stopped}): "
        f"{output_text[:120]!r}")
    del reloaded, base_fresh
    gc.collect()
    torch.cuda.empty_cache()

    # ---- 11. receipt -------------------------------------------------------
    receipt = {
        "schema": "selfforge-gen83-30b-dense-forge-run/1",
        "family": str(config["family"]),
        "generation": str(config["generation"]),
        "forge_job_id": forge_job_id,
        "dispatch": {
            "queue_provider": str(config["forge_dispatch"]["queue_provider"]),
            "gpu": str(config["forge_dispatch"]["gpu"]),
            "tier_policy": str(config["forge_dispatch"]["tier_policy"]),
            "allow_paid": bool(config["forge_dispatch"]["allow_paid"]),
            "budget_usd": str(config["forge_dispatch"]["budget_usd"]),
            "budget_units": str(config["forge_dispatch"].get("budget_units", "")),
            # The queue row is the authority on spend (tools/gen83_30b_forge_receipt_merge.py
            # judges it); these two fields only restate the dispatch policy the job saw.
            "spend_usd": 0 if not config["forge_dispatch"]["allow_paid"] else None,
            "metered_spend": "none - included-credit Colab units under free_only policy; "
                             "final unit delta recorded in the Forge queue row",
        },
        "repo_ref": REF,
        "config": {"path": CONFIG_PATH, "sha256": sha256_bytes(config_bytes)},
        "dataset": {
            "path": CORPUS_PATH, "sha256": corpus_sha,
            "train_rows": len(train_rows), "val_rows": len(val_rows),
            "trained_rows": len(train_enc), "eval_rows": len(val_enc),
            "masking_modes": sorted(masking_modes),
            "full_text_rows_dropped": full_text_rows,
            "prefix_match_count": prefix_counter[0],
            "train_target_tokens": target_tokens,
            "zero_target_rows": dropped,
        },
        "base_model": {
            "repo": base_repo, "revision": revision,
            "model_type": base_config.get("model_type"),
            "architectures": base_config.get("architectures"),
            "config_sha256": base_config_sha,
        },
        "training": {
            "seq_len": seq_len, "epochs": epochs,
            "lr": lr_peak, "lora_r": int(config["training"]["lora_r"]),
            "lora_alpha": int(config["training"]["lora_alpha"]),
            "lora_dropout": float(config["training"]["lora_dropout"]),
            "batch": int(config["training"]["batch"]), "grad_accum": accum,
            "optim": "paged_adamw_8bit",
            "ce": parity_record,
            "seed": SEED,
            "optimizer_steps": optimizer_steps, "micro_steps": micro_index,
            "final_train_loss": round(final_train_loss, 6),
            "eval_loss": round(eval_loss, 6),
            "eval_target_tokens": eval_tokens,
            "eval_before_loss": round(eval_before_loss, 6),
            "eval_before_target_tokens": eval_before_tokens,
            "train_seconds": round(train_seconds, 1),
            "peak_vram_gib": peak_vram_gib,
            "loss_curve_last": curve[-5:],
        },
        "checkpoint": {
            "adapter_dir": "adapter",
            "adapter_model_safetensors_sha256": adapter_sha,
            "files_sha256": files_sha,
        },
        "generation_check": generation_record,
        "environment": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "peft": peft.__version__,
            "bitsandbytes": bnb.__version__,
            "gpu": gpu_name,
            "cuda_available": bool(torch.cuda.is_available()),
        },
        "elapsed_seconds": round(time.time() - START, 1),
    }
    receipt_path = ckpt_dir / "run_receipt.json"
    tmp = receipt_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, receipt_path)
    log(f"receipt written: {receipt_path}")
    print("GEN83_RUN_OK", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(guarded_main())
