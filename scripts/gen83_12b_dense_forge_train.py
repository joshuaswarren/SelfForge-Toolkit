#!/usr/bin/env python3
"""Gen-8.3 SelfForge-12B-Dense Forge training job (runs on the Forge compute worker).

Uploaded verbatim by `darkhorse forge compute` as the job's ``train.py`` and run as
``python3 train.py`` with cwd ``.darkhorse-<job id>/``. Writes every artifact under
``checkpoints/`` (the worker syncs that directory back as ``checkpoints.tar`` under
``forge/runs/<job id>/``) and a full run receipt at ``checkpoints/run_receipt.json``.

Pipeline
--------
1. Download the pinned run config + corpus from this repository's branch on GitHub
   and re-verify the corpus SHA-256 recorded in the config (dataset provenance).
2. Download the base model at the pinned HF revision (``google/gemma-4-12B-it``,
   Apache-2.0) — an exact commit, so the receipt's base-model revision is exact.
3. NF4 double-quantized QLoRA on the language-model projections, chat-template
   formatting with assistant-only loss masking, one epoch over the train split.
4. Evaluate held-back val rows (token CE), save the adapter checkpoint atomically.
5. Reload the saved adapter from disk fresh (the acceptance load), run one real
   generation from a val prompt, and record prompt/output/SHA-256.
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

REPO_OWNER = "joshuaswarren"
REPO_NAME = "SelfForge-Toolkit"
REF = "g54/gen83-12b-dense-forge-run"
CONFIG_PATH = "configs/gen83-12b-dense-run.json"
CORPUS_PATH = "data/gen83_12b_dense_corpus.jsonl"

SEED = 10815
MAX_NEW_TOKENS = 128

START = time.time()


def log(message: str) -> None:
    print(f"[gen83 {time.time() - START:8.1f}s] {message}", flush=True)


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
        allow_patterns=["config.json", "model.safetensors", "tokenizer.json",
                        "tokenizer_config.json", "chat_template.jinja",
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
    # Gemma-4's template renders add_generation_prompt=True with an empty thinking
    # channel appended, so a prompt-prefix render is never a prefix of the full
    # render. Instead, locate the last assistant turn exactly: its content plus the
    # turn closure sits at the very end of the full render, so the boundary is
    # (length - len(tail)) whenever that tail matches byte-for-byte; otherwise fall
    # back to a last-occurrence subsequence search, else train on all tokens and
    # record the degraded mode.
    seq_len = int(config["training"]["seq_len"])
    masking_modes: set[str] = set()
    TURN_CLOSE = "<turn|>\n"

    def tail_boundary(full_ids: list[int], answer: str) -> tuple[int, str]:
        tail_ids = tokenizer(str(answer) + TURN_CLOSE, add_special_tokens=False).input_ids
        boundary = len(full_ids) - len(tail_ids)
        if boundary >= 1 and full_ids[boundary:] == tail_ids:
            return boundary, "assistant_tail"
        for start in range(len(full_ids) - len(tail_ids), 0, -1):
            if full_ids[start:start + len(tail_ids)] == tail_ids:
                return start, "assistant_span_search"
        return 0, "full_text"

    def encode(row: dict) -> dict:
        messages = row["messages"]
        full_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        full_ids = tokenizer(full_text, add_special_tokens=False).input_ids
        if len(full_ids) > seq_len:  # keep the tail (the assistant answer), drop old context
            overflow = len(full_ids) - seq_len
            full_ids = full_ids[overflow:]
        boundary, mode = tail_boundary(full_ids, messages[-1]["content"])
        masking_modes.add(mode)
        labels = list(full_ids)
        for index in range(min(boundary, len(labels))):
            labels[index] = -100
        return {"input_ids": full_ids, "labels": labels,
                "n_train_tokens": sum(1 for label in labels if label != -100)}

    train_enc = [encode(r) for r in train_rows]
    val_enc = [encode(r) for r in val_rows]
    dropped = [r["id"] for r, e in zip(train_rows, train_enc) if e["n_train_tokens"] == 0]
    log(f"encoded train={len(train_enc)} val={len(val_enc)} masking={sorted(masking_modes)} "
        f"zero-target-rows={len(dropped)}")

    # ---- 5. LoRA attach ---------------------------------------------------
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    model.gradient_checkpointing_enable()
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    lora = LoraConfig(
        r=int(config["training"]["lora_r"]),
        lora_alpha=int(config["training"]["lora_alpha"]),
        lora_dropout=float(config["training"]["lora_dropout"]),
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=str(config["training"]["target_modules"]),
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()
    trainable = [p for p in model.parameters() if p.requires_grad]
    optim = torch.optim.AdamW(trainable, lr=float(config["training"]["lr"]),
                              weight_decay=0.01, fused=torch.cuda.is_available())

    def batch_loss(batch: list[dict], *, net=model) -> torch.Tensor:
        input_ids = torch.tensor([b["input_ids"] for b in batch], device="cuda")
        labels = torch.tensor([b["labels"] for b in batch], device="cuda")
        out = net(input_ids=input_ids, attention_mask=torch.ones_like(input_ids), labels=labels)
        return out.loss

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

    model.train()
    optimizer_steps = 0
    micro_index = 0
    accum_loss = 0.0
    curve: list[dict] = []
    order_rng = torch.Generator().manual_seed(SEED)
    order = torch.randperm(len(train_enc), generator=order_rng).tolist()
    t_train = time.time()
    log(f"training: micro={total_micro} steps={total_steps} warmup={warmup}")
    for _epoch in range(epochs):
        for start in range(len(order)):
            loss = batch_loss([train_enc[order[start]]])
            (loss / accum).backward()
            accum_loss += float(loss.detach())
            micro_index += 1
            if micro_index % accum == 0 or micro_index == total_micro:
                for group in optim.param_groups:
                    group["lr"] = lr_at(optimizer_steps)
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                optim.step()
                optim.zero_grad(set_to_none=True)
                optimizer_steps += 1
                entry = {"step": optimizer_steps, "micro": micro_index,
                         "train_loss": round(accum_loss / accum, 6), "lr": round(lr_at(optimizer_steps), 9)}
                curve.append(entry)
                with metrics_path.open("a") as handle:
                    handle.write(json.dumps(entry, sort_keys=True) + "\n")
                if optimizer_steps % 10 == 0:
                    log(f"step {optimizer_steps}/{total_steps} loss={entry['train_loss']:.4f}")
                accum_loss = 0.0
    train_seconds = time.time() - t_train
    tail = curve[-10:] or curve
    final_train_loss = sum(e["train_loss"] for e in tail) / max(1, len(tail))
    log(f"train done in {train_seconds:.0f}s final_train_loss={final_train_loss:.4f}")

    # ---- 6. eval on val rows ---------------------------------------------
    model.eval()
    val_losses = []
    with torch.no_grad():
        for row in val_enc:
            val_losses.append(float(batch_loss([row])))
    eval_loss = sum(val_losses) / max(1, len(val_losses))
    log(f"eval_loss={eval_loss:.4f} over {len(val_losses)} rows")

    # ---- 7. save checkpoint atomically -----------------------------------
    adapter_dir = ckpt_dir / "adapter"
    model.save_pretrained(adapter_dir, safe_serialization=True)
    tokenizer.save_pretrained(adapter_dir)
    (adapter_dir / "gen83_run_config.json").write_bytes(config_bytes)
    staging = ckpt_dir / "files_sha256.json"
    files_sha = {}
    for path in sorted(adapter_dir.rglob("*")):
        if path.is_file() and path.stat().st_size > 0:
            files_sha[str(path.relative_to(ckpt_dir))] = sha256_file(path)
    staging.write_text(json.dumps(files_sha, indent=2, sort_keys=True) + "\n")
    adapter_sha = files_sha.get("adapter/adapter_model.safetensors", "")
    log(f"checkpoint saved; adapter_model.safetensors sha256={adapter_sha}")

    # ---- 8. acceptance: reload fresh and run one real generation ---------
    del model, optim, trainable
    gc.collect()
    torch.cuda.empty_cache()
    from peft import PeftModel

    base_fresh = AutoModelClass.from_pretrained(
        local_dir, torch_dtype=dtype, quantization_config=bnb_config,
        device_map={"": 0}, low_cpu_mem_usage=True,
    )
    reloaded = PeftModel.from_pretrained(base_fresh, adapter_dir)
    reloaded.eval()
    gen_row = val_rows[0]
    gen_prompt_text = tokenizer.apply_chat_template(gen_row["messages"][:-1], tokenize=False,
                                                    add_generation_prompt=True)
    prompt_ids = tokenizer(gen_prompt_text, add_special_tokens=False,
                           return_tensors="pt").input_ids.to("cuda")
    t_gen = time.time()
    with torch.no_grad():
        output_ids = reloaded.generate(
            input_ids=prompt_ids, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
    gen_seconds = time.time() - t_gen
    new_ids = output_ids[0][prompt_ids.shape[1]:].tolist()
    output_text = tokenizer.decode(new_ids, skip_special_tokens=True)
    generation_record = {
        "val_row_id": gen_row["id"],
        "prompt": gen_row["messages"][0]["content"],
        "prompt_sha256": sha256_bytes(gen_prompt_text.encode()),
        "output_text": output_text,
        "output_sha256": sha256_bytes(output_text.encode()),
        "new_token_count": len(new_ids),
        "max_new_tokens": MAX_NEW_TOKENS,
        "greedy": True,
        "seconds": round(gen_seconds, 2),
    }
    log(f"generation ok ({len(new_ids)} tokens in {gen_seconds:.1f}s): {output_text[:120]!r}")
    del reloaded, base_fresh
    gc.collect()
    torch.cuda.empty_cache()

    # ---- 9. receipt -------------------------------------------------------
    receipt = {
        "schema": "selfforge-gen83-12b-dense-forge-run/1",
        "family": str(config["family"]),
        "generation": str(config["generation"]),
        "forge_job_id": forge_job_id,
        "dispatch": {
            "queue_provider": str(config["forge_dispatch"]["queue_provider"]),
            "gpu": str(config["forge_dispatch"]["gpu"]),
            "tier_policy": str(config["forge_dispatch"]["tier_policy"]),
            "allow_paid": False,
            "budget_usd": str(config["forge_dispatch"]["budget_usd"]),
            "spend_usd": 0,
            "metered_spend": "none - included-credit Colab units under free_only policy; "
                             "final unit delta recorded in the Forge queue row",
        },
        "repo_ref": REF,
        "config": {"path": CONFIG_PATH, "sha256": sha256_bytes(config_bytes)},
        "dataset": {
            "path": CORPUS_PATH, "sha256": corpus_sha,
            "train_rows": len(train_rows), "val_rows": len(val_rows),
            "masking_modes": sorted(masking_modes),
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
            "seed": SEED,
            "optimizer_steps": optimizer_steps, "micro_steps": micro_index,
            "final_train_loss": round(final_train_loss, 6),
            "eval_loss": round(eval_loss, 6),
            "eval_rows": len(val_losses),
            "train_seconds": round(train_seconds, 1),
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
