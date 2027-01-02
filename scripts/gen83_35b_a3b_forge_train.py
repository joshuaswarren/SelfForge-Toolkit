#!/usr/bin/env python3
"""Gen-8.3 SelfForge-35B-A3B Forge training job (runs on the Forge compute worker).

Uploaded verbatim by `darkhorse forge compute` as the job's ``train.py`` and run as
``python3 train.py`` with cwd ``.darkhorse-<job id>/``. Writes every artifact under
``checkpoints/`` (the worker syncs that directory back as ``checkpoints.tar`` under
``forge/runs/<job id>/``) and a full run receipt at ``checkpoints/run_receipt.json``.

The base is ``Qwen/Qwen4-35B-A3B`` at the exact revision pinned in the run config:
a hybrid 40-layer MoE (``full_attention``/``linear_attention`` layers, 256 routed
experts, k = 8) with a vision tower, an MTP head and a hashed n-gram PLE table.

Pipeline
--------
1. Download the pinned run config + corpus from this repository's branch on GitHub
   and re-verify the corpus SHA-256 recorded in the config (dataset provenance).
2. Preflight the worker against the placement the checkpoint needs (CUDA, GPU
   memory, host RAM for the n-gram table, disk for the snapshot); a refusal here
   costs no training time.
3. Download the base snapshot at the pinned revision (ungated, Apache-2.0) and the
   stock ``tokenizer-compat/`` tokenizer. The root tokenizer carries a
   ``trust_remote_code`` auto_map and is never used: no remote code runs.
4. NF4 double-quantized QLoRA on the q/v/o projections of the full-attention
   layers only (key projections, routers, experts, linear-attention layers, the vision tower, the
   MTP head and the n-gram table stay frozen), assistant-only loss masking, one
   epoch over the train split. The Qwen4 template renders an empty ``<think></think>``
   scaffold before every answer-only turn; it is masked, never supervised.
5. Evaluate held-back val rows (token CE), write ``checkpoints/metrics.json``, and
   save the adapter checkpoint atomically; record everything measured so far in
   ``checkpoints/stage1.json``.
6. Re-execute this file (``execv``, same pid) as a fresh process that reloads the base
   and the saved adapter from disk (the acceptance load) and runs one real generation
   from a val prompt. The training process owns a 38 GiB CPU-resident table that a
   second copy in the same process cannot fit on a 70 GiB rental (exit 137 once).
7. Write ``run_receipt.json`` with losses, checkpoint digests, the generation
   record, measured peak memory and environment versions. Exit 0 only if every step
   above succeeded; a failed step exits nonzero with no half receipt.

The job is free-tier by policy (``free_only``, budget 0 USD, paid never allowed);
this script cannot spend money: it only reads public artifacts.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from collections.abc import Callable, Iterable
from pathlib import Path

REPO_OWNER = "joshuaswarren"
REPO_NAME = "SelfForge-Toolkit"
REF = "g54/gen83-35b-a3b-forge-run"
CONFIG_PATH = "configs/gen83-35b-a3b-run.json"

SEED = 10815
MAX_NEW_TOKENS = 128
# transformers must ship Qwen4MoeForConditionalGeneration (model_type qwen4_moe). torch is
# pinned too: a fresh rental VM's system Python has none (scripts/cloudrift_vm_run.sh).
PINNED = ["torch>=2.6", "transformers>=5.27,<6", "accelerate>=1.0", "peft>=0.17", "bitsandbytes>=0.48",
          "huggingface_hub>=0.36", "safetensors>=0.6"]
SNAPSHOT_PATTERNS = ["config.json", "generation_config.json", "model.safetensors.index.json",
                     "*.safetensors", "tokenizer-compat/*"]

START = time.time()

# Only direct children of text-stack attention modules (selfforge/lora_scope.py),
# with k_proj excluded for Gen-8.3 (Goal G44). This deliberately cannot select
# a vision tower, MTP layer, MoE expert, router, indexer, PLE table, k_proj, or
# linear-attention projection.
TEXT_PROJECTION = re.compile(
    r"(?:(?:model\.)?(?:language_model|text_model)\.(?:model\.)?|model\.|transformer\.)?"
    r"layers\.(\d+)\.(?:self_attn|attention|attn)\."
    r"(?:q_proj|v_proj|o_proj|qkv_proj|qkv|query_key_value|out_proj|dense|Wqkv)"
)
FULL_ATTENTION = frozenset({"full_attention", "indexed_attention"})
THINK_OPEN, THINK_CLOSE, IM_END = "<think>", "</think>", "<|im_end|>"


def log(message: str) -> None:
    print(f"[gen83-35b {time.time() - START:8.1f}s] {message}", flush=True)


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


# ---- placement: LoRA targets ---------------------------------------------------------------

def full_attention_layers(kinds: Iterable[str] | None, depth: int | None) -> set[int]:
    """Layers whose checkpoint-declared schedule is full attention; refuse a missing schedule."""
    kinds = list(kinds or [])
    if not kinds or depth is None or len(kinds) != depth:
        raise ValueError("missing or incomplete full-attention schedule in text_config.layer_types")
    return {index for index, kind in enumerate(kinds) if kind in FULL_ATTENTION}


def select_targets(named_modules: Iterable[tuple[str, object]], layers: set[int]) -> list[str]:
    """Attention projection paths on the scheduled layers, exactly as the five-domain recipe."""
    paths: list[str] = []
    found: set[int] = set()
    for name, module in named_modules:
        hit = TEXT_PROJECTION.fullmatch(name)
        if hit is None or getattr(getattr(module, "weight", None), "ndim", None) != 2:
            continue
        layer = int(hit[1])
        if layer in layers:
            paths.append(name)
            found.add(layer)
    missing = sorted(layers - found)
    if not paths or missing:
        raise ValueError(f"no supported full-attention LoRA projections for text layers {missing}")
    return paths


def target_regex(paths: list[str]) -> str:
    """One anchored regex matching exactly ``paths`` (peft fullmatches a str target against the key)."""
    grouped: dict[str, list[str]] = {}
    atoms: list[str] = []
    for path in paths:
        parent, sep, name = path.rpartition(".")
        if sep:
            grouped.setdefault(parent, []).append(name)
        else:
            atoms.append(path)
    alts = [re.escape(atom) for atom in atoms]
    for parent, names in grouped.items():
        alts.append(re.escape(parent) + r"\.(?:" + "|".join(map(re.escape, names)) + ")")
    return r"\A(?:" + "|".join(alts) + r")\Z"


def expected_trainables(paths: Iterable[str]) -> set[str]:
    return {f"base_model.model.{path}.lora_{side}.default.weight" for path in paths for side in "AB"}


# ---- placement: loss mask -------------------------------------------------------------------

def tail_boundary(full_ids: list[int], tail_ids: list[int]) -> tuple[int, str]:
    """Where the supervised assistant tail starts: an exact tail match, else a recorded degraded mode."""
    boundary = len(full_ids) - len(tail_ids)
    if boundary >= 1 and full_ids[boundary:] == tail_ids:
        return boundary, "assistant_tail"
    for start in range(len(full_ids) - len(tail_ids), 0, -1):
        if full_ids[start:start + len(tail_ids)] == tail_ids:
            return start, "assistant_span_search"
    return 0, "full_text"


def direct_reply_prefix(prompt: str, full_text: str) -> str:
    """Keep Qwen's empty thinking scaffold out of the supervised completion (scripts/direct_reply.py).

    The default generation prompt opens ``<think>`` even for answer-only rows; when the
    full text closes it immediately, the closer belongs to the prompt, not the answer.
    """
    if prompt.rstrip().endswith(THINK_OPEN):
        close = re.match(r"\s*</think>", full_text[len(prompt):])
        if close:
            return prompt + close[0]
    return prompt


def encode_row(row: dict, render: Callable[[list[dict], bool], str],
               tokenize: Callable[[str], list[int]], seq_len: int) -> dict:
    """One sequence per row, loss on the final assistant turn (its content plus <|im_end|>)."""
    messages = row["messages"]
    if not messages or messages[-1].get("role") != "assistant":
        raise ValueError(f"row {row.get('id')!r} must end with an assistant turn")
    full_text = render(messages, False)
    if not full_text.endswith(IM_END + "\n"):
        raise ValueError(f"row {row.get('id')!r}: template did not close the assistant turn with <|im_end|>")
    full_text = full_text[:-1]  # the inter-turn newline the template appends after <|im_end|>
    full_ids = tokenize(full_text)
    answer = str(messages[-1]["content"]).strip()
    if not answer:
        raise ValueError(f"row {row.get('id')!r}: empty assistant content")
    tail_ids = tokenize(answer + IM_END)
    boundary, mode = tail_boundary(full_ids, tail_ids)
    prompt_text = full_text[: len(full_text) - len(answer + IM_END)] if mode == "assistant_tail" else ""
    scaffold_masked = mode == "assistant_tail" and prompt_text.endswith(THINK_OPEN + THINK_CLOSE)
    if len(full_ids) > seq_len:  # keep the tail (the assistant answer), drop old context
        overflow = len(full_ids) - seq_len
        full_ids = full_ids[overflow:]
        boundary = max(1, boundary - overflow)
        mode = "assistant_tail_truncated"
    labels = list(full_ids)
    for index in range(min(boundary, len(labels))):
        labels[index] = -100
    return {"id": row.get("id"), "input_ids": full_ids, "labels": labels, "mask_mode": mode,
            "scaffold_masked": scaffold_masked, "n_train_tokens": sum(1 for x in labels if x != -100)}


def lr_at(step: int, total_steps: int, warmup: int, peak: float) -> float:
    if step < warmup:
        return peak * (step + 1) / warmup
    progress = (step - warmup) / max(1, total_steps - warmup)
    return peak * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress))))


# ---- worker preflight -----------------------------------------------------------------------

def meminfo_kib(field: str) -> int:
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith(field + ":"):
            return int(line.split()[1])
    raise RuntimeError(f"/proc/meminfo has no {field}")


def preflight(config: dict, snapshot_bytes: int | None, download_dir: Path) -> dict:
    """Refuse a worker that cannot hold the pinned placement before the shards are downloaded."""
    placement = config.get("placement", {})
    import torch  # noqa: PLC0415 - after the pinned install

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required (NF4 bitsandbytes has no CPU path)")
    gpu_name = torch.cuda.get_device_name(0)
    gpu_gib = torch.cuda.get_device_properties(0).total_memory / 2**30
    ram_gib = meminfo_kib("MemAvailable") / 2**20
    # The snapshot lands in the hub cache and the artifacts in cwd: the smaller free space binds.
    disk_gib = min(shutil.disk_usage(p).free for p in (download_dir, Path.cwd()) if p.exists()) / 2**30
    measured = {"gpu": gpu_name, "gpu_total_gib": round(gpu_gib, 2), "ram_available_gib": round(ram_gib, 2),
                "disk_free_gib": round(disk_gib, 2)}
    refusals = []
    if gpu_gib < float(placement.get("min_gpu_gib", 0)):
        refusals.append(f"GPU has {gpu_gib:.1f} GiB, placement needs {placement['min_gpu_gib']} GiB")
    if ram_gib < float(placement.get("min_ram_gib", 0)):
        refusals.append(f"host RAM {ram_gib:.1f} GiB available, the n-gram table needs {placement['min_ram_gib']} GiB")
    need_gib = (snapshot_bytes or 0) / 2**30 + float(placement.get("disk_headroom_gib", 0))
    if disk_gib < need_gib:
        refusals.append(f"disk {disk_gib:.1f} GiB free, the pinned snapshot plus headroom needs {need_gib:.1f} GiB")
    if refusals:
        raise RuntimeError("placement refused: " + "; ".join(refusals))
    log(f"preflight ok: {measured}")
    return measured


# ---- job ------------------------------------------------------------------------------------

def pip_install(python: str, *args: str, timeout: int = 2400) -> bool:
    """``pip install`` for one interpreter. False on any refusal; never forces a system Python."""
    done = subprocess.run([python, "-m", "pip", "install", "--quiet", *args], capture_output=True, text=True, timeout=timeout)
    if done.returncode == 0:
        return True
    if "externally-managed-environment" not in (done.stderr or ""):
        log(f"pip refused for {python} (rc {done.returncode}): {(done.stderr or done.stdout).strip()[-400:]}")
    return False


def ensure_environment() -> None:
    """Make the pinned stack importable in this interpreter, re-executing once inside a job venv.

    A Colab runtime already carries torch and allows in-place installs. A fresh rental VM
    (Ubuntu + R580 driver) has neither pip nor torch and is PEP 668 managed, so the job
    builds ``.venv`` in its own directory, installs there and re-executes itself; a system
    interpreter is never forced with ``--break-system-packages``.
    """
    if os.environ.get("GEN83_JOB_VENV"):
        return
    if pip_install(sys.executable, *PINNED):
        return
    venv = Path.cwd() / ".venv"
    python = venv / "bin" / "python"
    if not python.is_file():
        apt = [] if os.geteuid() == 0 else ["sudo", "-n"]
        subprocess.run([*apt, "apt-get", "update", "-qq"], check=False, timeout=900)
        subprocess.run([*apt, "apt-get", "install", "-y", "-qq", "python3-venv", "python3-pip"], check=False, timeout=900)
        subprocess.run([sys.executable, "-m", "venv", str(venv)], check=True, timeout=600)
    pip_install(str(python), "--upgrade", "pip")
    if not pip_install(str(python), *PINNED):
        raise RuntimeError(f"could not install the pinned stack into {venv}")
    os.environ["GEN83_JOB_VENV"] = "1"
    os.environ["GEN83_BOOTSTRAP_SECONDS"] = str(round(time.time() - START, 1))
    script = Path(sys.argv[0]).resolve()
    log(f"re-executing inside {venv}")
    os.execv(str(python), [str(python), str(script), *sys.argv[1:]])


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
    """Stage 1 trains, evaluates and saves; it then re-executes this file as stage 2 (``--acceptance``).

    The acceptance load runs in a fresh process on purpose: the training process holds the
    38 GiB n-gram table on the host, and a second copy inside the same process was OOM-killed
    on a 70 GiB rental (exit 137, job dh-6a97a725d2184077a6761b4d22852b8e). execv keeps the
    pid the Forge watches and frees every byte of stage 1 before the reload.
    """
    if sys.argv[1:] == ["--acceptance"]:
        return acceptance_stage()
    return training_stage()


def _job_dirs() -> tuple[str, Path, Path]:
    run_root = Path.cwd()
    forge_dir = run_root.name
    forge_job_id = forge_dir[len(".darkhorse-"):] if forge_dir.startswith(".darkhorse-") else forge_dir
    ckpt_dir = run_root / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    return forge_job_id, run_root, ckpt_dir


def load_base(local_dir: str):
    """NF4 on GPU 0 everywhere except the n-gram PLE table, which stays on the CPU (bf16)."""
    import torch  # noqa: PLC0415 - after the pinned install
    import transformers  # noqa: PLC0415
    from transformers import AutoModelForImageTextToText, BitsAndBytesConfig  # noqa: PLC0415

    dtype = torch.bfloat16
    with torch.device("meta"):
        skeleton = AutoModelForImageTextToText.from_config(
            transformers.AutoConfig.from_pretrained(local_dir), dtype=dtype)
    keys = skeleton.state_dict().keys()
    # Qwen4 does the lookup on the table's device; an explicit CPU offload hook would
    # page the whole 38 GiB table back in on every forward (scripts/train_qlora.py).
    # Match every tensor under ngram_embedding: the pinned checkpoint stores the table
    # as shard_N slices, which transformers merges into one nn.Embedding on load.
    tables = [key for key in keys if ".ple.ple_embedding.ngram_embedding." in key]
    if not tables:
        raise RuntimeError("missing Qwen4 n-gram table; refusing all-GPU load")
    device_map = dict.fromkeys(keys - set(tables), 0)
    del skeleton
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype,
    )
    model = AutoModelForImageTextToText.from_pretrained(
        local_dir, quantization_config=bnb_config, attn_implementation="sdpa", dtype=dtype,
        device_map=device_map, low_cpu_mem_usage=True,
    )
    for name in tables:
        table = model.get_parameter(name)
        if table.device.type != "cpu":
            raise RuntimeError(f"expected CPU n-gram table: {name}")
        table.requires_grad_(False)
    # Single-device maps install no dispatch hooks: keep Trainer/.to(cuda) off the table.
    model.hf_device_map = device_map
    return model, tables, device_map, bnb_config


def training_stage() -> int:
    forge_job_id, run_root, ckpt_dir = _job_dirs()
    metrics_path = ckpt_dir / "train_metrics.jsonl"

    # ---- 1. pinned run config + verified corpus --------------------------
    config_bytes = fetch_raw(CONFIG_PATH)
    config = json.loads(config_bytes)
    corpus_path = str(config["dataset"]["path"])
    corpus_bytes = fetch_raw(corpus_path)
    corpus_sha = sha256_bytes(corpus_bytes)
    want_sha = str(config["dataset"]["sha256"])
    if corpus_sha != want_sha:
        log(f"corpus sha256 mismatch: got {corpus_sha} want {want_sha}")
        return 3
    rows = [json.loads(line) for line in corpus_bytes.decode().splitlines() if line.strip()]
    train_rows = [r for r in rows if r["split"] == "train"]
    val_rows = [r for r in rows if r["split"] == "val"]
    if len(train_rows) != int(config["dataset"]["train_rows"]) or len(val_rows) != int(config["dataset"]["val_rows"]):
        log("split sizes do not match the run config")
        return 3
    log(f"config ok; corpus sha ok; rows train={len(train_rows)} val={len(val_rows)}")

    # ---- 2. dependencies at pinned minimums, then the placement ----------
    ensure_environment()
    bootstrap_seconds = float(os.environ.get("GEN83_BOOTSTRAP_SECONDS", "0"))
    import torch  # noqa: PLC0415 - after the pinned install
    import transformers  # noqa: PLC0415
    import peft  # noqa: PLC0415
    import bitsandbytes as bnb  # noqa: PLC0415
    from huggingface_hub import snapshot_download  # noqa: PLC0415
    log(f"versions torch={torch.__version__} transformers={transformers.__version__} "
        f"peft={peft.__version__} bitsandbytes={bnb.__version__}")

    base_repo = str(config["base_model"]["repo"])
    revision = str(config["base_model"]["revision"])
    # The shard total comes from the hub index before the shards are pulled, so the
    # disk check below refuses an undersized worker without downloading 100+ GiB first.
    from huggingface_hub import hf_hub_download  # noqa: PLC0415

    index_path = hf_hub_download(base_repo, "model.safetensors.index.json", revision=revision)
    snapshot_bytes = int(json.loads(Path(index_path).read_text())["metadata"]["total_size"])
    from huggingface_hub.constants import HF_HUB_CACHE  # noqa: PLC0415

    placement_measured = preflight(config, snapshot_bytes, Path(HF_HUB_CACHE))

    # ---- 3. base snapshot + stock tokenizer (no remote code) -------------
    local_dir = snapshot_download(base_repo, revision=revision, allow_patterns=SNAPSHOT_PATTERNS, max_workers=8)
    base_dir_path = Path(local_dir)
    base_config = json.loads((base_dir_path / "config.json").read_text())
    base_config_sha = sha256_file(base_dir_path / "config.json")
    if base_config.get("model_type") != str(config["base_model"]["model_type"]):
        log(f"model_type {base_config.get('model_type')!r} != {config['base_model']['model_type']!r}")
        return 4
    log(f"base snapshot at {local_dir} model_type={base_config.get('model_type')} "
        f"architectures={base_config.get('architectures')}")

    from transformers import AutoTokenizer  # noqa: PLC0415

    if not (base_dir_path / "tokenizer-compat" / "tokenizer.json").is_file():
        raise RuntimeError("tokenizer-compat/ missing: refusing the trust_remote_code tokenizer")
    tokenizer = AutoTokenizer.from_pretrained(local_dir, subfolder="tokenizer-compat")

    def render(messages: list[dict], generate: bool) -> str:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=generate)

    def tokenize(text: str) -> list[int]:
        return tokenizer(text, add_special_tokens=False).input_ids

    # ---- 4. encode with assistant-only masking -------------------------
    seq_len = int(config["training"]["seq_len"])
    encoded = [encode_row(r, render, tokenize, seq_len) for r in rows]
    by_id = {e["id"]: e for e in encoded}
    train_enc = [by_id[r["id"]] for r in train_rows]
    val_enc = [by_id[r["id"]] for r in val_rows]
    modes: dict[str, int] = {}
    for e in encoded:
        modes[e["mask_mode"]] = modes.get(e["mask_mode"], 0) + 1
    dropped = [e["id"] for e in train_enc if e["n_train_tokens"] == 0]
    if dropped or any(not e["scaffold_masked"] for e in encoded):
        raise RuntimeError(f"masking degraded: modes={modes} zero-target={dropped}")
    log(f"encoded train={len(train_enc)} val={len(val_enc)} masking={modes} "
        f"scaffold masked on all {len(encoded)} rows, max tokens={max(len(e['input_ids']) for e in encoded)}")

    # ---- 5. load: NF4 everywhere except the n-gram table, which stays on CPU ----
    torch.manual_seed(SEED)
    text_cfg = base_config.get("text_config", base_config)
    layers = full_attention_layers(text_cfg.get("layer_types"), text_cfg.get("num_hidden_layers"))
    model, tables, device_map, bnb_config = load_base(local_dir)
    log(f"loaded base on {placement_measured['gpu']}; n-gram table on CPU: {len(tables)}")

    # ---- 6. LoRA on the full-attention projections only --------------------
    paths = select_targets(model.named_modules(), layers)
    regex = target_regex(paths)
    from peft import LoraConfig, get_peft_model  # noqa: PLC0415

    model.config.use_cache = False
    # Not peft's prepare_model_for_kbit_training: it casts every bf16 parameter to fp32,
    # which would double the 38 GiB CPU-resident n-gram table. get_peft_model freezes the
    # base itself; only checkpointing and input grads need enabling (scripts/train_qlora.py).
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    lora = LoraConfig(
        r=int(config["training"]["lora_r"]), lora_alpha=int(config["training"]["lora_alpha"]),
        lora_dropout=float(config["training"]["lora_dropout"]), bias="none", task_type="CAUSAL_LM",
        target_modules=regex,
    )
    model = get_peft_model(model, lora)
    actual = {name for name, p in model.named_parameters() if p.requires_grad}
    expected = expected_trainables(paths)
    if actual != expected:
        raise RuntimeError(f"wrong trainable parameters: {len(actual - expected)} extra, {len(expected - actual)} missing")
    model.print_trainable_parameters()
    trainable = [p for p in model.parameters() if p.requires_grad]
    optim = torch.optim.AdamW(trainable, lr=float(config["training"]["lr"]), weight_decay=0.01, fused=True)

    def batch_loss(net: torch.nn.Module, batch: list[dict]) -> torch.Tensor:
        # ``net`` is explicit: a default argument would keep the trained copy alive past
        # ``del model`` and double the 38 GiB CPU table during the acceptance reload.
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

    model.train()
    optimizer_steps = 0
    micro_index = 0
    accum_loss = 0.0
    curve: list[dict] = []
    order_rng = torch.Generator().manual_seed(SEED)
    order = torch.randperm(len(train_enc), generator=order_rng).tolist()
    t_train = time.time()
    log(f"training: micro={total_micro} steps={total_steps} warmup={warmup} lora_modules={len(paths)}")
    for _epoch in range(epochs):
        for start in range(len(order)):
            loss = batch_loss(model, [train_enc[order[start]]])
            (loss / accum).backward()
            accum_loss += float(loss.detach())
            micro_index += 1
            if micro_index % accum == 0 or micro_index == total_micro:
                for group in optim.param_groups:
                    group["lr"] = lr_at(optimizer_steps, total_steps, warmup, lr_peak)
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                optim.step()
                optim.zero_grad(set_to_none=True)
                optimizer_steps += 1
                entry = {"step": optimizer_steps, "micro": micro_index,
                         "train_loss": round(accum_loss / accum, 6),
                         "lr": round(lr_at(optimizer_steps, total_steps, warmup, lr_peak), 9)}
                curve.append(entry)
                with metrics_path.open("a") as handle:
                    handle.write(json.dumps(entry, sort_keys=True) + "\n")
                if optimizer_steps % 10 == 0:
                    log(f"step {optimizer_steps}/{total_steps} loss={entry['train_loss']:.4f}")
                accum_loss = 0.0
    train_seconds = time.time() - t_train
    tail = curve[-10:] or curve
    final_train_loss = sum(e["train_loss"] for e in tail) / max(1, len(tail))
    peak_gib = torch.cuda.max_memory_allocated() / 2**30
    log(f"train done in {train_seconds:.0f}s final_train_loss={final_train_loss:.4f} peak_gpu={peak_gib:.2f} GiB")

    # ---- 7. eval on val rows ---------------------------------------------
    model.eval()
    val_losses = []
    with torch.no_grad():
        for row in val_enc:
            val_losses.append(float(batch_loss(model, [row])))
    eval_loss = sum(val_losses) / max(1, len(val_losses))
    log(f"eval_loss={eval_loss:.4f} over {len(val_losses)} rows")

    # ---- 8. save checkpoint atomically + the Forge step contract ----------
    adapter_dir = ckpt_dir / "adapter"
    model.save_pretrained(adapter_dir, safe_serialization=True)
    tokenizer.save_pretrained(adapter_dir)
    (adapter_dir / "gen83_run_config.json").write_bytes(config_bytes)
    (ckpt_dir / "metrics.json").write_text(json.dumps(
        {"steps": optimizer_steps, "loss": round(final_train_loss, 6), "schema": "selfforge-gen83-metrics/1"},
        indent=2, sort_keys=True) + "\n")
    files_sha = {str(path.relative_to(ckpt_dir)): sha256_file(path)
                 for path in sorted(adapter_dir.rglob("*")) if path.is_file() and path.stat().st_size > 0}
    (ckpt_dir / "files_sha256.json").write_text(json.dumps(files_sha, indent=2, sort_keys=True) + "\n")
    adapter_sha = files_sha.get("adapter/adapter_model.safetensors", "")
    if not adapter_sha:
        raise RuntimeError("adapter_model.safetensors missing after save")
    log(f"checkpoint saved; adapter_model.safetensors sha256={adapter_sha}")

    # ---- 9. hand the acceptance load to a fresh process -------------------
    # The training process still owns the 38 GiB CPU-resident table (peft and transformers
    # keep interior references a del does not reach); a second copy in this process was
    # OOM-killed on a 70 GiB rental. execv keeps the pid the Forge watches and frees all of
    # stage 1 before stage 2 reloads the saved adapter from disk.
    dispatch = config["forge_dispatch"]
    stage1 = {
        "schema": "selfforge-gen83-35b-a3b-forge-run/1",
        "family": str(config["family"]),
        "generation": str(config["generation"]),
        "forge_job_id": forge_job_id,
        "dispatch": {
            "first_choice_tier": {"queue_provider": str(dispatch["queue_provider"]), "gpu": str(dispatch["gpu"]),
                                  "tier_policy": str(dispatch["tier_policy"]), "allow_paid": False,
                                  "budget_usd": str(dispatch["budget_usd"])},
            "worker_can_spend": False,
            "note": "The worker only reads public artifacts and cannot authorize or spend anything. The tier the "
                    "Forge actually placed the job on and the provider-measured cost are merged from the queue row "
                    "(forge_job); when that cost was settled from included credit, included_credit carries the "
                    "provider ledger evidence.",
        },
        "repo_ref": REF,
        "config": {"path": CONFIG_PATH, "sha256": sha256_bytes(config_bytes)},
        "dataset": {
            "path": corpus_path, "sha256": corpus_sha,
            "train_rows": len(train_rows), "val_rows": len(val_rows),
            "masking_modes": modes, "scaffold_masked_rows": sum(1 for e in encoded if e["scaffold_masked"]),
            "zero_target_rows": dropped,
        },
        "base_model": {
            "repo": base_repo, "revision": revision,
            "model_type": base_config.get("model_type"),
            "architectures": base_config.get("architectures"),
            "config_sha256": base_config_sha,
            "snapshot_bytes": snapshot_bytes,
            "snapshot_dir": local_dir,
            "ngram_table_cpu": list(tables),
        },
        "training": {
            "seq_len": seq_len, "epochs": epochs,
            "lr": lr_peak, "lora_r": int(config["training"]["lora_r"]),
            "lora_alpha": int(config["training"]["lora_alpha"]),
            "lora_dropout": float(config["training"]["lora_dropout"]),
            "lora_target_modules": len(paths),
            "lora_target_layers": sorted(layers),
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
        "placement": {**placement_measured, "peak_gpu_allocated_gib": round(peak_gib, 2)},
        "environment": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "peft": peft.__version__,
            "bitsandbytes": bnb.__version__,
            "gpu": placement_measured["gpu"],
            "cuda_available": bool(torch.cuda.is_available()),
        },
        "stage1_seconds": round(time.time() - START + bootstrap_seconds, 1),
        "bootstrap_seconds": bootstrap_seconds,
        "generation_val_row": {"id": val_rows[0]["id"], "messages": val_rows[0]["messages"]},
    }
    stage1_path = ckpt_dir / "stage1.json"
    stage1_path.write_text(json.dumps(stage1, indent=2, sort_keys=True) + "\n")
    script = Path(sys.argv[0]).resolve()
    log(f"stage 1 done in {stage1['stage1_seconds']} s; re-executing as a fresh process for the acceptance load")
    os.execv(sys.executable, [sys.executable, str(script), "--acceptance"])
    return 0  # not reached: execv replaces this process


def acceptance_stage() -> int:
    """Stage 2: a fresh process reloads the saved adapter from disk and runs one real generation."""
    forge_job_id, run_root, ckpt_dir = _job_dirs()
    stage1 = json.loads((ckpt_dir / "stage1.json").read_text())
    adapter_dir = ckpt_dir / "adapter"
    if forge_job_id != stage1["forge_job_id"] or not (adapter_dir / "adapter_model.safetensors").is_file():
        raise RuntimeError("stage 1 artifacts do not belong to this job directory")
    adapter_sha = sha256_file(adapter_dir / "adapter_model.safetensors")
    if adapter_sha != stage1["checkpoint"]["adapter_model_safetensors_sha256"]:
        raise RuntimeError("adapter_model.safetensors changed since stage 1 saved it")
    ensure_environment()
    import torch  # noqa: PLC0415 - after the pinned install
    import peft  # noqa: PLC0415
    from huggingface_hub import snapshot_download  # noqa: PLC0415
    from transformers import AutoTokenizer  # noqa: PLC0415

    config = json.loads((adapter_dir / "gen83_run_config.json").read_text())
    local_dir = str(stage1["base_model"].get("snapshot_dir") or "")
    if not (local_dir and (Path(local_dir) / "config.json").is_file()):
        local_dir = snapshot_download(str(config["base_model"]["repo"]), revision=str(config["base_model"]["revision"]),
                                      allow_patterns=SNAPSHOT_PATTERNS, max_workers=8)
    tokenizer = AutoTokenizer.from_pretrained(local_dir, subfolder="tokenizer-compat")

    def render(messages: list[dict], generate: bool) -> str:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=generate)

    t_load = time.time()
    model, tables, _device_map, _bnb = load_base(local_dir)
    model.config.use_cache = True
    reloaded = peft.PeftModel.from_pretrained(model, adapter_dir)
    reloaded.eval()
    log(f"fresh process reloaded base + adapter in {time.time() - t_load:.0f}s (n-gram table on CPU: {len(tables)})")

    gen_row = stage1["generation_val_row"]
    gen_prompt_text = direct_reply_prefix(render(gen_row["messages"][:-1], True), render(gen_row["messages"], False))
    prompt_ids = tokenizer(gen_prompt_text, add_special_tokens=False, return_tensors="pt").input_ids.to("cuda")
    t_gen = time.time()
    with torch.no_grad():
        output_ids = reloaded.generate(
            input_ids=prompt_ids, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
            pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id,
        )
    gen_seconds = time.time() - t_gen
    new_ids = output_ids[0][prompt_ids.shape[1]:].tolist()
    output_text = tokenizer.decode(new_ids, skip_special_tokens=True)
    generation_record = {
        "val_row_id": gen_row["id"],
        "prompt": gen_row["messages"][0]["content"],
        "prompt_sha256": sha256_bytes(gen_prompt_text.encode()),
        "direct_reply": gen_prompt_text.endswith(THINK_CLOSE),
        "output_text": output_text,
        "output_sha256": sha256_bytes(output_text.encode()),
        "new_token_count": len(new_ids),
        "max_new_tokens": MAX_NEW_TOKENS,
        "greedy": True,
        "seconds": round(gen_seconds, 2),
        "reloaded_by": "fresh process (execv) from the saved adapter on disk",
    }
    log(f"generation ok ({len(new_ids)} tokens in {gen_seconds:.1f}s): {output_text[:120]!r}")

    # ---- 10. receipt -------------------------------------------------------
    receipt = dict(stage1)
    receipt["base_model"] = {k: v for k, v in stage1["base_model"].items() if k != "snapshot_dir"}
    receipt["generation_check"] = generation_record
    receipt["elapsed_seconds"] = round(stage1["stage1_seconds"] + time.time() - START, 1)
    receipt["stage2_seconds"] = round(time.time() - START, 1)
    receipt.pop("stage1_seconds")
    receipt.pop("generation_val_row")
    receipt_path = ckpt_dir / "run_receipt.json"
    tmp = receipt_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, receipt_path)
    log(f"receipt written: {receipt_path}")
    print("GEN83_RUN_OK", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(guarded_main())
