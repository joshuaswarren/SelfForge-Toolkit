#!/usr/bin/env python3
"""Gen-8.1 core trainer: catalyzed finetuning with the Fisher post-step (WB #304 follow-up).

``scripts/catalyst_merge.py`` (WB #304) transplants a continual-learning update,

    theta_new = theta_post + lambda * (m_rho * (theta_sim_ft - theta_sim)),

but it consumes checkpoints: its docstring says the two training stages happen
"outside these tools". This module is the trainer that produces its inputs, so
one command goes from a post-trained checkpoint to masked lambda-sweep
candidates:

1. **Catalyst stage** — train a LoRA adapter on pretraining-like text.
   Content-addressed through ``scripts/catalyst_cache.py``, so one catalyst
   serves every later data set.
2. **Simulate** — ``catalyst_merge.simulate_dir`` writes
   ``theta_sim = theta_post + catalyst`` to disk.
3. **Task stage** — a fresh LoRA trains on top of the materialized
   ``theta_sim`` on the new task, optionally weighted by attempt-DAG path
   credit (``scripts/path_credit.py``) with a listwise contrast across every
   candidate of a group.
4. **Fisher pass** — per-example squared gradients of the update directions,
   accumulated in FP32 through forward hooks on the frozen base (one backward
   per example, never batched: the square of a batch gradient is a different
   quantity). Written as a ``safetensors`` file keyed by checkpoint tensor
   name, so ``catalyst_merge`` consumes it unchanged.
5. **Post-step** — ``catalyst_merge.merge_dirs`` writes ``out/lambda-*/`` with
   the Fisher mask; ``scripts/four_axis_retention_gate.py`` then judges them.

Training-loop conventions follow the reference recipe (Chen Wu, Arnav Chavan,
Aditi Raghunathan, *Catalyzed Finetuning: Simulating Pretrained Models
Improves Continual Learning for Post-Trained Models*, arXiv:2612.34081,
Apache-2.0, written from the paper alone): AdamW, gradient clipping at 1,
linear warmup then a constant schedule for the catalyst stage and cosine for
the task stage, loss on response tokens only for chat data. Adapted to this
repo's turnkey shape: LoRA instead of full finetuning (the paper's results do
not cover it), the Gen-8 optimizer (``scripts/gated_erl.py``) by default, and
micro-batch gradient accumulation normalized by the window's weighted
supervised tokens. Stages run in eval mode: the listwise contrast scores each
candidate in its own pass, and dropout would make those passes disagree.

The Fisher here is measured on the *finetuned simulated model*, as the
squared per-example gradient of the update adapter's effective directions on
the retained data — not the full-parameter Fisher of ``theta_post`` that
``catalyst_merge`` documents. Both rank the same tensors for the ``retained``
choice; pass ``--fisher-file`` to use #182's own Fisher file instead, and the
merge cannot tell the difference.

Usage::

    python3 scripts/gen81_train.py catalyst --post POST --corpus PRETRAIN.jsonl \
        --cache CACHE --out OUT
    python3 scripts/gen81_train.py task --post POST --cache CACHE \
        --corpus NEW_TASK.jsonl --retained RETAINED.jsonl --out OUT \
        --rho 0.2 --fisher-on retained

Exit 0 when written, 44 when an input is refused. A stage that fails leaves
no half-written directory behind.
"""
from __future__ import annotations

import argparse
import functools
import hashlib
import json
import math
import re
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import path_credit  # noqa: E402
from catalyst_cache import CatalystCache  # noqa: E402
from catalyst_merge import REFUSE, Refused, simulate_dir  # noqa: E402
from direct_reply import direct_reply_prefix  # noqa: E402
from lora_target_scope import LORA_MODES, peft_targets  # noqa: E402

SCHEMA = "selfforge-gen81-trainer/1"
LAMBDAS = (0.25, 0.5, 0.75, 1.0)
FISHER_ON = ("retained", "new")
DEFAULT_TARGETS = (
    r"model\.language_model\..*\."
    r"(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj|"
    r"in_proj_a|in_proj_b|in_proj_qkv|in_proj_z|out_proj)$"
)


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def read_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    for f in [path] if path.is_file() else sorted(path.glob("*.jsonl")):
        for index, line in enumerate(f.read_text().splitlines()):
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except ValueError as error:
                    raise Refused(f"{f}: line {index + 1} is not JSON: {error}") from error
    if not rows:
        raise Refused(f"{path}: no rows")
    return rows


def sha256_file(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


# ---- the LoRA the trainer itself attaches --------------------------------------------------

@dataclass
class Wrap:
    """One LoRA attached to one ``nn.Linear`` through forward hooks.

    ``name`` is the checkpoint tensor name of the base weight, so Fisher
    values and saved adapters are keyed exactly like ``catalyst_merge``
    expects. ``calls`` counts invocations: the Fisher pass needs one call per
    example, and a module the model invokes twice per forward (weight tying)
    would square a summed gradient — refused, not averaged.
    """

    module: torch.nn.Module
    name: str
    a: torch.Tensor
    b: torch.Tensor
    scale: float
    trainable: bool
    fused: bool = False
    recompute_rank: bool = False
    calls: int = 0
    handles: list = field(default_factory=list)


@dataclass
class Adapter:
    """Every LoRA this trainer attached to one model."""

    wraps: dict[str, Wrap] = field(default_factory=dict)
    rank: int = 0
    alpha: float = 0.0

    def parameters(self) -> list[torch.nn.Parameter]:
        params: list[torch.nn.Parameter] = []
        for wrap in self.wraps.values():
            if wrap.trainable:
                params += [wrap.a, wrap.b]
        return params

    def fused_factors(self) -> list[tuple[torch.Tensor, torch.Tensor]]:
        return [(wrap.a, wrap.b) for wrap in self.wraps.values() if wrap.trainable and wrap.fused]

    def state_dict(self) -> dict[str, torch.Tensor]:
        out = {}
        for wrap in self.wraps.values():
            base = f"base_model.model.{wrap.name.removesuffix('.weight')}."
            out[base + "lora_A.weight"] = wrap.a.detach().cpu()
            out[base + "lora_B.weight"] = wrap.b.detach().cpu()
        return out

    def save(self, out: Path) -> Path:
        from safetensors.torch import save_file

        out.mkdir(parents=True, exist_ok=True)
        save_file(self.state_dict(), str(out / "adapter_model.safetensors"),
                  metadata={"format": "pt"})
        (out / "adapter_config.json").write_text(json.dumps({
            "r": self.rank, "lora_alpha": self.alpha, "lora_dropout": 0.0,
            "target_modules": sorted(self.wraps), "bias": "none", "task_type": None,
        }, indent=2) + "\n")
        return out


# Registered as partials, not closures: copy.deepcopy gives a copied model a partial of its own Wrap.
# It shares a closure as it is, so with one the copy followed the original's LoRA as it trained.
def _hook(wrap: Wrap, _module, inputs, output):
    wrap.calls += 1
    x = inputs[0]
    if wrap.fused:
        from fused_lora_backward import fused_lora_add

        return fused_lora_add(x, output, wrap.a, wrap.b, wrap.scale, recompute_rank=wrap.recompute_rank)
    xf = x.reshape(-1, wrap.a.shape[1]).to(wrap.a.dtype)
    delta = torch.nn.functional.linear(xf, wrap.b @ wrap.a) * wrap.scale
    return output + delta.reshape(*output.shape[:-1], delta.shape[-1]).to(output.dtype)


def _pre_hook(wrap: Wrap, _module, args):
    if wrap.trainable and torch.is_grad_enabled() and args and \
            isinstance(args[0], torch.Tensor) and not args[0].requires_grad:
        args[0].requires_grad_(True)


def attach_lora(model: torch.nn.Module, *, rank: int, alpha: float, target_modules: str,
                seed: int, trainable: bool = True, fused: bool = False, recompute_rank: bool = False) -> Adapter:
    """Attach LoRA to every matching ``nn.Linear`` and freeze the base model.

    ``A`` is seeded Kaiming-uniform and ``B`` starts at zero, so an untrained
    adapter is the identity — the same init PEFT uses, and the same layout its
    loader (and ``catalyst_merge.catalyst_targets``) reads back.
    """
    if rank <= 0 or not alpha > 0:
        raise Refused(f"rank and alpha must be positive, got {rank}, {alpha}")
    generator = torch.Generator().manual_seed(seed)
    adapter = Adapter(rank=rank, alpha=alpha)
    model.requires_grad_(False)
    for name, module in model.named_modules():
        if not re.search(target_modules, name):
            continue
        weight = getattr(module, "weight", None)
        if not isinstance(module, torch.nn.Linear) or weight is None or weight.ndim != 2:
            continue
        if fused and weight.dtype != torch.bfloat16:
            raise Refused(f"{name}: fused adapter path needs native BF16 weights")
        # The seeded generator is CPU-side; initialize the small factor there
        # before placing it beside its shard's projection.
        a = torch.empty(rank, weight.shape[1], dtype=torch.float32)
        torch.nn.init.kaiming_uniform_(a, a=math.sqrt(5), generator=generator)
        a = a.to(weight.device)
        b = torch.zeros(weight.shape[0], rank, dtype=torch.float32, device=weight.device)
        a.requires_grad_(trainable)
        b.requires_grad_(trainable)
        wrap = Wrap(module, f"{name}.weight", a, b, alpha / rank, trainable, fused=fused,
                    recompute_rank=recompute_rank)
        wrap.handles = [module.register_forward_hook(functools.partial(_hook, wrap))]
        if not fused:
            wrap.handles.append(module.register_forward_pre_hook(functools.partial(_pre_hook, wrap)))
        adapter.wraps[name] = wrap
    if not adapter.wraps:
        raise Refused(f"no module matches target_modules {target_modules!r}")
    if trainable:
        log(f"LoRA on {len(adapter.wraps)} modules (rank {rank}, alpha {alpha:g})")
    return adapter


# ---- rows to examples ----------------------------------------------------------------------

def _last_assistant(messages: Sequence[Mapping]) -> tuple[list[Mapping], Mapping]:
    index = max(i for i, m in enumerate(messages) if m.get("role") == "assistant")
    return list(messages[:index]), messages[index]


def encode_rows(tokenizer, rows: Sequence[Mapping], seq_len: int) -> list[dict]:
    """Render corpus rows to training examples: one sequence each, loss on the
    final assistant turn (or all tokens for plain text). Chat rows must render
    prompt-then-full; a template whose full text does not start with its
    prompt text is refused rather than guessed at — ``unroll_last_turn`` in
    ``scripts/gen8_data_template_hygiene.py`` is the fix for Qwen3.5-style
    templates that emit reasoning on every turn."""
    eos = getattr(tokenizer, "eos_token_id", None)
    examples: list[dict] = []
    for index, row in enumerate(rows):
        where = f"row {index}"
        if not isinstance(row, Mapping):
            raise Refused(f"{where}: rows must be JSON objects")
        if "messages" in row:
            if not isinstance(row["messages"], list) or not row["messages"]:
                raise Refused(f"{where}: messages must be a non-empty list")
            prompt_msgs, _answer = _last_assistant(row["messages"])
            prompt_text = tokenizer.apply_chat_template(prompt_msgs, tokenize=False,
                                                        add_generation_prompt=True)
            full_text = tokenizer.apply_chat_template(list(row["messages"]), tokenize=False,
                                                      add_generation_prompt=False)
            prompt_text = direct_reply_prefix(prompt_text, full_text=full_text)
            if not full_text.startswith(prompt_text):
                raise Refused(f"{where}: the chat template does not render the prompt as a "
                              "prefix of the full text; unroll the rows first")
            full_ids = tokenizer(full_text, add_special_tokens=False)["input_ids"]
            prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
            completion_ids = full_ids[len(prompt_ids):]
            if eos is not None and (not completion_ids or completion_ids[-1] != eos):
                completion_ids = completion_ids + [eos]
            head = {"prompt_ids": prompt_ids, "completion_ids": completion_ids}
        elif "text" in row:
            ids = tokenizer(str(row["text"]), add_special_tokens=False)["input_ids"]
            if eos is not None and (not ids or ids[-1] != eos):
                ids = ids + [eos]
            head = {"prompt_ids": [], "completion_ids": ids}
        else:
            raise Refused(f"{where}: rows must carry \"messages\" or \"text\"")
        if not head["completion_ids"]:
            raise Refused(f"{where}: nothing to train on")
        overflow = len(head["prompt_ids"]) + len(head["completion_ids"]) - seq_len
        if overflow > 0:
            if overflow <= len(head["prompt_ids"]):
                head["prompt_ids"] = head["prompt_ids"][overflow:]
            else:
                head["completion_ids"] = head["completion_ids"][:-(overflow - len(head["prompt_ids"]))]
                head["prompt_ids"] = []
            if not head["completion_ids"]:
                raise Refused(f"{where}: longer than seq_len {seq_len} with no room left")
        group = row.get("group")
        if group is not None and not (isinstance(group, str) and group):
            raise Refused(f"{where}: group must be a non-empty string when present")
        head.update(group=group, node_id=row.get("id") if group else None, row=index)
        if group and not (isinstance(head["node_id"], str) and head["node_id"]):
            raise Refused(f"{where}: a grouped row needs its attempt \"id\"")
        examples.append(head)
    return examples


def _example_tensors(example: Mapping, device) -> dict:
    ids = example["prompt_ids"] + example["completion_ids"]
    return {"ids": torch.tensor([ids], dtype=torch.long, device=device),
            "start": len(example["prompt_ids"]), "count": len(example["completion_ids"])}


def make_loss_fns(device):
    """Two scorers over one example's supervised tokens: the training loss
    (weighted mean cross-entropy, plus a contrast coefficient times the
    length-normalized log-prob) and the bare mean log-prob the listwise pass
    scores candidates with. ``fit`` divides the window's accumulated gradients
    by the total weighted token count, so a heavy candidate moves the step
    exactly as much as its weight says."""

    def score(model, example):
        batch = example["tensors"]
        ids = batch["ids"]
        # The final prompt row predicts the first completion token. For
        # unprompted text start at row zero (no target precedes token zero).
        # Softmax is independent across rows, so trim before the FP32 cast
        # and log-softmax rather than masking the gathered scores afterward.
        first = max(batch["start"] - 1, 0)
        logits = model(input_ids=ids).logits[:, first:-1].float()
        targets = ids[:, first + 1:]
        token_lp = torch.log_softmax(logits, dim=-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        return token_lp, batch["count"]

    def train_loss(model, example):
        supervised, count = score(model, example)
        nll = -supervised.mean()
        weight = float(example.get("weight", 1.0))
        loss = weight * nll + float(example.get("contrast_coeff", 0.0)) * nll
        return loss, weight * count

    return train_loss, score


def plan_windows(examples: Sequence[Mapping], batch: int) -> list[list[Mapping]]:
    """Pack optimizer windows in two linear passes over encoded examples.

    A group is placed at its first occurrence, with its rows still in file
    order. It must fit wholly in one window for the listwise softmax.
    """
    groups: dict[str, list[Mapping]] = {}
    for example in examples:
        group = example["group"]
        if group is not None:
            groups.setdefault(group, []).append(example)

    windows: list[list[Mapping]] = []
    current: list[Mapping] = []
    for example in examples:
        group = example["group"]
        if group is None:
            block = (example,)
        else:
            block = groups.pop(group, None)
            if block is None:
                continue
            if len(block) > batch:
                raise Refused(f"group {group!r} has {len(block)} candidates, more than "
                              f"the window of {batch}; raise --batch")
        if current and len(current) + len(block) > batch:
            windows.append(current)
            current = []
        current.extend(block)
    if current:
        windows.append(current)
    return windows


def expand_windows(windows: Sequence[Sequence[Mapping]], epochs: float, cap: int | None) -> list:
    """Materialize just the requested prefix of whole and fractional epochs."""
    if not 0 < epochs:
        raise Refused(f"epochs must be above 0, got {epochs}")
    if cap is not None and cap <= 0:
        raise Refused(f"--steps must be above 0, got {cap}")
    size = len(windows)
    if size == 0:
        return []
    count = epochs * size
    if cap is not None:
        count = min(count, cap)
    whole, tail = divmod(max(int(count), 1), size)
    out = list(windows) * whole if whole else []
    out.extend(windows[:tail])
    return out


@dataclass
class Credit:
    """Path-credit tables and the listwise settings a fit() call uses."""

    tables: Mapping[str, path_credit.GroupCredit] = field(default_factory=dict)
    tau: float = 10.0
    contrast: float = 1.0

    def prepare_window(self, model, window: Sequence[Mapping], score: Callable,
                       device) -> list[dict]:
        """Fill in per-candidate weights and contrast coefficients for one
        window. Grouped rows first get a no-gradient scoring pass so the
        listwise coefficients are computed once for the whole group; they are
        constants by the time gradients flow (``path_credit.listwise_coefficients``
        documents the identity that makes the gradient exact)."""
        prepared: list[dict] = []
        groups: dict[str, list[dict]] = {}
        for example in window:
            item = dict(example)
            item["tensors"] = _example_tensors(example, device)
            if example["group"] is None:
                item["weight"], item["contrast_coeff"] = 1.0, 0.0
            else:
                groups.setdefault(example["group"], []).append(item)
            prepared.append(item)
        for name, members in groups.items():
            table = self.tables.get(name)
            if table is None:
                raise Refused(f"group {name!r} has no path-credit record in this corpus")
            scores = {}
            for member in members:
                if member["node_id"] not in table.nodes:
                    raise Refused(f"group {name!r}: attempt {member['node_id']!r} is not in "
                                  "its path-credit records")
                with torch.no_grad():
                    supervised, _count = score(model, member)
                scores[member["node_id"]] = float(supervised.mean())
            coefficients = path_credit.listwise_coefficients(scores, table, self.tau, self.contrast)
            for member in members:
                member["weight"] = table.weights.get(member["node_id"], 0.0)
                member["contrast_coeff"] = coefficients.get(member["node_id"], 0.0)
        return prepared


# ---- the optimizer loop --------------------------------------------------------------------

def fit(model: torch.nn.Module, params: Sequence[torch.nn.Parameter], windows: Sequence[Sequence[Mapping]],
        credit: Credit, train_loss: Callable, score: Callable, *, lr: float, warmup: int,
        schedule: str, weight_decay: float, clip: float, seed: int, gen8: bool,
        fused_factors: Sequence[tuple[torch.Tensor, torch.Tensor]] = ()) -> list[dict]:
    """One pass over the windows: a no-gradient scoring pass for grouped
    windows, one backward per example, gradient normalization by the window's
    weighted token count, clip, step. Runs in eval mode (see the module
    docstring). The optimizer is the Gen-8 default (``gated_erl.build_optimizer``)
    unless ``gen8`` is false, which builds plain AdamW with the reference
    paper's betas (0.9, 0.95)."""
    if not windows:
        raise Refused("no training windows")
    if schedule not in ("constant", "cosine"):
        raise Refused(f"schedule must be constant or cosine, got {schedule!r}")
    if not params:
        raise Refused("nothing to train")
    if gen8:
        import gated_erl
        opt = gated_erl.build_optimizer(params, gated_erl.Gen8TrainerConfig(
            learning_rate=lr, weight_decay=weight_decay))
    else:
        opt = torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.95), weight_decay=weight_decay)
    total = len(windows)
    warmup = min(max(int(warmup), 0), total)

    def factor(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        if schedule == "constant":
            return 1.0
        span = max(total - warmup, 1)
        return 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / span))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, factor)
    torch.manual_seed(seed)
    model.eval()
    device = next(iter(params)).device
    history = []
    accumulator = None
    if fused_factors:
        from fused_lora_backward import GradientWindow

        accumulator = GradientWindow(fused_factors)
    for step, window in enumerate(windows):
        prepared = credit.prepare_window(model, window, score, device)
        if step == 0:
            check_forward_determinism(model, train_loss, prepared[0])
        opt.zero_grad(set_to_none=True)
        tokens = 0.0
        window_loss = 0.0
        deferred_losses = []
        with accumulator if accumulator is not None else nullcontext():
            for item in prepared:
                if item["weight"] == 0.0 and item["contrast_coeff"] == 0.0:
                    continue
                loss, count = train_loss(model, item)
                if accumulator is None:
                    if not torch.isfinite(loss):
                        raise Refused(f"window {step}: non-finite loss")
                    window_loss += float(loss.detach()) * count
                else:
                    # Don't synchronize the CUDA stream on every microbatch.
                    # The window still cannot reach opt.step() with bad loss.
                    deferred_losses.append(loss.detach() * count)
                loss.backward()
                tokens += count
        if tokens <= 0.0:
            raise Refused(f"window {step}: every candidate has zero weight")
        if deferred_losses:
            window_loss = float(torch.stack(deferred_losses).sum())
            if not math.isfinite(window_loss):
                raise Refused(f"window {step}: non-finite loss")
        for p in params:
            if p.grad is not None:
                p.grad.div_(tokens)
        norm = torch.nn.utils.clip_grad_norm_(params, clip)
        if not torch.isfinite(norm):
            raise Refused(f"window {step}: non-finite gradient norm {float(norm)}")
        opt.step()
        sched.step()
        history.append({"step": step, "loss": window_loss / tokens,
                        "grad_norm": float(norm), "lr": sched.get_last_lr()[0]})
        if step % 10 == 0 or step + 1 == total:
            log(f"step {step + 1}/{total} loss {history[-1]['loss']:.4f} "
                f"norm {history[-1]['grad_norm']:.3f}")
    return history


def check_forward_determinism(model: torch.nn.Module, train_loss: Callable, example: Mapping) -> None:
    """Two forwards must agree exactly: the listwise contrast scores every
    candidate in a separate pass, and a stochastic forward would make the
    coefficients wrong rather than approximate."""
    first, _ = train_loss(model, example)
    second, _ = train_loss(model, example)
    if not torch.equal(first.detach(), second.detach()):
        raise Refused("two forwards of the same example disagree; the listwise "
                      "pass needs deterministic forwards")


# ---- the Fisher pass -----------------------------------------------------------------------

def activation_fisher(model: torch.nn.Module, adapter: Adapter, examples: Sequence[Mapping],
                      train_loss: Callable) -> tuple[dict[str, torch.Tensor], dict]:
    """Per-example squared gradients of the update directions, in FP32, one
    backward per example. Each module must run exactly once per forward; a
    module the model calls twice would square a summed gradient and silently
    misrank the mask. The Fisher lives on the CPU, so it never competes with
    the model for VRAM."""
    if not examples:
        raise Refused("the Fisher pass needs at least one example")
    wraps = [w for w in adapter.wraps.values() if w.trainable]
    if not wraps:
        raise Refused("no trainable adapter to measure")
    checkpointing = bool(getattr(model, "is_gradient_checkpointing", False))
    if checkpointing and hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()
    model.eval()
    fisher = {w.name: torch.zeros(w.b.shape[0], w.a.shape[1], dtype=torch.float32)
              for w in wraps}
    try:
        for index, example in enumerate(examples):
            for w in wraps:
                w.calls = 0
                if w.fused:
                    # Hook-owned leaves aren't model parameters; the fused
                    # trainer can arrive here with a published optimizer window.
                    w.a.grad = w.b.grad = None
            model.zero_grad(set_to_none=True)
            loss, _count = train_loss(model, example)
            if not torch.isfinite(loss):
                raise Refused(f"Fisher example {index}: non-finite loss")
            loss.backward()
            doubled = [(w.name, w.calls) for w in wraps if w.calls != 1]
            if doubled:
                raise Refused(f"Fisher example {index}: {doubled[:3]} did not run exactly once "
                              "per forward; per-example Fisher needs one call per module "
                              "(weight tying must stay out of the pass)")
            for w in wraps:
                if w.a.grad is None or w.b.grad is None:
                    continue  # never reached by this example: stays a missing measurement
                grad_w = (w.b.grad @ w.a.grad) * w.scale
                fisher[w.name] += grad_w.to(torch.float32).square().cpu()
        fisher = {name: tensor / len(examples) for name, tensor in fisher.items()}
    finally:
        model.zero_grad(set_to_none=True)
        for w in wraps:
            if w.fused:
                w.a.grad = w.b.grad = None
        if checkpointing and hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable()
    for name, tensor in fisher.items():
        if not torch.isfinite(tensor).all():
            raise Refused(f"{name}: Fisher is not finite")
    measured = [name for name, tensor in fisher.items() if bool((tensor > 0).any())]
    meta = {"examples": len(examples), "modules": len(wraps), "measured": len(measured),
            "unmeasured": sorted(set(fisher) - set(measured)),
            "estimator": "per-example squared gradient of the adapter directions, "
                         "mean over examples, FP32"}
    log(f"Fisher: {meta['measured']}/{meta['modules']} modules measured on {len(examples)} examples")
    return fisher, meta


def save_fisher(fisher: Mapping[str, torch.Tensor], out: Path) -> Path:
    from safetensors.torch import save_file

    out.parent.mkdir(parents=True, exist_ok=True)
    save_file({name: tensor.contiguous() for name, tensor in fisher.items()},
              str(out), metadata={"format": "pt", "schema": SCHEMA})
    return out


# ---- model loading -------------------------------------------------------------------------

def load_model(path: Path, *, dtype: str, nf4: bool, device: str, grad_checkpoint: bool):
    from transformers import AutoModelForCausalLM

    kwargs: dict[str, Any] = {"dtype": getattr(torch, dtype), "device_map": device}
    if nf4:
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=getattr(torch, dtype), bnb_4bit_use_double_quant=True)
    try:
        model = AutoModelForCausalLM.from_pretrained(str(path), **kwargs)
    except (ValueError, KeyError) as error:
        from transformers import AutoModelForImageTextToText

        log(f"AutoModelForCausalLM refused {path.name} ({type(error).__name__}); "
            "trying the image-text-to-text head")
        model = AutoModelForImageTextToText.from_pretrained(str(path), **kwargs)
    model.config.use_cache = False
    if grad_checkpoint and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return model


def _tokenizer(path: Path):
    from transformers import AutoTokenizer

    try:
        tok = AutoTokenizer.from_pretrained(str(path))
    except (ValueError, OSError):
        tok = AutoTokenizer.from_pretrained(str(path), subfolder="tokenizer-compat")
    if tok.pad_token is None and getattr(tok, "eos_token_id", None) is not None:
        tok.pad_token = tok.eos_token
    return tok


def _device_of(model) -> torch.device:
    return next(model.parameters()).device


# ---- stage drivers -------------------------------------------------------------------------

def _shared_flags(args) -> dict:
    return {"rank": args.rank, "alpha": args.alpha, "target_modules": args.target_modules,
            "lora_mode": args.lora_mode,
            "batch": args.batch, "lr": args.lr, "warmup": args.warmup, "schedule": args.schedule,
            "weight_decay": args.weight_decay, "clip": args.clip, "seed": args.seed,
            "seq_len": args.seq_len, "gen8_optimizer": args.gen8_optimizer,
            "tau": args.tau, "contrast": args.contrast, "device": args.device,
            "grad_checkpoint": args.grad_checkpoint, "nf4": args.nf4, "dtype": args.dtype,
            **({"fused_lora": True, "lora_recompute_rank": args.lora_recompute_rank} if args.fused_lora else {})}


def _run_stage(model, rows, args, tokenizer_source: Path, epochs: float,
               cap: int | None, out: Path, stage: str) -> tuple[Adapter, Path, dict]:
    tokenizer = _tokenizer(tokenizer_source)
    examples = encode_rows(tokenizer, rows, args.seq_len)
    grouped = [{k: row[k] for k in ("id", "group", "parents", "outcome", "score") if k in row}
               for row in rows if row.get("group") is not None]
    tables = path_credit.compile_path_credit(grouped) if grouped else {}
    targets = args.target_modules
    if targets is None:
        targets = peft_targets(model, args.lora_mode, DEFAULT_TARGETS)
    adapter = attach_lora(model, rank=args.rank, alpha=args.alpha,
                          target_modules=targets, seed=args.seed, fused=args.fused_lora,
                          recompute_rank=args.lora_recompute_rank)
    train_loss, score = make_loss_fns(_device_of(model))
    windows = expand_windows(plan_windows(examples, args.batch), epochs, cap)
    history = fit(model, adapter.parameters(), windows,
                  Credit(tables, args.tau, args.contrast), train_loss, score,
                  lr=args.lr, warmup=args.warmup, schedule=args.schedule,
                  weight_decay=args.weight_decay, clip=args.clip, seed=args.seed,
                  gen8=args.gen8_optimizer, fused_factors=adapter.fused_factors())
    adapter_dir = adapter.save(out)
    receipt = {"schema": SCHEMA, "stage": stage, "steps": len(history),
               "history_tail": history[-5:], "targets": len(adapter.wraps),
               "fused_lora": args.fused_lora, "lora_recompute_rank": args.lora_recompute_rank,
               "groups": {name: table.summary() for name, table in tables.items()}}
    (out / "train_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    log(f"{stage} adapter written to {out}")
    return adapter, adapter_dir, receipt


def cmd_catalyst(args) -> int:
    post = Path(args.post)
    rows = read_jsonl(Path(args.corpus))
    epochs = args.epochs if args.epochs is not None else 1.0
    recipe = {"stage": "catalyst", "corpus_sha256": sha256_file(Path(args.corpus)),
              "epochs": epochs, "steps": args.steps, **_shared_flags(args)}
    cache = CatalystCache(Path(args.cache))

    def build(work: Path) -> None:
        model = load_model(post, dtype=args.dtype, nf4=args.nf4, device=args.device,
                           grad_checkpoint=args.grad_checkpoint)
        try:
            _run_stage(model, rows, args, post, epochs=epochs, cap=args.steps, out=work, stage="catalyst")
        finally:
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    entry = cache.get_or_build(post, recipe, build)
    log(f"catalyst adapter at {entry}")
    print(json.dumps({"catalyst": str(entry)}))
    return 0


def cmd_task(args) -> int:
    post = Path(args.post)
    out = Path(args.out)
    rows = read_jsonl(Path(args.corpus))
    retained_rows = read_jsonl(Path(args.retained)) if args.retained else None

    if not args.catalyst_adapter:
        raise Refused("task needs --catalyst-adapter (the catalyst stage prints its path)")
    catalyst_dir = Path(args.catalyst_adapter)
    if not catalyst_dir.is_dir():
        raise Refused(f"{catalyst_dir}: no such adapter directory")
    # A bad post-step argument must not cost a training run first.
    if not 0.0 < args.rho <= 1.0:
        raise Refused(f"rho must be above 0 and at most 1, got {args.rho}")
    lambdas = _lambdas(args.lambdas)
    if args.fisher_file and not Path(args.fisher_file).is_file():
        raise Refused(f"{args.fisher_file}: no such Fisher file")

    sim = out / "sim"
    simulate_dir(post, catalyst_dir, sim)
    log(f"theta_sim written to {sim}")

    model = load_model(sim, dtype=args.dtype, nf4=args.nf4, device=args.device,
                       grad_checkpoint=args.grad_checkpoint)
    try:
        adapter, update_dir, _receipt = _run_stage(model, rows, args, sim,
                                                   epochs=args.epochs if args.epochs is not None else 2.0,
                                                   cap=args.steps, out=out / "adapter", stage="task")
        if args.fisher_file:
            fisher_path = Path(args.fisher_file)
            fisher_meta = {"source": str(fisher_path), "examples": None}
        else:
            retained_examples = encode_rows(_tokenizer(sim), retained_rows, args.seq_len)
            retained = [{**ex, "weight": 1.0, "contrast_coeff": 0.0,
                         "tensors": _example_tensors(ex, _device_of(model))}
                        for ex in retained_examples]
            train_loss, _score = make_loss_fns(_device_of(model))
            fisher, fisher_meta = activation_fisher(model, adapter, retained, train_loss)
            fisher_path = save_fisher(fisher, out / "fisher.safetensors")
            fisher_meta["source"] = "activation hooks on the finetuned simulated model"
    finally:
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    sim_ft = out / "sim-ft"
    simulate_dir(sim, update_dir, sim_ft)
    merged = out / "merged"
    from catalyst_merge import merge_dirs

    receipts = merge_dirs(post, sim, sim_ft, fisher_path, merged,
                          rho=args.rho, fisher_on=args.fisher_on, lambdas=lambdas)
    report = {
        "schema": SCHEMA, "post": str(post), "sim": str(sim), "sim_ft": str(sim_ft),
        "catalyst": str(catalyst_dir), "adapter": str(update_dir), "fisher": str(fisher_path),
        "fisher_meta": fisher_meta, "rho": args.rho, "fisher_on": args.fisher_on,
        "merged": receipts,
        "gate": "python3 scripts/four_axis_retention_gate.py --reference <ref jsons> "
                f"--candidate lambda-<v> {merged / 'lambda-<v>'} <eval jsons>",
    }
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"out": str(out), "lambdas": sorted(receipts)}))
    return 0


def _lambdas(values: Sequence[float] | None) -> list[float]:
    if not values:
        return list(LAMBDAS)
    out = [float(v) for v in values]
    if len(set(out)) != len(out) or not all(0 < v <= 1 for v in out):
        raise Refused(f"lambdas must be distinct and in (0, 1], got {out}")
    return out


# ---- CLI -----------------------------------------------------------------------------------

def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="command", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--post", required=True, help="the post-trained checkpoint directory")
    common.add_argument("--rank", type=int, default=64)
    common.add_argument("--alpha", type=float, default=128.0)
    common.add_argument("--lora-mode", choices=LORA_MODES, default="auto",
                        help="auto scopes hybrid models to full attention; all uses the legacy scope")
    common.add_argument("--target-modules", help="explicit target regex, overrides --lora-mode")
    common.add_argument("--batch", type=int, default=8, help="examples per optimizer window")
    common.add_argument("--lr", type=float, default=None, help="default 2e-4 catalyst / 1e-4 task")
    common.add_argument("--warmup", type=int, default=None)
    common.add_argument("--schedule", choices=("constant", "cosine"), default=None,
                        help="default constant catalyst / cosine task")
    common.add_argument("--weight-decay", type=float, default=0.01)
    common.add_argument("--clip", type=float, default=1.0)
    common.add_argument("--seed", type=int, default=10815)
    common.add_argument("--seq-len", type=int, default=2048)
    common.add_argument("--tau", type=float, default=10.0, help="listwise contrast temperature")
    common.add_argument("--contrast", type=float, default=1.0, help="listwise contrast weight")
    common.add_argument("--epochs", type=float, default=None, help="default 1 catalyst / 2 task")
    common.add_argument("--steps", type=int, default=None, help="cap on optimizer windows")
    common.add_argument("--dtype", default="bfloat16")
    common.add_argument("--nf4", action="store_true", help="load the base in 4-bit NF4")
    common.add_argument("--fused-lora", action="store_true",
                        help="single-device BF16 LoRA with fused FP32 gradient windows")
    common.add_argument("--lora-recompute-rank", action="store_true",
                        help="with --fused-lora, replay the rank projection instead of saving its activation")
    common.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    common.add_argument("--no-grad-checkpoint", dest="grad_checkpoint", action="store_false",
                        help="leave gradient checkpointing off (on by default for CUDA)")
    common.add_argument("--no-gen8-optimizer", dest="gen8_optimizer", action="store_false",
                        help="plain AdamW with betas (0.9, 0.95) instead of the Gen-8 optimizer")
    common.set_defaults(grad_checkpoint=True)

    p = sub.add_parser("catalyst", parents=[common], help="train (or reuse) the catalyst adapter")
    p.add_argument("--corpus", required=True, help="pretraining-like rows: {\"text\": ...}")
    p.add_argument("--cache", required=True,
                   help="the catalyst cache; the stage prints the entry's path")

    t = sub.add_parser("task", parents=[common], help="train on the new task, then the post-step")
    t.add_argument("--corpus", required=True, help="new-task rows; may carry attempt groups")
    t.add_argument("--retained", help="retained-skill rows for the Fisher pass")
    t.add_argument("--fisher-file", help="use this Fisher file instead of measuring")
    t.add_argument("--catalyst-adapter", required=True,
                   help="the catalyst adapter directory (the catalyst stage prints its path)")
    t.add_argument("--rho", type=float, default=0.2)
    t.add_argument("--fisher-on", choices=FISHER_ON, default="retained")
    t.add_argument("--lambdas", type=float, nargs="+", default=None)
    t.add_argument("--out", required=True)

    args = ap.parse_args(argv)
    if args.fused_lora and (args.nf4 or args.dtype != "bfloat16"):
        ap.error("--fused-lora needs native BF16 projections (--dtype bfloat16, no --nf4)")
    if args.lora_recompute_rank and not args.fused_lora:
        ap.error("--lora-recompute-rank needs --fused-lora")
    if args.lr is None:
        args.lr = 2e-4 if args.command == "catalyst" else 1e-4
    if args.schedule is None:
        args.schedule = "constant" if args.command == "catalyst" else "cosine"
    if args.warmup is None:
        args.warmup = 0 if args.schedule == "constant" else 5
    if args.command == "task" and (args.retained is None) == (args.fisher_file is None):
        ap.error("task needs exactly one of --retained and --fisher-file")
    try:
        return cmd_catalyst(args) if args.command == "catalyst" else cmd_task(args)
    except (Refused, path_credit.Refused, OSError, ValueError) as error:
        print(json.dumps({"refused": str(error)}))
        return REFUSE


if __name__ == "__main__":
    raise SystemExit(main())
