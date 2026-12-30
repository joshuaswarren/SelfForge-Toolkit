#!/usr/bin/env python3
"""Turnkey offline preference training — DPO and SimPO on the
{chosen, rejected} contrastive rows prepare_corpus.py understands, plus
DeepSeek-R1 reward shaping usable as RLVR rewards (Workbook #204).

Three pieces:

1. ``pairs_from_rows`` — extracts {prompt, chosen, rejected} triples from
   contrastive corpus rows ({"messages": [...], "chosen": [...],
   "rejected": [...]}) and flat {"prompt", "chosen", "rejected"} rows.
   Plain SFT rows carry no preference signal and are skipped.

2. ``dpo_loss`` (Rafailov et al., arXiv:2305.18290) and ``simpo_loss``
   (Meng et al., arXiv:2405.14734) — pure-torch offline objectives over
   summed sequence log-probs. DPO needs a frozen reference model; SimPO
   is reference-free and divides by completion length so a long chosen
   answer does not eat the whole margin.

3. DeepSeek-R1 (arXiv:2501.12948) rule rewards for RLVR:
   ``language_consistency_reward`` is the share of reasoning-block
   letters in the prompt's dominant script (R1 trained this to stop CoT
   language mixing); ``think_cap_reward`` decays once the think block
   passes a word cap; ``r1_format_reward`` checks the well-formed
   <think>…</think> + answer shape; ``shaped_reward`` combines them and
   imports cleanly without torch. ``--shape-weight`` folds the same
   chosen-minus-rejected margin into the offline objective.

Usage:
    python3 scripts/preference_train.py \
        --model /path/to/base --corpus /path/to/pairs.jsonl \
        --objective dpo --out /path/to/run
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import time
from collections import Counter
from pathlib import Path


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def _assistant_text(msgs) -> str:
    return "".join(m.get("content", "") for m in msgs)


def pairs_from_rows(rows) -> tuple[list[dict], int]:
    """Contrastive and flat-pair corpus rows -> preference triples.

    Returns (pairs, skipped). Each pair is
    {"prompt", "chosen", "rejected", "prompt_is_messages"} where prompt
    keeps the message list for chat-template rendering when the row had
    one; "chosen"/"rejected" are the assistant text of each branch."""
    pairs, skipped = [], 0
    for r in rows:
        if "messages" in r and r.get("chosen") and r.get("rejected"):
            pairs.append({
                "prompt": list(r["messages"]),
                "chosen": _assistant_text(r["chosen"]),
                "rejected": _assistant_text(r["rejected"]),
                "prompt_is_messages": True,
            })
        elif all(isinstance(r.get(k), str) for k in
                 ("prompt", "chosen", "rejected")):
            pairs.append({
                "prompt": r["prompt"],
                "chosen": r["chosen"],
                "rejected": r["rejected"],
                "prompt_is_messages": False,
            })
        else:
            skipped += 1
    return pairs, skipped


def load_pairs(corpus: Path) -> tuple[list[dict], int]:
    files = [corpus] if corpus.is_file() else sorted(corpus.glob("*.jsonl"))
    rows = []
    for f in files:
        for line in f.read_text().splitlines():
            if line.strip():
                rows.append(json.loads(line))
    pairs, skipped = pairs_from_rows(rows)
    log(f"{len(pairs)} pairs from {corpus} ({skipped} rows skipped)")
    return pairs, skipped


# ---------------------------------------------------------------- losses

def dpo_loss(pol_c, pol_r, ref_c, ref_r, beta: float = 0.1, margin=None):
    """DPO (arXiv:2305.18290): -log sigmoid(beta * ((pol-ref)_c - (pol-ref)_r)).

    ``margin`` is an optional detached per-pair target reward margin
    (e.g. the R1 shaping margin) the policy log-ratio must clear —
    subtracted inside the sigmoid, the Offset-DPO convention. Returns
    (loss, metrics) with detached "margin" (chosen - rejected rewards)
    and "acc"."""
    import torch

    logratios = (pol_c - ref_c) - (pol_r - ref_r)
    logits = beta * logratios
    if margin is not None:
        logits = logits - margin
    loss = -torch.nn.functional.logsigmoid(logits).mean()
    with torch.no_grad():
        metrics = {"margin": logratios.mean().item(),
                   "acc": (logits > 0).float().mean().item()}
    return loss, metrics


def simpo_loss(pol_c, pol_r, len_c, len_r, beta: float = 10.0,
               gamma: float = 0.5, margin=None):
    """SimPO (arXiv:2405.14734): reference-free, length-normalized.

    -log sigmoid(beta * (pol_c/len_c - pol_r/len_r) - gamma): the average
    per-token log-prob margin must clear the target margin gamma.
    """
    import torch

    avg_margin = pol_c / len_c.clamp(min=1) - pol_r / len_r.clamp(min=1)
    logits = beta * avg_margin - gamma
    if margin is not None:
        logits = logits - margin
    loss = -torch.nn.functional.logsigmoid(logits).mean()
    with torch.no_grad():
        metrics = {"margin": avg_margin.mean().item(),
                   "acc": (logits > 0).float().mean().item()}
    return loss, metrics


# ----------------------------------------------------- R1 reward shaping

_SCRIPT_RANGES = {
    "cjk": [(0x2E80, 0x2EFF), (0x3400, 0x4DBF), (0x4E00, 0x9FFF),
            (0xF900, 0xFAFF)],
    "hangul": [(0x1100, 0x11FF), (0xAC00, 0xD7AF)],
    "kana": [(0x3040, 0x30FF), (0x31F0, 0x31FF)],
    "cyrillic": [(0x0400, 0x04FF)],
    "arabic": [(0x0600, 0x06FF), (0x0750, 0x077F), (0x08A0, 0x08FF)],
    "hebrew": [(0x0590, 0x05FF)],
    "devanagari": [(0x0900, 0x097F)],
    "thai": [(0x0E00, 0x0E7F)],
    "latin": [(0x41, 0x5A), (0x61, 0x7A), (0xC0, 0x2AF),
              (0x1E00, 0x1EFF)],
}


def _script_of(ch: str) -> str | None:
    cp = ord(ch)
    for name, ranges in _SCRIPT_RANGES.items():
        for lo, hi in ranges:
            if lo <= cp <= hi:
                return name
    return None


def _script_counts(text: str) -> Counter:
    counts: Counter = Counter()
    for ch in text:
        s = _script_of(ch)
        if s is not None:
            counts[s] += 1
    return counts


def dominant_script(text: str) -> str | None:
    counts = _script_counts(text)
    return counts.most_common(1)[0][0] if counts else None


_THINK_RE = re.compile(r"<think>(.*?)</think>", re.S)


def think_contents(text: str) -> list[str]:
    return _THINK_RE.findall(text)


def _scored_region(completion: str) -> str:
    spans = think_contents(completion)
    return spans[0] if spans else completion


def language_consistency_reward(prompt: str, completion: str) -> float:
    """DeepSeek-R1 language consistency: the share of reasoning-block
    letters in the prompt's dominant script. With no think block the
    whole completion is scored. A completion with no letters scores 1.0 —
    nothing to be inconsistent with."""
    target = dominant_script(prompt) or "latin"
    counts = _script_counts(_scored_region(completion))
    total = sum(counts.values())
    return counts.get(target, 0) / total if total else 1.0


def think_cap_reward(completion: str, cap_words: int = 1024) -> float:
    """1.0 while the think block stays within ``cap_words``, linear decay
    to 0.0 at twice the cap. No think block scores 1.0 — the cap shapes
    reasoning length, not its presence (r1_format_reward owns presence)."""
    if cap_words <= 0:
        raise ValueError("cap_words must be positive")
    spans = think_contents(completion)
    if not spans:
        return 1.0
    n = max(len(s.split()) for s in spans)
    if n <= cap_words:
        return 1.0
    return max(0.0, (2 * cap_words - n) / cap_words)


def r1_format_reward(completion: str) -> float:
    """1.0 for the R1 reply shape: one leading <think>…</think> with
    non-empty reasoning and a non-empty answer after it."""
    spans = think_contents(completion)
    if len(spans) != 1 or not spans[0].strip():
        return 0.0
    head, _, tail = completion.partition("</think>")
    if head != "<think>" + spans[0] or "<think>" in tail or not tail.strip():
        return 0.0
    return 1.0


def shaped_reward(prompt: str, completion: str, cap_words: int = 1024,
                  w_format: float = 0.25, w_lang: float = 0.5,
                  w_cap: float = 0.25) -> float:
    """Weighted R1 shaping reward for RLVR: format + language consistency
    + think cap, normalized by total weight."""
    w = w_format + w_lang + w_cap
    if w <= 0:
        raise ValueError("reward weights must sum to a positive value")
    return (w_format * r1_format_reward(completion)
            + w_lang * language_consistency_reward(prompt, completion)
            + w_cap * think_cap_reward(completion, cap_words)) / w


def shaping_margin(prompt: str, chosen: str, rejected: str,
                   **kw) -> float:
    """shaped_reward(chosen) - shaped_reward(rejected) — the offline
    counterpart of the RLVR reward."""
    return shaped_reward(prompt, chosen, **kw) - shaped_reward(
        prompt, rejected, **kw)


def _prompt_text(pair: dict) -> str:
    p = pair["prompt"]
    if isinstance(p, list):
        return "\n".join(m.get("content", "") for m in p)
    return p


# ---------------------------------------------------------------- encode

def _encode(tokenizer, text: str) -> list[int]:
    return tokenizer(text, add_special_tokens=False)["input_ids"]


def encode_pair(tokenizer, pair: dict, max_prompt: int = 1024,
                max_completion: int = 1024) -> dict | None:
    """Tokenize one pair: prompt ids (chat template when the row carried
    messages) + completion ids per side with EOS appended. Prompt ids
    keep their tail (the question end), completions their head."""
    if pair["prompt_is_messages"]:
        prompt_text = tokenizer.apply_chat_template(
            pair["prompt"], tokenize=False, add_generation_prompt=True)
    else:
        prompt_text = pair["prompt"]
    prompt_ids = _encode(tokenizer, prompt_text)[-max_prompt:]
    if not prompt_ids:
        return None
    eos_id = getattr(tokenizer, "eos_token_id", None)
    out = {"prompt_ids": prompt_ids, "prompt_text": prompt_text}
    for key in ("chosen", "rejected"):
        ids = _encode(tokenizer, pair[key])
        if eos_id is not None:
            ids = ids + [eos_id]
        out[key + "_ids"] = ids[:max_completion]
        if not out[key + "_ids"]:
            return None
    return out


def _seq_logp(model, input_ids: list[int], n_completion: int, device):
    """Sum of per-token log-probs over the completion span."""
    import torch

    ids = torch.as_tensor([input_ids], dtype=torch.long, device=device)
    logits = model(ids).logits
    token_lp = torch.log_softmax(logits[:, :-1], dim=-1).gather(
        -1, ids[:, 1:].unsqueeze(-1)).squeeze(-1)
    return token_lp[0, -n_completion:].sum()


# ------------------------------------------------------------------ main

def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    h.update(p.read_bytes())
    return h.hexdigest()


def make_optimizer(named_parameters, args):
    """Build the training optimizer for ``--optimizer``.

    ``adamw`` is the historical default. ``rc-muon`` (scripts/rc_muon.py,
    Workbook #190) data-clocks every 2D trainable matrix while 1D
    parameters and embed/lm_head stay on the step-clocked AdamW
    companion; it is returned with a ``step(tokens)`` adapter so the loop
    passes the accumulation window's supervised-token count. ``wave-muon``
    (scripts/wave_muon.py, Workbook #286) is step-clocked, so its adapter
    ignores the token count.
    """
    import torch

    if args.optimizer == "rc-muon":
        import rc_muon
        opt = rc_muon.RCMuon(named_parameters, lr=args.muon_lr)

        def step(tokens: float) -> None:
            opt.step(tokens)

        return opt, step

    if args.optimizer == "wave-muon":
        import wave_muon
        opt = wave_muon.WaveMuon(named_parameters, lr=args.muon_lr)
        return opt, lambda _tokens: opt.step()

    params = [p for _, p in named_parameters if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr)
    return opt, lambda _tokens: opt.step()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--ref-model", default=None,
                    help="DPO reference; defaults to a frozen copy of --model")
    ap.add_argument("--corpus", required=True, help="file or dir of .jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--objective", choices=["dpo", "simpo"], default="dpo")
    ap.add_argument("--beta", type=float, default=None,
                    help="logit scale (default 0.1 dpo / 10.0 simpo)")
    ap.add_argument("--gamma", type=float, default=0.5,
                    help="simpo target reward margin")
    ap.add_argument("--shape-weight", type=float, default=0.0,
                    help="weight of the R1 shaping margin inside the sigmoid")
    ap.add_argument("--think-cap", type=int, default=1024,
                    help="think-block word cap for the shaping reward")
    ap.add_argument("--lora", type=int, default=16,
                    help="LoRA rank (0 = full fine-tune)")
    ap.add_argument("--lr", type=float, default=5e-7)
    ap.add_argument("--optimizer", choices=["adamw", "rc-muon", "wave-muon"],
                    default="adamw",
                    help="rc-muon: Workbook #190 data-clocked polar "
                    "optimizer; wave-muon: Workbook #286 wave-damped "
                    "spectral-orthogonal optimizer; both for the 2D "
                    "LoRA/trainable matrices")
    ap.add_argument("--muon-lr", type=float, default=2e-2,
                    help="polar learning rate for --optimizer rc-muon / "
                    "wave-muon")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--max-prompt", type=int, default=1024)
    ap.add_argument("--max-completion", type=int, default=1024)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=10815)
    args = ap.parse_args(argv)

    import torch

    device = args.device
    if device == "auto":
        device = ("cuda" if torch.cuda.is_available()
                  else "mps" if torch.backends.mps.is_available() else "cpu")

    pairs, skipped = load_pairs(Path(args.corpus))
    if not pairs:
        log("no preference pairs — nothing to train")
        return 1

    from transformers import AutoModelForCausalLM, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype="auto").to(device)
    if args.lora:
        from peft import LoraConfig, get_peft_model
        model = get_peft_model(model, LoraConfig(
            r=args.lora, lora_alpha=args.lora * 2,
            target_modules="all-linear"))
    model.train()

    ref = None
    if args.objective == "dpo":
        ref = AutoModelForCausalLM.from_pretrained(
            args.ref_model or args.model, torch_dtype="auto").to(device)
        ref.requires_grad_(False)
        ref.eval()

    beta = args.beta if args.beta is not None else (
        0.1 if args.objective == "dpo" else 10.0)
    rng = random.Random(args.seed)
    opt, opt_step = make_optimizer(model.named_parameters(), args)

    encoded = []
    for pair in pairs:
        enc = encode_pair(tokenizer, pair, args.max_prompt,
                          args.max_completion)
        if enc is None:
            skipped += 1
            continue
        enc["margin"] = args.shape_weight * shaping_margin(
            _prompt_text(pair), pair["chosen"], pair["rejected"],
            cap_words=args.think_cap)
        encoded.append(enc)
    log(f"{len(encoded)} pairs encoded ({skipped} skipped), "
        f"objective={args.objective} beta={beta:g} device={device}")

    def lp(enc, name, m=model):
        ids = enc["prompt_ids"] + enc[name + "_ids"]
        return _seq_logp(m, ids, len(enc[name + "_ids"]), device)

    history = []
    for epoch in range(args.epochs):
        rng.shuffle(encoded)
        losses, accs, margins = [], [], []
        opt.zero_grad()
        window_tokens = 0
        for i, enc in enumerate(encoded):

            if args.objective == "dpo":
                if epoch == 0:
                    with torch.no_grad():
                        enc["ref_logps"] = (lp(enc, "chosen", ref), lp(enc, "rejected", ref))
                ref_c, ref_r = enc["ref_logps"]
                loss, m = dpo_loss(
                    lp(enc, "chosen"), lp(enc, "rejected"),
                    ref_c, ref_r, beta, enc["margin"])
            else:
                loss, m = simpo_loss(
                    lp(enc, "chosen"), lp(enc, "rejected"),
                    torch.as_tensor(float(len(enc["chosen_ids"])),
                                    device=device),
                    torch.as_tensor(float(len(enc["rejected_ids"])),
                                    device=device),
                    beta, args.gamma, enc["margin"])
            (loss / args.grad_accum).backward()
            losses.append(loss.item())
            accs.append(m["acc"])
            margins.append(m["margin"])
            window_tokens += len(enc["chosen_ids"]) + len(enc["rejected_ids"])
            if (i + 1) % args.grad_accum == 0 or i + 1 == len(encoded):
                opt_step(window_tokens)
                opt.zero_grad()
                window_tokens = 0
        row = {"epoch": epoch, "loss": sum(losses) / len(losses),
               "acc": sum(accs) / len(accs),
               "margin": sum(margins) / len(margins)}
        history.append(row)
        log(json.dumps(row, sort_keys=True))

    out = Path(args.out)
    save_dir = out / ("adapter" if args.lora else "model")
    save_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(save_dir)
    tokenizer.save_pretrained(out)
    report = {
        "model": args.model,
        "ref_model": args.ref_model or args.model
        if args.objective == "dpo" else None,
        "objective": args.objective,
        "beta": beta,
        "gamma": args.gamma if args.objective == "simpo" else None,
        "shape_weight": args.shape_weight,
        "think_cap": args.think_cap,
        "lora": args.lora,
        "lr": args.lr,
        "pairs_in": len(pairs),
        "skipped": skipped,
        "encoded": len(encoded),
        "history": history,
        "files": {str(p.relative_to(out)): sha256_file(p)
                  for p in sorted(out.rglob("*")) if p.is_file()
                  and p.name != "report.json"},
    }
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    log(f"saved to {save_dir} + report.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
