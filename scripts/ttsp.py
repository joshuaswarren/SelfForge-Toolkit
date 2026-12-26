#!/usr/bin/env python3
"""Stage-0 test-time self-pretraining (TTSP) and the held-out-perplexity gate that precedes RL.

Source: Xiang, Khalifa, Wu, Gandhi, Haber, Kumar, "Self-Pretraining at Test Time Enables
Self-Improvement" (violetxi.github.io/self-pretraining). An already post-trained model explores an
environment, writes documents about it, and trains on those documents by plain next-token prediction
(no chat template, no task prompt), with a small down-weighted replay loss on its own agentic
trajectories:

    L(theta) = L_NTP(theta; D_TTSP) + beta * L_replay(theta; pi_base)

The paper reports that (a) only agent-WRITTEN documents help; raw environment text and raw tool
observations at the same token budget do not, (b) a few million document tokens can hurt and the gain
becomes log-linear past ~10M, (c) replay keeps tool calling intact when the eval uses tools, and
(d) perplexity on held-out documents after TTSP tracks downstream quiz and RL performance.

This module is the data and gate side of that stage; it does not train. It provides

  * corpus building   -- ``build_corpus``: agent-written docs only, exact-duplicate removal, and a
                         lineage-grouped train / held-out split so a held-out document is never a
                         rewrite of a training document; docs that name a held-out RL task are dropped;
  * the objective     -- ``ttsp_loss`` / ``next_token_nll`` / ``mix_batches`` (document tokens plus
                         beta-weighted replay tokens, padding-masked, float32 log-softmax);
  * held-out perplexity -- ``heldout_perplexity``: token-weighted, engine-agnostic (any
                         ``nll_fn(text) -> per-token NLL``), with a Hugging Face scorer;
  * the pre-RL gate   -- ``ttsp_gate``: PASS only if the same held-out set was scored before and
                         after, perplexity fell by the required margin, enough document tokens were
                         trained on, replay stayed in range and the replay-format held-out loss did not
                         regress. Missing evidence fails; nothing is "passed because unchecked".

The gate is necessary, not sufficient: the paper's perplexity-to-RL relation is a trend across
checkpoints of one run, not a guarantee for any single checkpoint.

CLI:
    ttsp.py build --docs DIR|FILE.jsonl --out OUT [--held-out-task-ids F] [--heldout-frac 0.1]
    ttsp.py ppl   --model DIR --heldout OUT/heldout.jsonl --out ppl.json [--max-len 2048]
    ttsp.py gate  --base base.json --tuned tuned.json --manifest OUT/manifest.json \\
                  [--base-replay b.json --tuned-replay t.json | --no-replay-guard] --out gate.json
    ttsp.py check-gate gate.json     # exit 0 iff a self-consistent PASS (used by gen5_train.sh)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

CORPUS_SCHEMA = "ttsp-corpus/1"
PPL_SCHEMA = "ttsp-ppl/1"
GATE_SCHEMA = "ttsp-gate/1"

TRAIN_KINDS = frozenset({"agent_written"})
RAW_KINDS = frozenset({"raw_document", "raw_observation"})

# Paper ranges (CS312 / Calderwood & Harkness / Equational Theories runs).
BETA_RANGE = (0.01, 0.2)
REPLAY_FRAC_RANGE = (0.10, 0.30)
PAPER_MIN_TRAIN_TOKENS = 10_000_000  # gains become log-linear past ~10M; fewer can hurt


class TtspError(ValueError):
    """Bad input to the TTSP stage; always fatal, never coerced."""


# ----------------------------------------------------------------- config

@dataclass(frozen=True)
class TtspConfig:
    """Training-side knobs; ``validate`` pins them to the paper's reported ranges."""
    beta: float = 0.1                 # replay loss weight
    replay_token_frac: float = 0.10   # share of each batch's tokens that are replay
    heldout_frac: float = 0.10        # share of lineage GROUPS held out
    seed: int = 10815

    def validate(self) -> TtspConfig:
        lo, hi = BETA_RANGE
        if not lo <= self.beta <= hi:
            raise TtspError(f"beta {self.beta} outside the paper range [{lo}, {hi}]")
        lo, hi = REPLAY_FRAC_RANGE
        if not lo <= self.replay_token_frac <= hi:
            raise TtspError(
                f"replay_token_frac {self.replay_token_frac} outside [{lo}, {hi}]")
        if not 0.0 < self.heldout_frac < 0.5:
            raise TtspError("heldout_frac must be in (0, 0.5)")
        return self


# ----------------------------------------------------------------- corpus

@dataclass
class Doc:
    doc_id: str
    text: str
    kind: str = "agent_written"
    parents: tuple = ()               # doc ids (or external source ids) it was written from
    meta: dict = field(default_factory=dict)


def approx_tokens(text: str) -> int:
    """chars/4. Recorded as ``token_count_method`` in every receipt that uses it."""
    return max(1, math.ceil(len(text) / 4))


def _norm_text_hash(text: str) -> str:
    norm = re.sub(r"\s+", " ", text).strip()
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


class _UF:
    def __init__(self):
        self.p: dict = {}

    def find(self, x):
        self.p.setdefault(x, x)
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)   # root = smallest id: stable under reordering


def lineage_groups(docs: list[Doc]) -> dict[str, str]:
    """doc_id -> group key. Docs sharing a parent or linked by a parent chain share a group.

    The held-out split is taken over groups, so a held-out document can never be a rewrite of
    (or share a source with) a training document: without this, the perplexity gate would measure
    memorisation of the shared source, not generalisation to the environment. Exact-duplicate
    text needs no grouping: ``build_corpus`` keeps one copy and drops the rest.
    """
    uf = _UF()
    for d in docs:
        uf.find(d.doc_id)
        for p in d.parents:
            uf.union(d.doc_id, str(p))
    return {d.doc_id: uf.find(d.doc_id) for d in docs}


def _is_heldout_group(group: str, seed: int, frac: float) -> bool:
    h = hashlib.sha256(f"{seed}:{group}".encode()).digest()
    return int.from_bytes(h[:8], "big") / 2**64 < frac


def doc_set_hash(docs) -> str:
    """Identity of a held-out set: ids AND text, so two scorings are comparable only on the same docs."""
    items = sorted((d.doc_id, hashlib.sha256(d.text.encode("utf-8")).hexdigest())
                   for d in docs)
    return hashlib.sha256(json.dumps(items).encode()).hexdigest()


def audit_isolation(docs: list[Doc], held_out_task_ids) -> list[tuple[str, str]]:
    """(doc_id, task_id) for every doc whose text names a held-out RL/eval task id."""
    ids = sorted({str(t) for t in held_out_task_ids if str(t)})
    if not ids:
        return []
    # re only factors a prefix common to ALL alternatives, so one alternation
    # over heterogeneous ids tries every alternative at every offset (measured
    # 15x-43x slower than the pre-change scan on mixed suites). Key the ids by
    # their first k characters instead: a bucket's own alternation shares that
    # literal prefix, and a bucket whose k-prefix does not occur in the text
    # cannot contain a match, so it is skipped by a C-speed ``in`` check before
    # any regex runs. Every id has at least k characters, so an occurrence of
    # an id implies its bucket prefix occurs at the same offset - the gate can
    # never lose a match, and two different k-prefixes cannot both match at one
    # offset, so confirming ``startswith`` over the bucket's own ids keeps the
    # overlap semantics of the old two-level confirm exact.
    k = min(8, min(len(t) for t in ids))
    buckets: dict[str, list[str]] = {}
    for t in ids:
        buckets.setdefault(t[:k], []).append(t)
    compiled = [(p, re.compile("(?=(" + "|".join(re.escape(t) for t in ts) + "))"))
                for p, ts in buckets.items()]
    leaks: list[tuple[str, str]] = []
    for d in docs:
        text = d.text
        found: set[str] = set()
        for prefix, pattern in compiled:
            if prefix not in text:
                continue
            for m in pattern.finditer(text):
                i = m.start()
                for t in buckets[prefix]:
                    if text.startswith(t, i):
                        found.add(t)
        if found:
            leaks += [(d.doc_id, t) for t in ids if t in found]
    return leaks


def build_corpus(docs: list[Doc], config: TtspConfig, *, held_out_task_ids=(),
                 count_tokens=approx_tokens, token_count_method: str = "chars/4"
                 ) -> tuple[list[Doc], list[Doc], dict]:
    """Return (train, heldout, manifest). Raw-text kinds are refused, never filtered silently.

    Of exact-duplicate texts the lowest doc_id survives and decides the side.
    """
    config.validate()
    if not docs:
        raise TtspError("build_corpus got no documents")
    seen: set = set()
    for d in docs:
        if d.doc_id in seen:
            raise TtspError(f"duplicate doc_id {d.doc_id!r}")
        seen.add(d.doc_id)
        if d.kind in RAW_KINDS:
            raise TtspError(
                f"doc {d.doc_id!r} kind={d.kind!r}: raw environment text is not a TTSP "
                f"training source (paper: it does not beat the base model); rewrite it as "
                f"agent-written documents first")
        if d.kind not in TRAIN_KINDS:
            raise TtspError(f"doc {d.doc_id!r} has unknown kind {d.kind!r}")
        if not d.text.strip():
            raise TtspError(f"doc {d.doc_id!r} is empty")

    leaks = audit_isolation(docs, held_out_task_ids)
    leaked_ids = {i for i, _ in leaks}
    groups = lineage_groups(docs)
    # Group membership is computed BEFORE any drop so a dropped doc's group still
    # propagates its split to the survivors.
    held_groups = {g for g in set(groups.values())
                   if _is_heldout_group(g, config.seed, config.heldout_frac)}

    train, heldout, dups = [], [], 0
    kept_hash: set = set()
    for d in sorted(docs, key=lambda x: x.doc_id):
        if d.doc_id in leaked_ids:
            continue
        h = _norm_text_hash(d.text)
        if h in kept_hash:
            dups += 1
            continue
        kept_hash.add(h)
        (heldout if groups[d.doc_id] in held_groups else train).append(d)

    tt = sum(count_tokens(d.text) for d in train)
    ht = sum(count_tokens(d.text) for d in heldout)
    train_hashes = {_norm_text_hash(d.text) for d in train}
    train_groups = {groups[d.doc_id] for d in train}
    held_groups_used = {groups[d.doc_id] for d in heldout}
    manifest = {
        "schema": CORPUS_SCHEMA, "seed": config.seed, "heldout_frac": config.heldout_frac,
        "beta": config.beta, "replay_token_frac": config.replay_token_frac,
        "token_count_method": token_count_method,
        "n_input": len(docs), "n_train": len(train), "n_heldout": len(heldout),
        "n_duplicates_dropped": dups, "n_task_leak_dropped": len(leaked_ids),
        "n_task_ids_audited": len({str(t) for t in held_out_task_ids if str(t)}),
        "task_leaks": [list(x) for x in leaks],
        "train_tokens": tt, "heldout_tokens": ht,
        "n_groups_train": len(train_groups), "n_groups_heldout": len(held_groups_used),
        "split_disjoint": (not (train_groups & held_groups_used)
                           and not (train_hashes & {_norm_text_hash(d.text) for d in heldout})),
        "heldout_doc_set_hash": doc_set_hash(heldout),
        "train_doc_ids": [d.doc_id for d in train],
        "heldout_doc_ids": [d.doc_id for d in heldout],
    }
    return train, heldout, manifest


def docs_from_jsonl(path: Path) -> list[Doc]:
    out = []
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            r = json.loads(line)
            out.append(Doc(doc_id=str(r["doc_id"]), text=r["text"],
                           kind=r.get("kind", "agent_written"),
                           parents=tuple(str(p) for p in r.get("parents", ())),
                           meta={k: v for k, v in r.items()
                                 if k not in ("doc_id", "text", "kind", "parents")}))
        except (KeyError, TypeError, json.JSONDecodeError) as e:
            raise TtspError(f"{path}:{n}: bad document row ({e})") from e
    return out


def docs_from_dir(root: Path, suffixes=(".md", ".txt")) -> list[Doc]:
    """One agent-written doc per file; doc_id = path relative to ``root``."""
    root = Path(root)
    return [Doc(doc_id=str(p.relative_to(root)), text=p.read_text(encoding="utf-8"))
            for p in sorted(root.rglob("*")) if p.is_file() and p.suffix in suffixes]


# -------------------------------------------------------------- objective

def next_token_nll(logits, input_ids, attention_mask=None):
    """Per-token NLL of ``input_ids[:, 1:]`` under ``logits[:, :-1]``; returns (nll, mask) [B, T-1].

    Plain next-token prediction on text: no chat template and no prompt mask. Padding (and
    only padding) is masked. log-softmax runs in float32.
    """
    import torch

    if logits.dim() != 3 or input_ids.shape != logits.shape[:2]:
        raise TtspError(f"logits {tuple(logits.shape)} vs input_ids {tuple(input_ids.shape)}")
    lp = torch.log_softmax(logits[:, :-1].float(), dim=-1)
    nll = -lp.gather(-1, input_ids[:, 1:].unsqueeze(-1)).squeeze(-1)
    if attention_mask is None:
        mask = torch.ones_like(nll, dtype=torch.bool)
    else:
        mask = attention_mask[:, 1:].bool() & attention_mask[:, :-1].bool()
    return nll, mask


def ttsp_loss(doc_batch, replay_batch=None, *, beta: float):
    """L = mean-token NLL on documents + beta * mean-token NLL on replay trajectories.

    Each batch is ``(logits, input_ids, attention_mask_or_None)``. Token-mean (not sequence-mean)
    inside each term, so document length does not change the weighting. A replay batch is
    required when beta > 0: silently dropping it would turn TTSP into the document-only ablation,
    which the paper shows loses tool-calling behaviour. Returns (loss, metrics).
    """
    import torch

    d_nll, d_mask = next_token_nll(*doc_batch)
    n_doc = int(d_mask.sum())
    if n_doc == 0:
        raise TtspError("document batch has no unmasked target tokens")
    ntp = (d_nll * d_mask).sum() / n_doc
    metrics = {"n_doc_tokens": n_doc, "ntp": float(ntp.detach())}
    if replay_batch is None:
        if beta > 0:
            raise TtspError("beta > 0 but no replay batch: pass replay or set beta=0 explicitly")
        metrics.update(replay=None, n_replay_tokens=0, effective_replay_weight=0.0)
        return ntp, metrics
    r_nll, r_mask = next_token_nll(*replay_batch)
    n_rep = int(r_mask.sum())
    if n_rep == 0:
        raise TtspError("replay batch has no unmasked target tokens")
    rep = (r_nll * r_mask).sum() / n_rep
    loss = ntp + beta * rep
    if not torch.isfinite(loss):
        raise TtspError("non-finite TTSP loss")
    metrics.update(replay=float(rep.detach()), n_replay_tokens=n_rep,
                   effective_replay_weight=beta * n_rep / (n_doc + n_rep))
    return loss, metrics


def mix_batches(docs: list[Doc], replay: list[Doc], *, batch_tokens: int,
                config: TtspConfig, count_tokens=approx_tokens) -> list[dict]:
    """Deterministic batches of whole documents plus whole replay items at ``replay_token_frac``.

    Items are never split, so each batch's realised replay fraction is reported (and the caller
    can assert it); replay items cycle if they run out. A document larger than the document
    budget gets a batch of its own.
    """
    config.validate()
    if batch_tokens <= 0 or not docs or not replay:
        raise TtspError("mix_batches needs batch_tokens > 0, documents and replay items")
    rng = random.Random(config.seed)
    order = list(docs)
    rng.shuffle(order)
    rorder = list(replay)
    rng.shuffle(rorder)
    doc_budget = batch_tokens * (1.0 - config.replay_token_frac)
    rep_budget = batch_tokens * config.replay_token_frac
    batches, ri, i = [], 0, 0
    while i < len(order):
        b_docs, dt = [], 0
        while i < len(order) and (not b_docs or dt + count_tokens(order[i].text) <= doc_budget):
            b_docs.append(order[i].doc_id)
            dt += count_tokens(order[i].text)
            i += 1
        b_rep, rt = [], 0
        while True:  # at least one replay item, then until the budget is met
            item = rorder[ri % len(rorder)]
            ri += 1
            b_rep.append(item.doc_id)
            rt += count_tokens(item.text)
            if rt >= rep_budget:
                break
        batches.append({"docs": b_docs, "replay": b_rep, "doc_tokens": dt,
                        "replay_tokens": rt,
                        "replay_frac": rt / (dt + rt)})
    return batches


# ------------------------------------------------------ held-out perplexity

def heldout_perplexity(docs: list[Doc], nll_fn, *, model_id: str,
                       tokens_method: str = "model-tokenizer") -> dict:
    """Token-weighted perplexity: exp(sum NLL / sum predicted tokens) over ALL docs.

    ``nll_fn(text) -> sequence of per-token NLL (nats)``. A non-finite NLL or an empty doc marks
    the receipt ``ok=False`` instead of being averaged away. Per-doc rows keep the data needed to
    recompute and to compare two scorings token for token.
    """
    if not docs:
        raise TtspError("heldout_perplexity got no documents")
    per_doc, total, n_tok, bad = [], 0.0, 0, []
    for d in sorted(docs, key=lambda x: x.doc_id):
        nll = [float(x) for x in nll_fn(d.text)]
        if not nll:
            bad.append(f"{d.doc_id}: no scored tokens")
            continue
        if not all(math.isfinite(x) and x >= 0.0 for x in nll):
            bad.append(f"{d.doc_id}: non-finite or negative NLL")
            continue
        s = math.fsum(nll)
        per_doc.append({"doc_id": d.doc_id, "n_tokens": len(nll), "nll_sum": s})
        total += s
        n_tok += len(nll)
    ok = not bad and n_tok > 0
    mean = total / n_tok if n_tok else float("nan")
    return {"schema": PPL_SCHEMA, "ok": ok, "errors": bad, "model_id": model_id,
            "tokens_method": tokens_method, "n_docs": len(per_doc), "n_tokens": n_tok,
            "nll_sum": total, "mean_nll": mean,
            "ppl": math.exp(mean) if ok else None,
            "bits_per_token": mean / math.log(2) if ok else None,
            "doc_set_hash": doc_set_hash(docs), "per_doc": per_doc}


def hf_nll_fn(model, tokenizer, *, max_len: int = 2048, device=None):
    """Per-token NLL scorer for a Hugging Face causal LM.

    Text is tokenised without special tokens, a BOS (if the tokenizer has one) is prepended so the
    first real token is predicted, and the sequence is cut into non-overlapping windows of
    ``max_len`` that each start from a fresh context (a window's first token is unpredicted unless
    it carries the BOS). Same scorer, same windows, same tokens for base and tuned models, so the
    two perplexities are comparable; it is not a sliding-window estimate.
    """
    import torch

    if max_len < 2:
        raise TtspError("max_len must be >= 2")
    dev = device or next(model.parameters()).device
    bos = getattr(tokenizer, "bos_token_id", None)

    def nll_fn(text: str):
        ids = list(tokenizer(text, add_special_tokens=False)["input_ids"])
        if bos is not None:
            ids = [bos] + ids
        out: list[float] = []
        for s in range(0, len(ids), max_len):
            chunk = ids[s:s + max_len]
            if len(chunk) < 2:
                continue
            x = torch.tensor([chunk], device=dev)
            with torch.no_grad():
                logits = model(input_ids=x)["logits"]
            nll, _ = next_token_nll(logits, x)
            out.extend(nll[0].cpu().tolist())
        return out

    return nll_fn


# ------------------------------------------------------------------- gate

def _check(name, ok, detail):
    return {"check": name, "ok": bool(ok), "detail": detail}


def ttsp_gate(base: dict, tuned: dict, manifest: dict, *,
              base_replay: dict | None = None, tuned_replay: dict | None = None,
              require_replay_guard: bool = True,
              min_rel_improvement: float = 0.05,
              min_train_tokens: int = PAPER_MIN_TRAIN_TOKENS,
              min_heldout_docs: int = 16, min_heldout_tokens: int = 50_000,
              max_replay_regression: float = 0.10) -> dict:
    """Pre-RL gate receipt (``ttsp-gate/1``). ``verdict`` is PASS only if every check passes.

    ``base`` / ``tuned`` are ``ttsp-ppl/1`` receipts over the SAME held-out documents. Thresholds
    other than ``min_train_tokens`` (paper) and the beta / replay ranges (paper) are conservative defaults
    chosen here, not paper values; callers may override them.
    """
    c = []

    def ppl_ok(r, label):
        good = (isinstance(r, dict) and r.get("schema") == PPL_SCHEMA and r.get("ok")
                and r.get("ppl") is not None and r.get("n_tokens", 0) > 0)
        c.append(_check(f"{label}_receipt_valid", good,
                        "ttsp-ppl/1, ok, scored tokens > 0" if good else "missing/invalid/failed"))
        return bool(good)

    both = ppl_ok(base, "base") & ppl_ok(tuned, "tuned")
    if both:
        same = (base["doc_set_hash"] == tuned["doc_set_hash"]
                and base["n_tokens"] == tuned["n_tokens"])
        c.append(_check("same_heldout_set", same,
                        "doc_set_hash and scored-token count match" if same else
                        "base and tuned were not scored on identical documents/tokens"))
        c.append(_check("tokenizer_comparable", base["tokens_method"] == tuned["tokens_method"],
                        f"{base['tokens_method']} vs {tuned['tokens_method']}"))
        c.append(_check("heldout_matches_manifest",
                        tuned["doc_set_hash"] == manifest.get("heldout_doc_set_hash"),
                        "scored set equals the corpus manifest's held-out set"))
        rel = 1.0 - tuned["ppl"] / base["ppl"]
        c.append(_check("ppl_improved", rel >= min_rel_improvement and tuned["ppl"] < base["ppl"],
                        f"relative ppl reduction {rel:.4f} >= {min_rel_improvement}"
                        f" (base {base['ppl']:.4f} -> tuned {tuned['ppl']:.4f})"))
        c.append(_check("heldout_big_enough",
                        tuned["n_docs"] >= min_heldout_docs and tuned["n_tokens"] >= min_heldout_tokens,
                        f"{tuned['n_docs']} docs / {tuned['n_tokens']} tokens, need "
                        f">= {min_heldout_docs} / {min_heldout_tokens}"))
    else:
        rel = None

    c.append(_check("split_disjoint", manifest.get("schema") == CORPUS_SCHEMA
                    and manifest.get("split_disjoint") is True,
                    "no lineage group or text shared by train and held-out"))
    n_aud = manifest.get("n_task_ids_audited", 0)
    c.append(_check("task_isolation_audited",
                    manifest.get("schema") == CORPUS_SCHEMA and n_aud > 0,
                    f"{n_aud} held-out task id(s) were checked against every document "
                    f"({manifest.get('n_task_leak_dropped')} naming one were dropped); "
                    f"an audit against zero ids is not evidence"))
    tt = manifest.get("train_tokens", 0)
    c.append(_check("enough_document_tokens", tt >= min_train_tokens,
                    f"{tt} training document tokens, need >= {min_train_tokens} "
                    f"(method {manifest.get('token_count_method')})"))
    lo, hi = BETA_RANGE
    b = manifest.get("beta")
    c.append(_check("beta_in_range", isinstance(b, (int, float)) and lo <= b <= hi,
                    f"beta={b}, paper range [{lo}, {hi}]"))
    lo, hi = REPLAY_FRAC_RANGE
    f = manifest.get("replay_token_frac")
    c.append(_check("replay_frac_in_range", isinstance(f, (int, float)) and lo <= f <= hi,
                    f"replay_token_frac={f}, paper range [{lo}, {hi}]"))

    replay_rel = None
    if require_replay_guard or base_replay is not None or tuned_replay is not None:
        ok_r = ppl_ok(base_replay, "base_replay") & ppl_ok(tuned_replay, "tuned_replay")
        if ok_r:
            same = (base_replay["doc_set_hash"] == tuned_replay["doc_set_hash"]
                    and base_replay["n_tokens"] == tuned_replay["n_tokens"])
            replay_rel = tuned_replay["ppl"] / base_replay["ppl"] - 1.0
            c.append(_check("replay_heldout_same_set", same, "same held-out replay set"))
            c.append(_check("replay_format_preserved", replay_rel <= max_replay_regression,
                            f"held-out replay ppl change {replay_rel:+.4f}, allowed "
                            f"<= {max_replay_regression:+.4f}"))

    ok = all(x["ok"] for x in c)
    return {"schema": GATE_SCHEMA, "verdict": "PASS" if ok else "FAIL",
            "base_ppl": base.get("ppl") if isinstance(base, dict) else None,
            "tuned_ppl": tuned.get("ppl") if isinstance(tuned, dict) else None,
            "rel_ppl_reduction": rel, "replay_ppl_change": replay_rel,
            "heldout_doc_set_hash": manifest.get("heldout_doc_set_hash"),
            "thresholds": {"min_rel_improvement": min_rel_improvement,
                           "min_train_tokens": min_train_tokens,
                           "min_heldout_docs": min_heldout_docs,
                           "min_heldout_tokens": min_heldout_tokens,
                           "max_replay_regression": max_replay_regression,
                           "require_replay_guard": require_replay_guard},
            "checks": c}


def check_gate_receipt(gate) -> tuple[bool, str]:
    """(ok, reason) for a ``ttsp-gate/1`` receipt; used by ``gen5_recipe.rl_step``."""
    if not isinstance(gate, dict) or gate.get("schema") != GATE_SCHEMA:
        return False, "not a ttsp-gate/1 receipt"
    checks = gate.get("checks")
    if not checks or not isinstance(checks, list):
        return False, "gate receipt has no checks"
    failed = [x.get("check") for x in checks if not x.get("ok")]
    if gate.get("verdict") != "PASS" or failed:
        return False, f"gate verdict {gate.get('verdict')}; failed: {failed}"
    return True, "ok"


def rank_checkpoints(gates: dict[str, dict]) -> list[tuple[str, float]]:
    """Checkpoints that PASS, best (lowest tuned held-out ppl) first.

    Only comparable within one run, so every gate must name the same held-out set.
    """
    if not gates:
        raise TtspError("rank_checkpoints got no gate receipts")
    sets = {g.get("heldout_doc_set_hash") for g in gates.values()}
    if len(sets) != 1 or None in sets:
        raise TtspError("gate receipts do not share one held-out set")
    passing = [(k, g["tuned_ppl"]) for k, g in gates.items() if check_gate_receipt(g)[0]]
    return sorted(passing, key=lambda kv: (kv[1], kv[0]))


# -------------------------------------------------------------------- CLI

def _write_jsonl(path: Path, docs: list[Doc]):
    path.write_text("".join(json.dumps({"doc_id": d.doc_id, "text": d.text, "kind": d.kind,
                                        "parents": list(d.parents)}) + "\n" for d in docs),
                    encoding="utf-8")


def _cmd_build(a) -> int:
    src = Path(a.docs)
    docs = docs_from_jsonl(src) if src.is_file() else docs_from_dir(src)
    ho = []
    if a.held_out_task_ids:
        ho = [x.strip() for x in Path(a.held_out_task_ids).read_text().splitlines() if x.strip()]
    cfg = TtspConfig(beta=a.beta, replay_token_frac=a.replay_frac,
                     heldout_frac=a.heldout_frac, seed=a.seed)
    train, held, man = build_corpus(docs, cfg, held_out_task_ids=ho)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    _write_jsonl(out / "train.jsonl", train)
    _write_jsonl(out / "heldout.jsonl", held)
    (out / "manifest.json").write_text(json.dumps(man, indent=2) + "\n")
    print(json.dumps({k: man[k] for k in ("n_train", "n_heldout", "train_tokens",
                                          "heldout_tokens", "split_disjoint")}))
    return 0


def _cmd_ppl(a) -> int:
    import torch
    import transformers

    tok = transformers.AutoTokenizer.from_pretrained(a.model)
    model = transformers.AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.float32)
    model.eval()
    r = heldout_perplexity(docs_from_jsonl(Path(a.heldout)), hf_nll_fn(model, tok, max_len=a.max_len),
                           model_id=a.model, tokens_method=f"hf-tokenizer:max_len={a.max_len}")
    Path(a.out).write_text(json.dumps(r, indent=2) + "\n")
    print(json.dumps({k: r[k] for k in ("ok", "n_docs", "n_tokens", "ppl")}))
    return 0 if r["ok"] else 1


def _load(p):
    return json.loads(Path(p).read_text()) if p else None


def _cmd_gate(a) -> int:
    g = ttsp_gate(_load(a.base), _load(a.tuned), _load(a.manifest),
                  base_replay=_load(a.base_replay), tuned_replay=_load(a.tuned_replay),
                  require_replay_guard=not a.no_replay_guard,
                  min_rel_improvement=a.min_rel_improvement, min_train_tokens=a.min_train_tokens,
                  min_heldout_docs=a.min_heldout_docs, min_heldout_tokens=a.min_heldout_tokens)
    Path(a.out).write_text(json.dumps(g, indent=2) + "\n")
    print(g["verdict"], [x["check"] for x in g["checks"] if not x["ok"]])
    return 0 if g["verdict"] == "PASS" else 1


def _cmd_check_gate(a) -> int:
    """Exit 0 only for a readable, self-consistent PASS receipt; the reason goes to stderr otherwise."""
    try:
        gate = json.loads(Path(a.gate).read_text())
    except (OSError, ValueError) as e:
        print(f"ttsp: cannot read gate receipt {a.gate}: {e}", file=sys.stderr)
        return 1
    ok, why = check_gate_receipt(gate)
    if not ok:
        print(f"ttsp: gate not passed: {why}", file=sys.stderr)
        return 1
    print(f"TTSP gate PASS: held-out ppl {gate['base_ppl']:.4f} -> {gate['tuned_ppl']:.4f}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--docs", required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--held-out-task-ids")
    b.add_argument("--heldout-frac", type=float, default=0.10)
    b.add_argument("--beta", type=float, default=0.1)
    b.add_argument("--replay-frac", type=float, default=0.10)
    b.add_argument("--seed", type=int, default=10815)
    p = sub.add_parser("ppl")
    p.add_argument("--model", required=True)
    p.add_argument("--heldout", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--max-len", type=int, default=2048)
    g = sub.add_parser("gate")
    g.add_argument("--base", required=True)
    g.add_argument("--tuned", required=True)
    g.add_argument("--manifest", required=True)
    g.add_argument("--base-replay")
    g.add_argument("--tuned-replay")
    g.add_argument("--no-replay-guard", action="store_true")
    g.add_argument("--min-rel-improvement", type=float, default=0.05)
    g.add_argument("--min-train-tokens", type=int, default=PAPER_MIN_TRAIN_TOKENS)
    g.add_argument("--min-heldout-docs", type=int, default=16)
    g.add_argument("--min-heldout-tokens", type=int, default=50_000)
    g.add_argument("--out", required=True)
    c = sub.add_parser("check-gate")
    c.add_argument("gate")
    a = ap.parse_args(argv)
    try:
        return {"build": _cmd_build, "ppl": _cmd_ppl, "gate": _cmd_gate,
                "check-gate": _cmd_check_gate}[a.cmd](a)
    except TtspError as e:
        print(f"ttsp: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
