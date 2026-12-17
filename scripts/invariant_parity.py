#!/usr/bin/env python3
"""Prefill == decode parity gate for SelfForge Gen-5/Gen-6 RL and eval.

``scripts/invariant_kernel.py`` makes the logp *evaluation* deterministic
(identical logits in, identical logp out). It cannot say anything about the
stage upstream of it: whether the engine produced the same logits when it
scored a token during decode as when the same token was scored during
prefill. That is exactly the claim of ByteDance Invariant-kernel
(github.com/bytedance/Invariant-kernel, MIT): one fixed reduction order for
prefill, decode and the training forward, so rollout and trainer log-probs
match to the bit and the importance ratio is exactly 1.0.

This module is the verification side of that claim, with no CUDA dependency
for the check itself:

* ``compare_bits`` / ``ulp_distance`` -- bit-pattern comparison (a bit
  mismatch is a failure even when the values compare equal, e.g. -0.0 vs
  +0.0; NaN payloads count).
* ``verify_prefill_decode`` -- score the generated tokens of one trajectory
  twice: (a) one prefill pass over ``prompt + gen``; (b) prefill of the
  prompt, then the generated tokens fed back one at a time through decode.
  Every row must be bit-identical. ``verify_batch_invariance`` checks that a
  sequence scored alone equals the same sequence scored inside a batch.
* ``audit_rollouts`` -- the same check over the rollouts of an RL step, used
  by ``gen5_recipe.rl_step`` (``RecipeConfig.parity_check``). Nothing audited
  is not a pass.
* ``check_parity_receipt`` -- eval side: ``gen5_verify`` refuses to PASS a
  candidate whose parity receipt is missing, malformed or not bitwise.
* ``require_sm100`` / ``import_upstream`` / ``load_invariant_trainer`` -- the
  guarded hand-off to the real kernels. Upstream supports only B200 (sm_100)
  and the model profiles qwen35 / gemma4 / qwen38 / qwen4_35b / glm5; this
  module fails closed with an actionable message instead of silently running
  stock kernels and reporting a parity it never tested.

Name clash: upstream's import name is ``invariant_kernel``, which is also
``scripts/invariant_kernel.py`` here. Run from ``scripts/`` the local file wins
and ``from invariant_kernel.transformers import ...`` fails. ``import_upstream``
detects that and drops the scripts directory from ``sys.path`` before the first
upstream import, which only works in a process that has not imported the local
module (the CLI below never does).

Engine protocol (duck-typed, see ``StepEngine``)::

    engine.score_prefill(prompt_ids, gen_ids) -> Tensor [G, ...]
    engine.score_decode(prompt_ids, gen_ids)  -> Tensor [G, ...]

Row ``i`` is the engine's output (logits or log-probs) at the position that
predicts ``gen_ids[i]``. The two tensors must have the same dtype and shape.

Usage (stock HF model on any device, receipt only):
    python3 scripts/invariant_parity.py --model /path/to/ckpt \\
        --prompt-ids 1,2,3,4 --gen-ids 5,6,7 --out parity.json
Usage (Invariant-kernel trainer kernels, needs B200):
    python3 scripts/invariant_parity.py --model /path/to/ckpt --invariant ...
"""
from __future__ import annotations

import argparse
import importlib
import inspect
import json
import os
import sys
from pathlib import Path

import torch

SCHEMA = "invariant-parity/1"
_SCRIPTS_DIR = Path(__file__).resolve().parent

# Upstream model profiles (invariant_kernel.vllm.VALID_MODEL_PROFILES) and the
# SelfForge sibling each one can serve. SelfForge-9B (Qwen3.5 dense hybrid) is
# deliberately absent: upstream's qwen35 profile is validated for the
# Qwen3.5-35B-A3B geometry and fails closed on unrecognised models.
UPSTREAM_PROFILES = {"selfforge-35b": "qwen4_35b"}

# Set before the first vLLM import when running stock vllm==0.32.0 (upstream
# examples do the same; a "batchinvariant" build does not need it).
UPSTREAM_ENV_DEFAULTS = {"VLLM_DISABLE_COMPILE_CACHE": "1"}


# ---------------------------------------------------------------- bit compare

_INT_VIEW = {torch.float32: torch.int32, torch.float16: torch.int16,
             torch.bfloat16: torch.int16, torch.float64: torch.int64}


def _int_view(t: torch.Tensor) -> torch.Tensor:
    if t.dtype not in _INT_VIEW:
        raise TypeError(f"unsupported dtype {t.dtype}; expected float16/bfloat16/"
                        "float32/float64")
    return t.contiguous().view(_INT_VIEW[t.dtype])


def ulp_distance(a: torch.Tensor, b: torch.Tensor) -> float:
    """Max ULP distance between two same-dtype float tensors.

    Sign-magnitude bit patterns are mapped onto one monotonic integer line, so
    adjacent floats are 1 apart and +0.0 / -0.0 are 0 apart (``compare_bits``
    still reports that pair as unequal). A NaN that is not bit-identical to its
    counterpart makes the result ``inf``.
    """
    ia, ib = _int_view(a).to(torch.int64), _int_view(b).to(torch.int64)
    lo = torch.iinfo(_INT_VIEW[a.dtype]).min
    ka = torch.where(ia < 0, lo - ia, ia)
    kb = torch.where(ib < 0, lo - ib, ib)
    dist = (ka - kb).abs().to(torch.float64)
    bad = (ia != ib) & (torch.isnan(a) | torch.isnan(b))
    dist = torch.where(bad, torch.full_like(dist, float("inf")), dist)
    return float(dist.max().item()) if dist.numel() else 0.0


def compare_bits(a: torch.Tensor, b: torch.Tensor) -> dict:
    """Bitwise comparison record for two tensors (dtype and shape must match)."""
    if a.dtype != b.dtype:
        raise TypeError(f"dtype mismatch {a.dtype} vs {b.dtype}")
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch {tuple(a.shape)} vs {tuple(b.shape)}")
    ne = _int_view(a) != _int_view(b)
    first = None
    if bool(ne.any()):
        first = [int(i) for i in ne.nonzero()[0].tolist()]
    return {"dtype": str(a.dtype).replace("torch.", ""),
            "bitwise": not bool(ne.any()),
            "n_mismatch": int(ne.sum().item()),
            "max_ulp": ulp_distance(a, b),
            "max_abs": float((a.double() - b.double()).abs().nan_to_num(
                nan=float("inf")).max().item()) if a.numel() else 0.0,
            "first_mismatch": first}


# ------------------------------------------------------------------- verifiers

def verify_prefill_decode(engine, prompt_ids, gen_ids) -> dict:
    """Score ``gen_ids`` by one prefill and by prefill+decode; compare bits."""
    prompt_ids, gen_ids = list(prompt_ids), list(gen_ids)
    if not prompt_ids or not gen_ids:
        raise ValueError("verify_prefill_decode needs a non-empty prompt and "
                         "at least one generated token")
    pre = engine.score_prefill(prompt_ids, gen_ids)
    dec = engine.score_decode(prompt_ids, gen_ids)
    if pre.shape[0] != len(gen_ids) or dec.shape[0] != len(gen_ids):
        raise ValueError(f"engine returned {pre.shape[0]}/{dec.shape[0]} rows "
                         f"for {len(gen_ids)} generated tokens")
    rec = compare_bits(pre, dec)
    rec.update({"schema": SCHEMA, "check": "prefill_vs_decode",
                "rows": len(gen_ids), "prompt_len": len(prompt_ids)})
    return rec


def verify_batch_invariance(engine, sequences) -> dict:
    """A sequence scored alone must equal the same sequence scored in a batch.

    ``sequences`` is a list of ``(prompt_ids, gen_ids)``. The engine needs
    ``score_prefill_batch(list_of_pairs) -> list[Tensor]``; without it the
    check is reported as not run (``bitwise`` False), never as a pass.
    """
    seqs = [(list(p), list(g)) for p, g in sequences]
    batch_fn = getattr(engine, "score_prefill_batch", None)
    if len(seqs) < 2 or batch_fn is None:
        return {"schema": SCHEMA, "check": "batch_invariance", "bitwise": False,
                "ran": False, "reason": "needs >=2 sequences and an engine "
                "with score_prefill_batch"}
    alone = [engine.score_prefill(p, g) for p, g in seqs]
    batched = batch_fn(seqs)
    recs = [compare_bits(a, b) for a, b in zip(alone, batched, strict=True)]
    return {"schema": SCHEMA, "check": "batch_invariance", "ran": True,
            "bitwise": all(r["bitwise"] for r in recs),
            "max_ulp": max(r["max_ulp"] for r in recs),
            "n_mismatch": sum(r["n_mismatch"] for r in recs),
            "sequences": len(seqs)}


def audit_rollouts(engine, items) -> dict:
    """Prefill-vs-decode parity over ``items = [(prompt_ids|None, gen_ids|None)]``.

    Items without ids are counted in ``missing_ids`` and fail the claim;
    ``checked == 0`` is not bitwise (a step with nothing to audit gets no free
    pass), matching ``gen5_recipe._invariant_audit``.
    """
    checked = missing = 0
    worst_ulp = 0.0
    mismatched = 0
    for prompt_ids, gen_ids in items:
        if not prompt_ids or not gen_ids:
            missing += 1
            continue
        if engine is None:
            raise ValueError("parity audit requested without an engine")
        rec = verify_prefill_decode(engine, prompt_ids, gen_ids)
        checked += 1
        worst_ulp = max(worst_ulp, rec["max_ulp"])
        mismatched += rec["n_mismatch"]
    return {"schema": SCHEMA, "check": "prefill_vs_decode", "checked": checked,
            "missing_ids": missing, "n_mismatch": mismatched,
            "max_ulp": worst_ulp,
            "bitwise": checked > 0 and missing == 0 and mismatched == 0}


def check_parity_receipt(receipt) -> tuple[bool, str]:
    """Eval gate: is this a well-formed, passing parity receipt?"""
    if not isinstance(receipt, dict) or receipt.get("schema") != SCHEMA:
        return False, f"not a {SCHEMA} receipt"
    if receipt.get("bitwise") is not True:
        return False, (f"prefill/decode logits are not bit-identical "
                       f"(max_ulp={receipt.get('max_ulp')})")
    if not (receipt.get("rows") or receipt.get("checked")):
        return False, "receipt audited zero rows"
    return True, "ok"


# --------------------------------------------------------------------- engines

class StepEngine:
    """Engine built from a stateful ``prefill`` / ``decode`` pair.

    ``prefill(ids) -> (logits [T, V], state)`` and
    ``decode(token_id, state) -> (logits [V], state)``. Logits (or log-probs)
    are returned as-is, in the engine's own dtype, so a parity claim covers the
    tensors the sampler and the loss actually see.
    """

    def __init__(self, prefill, decode, prefill_batch=None):
        self._prefill, self._decode, self._batch = prefill, decode, prefill_batch

    def score_prefill(self, prompt_ids, gen_ids):
        logits, _ = self._prefill(list(prompt_ids) + list(gen_ids)[:-1])
        return logits[len(prompt_ids) - 1:]

    def score_decode(self, prompt_ids, gen_ids):
        logits, state = self._prefill(list(prompt_ids))
        rows = [logits[-1]]
        for tok in list(gen_ids)[:-1]:
            row, state = self._decode(tok, state)
            rows.append(row)
        return torch.stack(rows)

    def score_prefill_batch(self, pairs):
        if self._batch is None:
            raise NotImplementedError("engine has no prefill_batch")
        seqs = [list(p) + list(g)[:-1] for p, g in pairs]
        return [out[len(p) - 1:] for out, (p, _) in
                zip(self._batch(seqs), pairs, strict=True)]


def hf_engine(model) -> StepEngine:
    """Wrap a Hugging Face causal LM (cache-backed decode) as a StepEngine."""
    dev = next(model.parameters()).device
    # transformers renamed the cache argument/output past_key_values -> cache
    # (the old name warns on 5.27 and is slated for removal); accept both.
    kw = ("cache" if "cache" in inspect.signature(model.forward).parameters
          else "past_key_values")

    def cache_of(out):
        return out["cache"] if "cache" in out else out["past_key_values"]

    def prefill(ids):
        with torch.no_grad():
            out = model(input_ids=torch.tensor([ids], device=dev),
                        use_cache=True)
        return out["logits"][0], cache_of(out)

    def decode(tok, state):
        with torch.no_grad():
            out = model(input_ids=torch.tensor([[tok]], device=dev),
                        use_cache=True, **{kw: state})
        return out["logits"][0, -1], cache_of(out)

    return StepEngine(prefill, decode)


# -------------------------------------------------------------- upstream hookup

def require_sm100() -> dict:
    """Raise unless a B200 (sm_100) device is present; return its identity."""
    if not torch.cuda.is_available():
        raise RuntimeError("Invariant-kernel needs CUDA; none is available. "
                           "Run the stock-kernel parity check instead (omit "
                           "--invariant) or move to a B200 host.")
    major, minor = torch.cuda.get_device_capability()
    if (major, minor) != (10, 0):
        raise RuntimeError(
            f"Invariant-kernel supports only B200 (sm_100); found "
            f"{torch.cuda.get_device_name()} (sm_{major}{minor}).")
    return {"name": torch.cuda.get_device_name(), "sm": 100}


def import_upstream(submodule: str = ""):
    """Import ByteDance ``invariant_kernel`` (or one submodule), past the local file."""
    name = "invariant_kernel" + (f".{submodule}" if submodule else "")
    local = sys.modules.get("invariant_kernel")
    if local is not None and not hasattr(local, "__path__"):
        raise ImportError(
            "scripts/invariant_kernel.py is shadowing ByteDance's "
            "invariant_kernel package in this process; run "
            "scripts/invariant_parity.py as a separate process (or import it "
            "before anything that imports the local module)")
    sys.path[:] = [p for p in sys.path
                   if Path(p or ".").resolve() != _SCRIPTS_DIR]
    try:
        return importlib.import_module(name)
    except ModuleNotFoundError as e:
        raise ImportError(
            f"cannot import {name}: install upstream with "
            "`pip install --no-deps -e` from a clone of "
            "github.com/bytedance/Invariant-kernel (B200 only)") from e


def apply_upstream_env() -> dict:
    """Export the env defaults upstream needs before vLLM is first imported."""
    for k, v in UPSTREAM_ENV_DEFAULTS.items():
        os.environ.setdefault(k, v)
    return {k: os.environ[k] for k in UPSTREAM_ENV_DEFAULTS}


def load_invariant_trainer(model_path: str, *, profile: str = "auto",
                           fp8_w8a8: bool = False, strict=None):
    """Load a causal LM with Invariant-kernel trainer kernels bound (B200)."""
    require_sm100()
    tf = import_upstream("transformers")
    return tf.AutoInvariantModelForCausalLM.from_pretrained(
        model_path, profile=profile, fp8_w8a8=fp8_w8a8, strict=strict,
        install_vision=False).to("cuda")


# ------------------------------------------------------------------------ CLI

def _ids(text: str) -> list[int]:
    return [int(x) for x in text.split(",") if x.strip()]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", required=True, help="HF checkpoint directory")
    ap.add_argument("--prompt-ids", required=True, type=_ids)
    ap.add_argument("--gen-ids", required=True, type=_ids)
    ap.add_argument("--invariant", action="store_true",
                    help="bind Invariant-kernel trainer kernels (B200 only)")
    ap.add_argument("--profile", default="auto")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)

    if args.invariant:
        apply_upstream_env()
        try:
            model = load_invariant_trainer(args.model, profile=args.profile)
        except (RuntimeError, ImportError, ValueError) as e:
            print(f"[parity] cannot bind Invariant-kernel: {e}", file=sys.stderr)
            return 2
    else:
        from transformers import AutoModelForCausalLM
        model = AutoModelForCausalLM.from_pretrained(args.model)
    model.eval()
    rec = verify_prefill_decode(hf_engine(model), args.prompt_ids, args.gen_ids)
    rec["kernels"] = "invariant-kernel" if args.invariant else "stock"
    text = json.dumps(rec, indent=2, sort_keys=True)
    if args.out:
        args.out.write_text(text + "\n")
    print(f"[parity] kernels={rec['kernels']} rows={rec['rows']} "
          f"bitwise={rec['bitwise']} max_ulp={rec['max_ulp']}")
    return 0 if rec["bitwise"] else 1


if __name__ == "__main__":
    sys.exit(main())
