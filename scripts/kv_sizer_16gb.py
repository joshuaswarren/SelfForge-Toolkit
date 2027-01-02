#!/usr/bin/env python3
"""G27 zero-OOM KV sizing calculator for 16 GB machines.

Goal G27: a CI-verifiable script that computes the safe KV cache size for a
16 GB RAM target under the lightweight-model profile
(``configs/g27-lightweight-profile.json``) and emits a receipt JSON
(``data/receipts/g27_kv_sizer_receipt.json``).

The profile pins, in integer bytes, the machine budget and the geometry of
every candidate artifact: weights, full-attention layers (KV grows with
context), sliding-attention layers (KV caps at the window), linear-attention
state (fixed regardless of context), and KV element width. The calculator
never guesses: every number in the receipt recomputes from the profile bytes.

Budget model (see ``docs/apple-silicon-sizing.md``):

* usable   = ram_bytes * usable_factor                (0.75 x 16 GiB = 12 GiB)
* kv_budget = usable - weights - runtime_overhead - kv_reserve
* kv/token = full_layers * kv_heads * head_dim * 2 (K+V) * elem_bytes
* SWA layers hold kv_heads * head_dim * 2 * elem_bytes * min(ctx, window)
* fixed_state_bytes is constant for any context (linear attention)

``safe_context_tokens`` is the largest context whose exact KV footprint fits
the kv_budget, capped by the artifact's ``max_context_tokens``. A model is
viable only when its granularity-floored recommended context reaches
``min_usable_context_tokens`` - on a
16 GB machine that honesty gate is what rules the 30B/35B artifacts out
(matching the sizing doc's "not viable" tier) instead of hand-waving them in.

Usage:
    python3 scripts/kv_sizer_16gb.py                       # verify (CI gate)
    python3 scripts/kv_sizer_16gb.py --verify
    python3 scripts/kv_sizer_16gb.py emit --out /tmp/r.json
    python3 scripts/kv_sizer_16gb.py plan --model selfforge-9b-q4-k-m --context 45056

Exit codes: 0 healthy, 1 drift/OOM plan, 2 refused arguments or unreadable
inputs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

PROFILE_SCHEMA = "selfforge-g27-lightweight-profile/1"
RECEIPT_SCHEMA = "selfforge-g27-kv-sizer-receipt/1"
DEFAULT_PROFILE = Path("configs/g27-lightweight-profile.json")
DEFAULT_RECEIPT = Path("data/receipts/g27_kv_sizer_receipt.json")
REPO_ROOT = Path(__file__).resolve().parents[1]
REPRODUCE = "python3 scripts/kv_sizer_16gb.py --verify"

# usable_factor is carried as a fraction with this denominator so all budget
# math stays in exact integers: 0.75 -> 192/256.
_FACTOR_DENOM = 256
_ELEM_BYTES = (1, 2, 4)


class Refused(ValueError):
    """The profile or the request cannot be evaluated as written (exit 2)."""


def _positive_int(value: Any, name: str) -> int:
    if type(value) is not int or value <= 0:
        raise Refused(f"{name} must be an integer > 0")
    return value


def _non_negative_int(value: Any, name: str) -> int:
    if type(value) is not int or value < 0:
        raise Refused(f"{name} must be an integer >= 0")
    return value


def load_profile(path: Path) -> dict[str, Any]:
    """Read and validate the G27 profile; raise Refused on any drift."""
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise Refused(f"cannot read profile {path}: {exc}") from exc
    try:
        profile = json.loads(raw)
    except ValueError as exc:
        raise Refused(f"profile {path} is not valid JSON: {exc}") from exc
    if not isinstance(profile, dict) or profile.get("schema") != PROFILE_SCHEMA:
        raise Refused(f"profile {path} must have schema {PROFILE_SCHEMA!r}")

    machine = profile.get("machine")
    if not isinstance(machine, dict):
        raise Refused("profile.machine must be an object")
    _positive_int(machine.get("ram_bytes"), "machine.ram_bytes")
    factor = machine.get("usable_factor")
    if type(factor) not in (int, float) or not 0.0 < float(factor) <= 1.0:
        raise Refused("machine.usable_factor must be in (0, 1]")
    for key in ("runtime_overhead_bytes", "kv_reserve_bytes"):
        _non_negative_int(machine.get(key), f"machine.{key}")
    _positive_int(machine.get("min_usable_context_tokens"),
                  "machine.min_usable_context_tokens")
    _positive_int(machine.get("context_granularity_tokens"),
                  "machine.context_granularity_tokens")

    models = profile.get("models")
    if not isinstance(models, list) or not models:
        raise Refused("profile.models must be a non-empty list")
    seen: set[str] = set()
    for model in models:
        if not isinstance(model, dict):
            raise Refused("every profile.models entry must be an object")
        model_id = model.get("id")
        if not isinstance(model_id, str) or not model_id:
            raise Refused("every model needs a non-empty id string")
        if model_id in seen:
            raise Refused(f"duplicate model id {model_id!r}")
        seen.add(model_id)
        _positive_int(model.get("weights_bytes"), f"{model_id}.weights_bytes")
        _positive_int(model.get("full_attention_layers"),
                      f"{model_id}.full_attention_layers")
        _non_negative_int(model.get("sliding_attention_layers"),
                          f"{model_id}.sliding_attention_layers")
        _non_negative_int(model.get("sliding_window_tokens"),
                          f"{model_id}.sliding_window_tokens")
        if model.get("sliding_attention_layers", 0) > 0 and \
                model.get("sliding_window_tokens", 0) <= 0:
            raise Refused(f"{model_id}: sliding layers need a positive window")
        _positive_int(model.get("kv_heads"), f"{model_id}.kv_heads")
        _positive_int(model.get("head_dim"), f"{model_id}.head_dim")
        if model.get("kv_elem_bytes") not in _ELEM_BYTES:
            raise Refused(f"{model_id}.kv_elem_bytes must be one of {_ELEM_BYTES}")
        _non_negative_int(model.get("fixed_state_bytes"),
                          f"{model_id}.fixed_state_bytes")
        _positive_int(model.get("max_context_tokens"),
                      f"{model_id}.max_context_tokens")
    return profile


def usable_bytes(machine: dict[str, Any]) -> int:
    """ram_bytes * usable_factor in exact integer arithmetic."""
    numerator = round(float(machine["usable_factor"]) * _FACTOR_DENOM)
    if not 0 < numerator <= _FACTOR_DENOM:
        raise Refused("machine.usable_factor must be a multiple of 1/256")
    return machine["ram_bytes"] * numerator // _FACTOR_DENOM


def kv_per_token_bytes(model: dict[str, Any]) -> int:
    """Bytes per token for the layers whose KV grows with context."""
    per_k_or_v = (model["kv_heads"] * model["head_dim"] * model["kv_elem_bytes"])
    return model["full_attention_layers"] * 2 * per_k_or_v


def _sliding_per_token_bytes(model: dict[str, Any]) -> int:
    per_k_or_v = model["kv_heads"] * model["head_dim"] * model["kv_elem_bytes"]
    return model["sliding_attention_layers"] * 2 * per_k_or_v


def swa_fixed_bytes(model: dict[str, Any], context: int) -> int:
    """Sliding-layer bytes at ``context``: capped at the window."""
    if model["sliding_attention_layers"] == 0:
        return 0
    capped = min(context, model["sliding_window_tokens"])
    return _sliding_per_token_bytes(model) * capped


def kv_bytes_at(model: dict[str, Any], context: int) -> int:
    """Exact KV cache footprint at ``context`` tokens, including fixed state."""
    return (context * kv_per_token_bytes(model)
            + swa_fixed_bytes(model, context)
            + model["fixed_state_bytes"])


def safe_context_tokens(model: dict[str, Any], budget: int,
                        max_context: int) -> int:
    """Largest context whose KV footprint fits ``budget`` (0 when none does).

    The footprint is piecewise linear with exactly two segments (below and at
    or above the sliding window), so both are solved in closed form.
    """
    per_token = kv_per_token_bytes(model)
    sliding = _sliding_per_token_bytes(model)
    fixed = model["fixed_state_bytes"]
    window = model["sliding_window_tokens"]
    if sliding:
        at_window = fixed + sliding * window
        if per_token > 0 and at_window <= budget:
            candidate = (budget - at_window) // per_token
            if candidate >= window:
                return min(max_context, candidate)
            # the branch-B candidate fell below the window: below it every
            # layer still grows, so solve the linear segment instead
        elif per_token == 0 and at_window <= budget:
            return max_context  # only capped sliding layers: constant above window
        linear = per_token + sliding
        if linear > 0:
            return min(max_context, max(0, (budget - fixed) // linear))
        return 0
    if per_token > 0:
        return min(max_context, max(0, (budget - fixed) // per_token))
    return max_context if fixed <= budget else 0


def size_model(model: dict[str, Any], machine: dict[str, Any]) -> dict[str, Any]:
    """The receipt row for one artifact: budget, safe context, zero-OOM plan."""
    budget = (usable_bytes(machine) - model["weights_bytes"]
              - machine["runtime_overhead_bytes"] - machine["kv_reserve_bytes"])
    safe = safe_context_tokens(model, budget, model["max_context_tokens"])
    granularity = machine["context_granularity_tokens"]
    recommended = safe - safe % granularity
    kv_at_rec = kv_bytes_at(model, recommended)
    planned_total = (model["weights_bytes"] + machine["runtime_overhead_bytes"]
                     + machine["kv_reserve_bytes"] + kv_at_rec)
    fits = planned_total <= usable_bytes(machine)
    min_ctx = machine["min_usable_context_tokens"]
    viable = recommended >= min_ctx
    if budget <= 0:
        reason = "weights+overhead+reserve exceed the usable budget"
    elif recommended < min_ctx:
        reason = (f"granularity-floored context {recommended} < min usable "
                  f"{min_ctx} tokens (safe context {safe})")
    else:
        reason = f"recommended context {recommended} >= min usable {min_ctx} tokens"
    return {
        "id": model["id"],
        "artifact": model["artifact"],
        "verdict": "viable" if viable else "not-viable",
        "reason": reason,
        "weights_bytes": model["weights_bytes"],
        "kv_full_per_token_bytes": kv_per_token_bytes(model),
        "swa_fixed_bytes": swa_fixed_bytes(model, recommended),
        "fixed_state_bytes": model["fixed_state_bytes"],
        "kv_budget_bytes": max(0, budget),
        "max_context_tokens": model["max_context_tokens"],
        "safe_context_tokens": safe,
        "recommended_context_tokens": recommended,
        "safe_kv_bytes": kv_at_rec,
        "planned_total_bytes": planned_total,
        "plan_fits": fits,
    }


def build_receipt(profile_path: Path, profile: dict[str, Any]) -> dict[str, Any]:
    """The deterministic receipt for the whole profile."""
    machine = profile["machine"]
    rows = [size_model(model, machine) for model in profile["models"]]
    # record the checkout-relative path so the receipt is byte-stable across
    # machines (CI checks out to a different prefix than a laptop)
    if profile_path.is_relative_to(REPO_ROOT):
        profile_field = profile_path.relative_to(REPO_ROOT).as_posix()
    else:
        profile_field = profile_path.as_posix()
    return {
        "schema": RECEIPT_SCHEMA,
        "goal": "G27",
        "profile": profile_field,
        "profile_sha256": hashlib.sha256(profile_path.read_bytes()).hexdigest(),
        "machine": {
            "name": machine.get("name", ""),
            "ram_bytes": machine["ram_bytes"],
            "usable_factor": machine["usable_factor"],
            "usable_bytes": usable_bytes(machine),
            "runtime_overhead_bytes": machine["runtime_overhead_bytes"],
            "kv_reserve_bytes": machine["kv_reserve_bytes"],
            "min_usable_context_tokens": machine["min_usable_context_tokens"],
            "context_granularity_tokens": machine["context_granularity_tokens"],
        },
        "models": rows,
        "viable_models": [row["id"] for row in rows if row["verdict"] == "viable"],
        "all_plans_zero_oom": all(row["plan_fits"] for row in rows
                                  if row["verdict"] == "viable"),
        "reproduce": REPRODUCE,
    }


def canonical_json(payload: dict[str, Any]) -> bytes:
    """Stable serialization: sorted keys, two-space indent, trailing newline."""
    return (json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True)
            + "\n").encode("utf-8")


def emit(profile_path: Path, out: Path | None) -> int:
    """Recompute the receipt and write (or print) it."""
    receipt = build_receipt(profile_path, load_profile(profile_path))
    payload = canonical_json(receipt)
    if out is None:
        sys.stdout.buffer.write(payload)
    else:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(payload)
        print(f"wrote {out} ({len(payload)} bytes)")
    return 0


def verify(profile_path: Path, receipt_path: Path) -> int:
    """The CI gate: the committed receipt must recompute byte-for-byte."""
    receipt = build_receipt(profile_path, load_profile(profile_path))
    try:
        committed = receipt_path.read_bytes()
    except OSError as exc:
        print(f"FAIL: cannot read receipt {receipt_path}: {exc}", file=sys.stderr)
        return 1
    fresh = canonical_json(receipt)
    if fresh != committed:
        print(f"FAIL: {receipt_path} does not match the recomputation from "
              f"{profile_path} (profile_sha256={receipt['profile_sha256']}). "
              "Regenerate with: "
              f"python3 {Path(__file__).name} emit --receipt {receipt_path}",
              file=sys.stderr)
        return 1
    if not receipt["all_plans_zero_oom"]:
        print("FAIL: a profile plan exceeds the usable budget", file=sys.stderr)
        return 1
    print(f"ok: {receipt_path} recomputes from {profile_path}; "
          f"{len(receipt['viable_models'])}/{len(receipt['models'])} models "
          "viable on 16 GB, all plans zero-OOM")
    return 0


def plan(profile_path: Path, model_id: str, context: int) -> int:
    """Zero-OOM check for one concrete (model, context) serving plan."""
    if context < 0:
        raise Refused("--context must be >= 0")
    profile = load_profile(profile_path)
    machine = profile["machine"]
    for model in profile["models"]:
        if model["id"] == model_id:
            break
    else:
        known = ", ".join(m["id"] for m in profile["models"])
        raise Refused(f"unknown model {model_id!r}; profile has: {known}")
    kv = kv_bytes_at(model, context)
    total = (model["weights_bytes"] + machine["runtime_overhead_bytes"]
             + machine["kv_reserve_bytes"] + kv)
    budget = usable_bytes(machine)
    fits = total <= budget and context <= model["max_context_tokens"]
    report = {
        "model": model_id,
        "context_tokens": context,
        "kv_bytes": kv,
        "planned_total_bytes": total,
        "usable_budget_bytes": budget,
        "fits": fits,
        "refusal": None if fits else (
            f"context {context} exceeds artifact max "
            f"{model['max_context_tokens']}" if context > model["max_context_tokens"]
            else f"plan needs {total} bytes > usable {budget} bytes"),
    }
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if fits else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--profile", type=Path, default=DEFAULT_PROFILE,
                        help=f"G27 profile (default: {DEFAULT_PROFILE})")
    parser.add_argument("--receipt", type=Path, default=DEFAULT_RECEIPT,
                        help=f"committed receipt (default: {DEFAULT_RECEIPT})")
    parser.add_argument("--verify", action="store_true",
                        help="byte-compare the committed receipt (default)")
    sub = parser.add_subparsers(dest="command")

    emit_p = sub.add_parser("emit", help="recompute and write the receipt")
    emit_p.add_argument("--receipt", type=Path, default=DEFAULT_RECEIPT)
    emit_p.add_argument("--out", type=Path, default=None,
                        help="write here instead of --receipt; omit for stdout")

    plan_p = sub.add_parser("plan", help="zero-OOM check for one serving plan")
    plan_p.add_argument("--model", required=True)
    plan_p.add_argument("--context", type=int, required=True)

    args = parser.parse_args(argv)
    root = REPO_ROOT
    profile_path = args.profile if args.profile.is_absolute() else root / args.profile
    try:
        if args.command == "emit":
            target = args.out if args.out is not None else args.receipt
            if target and not target.is_absolute():
                target = root / target
            return emit(profile_path, target)
        if args.command == "plan":
            return plan(profile_path, args.model, args.context)
        receipt_path = (args.receipt if args.receipt.is_absolute()
                        else root / args.receipt)
        return verify(profile_path, receipt_path)
    except Refused as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
