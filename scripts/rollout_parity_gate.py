"""Fail-closed rollout-vs-trainer probability parity gate (``rollout_probs_diff_max == 0``).

The Invariant-kernel RL contract (github.com/bytedance/Invariant-kernel, MIT)
is that the token probabilities the rollout engine reports and the ones the
trainer recomputes are the same bits, so the importance-sampling ratio is
exactly 1.0 (verl logs the gap as ``rollout_probs_diff_max``). This module is
the portable check of that contract for SelfForge: it compares two per-token
log-prob tensors and refuses anything that is not provably identical.

What it adds over a bare ``(a - b).abs().max() == 0``:

* NaN cannot hide. ``max(worst, nan)`` in Python returns ``worst``, so a
  NaN gap used to fold into a clean 0.0; here a non-finite value on either side
  fails the gate outright.
* Shape and dtype must match. A [1, T] vs [1, 1] pair used to broadcast and a
  bf16 vs float32 pair could compare equal by value; neither is the same bits.
* Equality is by bit pattern, so ``-0.0`` vs ``+0.0`` is a mismatch even though
  their difference is 0.
* The gap is reported in probability space (``exp`` in float64), the unit the
  RL stack logs, next to the log-prob gap.
* Nothing audited is not a pass: an empty step, or a rollout carrying only one
  side, fails.

Honest scope: it proves two supplied tensors are identical. It cannot make an
engine produce identical tensors (that needs the same kernels on both sides),
and a pass says nothing about correctness, only agreement.
"""
import math

import torch

_INT_VIEW = {
    torch.float16: torch.int16, torch.bfloat16: torch.int16,
    torch.float32: torch.int32, torch.float64: torch.int64,
}


def _bits(t: torch.Tensor) -> torch.Tensor:
    if t.dtype not in _INT_VIEW:
        raise TypeError(f"logp dtype {t.dtype} is not a float type")
    return t.contiguous().view(_INT_VIEW[t.dtype])


def compare_logp(rollout: torch.Tensor, train: torch.Tensor) -> dict:
    """Bitwise + probability-space comparison of one rollout's logp pair.

    Returns ``bitwise`` (the gate decision), ``rollout_probs_diff_max`` and
    ``logp_diff_max`` (``inf`` when the pair is not comparable or non-finite),
    the token count, and a ``reason`` when ``bitwise`` is False.
    """
    out = {"tokens": 0, "bitwise": False, "rollout_probs_diff_max": math.inf,
           "logp_diff_max": math.inf, "reason": ""}
    if rollout.shape != train.shape:
        out["reason"] = f"shape {tuple(rollout.shape)} != {tuple(train.shape)}"
        return out
    if rollout.dtype != train.dtype:
        out["reason"] = f"dtype {rollout.dtype} != {train.dtype}"
        return out
    if rollout.numel() == 0:
        out["reason"] = "no tokens"
        return out
    out["tokens"] = int(rollout.numel())
    if not (torch.isfinite(rollout).all() and torch.isfinite(train).all()):
        out["reason"] = "non-finite logp"
        return out
    r64, t64 = rollout.double(), train.double()
    out["logp_diff_max"] = float((r64 - t64).abs().max())
    out["rollout_probs_diff_max"] = float((r64.exp() - t64.exp()).abs().max())
    same = bool((_bits(rollout) == _bits(train)).all())
    out["bitwise"] = same
    if not same:
        out["reason"] = "bit patterns differ"
    return out


def gate(pairs) -> dict:
    """Aggregate ``compare_logp`` over an iterable of ``(rollout, train)``.

    A pair with ``None`` on exactly one side counts as ``missing`` and fails;
    ``(None, None)`` (a text-only rollout) is skipped. The gate passes only
    when at least one pair was audited, none is missing, and every audited
    pair is bitwise identical.
    """
    checked = missing = mismatched = 0
    probs_max = logp_max = 0.0
    reasons = []
    for rollout, train in pairs:
        if rollout is None and train is None:
            continue
        if rollout is None or train is None:
            missing += 1
            continue
        res = compare_logp(rollout, train)
        checked += 1
        # finite or inf (a non-finite pair returns before any subtraction), never NaN
        probs_max = max(probs_max, res["rollout_probs_diff_max"])
        logp_max = max(logp_max, res["logp_diff_max"])
        if not res["bitwise"]:
            mismatched += 1
            if res["reason"] not in reasons:
                reasons.append(res["reason"])
    ok = checked > 0 and missing == 0 and mismatched == 0
    return {"checked": checked, "missing": missing, "mismatched": mismatched,
            "rollout_probs_diff_max": probs_max, "logp_diff_max": logp_max,
            "bitwise": ok, "reasons": reasons}


def require(result: dict) -> None:
    """Raise ``RuntimeError`` unless ``result`` (from ``gate``) passed."""
    if result.get("bitwise") is not True:
        raise RuntimeError(
            "rollout_probs_diff_max gate failed: "
            f"checked={result.get('checked')} missing={result.get('missing')} "
            f"mismatched={result.get('mismatched')} "
            f"probs_diff_max={result.get('rollout_probs_diff_max')} "
            f"reasons={result.get('reasons')}")


def audit(pairs) -> dict:
    """``gate`` in the receipt shape the Gen-5/Gen-6 recipes already carry.

    Same keys as before (``checked``, ``missing_train``, ``max_gap``,
    ``bitwise``) plus ``rollout_probs_diff_max``, ``mismatched`` and
    ``reasons``. ``max_gap`` is ``inf`` for a non-comparable or non-finite pair.
    """
    res = gate(pairs)
    return {"checked": res["checked"], "missing_train": res["missing"],
            "mismatched": res["mismatched"], "max_gap": res["logp_diff_max"],
            "rollout_probs_diff_max": res["rollout_probs_diff_max"],
            "bitwise": res["bitwise"], "reasons": res["reasons"]}


def failure_message(inv: dict) -> str:
    """The step error for a failed ``audit`` result."""
    if inv["mismatched"]:
        return (f"train-inference logp gap {inv['max_gap']} != 0 (IS ratio != 1; "
                f"rollout_probs_diff_max {inv['rollout_probs_diff_max']}; "
                f"{', '.join(inv['reasons'])})")
    if inv["missing_train"]:
        return (f"{inv['missing_train']} rollout(s) lack train_logits and "
                f"{inv['checked']} were audited")
    return "no rollout carried logits and train_logits to audit (nothing audited is not a pass)"
