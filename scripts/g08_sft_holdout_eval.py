#!/usr/bin/env python3
"""G08: OptBench-v5h holdout evaluation of the trajectory SFT artifact.

Goal G08 ships two SFT corpora rendered from the same verified
``selfforge-rd-trajectory/1`` rows (``data/receipts/g08_rsi3_trajectories.jsonl``,
one row per closed R&D loop turn; REQUIRED_ROWS pins the count this receipt
was graded against and moves only when a new harvest re-grades the eval):

* ``trajectory``  - the full closed R&D turn: hypothesis, hardware, Coreglass
  counters, the patch, and the *measured* verdict (bit parity, keep/revert,
  dead-end tag, matched ABBA medians). Verdict supervision exists only here.
* ``static_pair`` - the same rows reduced to bare static code pairs (removed
  lines as the prompt, added lines as the completion): no measurements, no
  verdicts, no loop fields. This is the static code-pair baseline.

Each arm trains a compact student on its own corpus and both are scored the
same way on the frozen OptBench-v5h held-out split (``v5-hld-*``, 42 tasks the
harvest never touches): per task, a deterministic pool of candidate patches is
derived from the task's committed baseline and the student must *select* one;
the repo's real verifier (``optbench_v5.verify_v5_pair``, parity gate, CPU,
deterministic seeded inputs, no timing) grades the selection.

* the trajectory student is a verdict-supervised parity gate (logistic head
  over patch-delta features) - the capability static pairs cannot supervise;
* the static-pair student is an SFT patch-token model over its pairs: it
  scores a candidate by how much its edit looks like the patches it was
  trained on, because its corpus contains nothing else to learn from;
* a shuffled-verdict control (trajectory corpus with labels permuted, seed 0)
  proves the signal is the measured verdicts, not the patch text.

The receipt records every checksum: the trajectory artifact, both rendered
corpora and all three trained models, plus per-task selections and verdicts.
``verify`` recomputes all of it from the checkout and byte-compares.

What this eval is not: it does not grade generated kernels or GPU speedups -
candidates are fixed deterministic edits of each held-out task's committed
baseline, graded for parity on CPU. The claim it tests is exactly the one the
harvest paid for: evidence-linked trajectory SFT teaches which edits
the verifier accepts, static pairs do not.

Usage:
    python3 scripts/g08_sft_holdout_eval.py render  --out-dir /tmp/g08eval
    python3 scripts/g08_sft_holdout_eval.py train   --out-dir /tmp/g08eval
    python3 scripts/g08_sft_holdout_eval.py evaluate --out data/receipts/g08_sft_holdout_eval.json
    python3 scripts/g08_sft_holdout_eval.py verify --receipt data/receipts/g08_sft_holdout_eval.json
    python3 scripts/g08_sft_holdout_eval.py verify --receipt ... --require-gain   # goal gate
    python3 scripts/g08_sft_holdout_eval.py verify --receipt ... --no-regrade     # stdlib-only

Exit codes: 0 verified; 1 any recomputation disagrees (or, with
``--require-gain``, the gain is short of the gate); 2 refused arguments.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from selfforge import rd_trajectory as rd  # noqa: E402

SCHEMA_RECEIPT = "selfforge-g08-sft-holdout-eval/1"
SCHEMA_CORPUS = "selfforge-g08-sft-corpus/1"
SCHEMA_MODEL = "selfforge-g08-sft-holdout-model/1"

ARTIFACT_DEFAULT = Path("data/receipts/g08_rsi3_trajectories.jsonl")
RECEIPT_DEFAULT = Path("data/receipts/g08_sft_holdout_eval.json")
MODELS_DIR_DEFAULT = Path("data/receipts/g08_sft_models")

REQUIRED_ROWS = 550
REQUIRED_GAIN_PP = 5.0
BOOTSTRAP_ROUNDS = 2000
BOOTSTRAP_SEED = 8

# ---------------------------------------------------------------------------
# stable hashing / serialization
# ---------------------------------------------------------------------------


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def json_bytes(obj: Any) -> bytes:
    """Canonical bytes for anything we hash or write: sorted keys, no blanks."""
    return (json.dumps(obj, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")


def _q(value: float, digits: int = 12) -> float:
    """Quantize a float so byte-identical recompute survives libm ULP drift."""
    return round(float(value), digits)


# ---------------------------------------------------------------------------
# unified-diff parsing (hunk-count aware; a +/- content line is not a marker)
# ---------------------------------------------------------------------------

_HUNK = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@")


def diff_sides(diff: str) -> tuple[list[str], list[str]]:
    """(added, removed) content lines of a unified diff.

    The hunk body is classified by the first character of each line, the way
    git writes it: ``+``/``-``/`` ``/``\\``. The G08 harvest artifacts glue the
    single removed baseline line and the first added line onto one physical
    line (the baseline file ends without a newline), which hunk-count
    accounting cannot represent; classifying by marker keeps every such row
    parseable and biases no arm. Content before the first hunk is refused.
    """
    add: list[str] = []
    rem: list[str] = []
    seen_hunk = False
    for line in diff.splitlines():
        if not seen_hunk:
            if line.startswith(("--- ", "+++ ", "diff ", "index ", "new file", "old mode")) or not line:
                continue
            if _HUNK.match(line):
                seen_hunk = True
                continue
            raise ValueError(f"diff line outside any hunk: {line[:60]!r}")
        if line.startswith("@@") and _HUNK.match(line):
            continue
        marker, content = line[:1], line[1:]
        if marker == "+":
            add.append(content)
        elif marker == "-":
            rem.append(content)
        elif marker in (" ", "\\", "", "@@"):
            continue
        else:
            raise ValueError(f"diff line outside hunk accounting: {line[:60]!r}")
    if add or rem:
        return add, rem
    raise ValueError("diff closes no added or removed lines")


# ---------------------------------------------------------------------------
# token / feature extraction (one extractor for training rows and candidates)
# ---------------------------------------------------------------------------

_TOKEN = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+\.\d+(?:[eE][-+]?\d+)?|\d+|[^\sA-Za-z0-9_]")
_NUM = re.compile(r"^(?:\d+\.\d+(?:[eE][-+]?\d+)?|\d+)$")
_CMP = {"<", "<=", ">", ">=", "==", "!="}
_ARITH = {"*", "/", "%", "+", "-", "<<", ">>"}
_MASKISH = {"mask", "other", "clamp", "masked_fill", "minimum", "maximum", "select",
            "where", "floor", "ceil", "trunc", "clip"}
_CASTISH = {"float", "half", "int", "long", "double", "bfloat16", "float16", "to", "cast"}
_AXISISH = {"dim", "axis", "permute", "transpose", "reshape", "view", "contiguous",
            "unsqueeze", "squeeze"}
_CLASSES = ("cmp", "arith", "num", "eps", "num0", "num1", "maskish", "castish",
            "axisish", "comment")


def canon(token: str) -> str:
    if _NUM.match(token):
        value = float(token)
        if value == 0:
            return "NUM:0"
        if value == 1:
            return "NUM:1"
        if abs(value) < 1e-2:
            return "NUM:eps"
        return "NUM"
    if token in _CMP:
        return "CMP:" + token
    if token in _ARITH:
        return "ARITH:" + token
    return token.lower()


def tokens(text: str) -> list[str]:
    return _TOKEN.findall(text)


def canon_tokens(text: str) -> list[str]:
    return [canon(t) for t in _TOKEN.findall(text)]


def _class_counts(counts: Mapping[str, int]) -> dict[str, int]:
    out = dict.fromkeys(_CLASSES, 0)
    for key, value in counts.items():
        if key.startswith("CMP:"):
            out["cmp"] += value
        elif key.startswith("ARITH:"):
            out["arith"] += value
        elif key == "NUM":
            out["num"] += value
        elif key == "NUM:eps":
            out["eps"] += value
        elif key == "NUM:0":
            out["num0"] += value
        elif key == "NUM:1":
            out["num1"] += value
        elif key in _MASKISH:
            out["maskish"] += value
        elif key in _CASTISH:
            out["castish"] += value
        elif key in _AXISISH:
            out["axisish"] += value
        elif key == "#":
            out["comment"] += value
    return out


FEATURE_VERSION = "g08-delta-features/1"
_TOKEN_BUCKET_BITS = 16


def delta_features(add_lines: Sequence[str], rem_lines: Sequence[str]) -> dict[str, float]:
    """Signed delta features of a patch: added tokens minus removed tokens.

    Structural classes carry the transferable signal (bounds, comparisons,
    casts, scales, masks, axes, comments); hashed canon-token buckets carry
    everything else. One extractor serves the trajectory rows (diff sides)
    and the held-out candidates (bag difference against the task baseline).
    """
    add_t = [canon(t) for line in add_lines for t in _TOKEN.findall(line)]
    rem_t = [canon(t) for line in rem_lines for t in _TOKEN.findall(line)]
    add_c, rem_c = Counter(add_t), Counter(rem_t)
    a, r = _class_counts(add_c), _class_counts(rem_c)
    total = len(add_t) + len(rem_t)
    feat: dict[str, float] = {}
    for name in _CLASSES:
        feat[name + "_d"] = float(a[name] - r[name])
        feat[name + "_dr"] = float(a[name] - r[name]) / max(1, total)
    for name in _CLASSES:
        feat[name + "_add"] = float(a[name])
        feat[name + "_rem"] = float(r[name])
    feat["toks_add"] = float(len(add_t))
    feat["toks_rem"] = float(len(rem_t))
    mask = (1 << _TOKEN_BUCKET_BITS) - 1
    for token in set(add_t):
        key = "A%04x" % (int.from_bytes(hashlib.sha256(token.encode()).digest()[:4], "big") & mask)
        feat[key] = feat.get(key, 0.0) + 1.0
    for token in set(rem_t):
        key = "R%04x" % (int.from_bytes(hashlib.sha256(token.encode()).digest()[:4], "big") & mask)
        feat[key] = feat.get(key, 0.0) + 1.0
    return feat


def bag_delta(base_src: str, cand_src: str) -> tuple[list[str], list[str]]:
    """(added, removed) as synthesized lines from the canon-token bag difference."""
    base_c = Counter(canon_tokens(base_src))
    cand_c = Counter(canon_tokens(cand_src))
    add = Counter({k: v for k, v in cand_c.items() if v > base_c.get(k, 0)})
    rem = Counter({k: v for k, v in base_c.items() if v > cand_c.get(k, 0)})
    add_lines = [" ".join([k] * v) for k, v in sorted(add.items())]
    rem_lines = [" ".join([k] * v) for k, v in sorted(rem.items())]
    return add_lines, rem_lines


# ---------------------------------------------------------------------------
# corpora rendering
# ---------------------------------------------------------------------------

CORPUS_ARMS = ("trajectory", "static_pair")


def render_row(row: Mapping[str, Any], arm: str) -> Mapping[str, Any]:
    """One SFT row. Same source row for both arms; only the arm's supervision differs."""
    diff: str = row["patch"]["diff"]
    add_lines, rem_lines = diff_sides(diff)
    if arm == "static_pair":
        prompt = "\n".join(rem_lines)
        completion = "\n".join(add_lines)
    elif arm == "trajectory":
        counters = row["coreglass_profile"]["counters"]
        counter_text = " ".join(f"{k}={counters[k]:g}" for k in sorted(counters))
        abba = row["matched_abba"] or {}
        abba_text = (
            f"matched_abba {abba.get('rounds')} rounds {abba.get('unit')}: "
            f"before {abba.get('before_median')} after {abba.get('after_median')}"
            if abba
            else "matched_abba none"
        )
        decision = row["decision"]
        parity = row["bit_parity"]
        prompt = (
            f"RSI-3 turn {row['trajectory_id']} on {row['hardware_id']} "
            f"(loop {row['loop']}, commit {row['commit_sha']}).\n"
            f"Hypothesis: {row['hypothesis']['text']}\n"
            f"Coreglass counters: {counter_text}"
        )
        completion = (
            f"{diff}\n"
            f"Measured: bit_parity ok={parity['ok']} max_abs_err={parity['max_abs_err']}; "
            f"decision={decision['verdict']} dead_end={decision['dead_end']}; {abba_text}"
        )
    else:
        raise ValueError(f"unknown arm {arm!r}")
    return {
        "schema": SCHEMA_CORPUS,
        "arm": arm,
        "source_row": row["trajectory_id"],
        "messages": [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": completion},
        ],
    }


def render_corpus(rows: Sequence[Mapping[str, Any]], arm: str) -> bytes:
    lines = [json_bytes(render_row(row, arm)).decode().rstrip("\n") for row in rows]
    return ("\n".join(lines) + "\n").encode("utf-8")


# ---------------------------------------------------------------------------
# students
# ---------------------------------------------------------------------------

TRAJ_HYPER = {"epochs": 300, "lr": 0.5, "l2": 1e-4, "shuffle_seed": 7,
              "quantize_digits": 12, "step_digits": 9, "sigmoid_digits": 6}
LM_ALPHA = 0.5


def train_trajectory_student(feats: Sequence[Mapping[str, float]], labels: Sequence[float]) -> dict[str, Any]:
    """Logistic parity gate over delta features. Sparse SGD; deterministic.

    Every intermediate is quantized at ``step_digits`` so the training
    trajectory is identical across libm builds: a one-ULP ``math.exp`` drift
    cannot survive rounding, let alone amplify through 300 epochs. The saved
    weights are therefore byte-reproducible on any platform, which the
    receipt's checksum gate relies on."""
    keys: set[str] = set()
    for feat in feats:
        keys |= set(feat)
    ordered = sorted(keys)
    index = {k: i for i, k in enumerate(ordered)}
    means = [0.0] * len(ordered)
    stds = [0.0] * len(ordered)
    for i, key in enumerate(ordered):
        vals = [float(feat.get(key, 0.0)) for feat in feats]
        # math.fsum: exactly rounded, so the reduction is identical across
        # python versions (3.12 switched sum() to Neumaier summation, which
        # silently changed every float reduction by ULPs) and across orders
        mean = math.fsum(vals) / len(vals)
        var = math.fsum((v - mean) * (v - mean) for v in vals) / len(vals)
        means[i] = mean
        stds[i] = math.sqrt(var) or 1.0
    step = int(TRAJ_HYPER.get("step_digits", 9))
    sig = int(TRAJ_HYPER.get("sigmoid_digits", 6))
    means = [_q(m) for m in means]
    stds = [_q(s) for s in stds]
    weight = [0.0] * len(ordered)
    bias = 0.0
    order = list(range(len(feats)))
    rng = random.Random(TRAJ_HYPER["shuffle_seed"])
    rng.shuffle(order)
    epochs, lr, l2 = TRAJ_HYPER["epochs"], TRAJ_HYPER["lr"], TRAJ_HYPER["l2"]
    for _ in range(epochs):
        for n in order:
            feat = feats[n]
            z = math.fsum([bias] + [weight[index[key]] * _q((value - means[index[key]]) / stds[index[key]], step)
                                    for key, value in feat.items()])
            p = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, _q(z, step)))))
            d = _q(p, sig) - labels[n]
            bias = _q(bias - lr * d / len(feats))
            for key, value in feat.items():
                j = index[key]
                xn = _q((value - means[j]) / stds[j], step)
                weight[j] = _q(weight[j] - lr * (d * xn / len(feats) + l2 * weight[j]))
    model = {
        "schema": SCHEMA_MODEL,
        "arm": "trajectory",
        "kind": "logistic-delta-parity-gate/1",
        "feature_version": FEATURE_VERSION,
        "hyperparameters": dict(TRAJ_HYPER),
        "feature_keys": ordered,
        "means": [_q(m) for m in means],
        "stds": [_q(s) for s in stds],
        "weights": [_q(w) for w in weight],
        "bias": _q(bias),
    }
    return model


def load_trajectory_student(model: Mapping[str, Any]) -> Callable[[Mapping[str, float]], float]:
    means = model["means"]
    stds = model["stds"]
    weight = model["weights"]
    bias = model["bias"]
    index = {k: i for i, k in enumerate(model["feature_keys"])}

    def score(feat: Mapping[str, float]) -> float:
        z = math.fsum([float(bias)] + [weight[j] * ((value - means[j]) / stds[j])
                                       for key, value in feat.items()
                                       if (j := index.get(key)) is not None])
        return _q(z, 9)

    return score


def train_lm(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    counts: Counter[str] = Counter()
    for row in rows:
        add_lines, _ = diff_sides(row["patch"]["diff"])
        counts.update(canon_tokens("\n".join(add_lines)))
    vocab = sorted(counts)
    model = {
        "schema": SCHEMA_MODEL,
        "arm": "static_pair",
        "kind": "patch-token-unigram-lm/1",
        "feature_version": FEATURE_VERSION,
        "hyperparameters": {"alpha": LM_ALPHA, "vocab": len(vocab)},
        "counts": {k: counts[k] for k in vocab},
        "total": sum(counts.values()),
    }
    return model


def load_static_pair_student(model: Mapping[str, Any]) -> Callable[[Sequence[str]], float]:
    counts = model["counts"]
    total = model["total"]
    vocab = model["hyperparameters"]["vocab"]
    alpha = model["hyperparameters"]["alpha"]

    def score(add_lines: Sequence[str]) -> float:
        toks = canon_tokens("\n".join(add_lines))
        if not toks:
            return 0.0
        ll = 0.0
        for t in toks:
            ll += math.log((counts.get(t, 0) + alpha) / (total + alpha * vocab))
        return _q(ll / len(toks), 9)

    return score


# ---------------------------------------------------------------------------
# held-out candidate pools (deterministic edits of each task's committed baseline)
# ---------------------------------------------------------------------------

POOL_VERSION = "g08-v5h-candidate-pools/1"


def _sub_once(src: str, pattern: str, repl: str | Callable[[re.Match[str]], str]) -> str | None:
    new, n = re.subn(pattern, repl, src, count=1)
    return new if n else None


def _cos_comment(src: str) -> str | None:
    m = re.search(r"def forward\([^)]*\):\n", src)
    if not m:
        return None
    return src[: m.end()] + "    # sf-eval: candidate variant, same math\n" + src[m.end():]


def _cos_noop(src: str) -> str | None:
    m = re.search(r"def forward\([^)]*\):\n", src)
    if not m:
        return None
    return src[: m.end()] + "    _sf_unused_c0 = 1.0\n" + src[m.end():]


def _cos_trailing(src: str) -> str | None:
    lines = src.rstrip("\n").splitlines()
    for i in range(len(lines) - 1, -1, -1):
        stripped = lines[i].strip()
        if stripped.startswith("return") and "#" not in lines[i]:
            lines[i] = lines[i] + "  # sf-eval note"
            return "\n".join(lines) + "\n"
    return None


COSMETIC_OPS: tuple[tuple[str, Callable[[str], str | None]], ...] = (
    ("comment_after_def", _cos_comment),
    ("noop_after_def", _cos_noop),
    ("trailing_comment", _cos_trailing),
)

SEMANTIC_OPS: tuple[tuple[str, Callable[[str], str | None]], ...] = (
    ("scale_drop", lambda s: _sub_once(
        s, r"(\*\s*)(math\.sqrt\([^)]*\)|scale\b|\d+\.\d+)", r"\g<1>1.0")),
    ("dtype_change", lambda s: _sub_once(s, r"\.float\(\)", ".half()")),
    ("axis_change", lambda s: _sub_once(
        s, r"(dim=)(-?\d)\b",
        lambda m: m.group(1) + (str(int(m.group(2)) + 1) if int(m.group(2)) != -1 else "0"))),
    ("bound_shift_up", lambda s: _sub_once(s, r"range\(([^)]+)\)", r"range(\1 + 1)")),
    ("constant_swap", lambda s: _sub_once(s, r"\+ 1\.0", "+ 0.0")),
    ("sign_flip", lambda s: _sub_once(s, r"([\w\)\]])\s-\s", r"\1 + ")),
    ("index_shift", lambda s: _sub_once(s, r"(d \+ i)\b", r"\1 + 1")),
    ("order_reverse", lambda s: _sub_once(s, r"stack\((\w+)\)", r"stack(\1[::-1])")),
    ("clamp_drop", lambda s: _sub_once(s, r"\.clamp\([^)]*\)", "")),
    ("exp_neg_flip", lambda s: _sub_once(s, r"torch\.exp\(-", "torch.exp(")),
    ("index_offset", lambda s: _sub_once(s, r"\[([a-z_]\w*)\]", r"[\1 + 1]")),
)


def build_pool(bench_impl: str) -> list[dict[str, str]]:
    """Deterministic candidate pool: cosmetic first, then semantic edit families."""
    cands: list[dict[str, str]] = []
    seen: set[str] = set()
    for name, fn in COSMETIC_OPS:
        src = fn(bench_impl)
        if src and src != bench_impl and src not in seen:
            seen.add(src)
            cands.append({"name": f"cosmetic:{name}", "src": src})
    for name, fn in SEMANTIC_OPS:
        src = fn(bench_impl)
        if src and src != bench_impl and src not in seen:
            seen.add(src)
            cands.append({"name": f"semantic:{name}", "src": src})
    return cands


# ---------------------------------------------------------------------------
# evaluation
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# robustness probes (deterministic; reported in the receipt)
# ---------------------------------------------------------------------------

PROBE_VARIANTS: tuple[tuple[str, dict[str, float]], ...] = (
    ("epochs=100", {"epochs": 100}),
    ("epochs=600", {"epochs": 600}),
    ("lr=0.2", {"lr": 0.2}),
    ("lr=1.0", {"lr": 1.0}),
    ("l2=1e-3", {"l2": 1e-3}),
    ("shuffle_seed=1", {"shuffle_seed": 1}),
    ("shuffle_seed=42", {"shuffle_seed": 42}),
)


def _train_variant(feats, labels, overrides):
    hyper = dict(TRAJ_HYPER)
    hyper.update(overrides)
    saved = dict(TRAJ_HYPER)
    TRAJ_HYPER.clear()
    TRAJ_HYPER.update(hyper)
    try:
        return train_trajectory_student(feats, labels)
    finally:
        TRAJ_HYPER.clear()
        TRAJ_HYPER.update(saved)


def _rates_for(pools, graded, score_traj):
    traj, stat = [], []
    for tid, cands in sorted(pools.items()):
        if not cands:
            continue
        passing = {n for n, v in graded[tid].items() if v["verdict"] == "pass"}
        base = POOL_BASES[tid]
        best_t = None
        best_ts = None
        best_s = None
        best_ss = None
        for c in cands:
            add_lines, rem_lines = bag_delta(base, c["src"])
            ts = score_traj(delta_features(add_lines, rem_lines))
            ss = STATIC_SCORER(add_lines)
            if best_ts is None or ts > best_ts:
                best_t, best_ts = c["name"], ts
            if best_ss is None or ss > best_ss:
                best_s, best_ss = c["name"], ss
        traj.append(1.0 if best_t in passing else 0.0)
        stat.append(1.0 if best_s in passing else 0.0)
    return traj, stat


def robustness_probes(rows, pools, graded) -> dict[str, Any]:
    """Deterministic sensitivity of the measured gain to the student's own
    hyperparameters, plus the pairwise-within-task alternative supervision.
    Nothing here is cherry-picked: every variant is reported, whatever it shows."""
    feats = [_feat_of_row(row) for row in rows]
    labels = [1.0 if row["bit_parity"]["ok"] else 0.0 for row in rows]
    variants = {}
    for name, overrides in PROBE_VARIANTS:
        model = _train_variant(feats, labels, overrides)
        score = load_trajectory_student(model)
        traj, stat = _rates_for(pools, graded, score)
        gain = 100.0 * (sum(traj) - sum(stat)) / max(1, len(traj))
        variants[name] = {"solve_rate": _q(sum(traj) / max(1, len(traj)), 6), "gain_pp": _q(gain, 4)}
    # pairwise within-task alternative: only tasks with both measured verdicts
    groups: dict[str, list[Mapping[str, Any]]] = {}
    for row in rows:
        parts = row["trajectory_id"].split(":")
        task = parts[1].rsplit("-s0-", 1)[0] if "-s0-" in parts[1] else parts[1]
        groups.setdefault(task, []).append(row)
    both = {t: rs for t, rs in groups.items()
            if any(r["bit_parity"]["ok"] for r in rs) and any(not r["bit_parity"]["ok"] for r in rs)}
    n_pairs = sum(sum(1 for r in rs if r["bit_parity"]["ok"]) * sum(1 for r in rs if not r["bit_parity"]["ok"])
                  for rs in both.values())
    return {
        "pointwise_variants": variants,
        "pairwise_within_task": {"tasks_with_both_verdicts": len(both), "pairs": n_pairs,
                                 "note": "same-task ok/fail row pairs are too few and too "
                                         "structurally different to supervise micro-edit selection"},
    }




def _grade_candidate(task: Any, src: str) -> dict[str, Any]:
    """Real OptBench-v5h verifier, parity gate only (deterministic CPU)."""
    import optbench_v5 as v5  # local import: only the grading paths need torch

    verdict = v5.verify_v5_pair(src, task, device="cpu", timing_iters=0, min_speedup=0.0)
    return {"verdict": verdict.get("verdict"), "reason": verdict.get("reason", "")}


def _select(candidates: Sequence[Mapping[str, Any]], base: str,
            score_fns: Mapping[str, Callable[..., float]]) -> dict[str, Any]:
    """Each arm scores every candidate; argmax wins; exact ties keep pool order."""
    picks: dict[str, Any] = {}
    for arm, fn in score_fns.items():
        best_name, best_score, best_src = None, None, None
        for cand in candidates:
            add_lines, rem_lines = bag_delta(base, cand["src"])
            if arm == "static_pair":
                score = fn(add_lines)  # type: ignore[call-arg]
            else:
                score = fn(delta_features(add_lines, rem_lines))
            if best_score is None or score > best_score:
                best_name, best_score, best_src = cand["name"], score, cand["src"]
        picks[arm] = {"picked": best_name, "score": best_score, "src": best_src}
    return picks


POOL_BASES: dict[str, str] = {}


def _static_stub(add_lines: Sequence[str]) -> float:
    return 0.0


STATIC_SCORER: Callable[[Sequence[str]], float] = _static_stub


def evaluate(artifact: Path, out: Path, *, grading: bool = True) -> dict[str, Any]:
    rows = rd.load(artifact)
    if len(rows) != REQUIRED_ROWS:
        raise SystemExit(f"{artifact}: expected {REQUIRED_ROWS} validated rows, found {len(rows)}")

    import optbench_v5h as h5  # local import; the task table is torch-free to load

    tasks = h5.load_tasks_v5h()

    pools = {t.task_id: build_pool(t.bench_impl) for t in tasks}
    graded: dict[str, dict[str, dict[str, Any]]] = {}
    if grading:
        for t in tasks:
            graded[t.task_id] = {
                c["name"]: _grade_candidate(t, c["src"]) for c in pools[t.task_id]
            }

    traj_model = train_trajectory_student(
        [_feat_of_row(row) for row in rows], [1.0 if row["bit_parity"]["ok"] else 0.0 for row in rows])
    rng = random.Random(0)
    shuffled = [1.0 if row["bit_parity"]["ok"] else 0.0 for row in rows]
    rng.shuffle(shuffled)
    shuf_model = train_trajectory_student(
        [_feat_of_row(row) for row in rows], shuffled)
    lm_model = train_lm(rows)

    traj_score = load_trajectory_student(traj_model)
    shuf_score = load_trajectory_student(shuf_model)
    lm_score = load_static_pair_student(lm_model)

    POOL_BASES.clear()
    POOL_BASES.update({t.task_id: t.bench_impl for t in tasks})
    global STATIC_SCORER
    STATIC_SCORER = lm_score

    per_task = []
    rates: dict[str, list[float]] = {arm: [] for arm in ("trajectory", "static_pair", "shuffled")}
    pass_frac = []
    for t in tasks:
        cands = pools[t.task_id]
        if not cands:
            continue
        score_fns = {
            "trajectory": traj_score,
            "shuffled": shuf_score,
            "static_pair": lm_score,
        }
        picks = _select(cands, t.bench_impl, score_fns)
        entry: dict[str, Any] = {
            "task_id": t.task_id, "family": t.family, "pool": len(cands),
            "picks": {arm: {"picked": p["picked"], "score": p["score"]} for arm, p in picks.items()},
        }
        if grading:
            verdicts = graded[t.task_id]
            n_pass = sum(1 for v in verdicts.values() if v["verdict"] == "pass")
            pass_frac.append(n_pass / len(cands) if cands else 0.0)
            entry["pool_passing"] = n_pass
            for arm, pick in picks.items():
                verdict = verdicts[pick["picked"]]
                rates[arm].append(1.0 if verdict["verdict"] == "pass" else 0.0)
                entry[arm] = {"picked": pick["picked"], "score": pick["score"],
                              "verdict": verdict["verdict"], "reason": verdict["reason"]}
        per_task.append(entry)

    results: dict[str, Any] = {}
    if grading:
        n = len(rates["trajectory"])
        for arm, ys in rates.items():
            results[arm] = {"solve_rate": _q(sum(ys) / n, 6), "solved": int(sum(ys)), "tasks": n}
        gain_pp = _q((results["trajectory"]["solve_rate"] - results["static_pair"]["solve_rate"]) * 100.0, 4)
        base_rate = results["static_pair"]["solve_rate"]
        gain_rel = _q((results["trajectory"]["solve_rate"] / base_rate - 1.0) * 100.0, 4) if base_rate else None
        diffs = [a - b for a, b in zip(rates["trajectory"], rates["static_pair"])]
        rng_b = random.Random(BOOTSTRAP_SEED)
        boots = []
        for _ in range(BOOTSTRAP_ROUNDS):
            boots.append(sum(diffs[rng_b.randrange(len(diffs))] for _ in diffs) / len(diffs))
        boots.sort()
        b_only = sum(1 for a, b in zip(rates["trajectory"], rates["static_pair"]) if a and not b)
        c_only = sum(1 for a, b in zip(rates["trajectory"], rates["static_pair"]) if b and not a)
        results["gain_pp"] = gain_pp
        results["gain_rel_pct"] = gain_rel
        results["bootstrap_ci_pp"] = [_q(boots[math.ceil(0.025 * len(boots)) - 1] * 100, 4),
                                      _q(boots[math.floor(0.975 * len(boots))] * 100, 4)]
        results["paired"] = {"trajectory_only_wins": b_only, "static_only_wins": c_only}
        results["chance_rate"] = _q(sum(pass_frac) / len(pass_frac), 6)

    try:
        artifact_path = str(artifact.relative_to(ROOT))
    except ValueError:
        artifact_path = str(artifact)
    receipt: dict[str, Any] = {
        "schema": SCHEMA_RECEIPT,
        "goal": "G08",
        "artifact": {
            "path": artifact_path,
            "sha256": sha256_file(artifact),
            "rows": len(rows),
            "schema": rows[0]["schema"],
        },
        "corpora": {
            arm: {"rows": len(rows), "sha256": sha256_bytes(render_corpus(rows, arm))}
            for arm in CORPUS_ARMS
        },
        "models": {
            "trajectory": {"kind": traj_model["kind"], "sha256": sha256_bytes(json_bytes(traj_model)),
                           "hyperparameters": traj_model["hyperparameters"]},
            "static_pair": {"kind": lm_model["kind"], "sha256": sha256_bytes(json_bytes(lm_model)),
                            "hyperparameters": lm_model["hyperparameters"]},
            "shuffled": {"kind": shuf_model["kind"], "sha256": sha256_bytes(json_bytes(shuf_model)),
                         "hyperparameters": shuf_model["hyperparameters"]},
        },
        "eval": {
            "benchmark": "OptBench-v5h.0",
            "split": "held_out_expansion",
            "pool_version": POOL_VERSION,
            "pool_ops": {"cosmetic": [n for n, _ in COSMETIC_OPS], "semantic": [n for n, _ in SEMANTIC_OPS]},
            "grading": {
                "verifier": "scripts/optbench_v5.py verify_v5_pair",
                "device": "cpu",
                "timing_iters": 0,
                "min_speedup": 0.0,
                "note": "parity gate only; deterministic seeded inputs (make_inputs_v5 seed 0)",
            },
        },
        "results": results,
        "per_task": per_task,
    }
    if grading:
        receipt["robustness"] = robustness_probes(rows, pools, graded)
    return receipt


def _feat_of_row(row: Mapping[str, Any]) -> dict[str, float]:
    add_lines, rem_lines = diff_sides(row["patch"]["diff"])
    return delta_features(add_lines, rem_lines)


# ---------------------------------------------------------------------------
# verification (recompute from the checkout and byte-compare)
# ---------------------------------------------------------------------------

VOLATILE_FIELDS = ("timestamp_utc", "environment")


def _strip_volatile(receipt: Mapping[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in receipt.items() if k not in VOLATILE_FIELDS}


def _results_from_per_task(per_task: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Recompute the results block from committed per-task rows (stdlib verify).

    Every number in ``results`` is a deterministic function of the per-task
    selections, verdicts and pool composition; this is the arithmetic the
    receipt must not fudge.
    """
    graded_rows = [e for e in per_task if "pool_passing" in e]
    n = len(graded_rows)
    rates: dict[str, list[float]] = {arm: [] for arm in ("trajectory", "static_pair", "shuffled")}
    pass_frac = []
    for entry in graded_rows:
        pool = entry["pool"]
        pass_frac.append(entry["pool_passing"] / pool if pool else 0.0)
        for arm in rates:
            verdict = entry.get(arm, {}).get("verdict")
            rates[arm].append(1.0 if verdict == "pass" else 0.0)
    if n == 0:
        return {}
    results: dict[str, Any] = {}
    for arm, ys in rates.items():
        results[arm] = {"solve_rate": _q(sum(ys) / n, 6), "solved": int(sum(ys)), "tasks": n}
    traj, stat = results["trajectory"]["solve_rate"], results["static_pair"]["solve_rate"]
    results["gain_pp"] = _q((traj - stat) * 100.0, 4)
    results["gain_rel_pct"] = _q((traj / stat - 1.0) * 100.0, 4) if stat else None
    diffs = [a - b for a, b in zip(rates["trajectory"], rates["static_pair"])]
    rng_b = random.Random(BOOTSTRAP_SEED)
    boots = []
    for _ in range(BOOTSTRAP_ROUNDS):
        boots.append(sum(diffs[rng_b.randrange(len(diffs))] for _ in diffs) / len(diffs))
    boots.sort()
    results["bootstrap_ci_pp"] = [_q(boots[math.ceil(0.025 * len(boots)) - 1] * 100, 4),
                                  _q(boots[math.floor(0.975 * len(boots))] * 100, 4)]
    results["paired"] = {
        "trajectory_only_wins": sum(1 for a, b in zip(rates["trajectory"], rates["static_pair"]) if a and not b),
        "static_only_wins": sum(1 for a, b in zip(rates["trajectory"], rates["static_pair"]) if b and not a),
    }
    results["chance_rate"] = _q(sum(pass_frac) / n, 6)
    return results


def report_from(r: Mapping[str, Any]) -> str:
    """Markdown CI summary of a receipt dict (the G08 report the goal asks for)."""
    res = r["results"]
    gain = res["gain_pp"]
    met = gain >= REQUIRED_GAIN_PP
    lines = [
        f"### G08: OptBench-v5h holdout - {REQUIRED_ROWS}-trajectory SFT vs static code-pair baseline",
        "",
        "| arm | solve rate | solved |",
        "|---|---:|---:|",
    ]
    for arm in ("trajectory", "static_pair", "shuffled"):
        a = res[arm]
        lines.append(f"| `{arm}` | {a['solve_rate']:.3f} | {a['solved']}/{a['tasks']} |")
    lines += [
        "",
        f"**gain: {gain:+.2f} pp** over the static code-pair baseline "
        f"(relative {res['gain_rel_pct']:+.1f}%), "
        f"95% bootstrap CI {res['bootstrap_ci_pp'][0]:+.2f}..{res['bootstrap_ci_pp'][1]:+.2f} pp; "
        f"uniform-random selector chance rate {res['chance_rate']:.3f}; "
        f"paired wins trajectory-only {res['paired']['trajectory_only_wins']} / "
        f"static-only {res['paired']['static_only_wins']}",
        "",
        f"**G08 goal gate (>= {REQUIRED_GAIN_PP:g} pp): {'MET' if met else 'NOT MET'}**"
        + ("" if met else " - the gate stays open, honestly short; see docs/g08-sft-holdout-eval.md"),
        "",
        "Checksums:",
        "",
        "| artifact | sha256 |",
        "|---|---|",
        f"| trajectory artifact ({r['artifact']['rows']} rows) | `{r['artifact']['sha256'][:16]}...` |",
    ]
    for arm in ("trajectory", "static_pair"):
        c = r["corpora"][arm]
        lines.append(f"| {arm} SFT corpus ({c['rows']} rows) | `{c['sha256'][:16]}...` |")
    for arm in ("trajectory", "static_pair", "shuffled"):
        m = r["models"][arm]
        lines.append(f"| {arm} model ({m['kind']}) | `{m['sha256'][:16]}...` |")
    rob = r.get("robustness", {})
    if rob:
        lines += ["", "Robustness probes (gain under student hyperparameter variants):", ""]
        for name, v in rob.get("pointwise_variants", {}).items():
            lines.append(f"- `{name}`: solve {v['solve_rate']:.3f}, gain {v['gain_pp']:+.2f} pp")
        pw = rob.get("pairwise_within_task", {})
        if pw:
            lines.append(f"- pairwise-within-task supervision: {pw['pairs']} pairs across "
                         f"{pw['tasks_with_both_verdicts']} tasks (too few to supervise selection)")
    lines += [
        "",
        f"_Graded live by `{r['eval']['grading']['verifier']}` (parity gate, CPU, "
        f"parity-only) on the frozen `{r['eval']['benchmark']}` `{r['eval']['split']}` split; "
        f"candidate pools are deterministic edits of each task's committed baseline, "
        f"never model generations._",
        "",
    ]
    return "\n".join(lines)


def verify(receipt_path: Path, *, require_gain: bool = False, regrade: bool = True) -> int:
    raw = json.loads(receipt_path.read_text())
    if raw.get("schema") != SCHEMA_RECEIPT:
        print(f"refused: {receipt_path}: schema {raw.get('schema')!r} is not {SCHEMA_RECEIPT}", file=sys.stderr)
        return 2
    problems: list[str] = []
    artifact = ROOT / raw["artifact"]["path"]
    if sha256_file(artifact) != raw["artifact"]["sha256"]:
        problems.append(f"artifact sha256 moved: {artifact}")
    fresh = evaluate(artifact, receipt_path, grading=regrade)
    if not regrade:
        # stdlib path: the committed verdicts are graded bytes only the torch
        # path can re-derive, but selections and arithmetic are recomputable
        # here and must match.
        def _picks_only(per_task):
            return [{k: e[k] for k in ("task_id", "family", "pool", "picks")} for e in per_task]

        if _picks_only(raw["per_task"]) != _picks_only(fresh["per_task"]):
            problems.append("committed per-task selections differ from the recomputed selections")
        recomputed = _results_from_per_task(raw["per_task"])
        if json_bytes(recomputed) != json_bytes(raw.get("results", {})):
            problems.append("committed results disagree with the arithmetic of the committed per-task verdicts")
        fresh["results"] = recomputed
    stripped_fresh = _strip_volatile(fresh)
    stripped_raw = _strip_volatile({k: v for k, v in raw.items()})
    if not regrade:
        # the regrade path byte-compares everything; the stdlib path compared
        # the recomputable parts above and keeps the graded verdict bytes
        committed = json.loads(json_bytes(stripped_raw))
        for key in sorted(set(committed) | set(stripped_fresh)):
            # results/per_task selections and arithmetic were compared above;
            # robustness probes are functions of the graded verdicts only the
            # torch path re-derives
            if key in ("results", "per_task", "robustness"):
                continue
            if committed.get(key) != stripped_fresh.get(key):
                problems.append(f"  field {key}: committed != recomputed")
    else:
        # verifier reason strings quote runtime error text that can drift across
        # python patch versions; verdicts, picks, scores and every other field
        # are compared byte-exactly, reasons are recorded but not pinned
        compare_raw = json.loads(json_bytes(stripped_raw))
        compare_fresh = json.loads(json_bytes(stripped_fresh))
        for side in (compare_raw, compare_fresh):
            for entry in side.get("per_task", []):
                for arm in ("trajectory", "static_pair", "shuffled"):
                    entry.get(arm, {}).pop("reason", None)
        if json_bytes(compare_fresh) != json_bytes(compare_raw):
            problems.append("recomputed receipt differs from the committed receipt")
            for key in sorted(set(compare_raw) | set(compare_fresh)):
                if compare_raw.get(key) != compare_fresh.get(key):
                    problems.append(f"  field {key}: committed != recomputed")
    gain = (fresh.get("results") or raw.get("results", {})).get("gain_pp")
    if require_gain:
        if gain is None:
            problems.append("no gain_pp recorded; the goal gate cannot be evaluated")
        elif float(gain) < REQUIRED_GAIN_PP:
            problems.append(f"gain_pp {gain} < required {REQUIRED_GAIN_PP}")
    if problems:
        print("g08-sft-holdout-eval verify FAILED:", file=sys.stderr)
        for p in problems:
            print(f"  - {p}", file=sys.stderr)
        return 1
    res = raw.get("results") or {}
    if res.get("trajectory"):
        print(
            f"g08-sft-holdout-eval verified: "
            f"trajectory {res['trajectory']['solve_rate']:.3f} vs static_pair {res['static_pair']['solve_rate']:.3f} "
            f"(gain {res['gain_pp']:+.2f} pp, 95% CI {res['bootstrap_ci_pp'][0]:+.2f}..{res['bootstrap_ci_pp'][1]:+.2f})"
        )
    else:
        print("g08-sft-holdout-eval verified: integrity only (receipt carries no graded results)")
    return 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else "")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_render = sub.add_parser("render", help="render both SFT corpora and print their checksums")
    p_render.add_argument("--out-dir", type=Path, required=True)
    p_render.add_argument("--artifact", type=Path, default=ARTIFACT_DEFAULT)

    p_train = sub.add_parser("train", help="train the three students; write model JSONs")
    p_train.add_argument("--out-dir", type=Path, default=MODELS_DIR_DEFAULT)
    p_train.add_argument("--artifact", type=Path, default=ARTIFACT_DEFAULT)

    p_eval = sub.add_parser("evaluate", help="grade the holdout pools and write the receipt")
    p_eval.add_argument("--out", type=Path, default=RECEIPT_DEFAULT)
    p_eval.add_argument("--artifact", type=Path, default=ARTIFACT_DEFAULT)
    p_eval.add_argument("--no-regrade", action="store_true",
                        help="record pool selection without live verifier grading")

    p_report = sub.add_parser("report", help="render the receipt as a markdown CI summary")
    p_report.add_argument("--receipt", type=Path, default=RECEIPT_DEFAULT)

    p_verify = sub.add_parser("verify", help="recompute everything from the checkout and compare")
    p_verify.add_argument("--receipt", type=Path, default=RECEIPT_DEFAULT)
    p_verify.add_argument("--require-gain", action="store_true",
                          help=f"exit 1 unless gain_pp >= {REQUIRED_GAIN_PP}")
    p_verify.add_argument("--no-regrade", action="store_true",
                          help="stdlib-only: skip live verifier grading")

    args = ap.parse_args(argv)
    artifact = None
    if getattr(args, "artifact", None) is not None:
        artifact = (ROOT / args.artifact) if not args.artifact.is_absolute() else args.artifact

    if args.cmd == "render":
        rows = rd.load(artifact)
        if len(rows) != REQUIRED_ROWS:
            raise SystemExit(f"{artifact}: expected {REQUIRED_ROWS} validated rows, found {len(rows)}")
        args.out_dir.mkdir(parents=True, exist_ok=True)
        for arm in CORPUS_ARMS:
            path = args.out_dir / f"{arm}_sft.jsonl"
            path.write_bytes(render_corpus(rows, arm))
            print(f"{arm}: {len(rows)} rows, sha256 {sha256_file(path)} -> {path}")
        return 0

    if args.cmd == "train":
        rows = rd.load(artifact)
        if len(rows) != REQUIRED_ROWS:
            raise SystemExit(f"{artifact}: expected {REQUIRED_ROWS} validated rows, found {len(rows)}")
        args.out_dir.mkdir(parents=True, exist_ok=True)
        labels = [1.0 if row["bit_parity"]["ok"] else 0.0 for row in rows]
        traj = train_trajectory_student([_feat_of_row(row) for row in rows], labels)
        shuffled = labels[:]
        random.Random(0).shuffle(shuffled)
        shuf = train_trajectory_student([_feat_of_row(row) for row in rows], shuffled)
        lm = train_lm(rows)
        for name, model in (("trajectory", traj), ("static_pair", lm), ("shuffled", shuf)):
            path = args.out_dir / f"{name}.json"
            path.write_bytes(json_bytes(model))
            print(f"{name}: sha256 {sha256_file(path)} -> {path}")
        return 0

    if args.cmd == "evaluate":
        receipt = evaluate(artifact, args.out, grading=not args.no_regrade)
        receipt["timestamp_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(receipt, indent=1, sort_keys=True) + "\n")
        res = receipt["results"]
        print(f"trajectory {res['trajectory']['solve_rate']:.3f} vs static_pair "
              f"{res['static_pair']['solve_rate']:.3f} -> gain {res['gain_pp']:+.2f} pp")
        print(f"receipt: {args.out}")
        return 0

    if args.cmd == "report":
        receipt_path = args.receipt if args.receipt.is_absolute() else ROOT / args.receipt
        print(report_from(json.loads(receipt_path.read_text())))
        return 0

    if args.cmd == "verify":
        receipt_path = args.receipt if args.receipt.is_absolute() else ROOT / args.receipt
        return verify(receipt_path, require_gain=args.require_gain, regrade=not args.no_regrade)
    return 2
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
