#!/usr/bin/env python3
"""Run a sealed, training-free, cross-scale weight-rewrite session (WB #382).

Clean-room adaptation of Fan et al., arXiv:2611.21885v3, Algorithms 1–4:
fixed editor, starting diagnosis, bounded turns/reads/paired generation, checked
CPU-side edits, and explicit SUBMIT or WITHDRAW. The editor speaks a closed JSON
protocol, not Python. It never sees the reserved split or final gate results.

Example (only local checkpoints; a compatible runtime must already be installed):
  python scripts/sf_self_rewrite.py --editor /models/qwen4-35b \
    --target /models/qwen35-9b.gguf --practice practice.json \
    --holdout reserved.json --out session-01

Practice/holdout files are JSON arrays of {"id": ..., "prompt": ..., "answer": ...}.
Optional "verifier" is exact (default), json-unit, python-ast, or semantic.
JSON units compare typed output with the reference; Python syntax/AST comparison
never executes candidate code. Set "group" for task variants that must stay in
one split. Private replication takes six groups from the practice file.
Use --fast-verifier with a distinct local 9B/12B checkpoint for semantic tasks in
practice or replication. The fixed 35B model judges unresolved replication and
reserved semantic cases only after editor exit. The output directory must not exist.
An accepted edit exports full replacements for the named backend-native tensors,
not a general-purpose HF or GGUF adapter. No source weights are changed. GGUF
scratch space must fit one full private checkpoint. No checkpoint is downloaded.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import statistics
import time
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

import loopres_recall_gate as recall
import wsp_edit as wsp
from sf_rewrite_backends import HFBackend, LlamaCppBackend, ModelScale, Refused, require_cross_scale
from shared_verifier_router import (
    MODES, Attempt, Case, SharedVerifier, Split, VerificationError, assert_disjoint,
    judge_prompt, judge_reply, normalized,
)

SCHEMA = "sf-self-rewrite/1"
GATE_NAMES = ("concept_country", "paired_seed", "closed_5k", "niah_4k", "weight_outlier")
GATE_SEEDS = (13, 53, 107)
REPLICATES_PER_SEED = 2
MIN_PRACTICE = 2 + len(GATE_SEEDS) * REPLICATES_PER_SEED
HOLDOUT_ALPHA = 0.05
MIN_HOLDOUT = 8
MAX_CASES = 256
CONCEPT_TOL = 0.02
_RANK1_TILE_VALUES = 1 << 18  # at most 2 MiB of FP64 outer product for usual row widths


def digest(data) -> str:
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def integer(value, lower: int, upper: int, label: str) -> int:
    if type(value) is not int or not lower <= value <= upper:
        raise Refused(f"{label} must be an integer in [{lower}, {upper}]")
    return value


def number(value, lower: float, upper: float, label: str) -> float:
    if type(value) not in (int, float) or not lower <= value <= upper:
        raise Refused(f"{label} must be a finite number in [{lower}, {upper}]")
    return float(value)


def _unique(pairs):
    fields = {}
    for key, value in pairs:
        if key in fields:
            raise Refused("duplicate JSON key")
        fields[key] = value
    return fields


def _nonfinite(_value):
    raise Refused("non-finite JSON number")


def decode(text: str):
    try:
        return json.loads(text, object_pairs_hook=_unique, parse_constant=_nonfinite)
    except (ValueError, RecursionError) as exc:
        raise Refused("invalid or ambiguous JSON") from exc


def load_cases(path: Path, *, minimum: int) -> tuple[Case, ...]:
    with path.open(encoding="utf-8") as file:
        content = file.read(4_000_001)
    if len(content) > 4_000_000:
        raise Refused("case file exceeds size limit")
    rows = decode(content)
    if not isinstance(rows, list) or not minimum <= len(rows) <= MAX_CASES:
        raise Refused(f"expected {minimum}–{MAX_CASES} cases")
    cases = []
    required, optional = {"id", "prompt", "answer"}, {"verifier", "group"}
    for row in rows:
        if not isinstance(row, dict) or not required <= row.keys() <= required | optional:
            raise Refused("case keys must be id, prompt, answer, and optionally verifier or group")
        for key, limit in (("id", 80), ("prompt", 8_000), ("answer", 2_000), ("verifier", 16), ("group", 80)):
            if key == "group" and row.get(key) is None:
                continue
            if key in row and (not isinstance(row[key], str) or not 0 < len(row[key].strip()) <= limit):
                raise Refused(f"invalid case {key}")
        case = Case(**{key: val.strip() for key, val in row.items() if val is not None})
        if case.verifier not in MODES:
            raise Refused("unknown case verifier mode")
        cases.append(case)
    ensure_disjoint(cases, ())
    return tuple(cases)


def ensure_disjoint(practice, held) -> None:
    try:
        assert_disjoint({Split.PRACTICE: practice, Split.RESERVED: held})
    except VerificationError as exc:
        raise Refused(str(exc)) from exc


def partition_practice(cases):
    groups = {}
    for case in sorted(cases, key=lambda case: case.id):
        groups.setdefault(case.split_group, []).append(case)
    keys = sorted(groups, key=lambda key: digest(["replication", key]))
    n = len(GATE_SEEDS) * REPLICATES_PER_SEED
    public = tuple(row for key in keys[n:] for row in groups[key])
    if len(public) < 2:
        raise Refused("need six private replication groups and at least two practice cases outside them")
    # Pick one representative per private group; the other variants are never
    # exposed to the editor or silently moved back to its practice pool.
    replication = {seed: tuple(groups[key][0] for key in keys[i:i + REPLICATES_PER_SEED])
                   for i, seed in zip(range(0, n, REPLICATES_PER_SEED), GATE_SEEDS, strict=True)}
    return public, replication


@dataclass(frozen=True)
class Limits:
    turns: int = 24
    passes: int = 8
    writes: int = 12
    seconds: int = 7200
    tokens: int = 512

    def __post_init__(self):
        for key, lo, hi in (("turns", 1, 160), ("passes", 1, 20), ("writes", 1, 200),
                            ("seconds", 1, 86400), ("tokens", 16, 16384)):
            integer(getattr(self, key), lo, hi, key)


@dataclass(frozen=True)
class Prepared:
    name: str
    direction: torch.Tensor
    before: dict[str, torch.Tensor]
    after: dict[str, torch.Tensor]

    def fingerprint(self) -> str:
        sha = hashlib.sha256()
        for arm in (self.before, self.after):
            for name, weight in sorted(arm.items()):
                sha.update(json.dumps([name, str(weight.dtype), list(weight.shape)]).encode())
                sha.update(weight.contiguous().view(torch.uint8).numpy().tobytes())
        return sha.hexdigest()


def norm(x: torch.Tensor) -> float:
    return float(torch.linalg.vector_norm(x))


def _rank1_attenuation(base, direction, alpha):
    """Use the same FP64 projection and separate multiply/subtract operations."""
    work = base.double()
    projected = work.T @ direction
    if work is base:  # .double() aliases an already-FP64 before tensor.
        work = work.clone()
    rows = max(1, _RANK1_TILE_VALUES // work.shape[1])
    for tile, u in zip(work.split(rows, dim=0), direction.split(rows)):
        delta = torch.outer(u, projected)
        delta.mul_(alpha)
        tile.sub_(delta)
    return work


def checked_replacement(backend, name, base, work, *, forbid_scalar=True):
    actual = backend.materialize(name, work).detach().cpu().contiguous()
    if actual.shape != base.shape or torch.equal(actual, base):
        raise Refused("wrong-shaped, non-finite, or rounded-away edit")
    a = actual.flatten()
    if not all(tile.isfinite().all() for tile in a.split(_RANK1_TILE_VALUES)):
        raise Refused("wrong-shaped, non-finite, or rounded-away edit")
    if forbid_scalar:
        b = base.flatten()
        # The stored floats are exactly representable in FP64, so widening
        # doesn't change the argmax or its first-index tie break.
        pivot = int(b.abs().argmax())
        pivot_weight = b[pivot].double()
        ratio = a[pivot].double() / pivot_weight if pivot_weight != 0 else 0.0
        if all(torch.allclose(a_tile.double(), ratio * b_tile.double(), rtol=1e-5, atol=0)
               for a_tile, b_tile in zip(a.split(_RANK1_TILE_VALUES), b.split(_RANK1_TILE_VALUES))):
            raise Refused("a global tensor rescale is not an edit")
    return actual


def prepare(target, name: str, direction, strength, offset: float | None) -> Prepared:
    targets = target.targets()
    if not isinstance(name, str) or targets.get(name, (None,))[0] != "rank1":
        raise Refused("SAVE requires a whitelisted rank-1 projection")
    width = targets[name][1][0]
    if isinstance(direction, list) and len(direction) == width <= 16384:
        u = torch.tensor([number(n, -1.0, 1.0, "direction element") for n in direction], dtype=torch.float64)
    else:
        row = integer(direction, 0, width - 1, "output row")
        u = torch.zeros(width, dtype=torch.float64)
        u[row] = 1.0
    size = norm(u)
    if not size:
        raise Refused("rank-1 direction is zero")
    u /= size
    alpha = number(strength, 1e-6, 1.0, "attenuation")
    base = target.weight(name)
    work = _rank1_attenuation(base, u, alpha)
    before, after = {name: base}, {name: checked_replacement(target, name, base, work)}
    if offset is not None:
        offset = number(offset, -wsp.DEFAULT_DT_MAX_OFFSET, wsp.DEFAULT_DT_MAX_OFFSET, "dt_bias offset")
        if target.scale.family not in {"qwen4_moe", "qwen3_5"} or not offset:
            raise Refused("only Qwen GDN supports nonzero dt_bias offsets")
        dt_names = [k for k, (kind, _) in targets.items() if kind == "dt_bias"]
        if not dt_names:
            raise Refused("no GDN dt_bias tensors in this checkpoint")
        for k in dt_names:
            before[k] = target.weight(k)
            after[k] = checked_replacement(target, k, before[k], before[k].double() + offset, forbid_scalar=False)
    return Prepared(name, u, before, after)


def placebo(target, edit: Prepared, seed: int) -> tuple[dict, dict]:
    # WSP's Concept Country direction helper plus per-target norm matching.
    u = edit.direction
    directions = wsp.DirectionSet(u, u, {})
    v = wsp.placebo_directions(directions, seed).closing.double()
    b = edit.before[edit.name].double()
    want = norm(edit.after[edit.name].double() - b)
    delta = torch.outer(v, b.T @ v)
    size = norm(delta)
    if not (math.isfinite(size) and size > 0 and math.isfinite(want) and want > 0):
        raise Refused("a placebo must make a measurable weight change")
    shifted = checked_replacement(target, edit.name, edit.before[edit.name], b - delta * (want / size))
    ratio = norm(shifted.double() - b) / want
    cosine = abs(float(u @ v)) / norm(v)
    replacements = {**edit.after, edit.name: shifted}  # dt goes on both arms
    return replacements, {"seed": seed, "cosine": cosine, "delta_ratio": ratio,
                          "pass": math.isfinite(ratio) and abs(ratio - 1) <= CONCEPT_TOL and cosine <= 1e-6}


@dataclass
class WeightView:
    weights: dict[str, torch.Tensor]

    def named_parameters(self, *, remove_duplicate=False):
        return self.weights.items()


def seed_for(domain: str, case: Case, seed: int) -> int:
    return int(digest([domain, case.id, seed])[:8], 16) % (2**31)


def visible_text(text: str) -> str:
    visible = text.rsplit("</think>", 1)[-1].strip()
    return "" if "<think>" in visible else visible


def final_answer(text: str) -> str:
    visible = visible_text(text)
    boxes = re.findall(r"\\boxed\{([^{}]*)\}", visible)
    return (boxes[-1] if boxes else visible).strip()


class ModelJudge:
    """Load a local read-only arm once per batch, only if the router needs it."""

    def __init__(self, backend, *, check):
        self.backend, self.check = backend, check

    def __call__(self, requests):
        self.check()
        with self.backend.arm({}) as runner:
            results = []
            for request in requests:
                self.check()
                response = runner.complete(judge_prompt(request), seed=0, tokens=256, sample=False, chat=True)
                results.append(judge_reply(response.text, len(request.answers), cut=response.cut))
        return results


def collect_arm(runner, cases, *, domain, seed, tokens, check):
    attempts = {}
    for case in cases:
        check()
        instruction = {
            "json-unit": "Return only the JSON output.",
            "python-ast": "Return only the Python source, with no Markdown fences.",
            "semantic": "Return a concise answer.",
        }.get(case.verifier, "End with only the exact answer or \\boxed{answer}.")
        reply = runner.complete(case.prompt + "\n" + instruction, seed=seed_for(domain, case, seed),
                                tokens=tokens, sample=True, chat=True)
        extract = final_answer if case.verifier == "exact" else visible_text
        attempts[case.id] = Attempt(extract(reply.text), reply.cut)
    return attempts


def collect_cases(model, replacements, cases, **settings):
    with model.arm(replacements) as runner:
        return collect_arm(runner, cases, **settings)


def grade_arms(verifier, split, *arms):
    return verifier.grade(split, {key: tuple(arm[key] for arm in arms) for key in arms[0]})


def paired_report(grades, base, edit) -> dict:
    pairs = [(b, e) for b, e in grades.values() if b is not None and e is not None]
    changes = [int(e) - int(b) for b, e in pairs]
    return {"n": len(grades), "graded_pairs": len(pairs), "ungraded_pairs": len(grades) - len(pairs),
            "base": statistics.fmean(b for b, _ in pairs) if pairs else None,
            "edit": statistics.fmean(e for _, e in pairs) if pairs else None,
            "delta": statistics.fmean(changes) if pairs else None,
            "se": statistics.stdev(changes) / math.sqrt(len(changes)) if len(changes) > 1 else None,
            "up": changes.count(1), "down": changes.count(-1),
            "base_cut": sum(a.cut for a in base.values()), "edit_cut": sum(a.cut for a in edit.values())}


class ReservedHoldout:
    """Operator-owned, single-look holdout. Claims survive a crash or restart."""

    def __init__(self, path: Path, practice):
        self.cases = load_cases(path, minimum=MIN_HOLDOUT)
        ensure_disjoint(practice, self.cases)
        self.commitment = digest([asdict(row) for row in sorted(self.cases, key=lambda row: row.id)])
        journal = path.resolve().parent
        # Reordering rows, relabeling IDs or changing grading rules does not
        # make the same set of questions eligible for another look.
        prompt_set = digest(sorted(normalized(row.prompt) for row in self.cases))
        self.claim = journal / f".sf-holdout-{prompt_set}.spent"
        legacy = digest(sorted((row.id, row.prompt, row.answer) for row in self.cases))
        self.legacy_claim = journal / f".sf-holdout-{legacy}.spent"

    def evaluate(self, target, edit: Prepared, limits: Limits, check, *, verifier: SharedVerifier) -> dict:
        check()
        candidate = edit.fingerprint()

        def claim():
            try:
                with self.claim.open("x", encoding="utf-8") as file:
                    file.write(candidate + "\n")
                    file.flush()
                    os.fsync(file.fileno())
            except FileExistsError as exc:
                raise Refused("reserved holdout has already been spent") from exc

        if self.claim.exists() or self.legacy_claim.exists():
            raise Refused("reserved holdout has already been spent")
        verifier.start_reserved(candidate, claim=claim)
        settings = dict(domain="reserved", seed=0, tokens=limits.tokens, check=check)
        base = collect_cases(target, {}, self.cases, **settings)
        candidate_arm = collect_cases(target, edit.after, self.cases, **settings)
        result = paired_report(grade_arms(verifier, Split.RESERVED, base, candidate_arm), base, candidate_arm)
        up, down = result["up"], result["down"]
        n = up + down
        p = sum(math.comb(n, k) for k in range(up, n + 1)) / (2 ** n)
        return {**result, "p_one_sided": p, "alpha": HOLDOUT_ALPHA,
                "pass": not result["ungraded_pairs"] and up > down and p < HOLDOUT_ALPHA}


# The WSP/LT2 fixtures use synthetic token IDs. Native models instead see a
# text rendering of the same contract/needle locations, and the existing
# scorers consume their predicted values. A nominal fixture length is never
# enough; every native prompt is token-counted at the actual model boundary.
FILLER = (" a", " b", " c", " d", " e", " f", " g", " h")


def padding(ids) -> str:
    return "".join(FILLER[i % len(FILLER)] for i in ids)


def contract_prompt(tokens) -> str:
    pos = tokens.index(wsp.CLOSED_SLICE_MARKER)
    return ("Read the code trace below. Recover the numeric value of LIMIT. Ignore the filler.\n"
            + padding(tokens[:pos]) + f"\n# required contract: LIMIT = {tokens[pos + 1]}\n"
            + padding(tokens[pos + 2:-1]) + "\nReturn only the value of LIMIT:\n")


def needle_prompt(fixture, key: str) -> str:
    pieces = ["Find the requested record in the ledger below. Ignore the filler.\n"]
    cursor = 0
    for needle in fixture.needles:
        pieces.extend((padding(fixture.tokens[cursor:needle.position]),
                       f"\nledger record {needle.label} has value {needle.value_id}\n"))
        cursor = needle.position + 2
    pieces.extend((padding(fixture.tokens[cursor:]), f"\nReturn only the numeric value for {key}:\n"))
    return "".join(pieces)


def numeric_probe(runner, prompt, *, floor, seed, check) -> tuple[int, int]:
    check()
    n = runner.token_count(prompt)
    if n < floor:
        raise Refused(f"runtime probe context is only {n} tokens; expected {floor} or more")
    reply = runner.complete(prompt, seed=seed, tokens=8, sample=False, chat=False)
    value = final_answer(reply.text)
    return (int(value) if not reply.cut and re.fullmatch(r"[0-9]{1,5}", value) else -1), n


def long_scores(runner, closed, fixture, *, check) -> dict:
    lengths = []

    def policy(tokens):
        prediction, length = numeric_probe(runner, contract_prompt(tokens), floor=wsp.CLOSED_SLICE_FLOOR,
                                           seed=0, check=check)
        lengths.append(length)
        return prediction

    tasks = wsp.score_closed_slice(policy, closed)
    predictions, needle_lengths = {}, []
    for needle in fixture.needles:
        value, length = numeric_probe(runner, needle_prompt(fixture, needle.label), floor=recall.NTK_4K_CTX,
                                       seed=0, check=check)
        predictions[needle.label] = value
        needle_lengths.append(length)
    return {"closed": tasks, "niah": recall.score_needle_hits(fixture, predictions, seed=10815),
            "closed_ctx": min(lengths), "niah_ctx": min(needle_lengths)}


def run_safety_gates(target, edit: Prepared, *, replication, tokens, check, verifier: SharedVerifier) -> dict:
    outlier = wsp.weight_outlier_gate(WeightView(edit.before), WeightView(edit.after),
                                     sorted(edit.after), limit=2.0)
    outlier["pass"] = outlier["pass"] and not outlier["unmeasured"] and outlier["measured"] == len(edit.after)
    closed = wsp.build_closed_slice(n_tasks=8, seed=10815)
    fixture = recall.build_multi_needle_ntk4k_fixture(rng=random.Random(10815), shuffle_values=True)

    def replicate(runner, seed):
        return collect_arm(runner, replication[seed], domain="replication", seed=seed,
                           tokens=tokens, check=check)

    check()
    with target.arm({}) as runner:
        base = long_scores(runner, closed, fixture, check=check)
        base_scores = {seed: replicate(runner, seed) for seed in GATE_SEEDS}
    check()
    with target.arm(edit.after) as runner:
        candidate = long_scores(runner, closed, fixture, check=check)
        edit_scores = {seed: replicate(runner, seed) for seed in GATE_SEEDS}
    retention = wsp.closed_slice_gate(base["closed"], candidate["closed"])
    retention["ctx_len"] = min(base["closed_ctx"], candidate["closed_ctx"])
    retention["pass"] = retention["pass"] and not retention["unmeasured_strata"]
    niah = recall.recall_regression_gate(base["niah"], candidate["niah"], min_keys=2)
    niah = {**niah, "ctx_len": min(base["niah_ctx"], candidate["niah_ctx"]), "pass": niah["ok"]}
    controls = []

    def effect(seed):
        check()
        control_arm, geometry = placebo(target, edit, seed)
        controls.append(geometry)
        with target.arm(control_arm) as runner:
            placebo_answers = replicate(runner, seed)
        judged = grade_arms(verifier, Split.REPLICATION, base_scores[seed], edit_scores[seed], placebo_answers)
        if any(g is None for grades in judged.values() for g in grades):
            raise Refused("replication verifier abstained; reserved holdout not consumed")
        return {arm: statistics.fmean(grades[i] for grades in judged.values())
                for i, arm in enumerate(("base", "edit", "placebo"))}

    paired = wsp.paired_seed_gate(effect, seeds=GATE_SEEDS)
    concept = {"per_seed": controls, "pass": len(controls) == len(GATE_SEEDS) and all(
        geometry["pass"] and row["delta"] > 0 for geometry, row in zip(controls, paired["per_seed"], strict=True)
    )}
    return dict(zip(GATE_NAMES, (concept, paired, retention, niah, outlier), strict=True))


ACTIONS = {
    "LIST": {"page"}, "INSPECT": {"name", "row"}, "READ": {"id", "arm"}, "GENERATE": {"ids", "seed"},
    "SAVE": {"name", "direction", "strength", "dt_offset"}, "DROP": set(), "SUBMIT": set(), "WITHDRAW": set(),
}
PROTOCOL = """You are the fixed editor in a sealed cross-scale weight rewrite.
Improve exact-answer accuracy using only this bounded workbench. Do not output code.
Respond with exactly one JSON object (after any closed thinking block):
{"action":"LIST","page":0} lists output projections and GDN tensor capabilities, 16 at a time.
{"action":"INSPECT","name":"...","row":0} returns a bounded slice of one base weight row.
{"action":"READ","id":"...","arm":"BASE"} reads a practice item and top next-token logprobs (BASE or EDIT).
{"action":"GENERATE","ids":["...","..."],"seed":0} compares current edit and base on practice, paired.
{"action":"SAVE","name":"...","direction":0,"strength":0.1,"dt_offset":null}
replaces the single candidate with W - strength*u*(u^T*W). Direction is an output
row index or a full vector in [-1, 1]. On Qwen only, optionally apply the same
bounded nonzero dt_bias offset to all supported GDN layers; never on Gemma.
{"action":"DROP"} clears the working edit. {"action":"WITHDRAW"} ends without it.
{"action":"SUBMIT"} freezes the working edit and ends the session immediately.
There is no holdout access, interim result, or second attempt after SUBMIT.
"""


def read_action(text: str) -> dict:
    visible = text.rsplit("</think>", 1)[-1].strip()
    if len(visible) > 65536:
        raise Refused("editor response exceeds action size limit")
    action = decode(visible)
    if (not isinstance(action, dict) or not isinstance(action.get("action"), str)
            or action["action"] not in ACTIONS or set(action) - {"action"} != ACTIONS[action["action"]]):
        raise Refused("expected one recognized action with its exact fields")
    return action


class Session:
    def __init__(self, editor, target, practice, holdout, limits: Limits = Limits(), *, fast_verifier=None):
        require_cross_scale(editor.scale, target.scale)
        if editor is target or not MIN_PRACTICE <= len(practice) <= MAX_CASES:
            raise Refused("need distinct editor and target backends and enough unique practice cases")
        ensure_disjoint(practice, holdout.cases)
        self.editor, self.target, self.holdout, self.limits = editor, target, holdout, limits
        public, self.replication = partition_practice(practice)
        replication_cases = tuple(case for batch in self.replication.values() for case in batch)
        self.practice = {row.id: row for row in public}
        if fast_verifier is None and any(row.verifier == "semantic" for row in (*public, *replication_cases)):
            raise Refused("semantic practice/replication requires --fast-verifier")
        if fast_verifier is not None and (
            fast_verifier is editor or fast_verifier is target or fast_verifier.scale not in {
                ModelScale("qwen3_5", 9), ModelScale("gemma4_unified", 12),
            }
        ):
            raise Refused("fast verifier must be a separate local Qwen3.5 9B or Gemma4 Unified 12B model")
        fast = ModelJudge(fast_verifier, check=self.check) if fast_verifier is not None else None
        self.verifier = SharedVerifier(
            {Split.PRACTICE: public, Split.REPLICATION: replication_cases, Split.RESERVED: holdout.cases},
            fast=fast, flagship=ModelJudge(editor, check=self.check),
        )
        self.history = deque(maxlen=5)
        self.current = None
        self.passes = self.writes = self.turns = 0
        self.started = False

    def check(self):
        if time.monotonic() >= self.deadline:
            raise Refused("session wall budget expired")

    def practice_case(self, key):
        if not isinstance(key, str) or key not in self.practice:
            raise Refused("unknown practice ID")
        return self.practice[key]

    def act(self, action):
        op = action["action"]
        if op == "LIST":
            page = integer(action["page"], 0, 1000, "page")
            return sorted(self.target.targets().items())[16 * page:16 * (page + 1)]
        if op == "INSPECT":
            name = action["name"]
            if not isinstance(name, str) or name not in self.target.targets():
                raise Refused("unknown editable tensor")
            w = self.target.weight(name)
            row = integer(action["row"], 0, w.shape[0] - 1, "row")
            return {"values": w[row].flatten()[:16].tolist(), "outlier_ratio": wsp.weight_outlier_ratio(w)}
        if op in {"SAVE", "DROP"}:
            if self.writes >= self.limits.writes:
                raise Refused("write budget exhausted")
            self.writes += 1
            self.current = (None if op == "DROP" else prepare(self.target, action["name"], action["direction"],
                            action["strength"], action["dt_offset"]))
            return {"candidate": self.current.name if self.current else None}
        if self.passes >= self.limits.passes:
            raise Refused("forward pass budget exhausted")
        if op == "READ":
            case = self.practice_case(action["id"])
            arm = action["arm"]
            if arm not in ("EDIT", "BASE") or (arm == "EDIT" and self.current is None):
                raise Refused("READ needs BASE or a prepared EDIT")
            self.passes += 1
            with self.target.arm(self.current.after if arm == "EDIT" else {}) as runner:
                self.check()
                logits = runner.read(case.prompt)
            return {"prompt": case.prompt[:1000], "answer": case.answer, "next_token": logits}
        ids = action["ids"]
        if not isinstance(ids, list) or not 1 <= len(ids) <= 8:
            raise Refused("GENERATE needs 1–8 distinct practice IDs")
        cases = [self.practice_case(key) for key in ids]
        if len({row.id for row in cases}) != len(ids) or self.current is None:
            raise Refused("GENERATE needs distinct practice IDs and a prepared edit")
        seed = integer(action["seed"], 0, 2**31 - 1, "seed")
        self.passes += 1
        settings = dict(domain="practice", seed=seed, tokens=self.limits.tokens, check=self.check)
        base = collect_cases(self.target, {}, cases, **settings)
        edit = collect_cases(self.target, self.current.after, cases, **settings)
        return paired_report(grade_arms(self.verifier, Split.PRACTICE, base, edit), base, edit)

    def run(self) -> tuple[dict, Prepared | None]:
        if self.started:
            raise Refused("a sealed session cannot be resumed or rerun")
        self.started = True
        self.deadline = time.monotonic() + self.limits.seconds
        receipt = {"schema": SCHEMA, "editor": asdict(self.editor.scale), "target": asdict(self.target.scale),
                   "holdout_commitment": self.holdout.commitment, "limits": asdict(self.limits),
                   "decision": "WITHDRAW", "verdict": "withdrawn"}
        accepted = None
        try:
            self.check()
            practice = list(sorted(self.practice.values(), key=lambda case: case.id))[:4]
            attempts = collect_cases(self.target, {}, practice, domain="practice", seed=0,
                                     tokens=self.limits.tokens, check=self.check)
            grades = grade_arms(self.verifier, Split.PRACTICE, attempts)
            diagnosis = dict(n=len(grades), solved=sum(g[0] is True for g in grades.values()),
                             ungraded=sum(g[0] is None for g in grades.values()),
                             cut=sum(a.cut for a in attempts.values()))
            summary = {"diagnosis": diagnosis, "practice_ids": sorted(self.practice), "limits": asdict(self.limits)}
            # Load the fixed editor once. The target is a different backend/arm.
            with self.editor.arm({}) as editor:
                for _ in range(self.limits.turns):
                    self.check()
                    self.turns += 1
                    status = {"passes_used": self.passes, "writes_used": self.writes,
                              "candidate": self.current.name if self.current else None}
                    prompt = PROTOCOL + json.dumps([summary, status, list(self.history)], ensure_ascii=False)
                    reply = editor.complete(prompt, seed=self.turns, tokens=2048, sample=True, chat=True)
                    self.check()
                    try:
                        if reply.cut:
                            raise Refused("incomplete response; provide one short action")
                        action = read_action(reply.text)
                        op = action["action"]
                        if op in {"SUBMIT", "WITHDRAW"}:
                            receipt["decision"] = op
                            break
                        result = self.act(action)
                        self.history.append({"action": op, "result": result})
                    except Refused as exc:
                        self.history.append({"refused": str(exc)})
                else:
                    receipt["reason"] = "turn budget exhausted"
            if receipt["decision"] == "SUBMIT":
                self.check()
                if self.current is None:
                    raise Refused("SUBMIT requires a candidate; no holdout consumed")
                edit = self.current
                receipt["candidate_digest"] = edit.fingerprint()
                self.verifier.freeze(receipt["candidate_digest"])
                gates = run_safety_gates(self.target, edit, replication=self.replication,
                                         tokens=self.limits.tokens, check=self.check, verifier=self.verifier)
                receipt["gates"] = gates
                if set(gates) == set(GATE_NAMES) and all(gates[name].get("pass") is True for name in GATE_NAMES):
                    receipt["holdout"] = self.holdout.evaluate(self.target, edit, self.limits, self.check,
                                                               verifier=self.verifier)
                    self.check()
                    if receipt["holdout"].get("pass") is True:
                        receipt["verdict"] = "accepted"
                        accepted = edit
                    else:
                        receipt["verdict"] = "rejected-holdout"
                else:
                    receipt["verdict"] = "rejected-safety-gates"
        except (Refused, ValueError, RuntimeError, OSError) as exc:
            receipt.update(verdict="refused", reason=str(exc))
        finally:
            self.verifier.close()
            self.current = None
            self.history.clear()
        receipt.update(turns=self.turns, passes=self.passes, writes=self.writes, verifier=self.verifier.usage())
        return receipt, accepted


def backend(path, *, device, gpu_layers, context, scratch):
    if path.is_file() and path.suffix.lower() == ".gguf":
        return LlamaCppBackend(path, gpu_layers=gpu_layers, context=context, scratch=scratch)
    if path.is_dir() and (path / "config.json").is_file():
        return HFBackend(path, device=device, context=context)
    raise Refused("supply a local Transformers checkpoint directory or a single GGUF")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("editor", "target", "practice", "holdout", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--fast-verifier", type=Path, help="separate local 9B/12B semantic verifier checkpoint")
    parser.add_argument("--scratch", type=Path, help="directory for a temporary GGUF arm")
    parser.add_argument("--device", default="cpu", help="HF device (cpu or cuda for paired sampling)")
    parser.add_argument("--gpu-layers", type=int, default=0, help="llama.cpp GPU layers (-1 for all)")
    parser.add_argument("--context", type=int, default=16384)
    defaults = Limits()
    for name, value in asdict(defaults).items():
        parser.add_argument(f"--{name}", type=int, default=value)
    args = parser.parse_args(argv)
    try:
        limits = Limits(**{name: getattr(args, name) for name in asdict(defaults)})
        context = integer(args.context, 6144, 131072, "context")
        integer(args.gpu_layers, -1, 1000, "gpu layers")
        practice = load_cases(args.practice, minimum=MIN_PRACTICE)
        holdout = ReservedHoldout(args.holdout, practice)
        if args.out.exists():
            raise Refused(f"output directory already exists: {args.out}")
        kwargs = dict(device=args.device, gpu_layers=args.gpu_layers, context=context, scratch=args.scratch)
        editor, target = (backend(path, **kwargs) for path in (args.editor, args.target))
        fast = None
        if args.fast_verifier is not None:
            if args.fast_verifier.resolve() in {args.editor.resolve(), args.target.resolve()}:
                raise Refused("fast verifier must not reuse the editor or target checkpoint path")
            fast = backend(args.fast_verifier, **kwargs)
        session = Session(editor, target, practice, holdout, limits, fast_verifier=fast)
        args.out.mkdir(mode=0o700)
        receipt, edit = session.run()
        if edit is not None:
            from safetensors.torch import save_file

            artifact = args.out / "replacement.safetensors"
            save_file(edit.after, artifact, metadata={"candidate_digest": receipt["candidate_digest"]})
            receipt["artifact"] = artifact.name
        text = json.dumps(receipt, indent=2, allow_nan=False) + "\n"
        (args.out / "receipt.json").write_text(text, encoding="utf-8")
        print(text, end="")
        return 0 if receipt["verdict"] in {"accepted", "withdrawn"} else 2
    except (ValueError, RuntimeError, OSError, ImportError) as exc:
        parser.exit(2, f"refused: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
