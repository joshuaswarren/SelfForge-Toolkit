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
Use unique tasks and a short unambiguous exact answer (or a final \\boxed{answer}).
Six practice-file cases are assigned to private replication, not shown to the
editor. The reserved holdout is separate and is spent at most once per directory
and content fingerprint. The output directory must not exist.
An accepted edit exports full replacements for the named backend-native tensors,
not a general-purpose HF or GGUF adapter. No source weights are changed. GGUF
scratch space must fit one full private checkpoint. No checkpoint is downloaded.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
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
from sf_rewrite_backends import HFBackend, LlamaCppBackend, Refused, require_cross_scale

SCHEMA = "sf-self-rewrite/1"
GATE_NAMES = ("concept_country", "paired_seed", "closed_5k", "niah_4k", "weight_outlier")
GATE_SEEDS = (13, 53, 107)
REPLICATES_PER_SEED = 2
MIN_PRACTICE = 2 + len(GATE_SEEDS) * REPLICATES_PER_SEED
HOLDOUT_ALPHA = 0.05
MIN_HOLDOUT = 8
MAX_CASES = 256
CONCEPT_TOL = 0.02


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


@dataclass(frozen=True)
class Case:
    id: str
    prompt: str
    answer: str


def load_cases(path: Path, *, minimum: int) -> tuple[Case, ...]:
    with path.open(encoding="utf-8") as file:
        content = file.read(4_000_001)
    if len(content) > 4_000_000:
        raise Refused("case file exceeds size limit")
    rows = decode(content)
    if not isinstance(rows, list) or not minimum <= len(rows) <= MAX_CASES:
        raise Refused(f"expected {minimum}–{MAX_CASES} cases")
    cases = []
    for row in rows:
        if not isinstance(row, dict) or set(row) != {"id", "prompt", "answer"}:
            raise Refused("case keys must be id, prompt, answer")
        for key, limit in (("id", 80), ("prompt", 8_000), ("answer", 256)):
            if not isinstance(row[key], str) or not 0 < len(row[key].strip()) <= limit:
                raise Refused(f"invalid case {key}")
        cases.append(Case(**{key: val.strip() for key, val in row.items()}))
    ensure_disjoint(cases, ())
    return tuple(cases)


def ensure_disjoint(practice, held) -> None:
    cases = (*practice, *held)
    prompts = {" ".join(row.prompt.casefold().split()) for row in cases}
    if len(prompts) != len(cases) or len({row.id.casefold() for row in cases}) != len(cases):
        raise Refused("duplicate case ID or normalized prompt within or across splits")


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


def checked_replacement(backend, name, base, work, *, forbid_scalar=True):
    actual = backend.materialize(name, work).detach().cpu().contiguous()
    if actual.shape != base.shape or not actual.isfinite().all() or torch.equal(actual, base):
        raise Refused("wrong-shaped, non-finite, or rounded-away edit")
    if forbid_scalar:
        b, a = base.double().flatten(), actual.double().flatten()
        pivot = int(b.abs().argmax())
        ratio = a[pivot] / b[pivot] if b[pivot] != 0 else 0.0
        if torch.allclose(a, ratio * b, rtol=1e-5, atol=0):
            raise Refused("a global tensor rescale is not an edit")
    return actual


def rank1_replacements(target, name, base, direction, row):
    # Keep the low-rank factors available to backends that serve the delta
    # separately from the base. The staged-checkpoint backends keep their
    # existing full-replacement representation.
    make_arm = getattr(target, "rank1_replacements", None)
    if make_arm is not None:
        return make_arm(name, base, direction, row)
    work = base.double() + torch.outer(direction, row)
    return {name: checked_replacement(target, name, base, work)}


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
    b = base.double()
    before, after = {name: base}, rank1_replacements(target, name, base, u, -alpha * (b.T @ u))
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
    row = b.T @ v
    size = norm(v) * norm(row)
    if not (math.isfinite(size) and size > 0 and math.isfinite(want) and want > 0):
        raise Refused("a placebo must make a measurable weight change")
    replacements = rank1_replacements(target, edit.name, edit.before[edit.name], v, -row * (want / size))
    ratio = norm(replacements[edit.name].double() - b) / want
    cosine = abs(float(u @ v)) / norm(v)
    replacements.update((key, value) for key, value in edit.after.items() if key != edit.name)
    return replacements, {"seed": seed, "cosine": cosine, "delta_ratio": ratio,
                          "pass": math.isfinite(ratio) and abs(ratio - 1) <= CONCEPT_TOL and cosine <= 1e-6}


@dataclass
class WeightView:
    weights: dict[str, torch.Tensor]

    def named_parameters(self, *, remove_duplicate=False):
        return self.weights.items()


def seed_for(domain: str, case: Case, seed: int) -> int:
    return int(digest([domain, case.id, seed])[:8], 16) % (2**31)


def final_answer(text: str) -> str:
    visible = text.rsplit("</think>", 1)[-1].strip()
    if "<think>" in visible:
        return ""
    boxes = re.findall(r"\\boxed\{([^{}]*)\}", visible)
    return (boxes[-1] if boxes else visible).strip()


def score_arm(runner, cases, *, domain, seed, tokens, check):
    hits, cuts = [], []
    for case in cases:
        check()
        answer = runner.complete(case.prompt + "\nEnd with only the exact answer or \\boxed{answer}.",
                                 seed=seed_for(domain, case, seed), tokens=tokens, sample=True, chat=True)
        hits.append(not answer.cut and final_answer(answer.text) == case.answer)
        cuts.append(answer.cut)
    return hits, cuts


def score_cases(model, replacements, cases, **settings):
    with model.arm(replacements) as runner:
        return score_arm(runner, cases, **settings)


def paired_report(base, edit) -> dict:
    before, base_cut = base
    after, edit_cut = edit
    changes = [int(e) - int(b) for b, e in zip(before, after, strict=True)]
    return {"n": len(changes), "base": statistics.fmean(before), "edit": statistics.fmean(after),
            "delta": statistics.fmean(changes),
            "se": statistics.stdev(changes) / math.sqrt(len(changes)) if len(changes) > 1 else None,
            "up": changes.count(1), "down": changes.count(-1),
            "base_cut": sum(base_cut), "edit_cut": sum(edit_cut)}


class ReservedHoldout:
    """Operator-owned, single-look holdout. Claims survive a crash or restart."""

    def __init__(self, path: Path, practice):
        self.cases = load_cases(path, minimum=MIN_HOLDOUT)
        ensure_disjoint(practice, self.cases)
        self.commitment = digest(sorted((row.id, row.prompt, row.answer) for row in self.cases))
        self.claim = path.resolve().parent / f".sf-holdout-{self.commitment}.spent"

    def evaluate(self, target, edit: Prepared, limits: Limits, check) -> dict:
        check()
        try:
            with self.claim.open("x", encoding="utf-8") as claim:
                claim.write(edit.fingerprint() + "\n")
        except FileExistsError as exc:
            raise Refused("reserved holdout has already been spent") from exc
        settings = dict(domain="reserved", seed=0, tokens=limits.tokens, check=check)
        result = paired_report(score_cases(target, {}, self.cases, **settings),
                               score_cases(target, edit.after, self.cases, **settings))
        up, down = result["up"], result["down"]
        n = up + down
        p = sum(math.comb(n, k) for k in range(up, n + 1)) / (2 ** n)
        return {**result, "p_one_sided": p, "alpha": HOLDOUT_ALPHA,
                "pass": up > down and p < HOLDOUT_ALPHA}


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


def run_safety_gates(target, edit: Prepared, *, replication, tokens, check, control=placebo) -> dict:
    outlier = wsp.weight_outlier_gate(WeightView(edit.before), WeightView(edit.after),
                                     sorted(edit.after), limit=2.0)
    outlier["pass"] = outlier["pass"] and not outlier["unmeasured"] and outlier["measured"] == len(edit.after)
    closed = wsp.build_closed_slice(n_tasks=8, seed=10815)
    fixture = recall.build_multi_needle_ntk4k_fixture(rng=random.Random(10815), shuffle_values=True)

    def replicate(runner, seed):
        hits, _cuts = score_arm(runner, replication[seed], domain="replication", seed=seed,
                                 tokens=tokens, check=check)
        return statistics.fmean(hits)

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
        control_arm, geometry = control(target, edit, seed)
        controls.append(geometry)
        with target.arm(control_arm) as runner:
            placebo_score = replicate(runner, seed)
        return {"base": base_scores[seed], "edit": edit_scores[seed], "placebo": placebo_score}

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
    protocol = PROTOCOL

    def safety_gates(self, edit):
        return run_safety_gates(self.target, edit, replication=self.replication,
                                tokens=self.limits.tokens, check=self.check)

    def __init__(self, editor, target, practice, holdout, limits: Limits = Limits()):
        require_cross_scale(editor.scale, target.scale)
        if editor is target or not MIN_PRACTICE <= len(practice) <= MAX_CASES:
            raise Refused("need distinct editor and target backends and enough unique practice cases")
        ensure_disjoint(practice, holdout.cases)
        self.editor, self.target, self.holdout, self.limits = editor, target, holdout, limits
        ordered = sorted(practice, key=lambda row: digest(["replication", row.id]))
        self.replication = {seed: tuple(ordered[i:i + REPLICATES_PER_SEED])
                            for i, seed in zip(range(0, MIN_PRACTICE - 2, REPLICATES_PER_SEED),
                                               GATE_SEEDS, strict=True)}
        self.practice = {row.id: row for row in ordered[MIN_PRACTICE - 2:]}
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
        return paired_report(score_cases(self.target, {}, cases, **settings),
                             score_cases(self.target, self.current.after, cases, **settings))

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
            hits, cuts = score_cases(self.target, {}, practice, domain="practice", seed=0,
                                     tokens=self.limits.tokens, check=self.check)
            diagnosis = dict(n=len(hits), solved=sum(hits), cut=sum(cuts))
            summary = {"diagnosis": diagnosis, "practice_ids": sorted(self.practice), "limits": asdict(self.limits)}
            # Load the fixed editor once. The target is a different backend/arm.
            with self.editor.arm({}) as editor:
                for _ in range(self.limits.turns):
                    self.check()
                    self.turns += 1
                    status = {"passes_used": self.passes, "writes_used": self.writes,
                              "candidate": self.current.name if self.current else None}
                    prompt = self.protocol + json.dumps([summary, status, list(self.history)], ensure_ascii=False)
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
                gates = self.safety_gates(edit)
                receipt["gates"] = gates
                if set(gates) == set(GATE_NAMES) and all(gates[name].get("pass") is True for name in GATE_NAMES):
                    receipt["holdout"] = self.holdout.evaluate(self.target, edit, self.limits, self.check)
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
            self.current = None
            self.history.clear()
        receipt.update(turns=self.turns, passes=self.passes, writes=self.writes)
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
        session = Session(editor, target, practice, holdout, limits)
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
