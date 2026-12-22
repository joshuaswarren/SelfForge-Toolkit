"""The ablation runner: one arm, one budget, everything else held fixed.

``run_arm`` trains a fresh student on exactly ``budget`` traces (a
``BudgetGuard`` refuses the N+1'th) for ``steps_for(budget)`` optimizer steps,
so at a given budget every arm sees the same number of updates and the same
sample count; only the arm's mechanism differs (``arms.arm_specs``). The
result carries what was consumed and what it scored, plus the arm's own
diagnostics (nightly consolidation log, halting histogram, clustering).
"""
from __future__ import annotations

import hashlib
import math
import random
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

import torch

from .arms import ARMS, Arm
from .budgets import BUDGETS, BudgetGuard, nested_plan
from .clustering import select_budgeted
from .credit import assign_coreglass_credit
from .fast_weights import HoldoutGuard, NightlyConsolidator
from .student import ToyStudent
from .traces import VerifiedTrace, synthetic_pool, tokenize

SCHEMA = "selfforge-efficiency-lab/1"

StudentFactory = Callable[[Arm, int], Any]
HoldoutEval = Callable[[Any], dict[str, float]]


@dataclass
class LabConfig:
    budgets: tuple[int, ...] = BUDGETS
    arms: tuple[Arm, ...] = ARMS
    seed: int = 0
    batch_size: int = 16
    epochs: int = 1
    lr: float = 0.05
    lr_fast: float = 0.1
    # toy student (CPU stand-in)
    vocab: int = 32
    d_model: int = 16
    max_loops: int = 3
    seq_len: int = 6
    # arm mechanisms
    nights: int = 10               # fast-weight nights per budget
    surprise_gain: float = 0.02    # nats of probe-NLL gain a night must produce to count as surprise
    holdout_tolerance: float = 0.0
    halt_eps: float = 0.05         # marginal-NLL halting threshold (nats)
    clusters: int = 4
    truncate_rank: int | None = None
    target: float | None = None    # holdout score for "traces to target" (None = not computed)

    def steps_for(self, budget: int) -> int:
        return math.ceil(budget / self.batch_size) * self.epochs

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["arms"] = [a.value for a in self.arms]
        d["budgets"] = list(self.budgets)
        return d


@dataclass
class ArmResult:
    arm: str
    budget: int
    traces_used: list[int]
    steps: int
    tokens: int
    nll_train: float
    holdout: dict[str, float]
    nights: list[dict[str, Any]] = field(default_factory=list)
    loops_mean: float | None = None
    loops_hist: dict[str, int] = field(default_factory=dict)
    clusters: dict[str, Any] | None = None
    wall_s: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class LabResult:
    schema: str
    config: dict[str, Any]
    pool_size: int
    results: list[ArmResult]
    metrics: dict[str, Any] = field(default_factory=dict)
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"schema": self.schema, "config": self.config, "pool_size": self.pool_size,
                "results": [r.to_dict() for r in self.results], "metrics": self.metrics, "note": self.note}


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def default_student_factory(cfg: LabConfig) -> StudentFactory:
    """Fresh toy student per (arm, seed): looped depth only for the looped arm."""
    def factory(arm: Arm, seed: int) -> ToyStudent:
        loops = cfg.max_loops if arm == Arm.LOOPED_CLUSTER else 1
        return ToyStudent(vocab=cfg.vocab, d_model=cfg.d_model, max_loops=loops, seed=seed)
    return factory


def arm_weights(arm: Arm, traces: Sequence[VerifiedTrace]) -> list[float]:
    """Per-trace loss weights of an arm: 1.0 everywhere except for the credit arm, whose
    weights are normalised to mean 1 so that it trains at the same loss scale as the baseline
    (the control for "the arm only re-weights samples")."""
    if arm != Arm.COREGLASS_CREDIT or not traces:
        return [1.0] * len(traces)
    weights = assign_coreglass_credit(traces)
    mean_w = sum(weights) / len(weights)
    return [w / mean_w for w in weights]


def cell_seed(cfg: LabConfig, budget: int) -> int:
    """Seed of one (budget) cell. Deliberately arm-independent: every arm at a budget
    starts from the same initial weights and the same batch order, so a difference
    between arms can never be init luck."""
    return cfg.seed * 1_000_003 + int(budget) * 131


def _tokens(traces: Sequence[VerifiedTrace], vocab: int, seq_len: int) -> torch.Tensor:
    if not traces:
        return torch.zeros((0, seq_len), dtype=torch.long)
    rows = []
    for t in traces:
        ids = list(t.token_ids) if t.token_ids else tokenize(t.completion or t.prompt, vocab)
        if len(ids) < 2:
            h = int(hashlib.sha256(t.id.encode()).hexdigest(), 16)
            ids = [h % vocab, (h + 1) % vocab]
        while len(ids) < seq_len:
            ids = ids + ids[: seq_len - len(ids)]
        rows.append(ids[:seq_len])
    return torch.tensor(rows, dtype=torch.long)


def _vectors(pool: Sequence[VerifiedTrace], dim: int = 32) -> torch.Tensor:
    """One vector per pool trace (indexed by pool index): a provided embedding, else a hashed bag of tokens."""
    rows = []
    for t in pool:
        if t.embedding is not None:
            rows.append(list(t.embedding))
        else:
            v = [0.0] * dim
            for tok in tokenize(t.completion or t.op or t.id, dim):
                v[tok] += 1.0
            rows.append(v)
    return torch.tensor(rows, dtype=torch.float32)


def simulation_holdout(cfg: LabConfig) -> tuple[HoldoutEval, list[VerifiedTrace]]:
    """Dev score for ``--simulate``: exp(-NLL) on 256 unseen synthetic traces.

    This is a dev-set fit measure for exercising the harness - it is *not* an
    OptBench-v5h / OptBench-Apple score; a real run injects those evaluators."""
    dev = synthetic_pool(n=256, vocab=cfg.vocab, families=8, seed=cfg.seed + 1)
    dev_x = _tokens(dev, cfg.vocab, cfg.seq_len)

    def evaluate(student) -> dict[str, float]:
        was = student.training
        student.eval()
        with torch.no_grad():
            nll = float(student.nll(dev_x))
        student.train(was)
        return {"dev": math.exp(-nll)}

    return evaluate, dev


# ---------------------------------------------------------------------------
# one arm at one budget
# ---------------------------------------------------------------------------

def run_arm(arm: Arm, budget: int, plans: dict[int, list[int]], pool: Sequence[VerifiedTrace], cfg: LabConfig,
            student_factory: StudentFactory, holdout_eval: HoldoutEval) -> ArmResult:
    t0 = time.monotonic()
    seed = cell_seed(cfg, budget)
    torch.manual_seed(seed)                                # identical initial weights for every arm
    student = student_factory(arm, seed)
    student.halt_eps = cfg.halt_eps if arm == Arm.LOOPED_CLUSTER else None
    guard = BudgetGuard(budget)
    plan = plans[budget]

    clusters: dict[str, Any] | None = None
    if arm == Arm.LOOPED_CLUSTER:
        sel = select_budgeted(plan, _vectors(pool), budget, max(1, min(cfg.clusters, budget)), seed=seed)
        indices = list(sel["selection"])
        clusters = {k: v for k, v in sel.items() if k != "selection"}
    else:
        indices = list(plan)
    traces = [pool[i] for i in indices]
    weights = arm_weights(arm, traces)

    steps_total = cfg.steps_for(budget)
    pos = {idx: j for j, idx in enumerate(indices)}
    batches: list[tuple[list[int], torch.Tensor, torch.Tensor]] = []
    for epoch in range(cfg.epochs):
        order = list(indices)
        random.Random(seed + epoch).shuffle(order)
        for s in range(0, len(order), cfg.batch_size):
            chunk = order[s:s + cfg.batch_size]
            w = torch.tensor([weights[pos[i]] for i in chunk], dtype=torch.float32)
            batches.append((chunk, _tokens([pool[i] for i in chunk], cfg.vocab, cfg.seq_len), w))
    # every arm takes exactly steps_total steps; a plan that batches unevenly is padded by cycling
    while len(batches) < steps_total:
        batches.append(batches[len(batches) % max(1, len(batches))])

    seen: set[int] = set()
    loops_hist: dict[int, int] = {}
    loop_sum, n_seq, loss_sum, n_loss = 0, 0, 0.0, 0

    def consume(chunk: list[int]) -> None:
        for i in chunk:
            if i not in seen:
                guard.take(i)
                seen.add(i)

    def record() -> None:
        nonlocal loop_sum, n_seq
        if getattr(student, "last_loops", None) is not None:
            for ell, c in zip(*torch.unique(student.last_loops, return_counts=True)):
                loops_hist[int(ell)] = loops_hist.get(int(ell), 0) + int(c)
            loop_sum += int(student.last_loops.sum())
            n_seq += int(student.last_loops.numel())

    def probe(chunk_ids: list[int]) -> float:
        if not chunk_ids:
            return 0.0
        was = student.training
        student.eval()
        with torch.no_grad():
            out = float(student.nll(_tokens([pool[i] for i in chunk_ids], cfg.vocab, cfg.seq_len)))
        student.train(was)
        return out

    nights: list[dict[str, Any]] = []
    student.train()
    if arm == Arm.FAST_WEIGHT:
        n_nights = max(1, min(cfg.nights, steps_total))
        per = [steps_total // n_nights + (1 if k < steps_total % n_nights else 0) for k in range(n_nights)]
        consolidator = NightlyConsolidator(
            student, HoldoutGuard(holdout_eval, cfg.holdout_tolerance),
            surprise_gain=cfg.surprise_gain, truncate_rank=cfg.truncate_rank)
        cursor = 0
        for k, n_steps in enumerate(per):
            window = batches[cursor:cursor + n_steps]
            cursor += n_steps
            chunk_ids = sorted({i for ids, _, _ in window for i in ids})   # the night's probe set

            def train_chunk(s, window=window) -> None:
                nonlocal loss_sum, n_loss
                opt_f = torch.optim.SGD(s.trainable("fast"), lr=cfg.lr_fast)   # fast weights are ephemeral
                for ids, x, w in window:
                    consume(ids)
                    loss_sum += s.train_step(x, w, opt_f, "fast")
                    n_loss += 1
                    record()

            report = consolidator.night(k, len(chunk_ids), train_chunk, lambda s: probe(chunk_ids))
            nights.append(report.to_dict())
    else:
        opt = torch.optim.SGD(student.trainable("sft"), lr=cfg.lr)
        for ids, x, w in batches:
            consume(ids)
            loss_sum += student.train_step(x, w, opt, "sft")
            n_loss += 1
            record()

    student.eval()
    holdout = dict(holdout_eval(student))
    with torch.no_grad():
        nll_train = float(student.nll(_tokens(traces, cfg.vocab, cfg.seq_len))) if traces else 0.0
    return ArmResult(
        arm=arm.value, budget=budget, traces_used=sorted(guard.consumed), steps=n_loss,
        tokens=sum(pool[i].tokens for i in guard.consumed), nll_train=nll_train, holdout=holdout,
        nights=nights, loops_mean=(loop_sum / n_seq if n_seq else None),
        loops_hist={str(k): v for k, v in sorted(loops_hist.items())}, clusters=clusters,
        wall_s=round(time.monotonic() - t0, 3),
    )


# ---------------------------------------------------------------------------
# the whole ablation + sample-efficiency metrics
# ---------------------------------------------------------------------------

def score_key(result: LabResult) -> str:
    """Which holdout score the efficiency metrics read (``dev`` in simulation)."""
    keys = {k for r in result.results for k in r.holdout}
    return "dev" if "dev" in keys else sorted(keys)[0]


def sample_efficiency(result: LabResult, key: str | None = None) -> dict[str, Any]:
    """Per arm: score at every budget, first budget reaching ``target``, AUC over log-budget."""
    key = key or score_key(result)
    out: dict[str, Any] = {}
    for arm in result.config.get("arms", [a.value for a in ARMS]):
        rows = sorted((r for r in result.results if r.arm == arm), key=lambda r: r.budget)
        scores = {str(r.budget): r.holdout[key] for r in rows}
        target = result.config.get("target")
        reached = next((r.budget for r in rows if target is not None and r.holdout[key] >= target), None)
        xs = [math.log(r.budget) for r in rows]
        ys = [r.holdout[key] for r in rows]
        auc = sum((xs[i + 1] - xs[i]) * (ys[i + 1] + ys[i]) / 2 for i in range(len(rows) - 1))
        auc = auc / (xs[-1] - xs[0]) if len(xs) > 1 and xs[-1] > xs[0] else (ys[0] if ys else 0.0)
        out[arm] = {"scores": scores, "traces_to_target": reached, "auc_log_budget": round(auc, 6),
                          "steps": {str(r.budget): r.steps for r in rows}}
    return out


def run_ablation(cfg: LabConfig, pool: Sequence[VerifiedTrace], student_factory: StudentFactory | None = None,
                 holdout_eval: HoldoutEval | None = None, note: str = "") -> LabResult:
    plans = nested_plan(pool, cfg.budgets, cfg.seed)
    student_factory = student_factory or default_student_factory(cfg)
    if holdout_eval is None:
        holdout_eval, _dev = simulation_holdout(cfg)
        note = note or "simulation: toy CPU student, dev = exp(-NLL) on unseen synthetic traces"
    results = [run_arm(arm, b, plans, pool, cfg, student_factory, holdout_eval)
               for b in cfg.budgets for arm in cfg.arms]
    result = LabResult(schema=SCHEMA, config=cfg.to_dict(), pool_size=len(pool), results=results, note=note)
    result.metrics = {"score_key": score_key(result), "arms": sample_efficiency(result, score_key(result))}
    return result
