#!/usr/bin/env python3
"""Prove the WSP edit gates on a small model whose answers are known exactly.

A gate only means something if a good edit passes it and a bad edit fails it.
A random-init model cannot show either: it scores 0 before and after any edit.
This benchmark builds an LT2 model by hand, without training. It retrieves
perfectly at any context length, and it carries one planted defect:

- loop 1 copies the previous token, loop 2 looks up the asked token, so one
  loop alone retrieves nothing;
- ``dt_bias`` leaks a constant drift into the residual on every loop. Positive
  drift suppresses every even answer, negative drift every odd one, and zero
  drift suppresses none.

So the right score of every edit is known before it runs. No network, no
downloads, no checkpoint. ``--negative-control`` breaks the gates one at a
time and requires this benchmark to notice each break.

    python3 scripts/bench_wsp_gates.py --out receipts/wsp-gate-bench.json
    python3 scripts/bench_wsp_gates.py --negative-control
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import random
import sys
import tempfile
from pathlib import Path
from typing import Callable, Sequence
from unittest import mock

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import loopres_recall_gate as lrg
import lt2
import wsp_edit as wsp

SCHEMA = "wsp-gate-bench/1"
FAILED = 44
VOCAB, MAX_LEN = 320, 6144
CODE, FREQS = 64, 32
TOKEN, PREV, OUT = 0, CODE, 2 * CODE  # residual channels, CODE dims each
POS = 3 * CODE
DRIFT, EVEN, ODD = POS + 2 * FREQS, POS + 2 * FREQS + 1, POS + 2 * FREQS + 2
D_MODEL = 264
DRIFT_DT = 0.125  # the planted defect: one default lattice step from healthy


class DriftBlock(lt2.TransformerBlock):
    """LT2's block plus a decay gate that leaks a constant drift every loop."""

    def __init__(self, dt: float):
        super().__init__(D_MODEL, n_heads=2, d_ff=8)
        self.dt_bias = torch.nn.Parameter(torch.tensor([dt]))
        self.register_buffer("axis", torch.eye(D_MODEL)[DRIFT])

    def forward(self, x, attn_mask=None):
        leak = 32.0 * (torch.sigmoid(self.dt_bias) - 0.5)
        return super().forward(x, attn_mask) + leak * self.axis


def token_codes() -> torch.Tensor:
    """One zero-sum unit-norm sign code per token."""
    rng = random.Random(326)
    rows = []
    for _ in range(VOCAB):
        row = [1.0] * (CODE // 2) + [-1.0] * (CODE // 2)
        rng.shuffle(row)
        rows.append(row)
    return torch.tensor(rows) / math.sqrt(CODE)


def planted_model(dt: float = DRIFT_DT) -> lt2.LoopedTransformerHybrid:
    """The hand-built retriever. ``dt=0`` is the healthy model."""
    model = lt2.LoopedTransformerHybrid(VOCAB, D_MODEL, n_heads=2, n_loops=2, max_len=MAX_LEN)
    block = model.looped.block = DriftBlock(dt)
    codes, eye = token_codes(), torch.eye(CODE)
    rng = random.Random(327)
    freqs = torch.tensor([rng.uniform(0.0, math.pi) for _ in range(FREQS)], dtype=torch.float64)
    angles = torch.arange(MAX_LEN, dtype=torch.float64)[:, None] * freqs
    head = D_MODEL // 2
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "ln" not in name and "norm" not in name and not name.endswith("dt_bias"):
                param.zero_()
        model.embed.weight[:, TOKEN:TOKEN + CODE] = codes
        model.pos.weight[:, POS:POS + FREQS] = (angles.cos() / math.sqrt(FREQS)).float()
        model.pos.weight[:, POS + FREQS:POS + 2 * FREQS] = (angles.sin() / math.sqrt(FREQS)).float()

        query, key, value = block.attn.in_proj_weight.view(3, D_MODEL, D_MODEL)
        # head 0 reads the previous position: its query is this position's
        # code turned back by one step
        step = torch.arange(FREQS)
        cos, sin = 6.0 * freqs.cos().float(), 6.0 * freqs.sin().float()
        query[step, POS + step], query[step, POS + FREQS + step] = cos, sin
        query[FREQS + step, POS + FREQS + step], query[FREQS + step, POS + step] = cos, -sin
        key[:2 * FREQS, POS:POS + 2 * FREQS] = torch.eye(2 * FREQS)
        # head 1 looks up the position whose previous token is this token
        query[head:head + CODE, TOKEN:TOKEN + CODE] = 16.0 * eye
        key[head:head + CODE, PREV:PREV + CODE] = eye
        for start, channel in ((0, PREV), (head, OUT)):
            value[start:start + CODE, TOKEN:TOKEN + CODE] = eye / 9.0
            block.attn.out_proj.weight[channel:channel + CODE, start:start + CODE] = eye

        # two threshold units: positive drift marks EVEN, negative marks ODD
        block.mlp[0].weight[0, DRIFT], block.mlp[0].weight[1, DRIFT] = 4.0, -4.0
        block.mlp[0].bias[:2] = -8.0
        block.mlp[2].weight[EVEN, 0] = block.mlp[2].weight[ODD, 1] = 0.02
        model.head.weight[:, OUT:OUT + CODE] = codes
        model.head.weight[0::2, EVEN] = model.head.weight[1::2, ODD] = -20.0
    return model.eval()


def odd_share(tasks: Sequence[dict]) -> float:
    return sum(task["answer"] % 2 for task in tasks) / len(tasks)


def fires_on(token: int) -> wsp.DirectionSet:
    """A bad edit direction: drift as seen by one question token. On a healthy
    model it makes that token trigger the suppression."""
    vec = torch.zeros(D_MODEL)
    vec[TOKEN:TOKEN + CODE] = token_codes()[token]
    vec[DRIFT] = 1.0
    return wsp.DirectionSet(vec, vec.clone(), {"planted": f"token {token} + drift"})


class KeyGuesser(torch.nn.Module):
    """Answers key + 10, which is right for every key of the default needle
    prompt. It never reads the context."""

    head = torch.nn.Identity()

    def forward_hidden(self, ids, n_loops=None):
        return torch.nn.functional.one_hot(ids + 10, VOCAB).float()


class Suite(list):
    """Checks with the expected value fixed before the gate runs."""

    def expect(self, name: str, got, want) -> None:
        self.append({"check": name, "want": want, "got": got, "ok": got == want})

    def refuses(self, name: str, call: Callable[[], object]) -> None:
        try:
            call()
        except wsp.Refused:
            self.expect(name, "refused", "refused")
        else:
            self.expect(name, "accepted", "refused")


def clean_verdict(closed_ctx: int, niah_ctx: int, unjudged_weights: bool = False) -> str:
    """What a run with every gate passing earns at these context lengths. The
    planted model is mostly zeros, so a LoRA edit of it has no outlier ratio."""
    if closed_ctx < 5000:
        return "pass-below-5k"
    if niah_ctx < 4096:
        return "pass-short-niah"
    return "pass-unmeasured-weights" if unjudged_weights else "pass"


def slice_recall(work: torch.nn.Module, _offset: float) -> dict:
    """The score a dt sweep climbs in this benchmark: a short closed slice."""
    probe = wsp.build_closed_slice(12, min_context=512, seed=23)
    return {"recall": wsp.score_closed_slice(wsp.lt2_policy(work), probe)["solve_rate"]}


def closing_edit(model: torch.nn.Module, strength: float = 1.0) -> tuple[wsp.DirectionSet, dict]:
    """Extract the closing direction and build the patch that removes it."""
    dirs = wsp.directions_from_tasks(model, wsp.build_closed_slice(4, min_context=512, seed=7))
    return dirs, wsp.build_lora_patch(model, dirs, scale=-strength / float(dirs.closing.norm()))


def idle_edit(model: torch.nn.Module) -> tuple[wsp.DirectionSet, dict]:
    """An edit a healthy model does not feel: it reads the drift channel, which
    is empty there, and a channel nothing writes. Its placebos read channels in
    use, so they do harm."""
    vec = torch.zeros(D_MODEL)
    vec[DRIFT] = vec[D_MODEL - 1] = 1.0
    dirs = wsp.DirectionSet(vec, vec.clone(), {"planted": "drift + an idle channel"})
    return dirs, wsp.build_lora_patch(model, dirs, scale=8.0)


def dense_model() -> lt2.LoopedTransformerHybrid:
    """A random LT2: no weight is zero, as in a trained model."""
    torch.manual_seed(331)
    return lt2.LoopedTransformerHybrid(64, 64, n_heads=2, n_loops=2, max_len=16).eval()


def orthogonal_suite(closed_ctx: int, niah_ctx: int, n_tasks: int) -> Suite:
    """The closing edit wins against orthogonal placebos that change every
    weight as much as it does, and a placebo submitted as the edit does not."""
    out = Suite()
    model = planted_model()
    dirs, patch = closing_edit(model)
    unit = dirs.closing / dirs.closing.norm()
    placebos = [wsp.placebo_directions(dirs, seed).closing for seed in range(32)]
    out.expect("placebo is orthogonal, 32 seeds",
               all(abs(float(p @ unit) / float(p.norm())) < 1e-6 for p in placebos), True)
    out.expect("placebo norm matches, 32 seeds",
               all(abs(float(p.norm() / dirs.closing.norm()) - 1) < 1e-6 for p in placebos), True)
    want = wsp.delta_norms(patch)
    out.expect("placebo changes each weight as much as the edit, 32 seeds",
               all(abs(size / want[name] - 1) < 1e-5 for seed in range(32) for name, size in
                   wsp.delta_norms(wsp.placebo_lora_patch(model, dirs, patch, seed)).items()), True)

    tensors = {key.split(".")[-3] + key[-9:-7]: value for key, value in patch["tensors"].items()}
    others = torch.stack([p / p.norm() for p in placebos])
    out.expect("mlp.0 delta ignores inputs orthogonal to the direction",
               float((others @ tensors["0_A"].T).abs().max()) < 1e-3, True)
    written = tensors["2_B"][:, 0] / tensors["2_B"].norm()
    out.expect("mlp.2 delta writes only along the direction",
               float((others @ written).abs().max()) < 1e-3, True)

    tasks = wsp.build_closed_slice(n_tasks, min_context=closed_ctx, seed=11)
    gates = {"slice_tasks": tasks, "niah_ctx": niah_ctx, "seeds": (0, 1, 2)}
    good = wsp.run_gates(model, directions=dirs, patch=patch, **gates)
    out.expect("closing edit: verdict", good["verdict"],
               clean_verdict(closed_ctx, niah_ctx, unjudged_weights=True))
    outlier = good["gates"]["weight_outlier"]
    out.expect("closing edit: no weight on the sparse planted model has a ratio to judge",
               [outlier["measured"], outlier["unmeasured"], outlier["pass"]],
               [0, [f"{name}.weight" for name in patch["targets"]], True])
    out.expect("closing edit: it beats the model without it on the holdouts",
               (good["gates"]["paired_seed_placebo"].get("mean_gain") or 0.0) > 0.0, True)
    out.expect("closing edit: closed slice",
               [good["gates"]["closed_slice_nonregression"][k] for k in ("base", "edit")],
               [odd_share(tasks), 1.0])
    out.expect("closing edit: NIAH",
               [good["gates"]["niah_recall_nonregression"][k] for k in ("base", "edit")],
               [0.5, 1.0])

    fake = wsp.placebo_directions(dirs, seed=99)
    fake_patch = wsp.build_lora_patch(model, fake, scale=patch["scale"])
    idle = wsp.run_gates(model, directions=fake, patch=fake_patch, **gates)
    out.expect("placebo as edit: only the paired gate fails",
               [idle["gates"][k]["pass"] for k in ("paired_seed_placebo",
                "closed_slice_nonregression", "niah_recall_nonregression")],
               [False, True, True])
    out.expect("placebo as edit: verdict", idle["verdict"], "fail")
    sweep = wsp.gdn_dt_sweep(model, slice_recall)
    rider = wsp.run_gates(model, directions=fake, patch=fake_patch, dt_patch=sweep, **gates)
    out.expect("placebo as edit, next to a dt patch that repairs the model: the edit earns nothing",
               [rider["gates"]["closed_slice_nonregression"]["edit"],
                rider["gates"]["paired_seed_placebo"].get("mean_delta"), rider["verdict"]],
               [1.0, 0.0, "fail"])
    healthy = planted_model(0.0)
    idle_dirs, idle_patch = idle_edit(healthy)
    paired = wsp.run_gates(healthy, directions=idle_dirs, patch=idle_patch,
                           **gates)["gates"]["paired_seed_placebo"]
    out.expect("edit that changes no answer, against placebos that break some: no gain, no pass",
               [all(row["edit"] == row.get("base") > row["placebo"]
                    for row in paired.get("per_seed", [{"edit": 0.0, "placebo": 0.0}])),
                paired.get("mean_gain"), paired["pass"]], [True, 0.0, False])
    out.refuses("one seed is not a replication",
                lambda: wsp.paired_seed_gate(lambda _: {"edit": 1.0, "placebo": 0.0}, seeds=(0,)))
    out.refuses("a repeated seed is not a replication",
                lambda: wsp.paired_seed_gate(lambda _: {"edit": 1.0, "placebo": 0.0}, seeds=(0, 0)))
    for edit, placebo in ((math.inf, 0.0), (math.nan, 0.0), (1.0, -math.inf)):
        out.refuses(f"edit {edit} against placebo {placebo}", lambda e=edit, p=placebo:
                    wsp.paired_seed_gate(lambda _: {"edit": e, "placebo": p}))
    out.refuses("directions that did not build the patch",
                lambda: wsp.run_gates(model, directions=fake, patch=patch, **gates))
    return out


def export_suite(closed_ctx: int, niah_ctx: int, n_tasks: int) -> Suite:
    """The saved adapter, loaded by PEFT, matches the model the gates scored."""
    import peft

    out = Suite()
    model = planted_model()
    ids = torch.tensor([wsp.build_closed_slice(1, min_context=512, seed=13)[0]["tokens"]])
    for strength in (0.5, 1.0, 2.0):
        _, patch = closing_edit(model, strength)
        gated = copy.deepcopy(model)
        wsp.apply_lora_patch(gated, patch)
        with tempfile.TemporaryDirectory() as tmp, torch.no_grad():
            adapter = wsp.save_lora_patch(patch, Path(tmp) / "adapter")
            size = sum(f.stat().st_size for f in adapter.iterdir())
            shipped = peft.PeftModel.from_pretrained(copy.deepcopy(model), str(adapter)).eval()
            want, got, base = gated(ids), shipped.base_model.model(ids), model(ids)
        out.expect(f"PEFT output equals the gated output, strength {strength}",
                   float((got - want).norm()) < 1e-3 * float((want - base).norm()), True)
        out.expect(f"whole adapter directory under budget, strength {strength}",
                   size <= wsp.DEFAULT_BUDGET_BYTES, True)
    dirs, _ = closing_edit(model)
    out.refuses("a target PEFT cannot reach",
                lambda: wsp.build_lora_patch(model, dirs, targets=["looped.block.attn.out_proj"]))
    out.refuses("a delta that overflows FP16",
                lambda: wsp.build_lora_patch(model, dirs, scale=1e6))

    def louder_config() -> dict:
        _, patch = closing_edit(model)
        with tempfile.TemporaryDirectory() as tmp:
            adapter = wsp.save_lora_patch(patch, Path(tmp) / "adapter")
            config = json.loads((adapter / "adapter_config.json").read_text())
            (adapter / "adapter_config.json").write_text(json.dumps({**config, "lora_alpha": 2}))
            return wsp.load_lora_patch(adapter)

    out.refuses("a saved adapter whose config doubles its scale", louder_config)
    dense = dense_model()
    spike = torch.zeros(64)
    spike[0] = 1.0
    small = wsp.build_lora_patch(dense, wsp.DirectionSet(spike, spike.clone(), {}), scale=0.01,
                                 targets=wsp.DEFAULT_TARGETS[:1])
    out.expect("a float32 weight holds a 1% edit of one column",
               wsp.apply_lora_patch(copy.deepcopy(dense), small), list(wsp.DEFAULT_TARGETS[:1]))
    for dtype in (torch.bfloat16, torch.float16):
        out.refuses(f"a {dtype} weight, which rounds part of that edit away",
                    lambda d=dtype: wsp.apply_lora_patch(copy.deepcopy(dense).to(d), small))
    return out


def closed_suite(closed_ctx: int, niah_ctx: int, n_tasks: int) -> Suite:
    """The slice measures reading the early contract, and nothing else."""
    out = Suite()
    healthy, drifted = planted_model(0.0), planted_model()
    tasks = wsp.build_closed_slice(n_tasks, min_context=closed_ctx, seed=17)

    def score(model, n_loops=None, window=closed_ctx) -> dict:
        policy = wsp.lt2_policy(model, n_loops)
        return wsp.score_closed_slice(
            lambda tokens: policy([3] * (closed_ctx - window) + tokens[closed_ctx - window:]),
            tasks)

    def rate(*args, **kwargs) -> float:
        return score(*args, **kwargs)["solve_rate"]

    out.expect("healthy model solves every task", rate(healthy), 1.0)
    out.expect("drifted model solves the odd answers", rate(drifted), odd_share(tasks))
    out.expect("one loop solves nothing", rate(healthy, n_loops=1), 0.0)
    out.expect("losing the first eighth of the context loses every task",
               rate(healthy, window=closed_ctx - closed_ctx // 8 - 1), 0.0)

    # a reader that starts at the first stratum-1 contract has lost stratum 0
    full = score(healthy)
    cut = score(healthy, window=closed_ctx - min(
        task["contract_position"] for task in tasks if task["stratum"] == 1))
    sizes = [stratum["n"] for stratum in full["strata"]]
    out.expect("a context cut after the farthest stratum loses that stratum alone",
               [stratum["solved"] for stratum in cut["strata"]], [0, *sizes[1:]])
    gate = wsp.closed_slice_gate(full, cut)
    out.expect("the gate names the lost stratum",
               [gate["regressed_strata"], gate["pass"]], [[0], False])
    stratum_of = {id(task["tokens"]): task["stratum"] for task in tasks}
    reader = wsp.lt2_policy(healthy)

    def blind_to(stratum: int) -> dict:
        return wsp.score_closed_slice(
            lambda tokens: -1 if stratum_of[id(tokens)] == stratum else reader(tokens), tasks)

    trade = wsp.closed_slice_gate(blind_to(0), blind_to(1))
    same = wsp.closed_slice_gate(blind_to(0), blind_to(0))
    out.expect("a stratum that neither arm solves is unmeasured, not regressed",
               [same["unmeasured_strata"], same["regressed_strata"], same["pass"]], [[0], [], True])
    out.expect("an edit that buys the farthest stratum with the next, total not lower",
               [trade["edit"] >= trade["base"], trade["regressed_strata"], trade["pass"]],
               [True, [1], False])

    nearest = [task for task in tasks if task["stratum"] == wsp.CLOSED_SLICE_STRATA - 1]
    relabelled = [{**nearest[0], "stratum": k} for k in range(wsp.CLOSED_SLICE_STRATA)]
    one_depth = wsp.score_closed_slice(reader, relabelled)
    out.expect("one depth under four labels fills one stratum",
               [stratum["n"] for stratum in one_depth["strata"]], [0, 0, 0, 4])
    late = [*tasks[0]["tokens"]]
    late[late.index(tasks[0]["answer"])] = 3
    late[-3:-1] = wsp.CLOSED_SLICE_MARKER, tasks[0]["answer"]
    out.refuses("a contract right before the question", lambda: wsp.score_closed_slice(
        reader, [{**tasks[0], "tokens": late}]))
    other = wsp.build_closed_slice(n_tasks, min_context=closed_ctx, seed=18)
    out.refuses("base and edit scored on different slices", lambda: wsp.closed_slice_gate(
        full, wsp.score_closed_slice(reader, other)))

    bad = fires_on(wsp.CLOSED_SLICE_MARKER)
    report = wsp.run_gates(healthy, directions=bad, slice_tasks=tasks, niah_ctx=niah_ctx,
                           patch=wsp.build_lora_patch(healthy, bad))
    gate = report["gates"]["closed_slice_nonregression"]
    out.expect("edit that breaks the question token: slice",
               [gate["base"], gate["edit"], gate["pass"]], [1.0, odd_share(tasks), False])
    out.expect("edit that breaks the question token: NIAH untouched",
               report["gates"]["niah_recall_nonregression"]["pass"], True)
    dirs, patch = closing_edit(drifted)
    blind = wsp.run_gates(drifted, directions=dirs, patch=patch, slice_tasks=tasks,
                          niah_ctx=niah_ctx, n_loops=1)["gates"]
    out.expect("0 against 0 is not a pass",
               [blind[k]["pass"] for k in ("closed_slice_nonregression",
                                           "niah_recall_nonregression")], [False, False])
    return out


def niah_suite(closed_ctx: int, niah_ctx: int, n_tasks: int) -> Suite:
    """Recall is exact, and losing any single key fails the gate."""
    out = Suite()
    healthy, drifted = planted_model(0.0), planted_model()
    seeds = range(4)
    out.expect("healthy model recalls 4 of 4, 4 fixtures",
               [wsp.score_niah_recall(healthy, ctx_len=niah_ctx, seed=s)["hits"] for s in seeds],
               [4] * 4)
    out.expect("drifted model recalls the 2 odd values, 4 fixtures",
               [wsp.score_niah_recall(drifted, ctx_len=niah_ctx, seed=s)["hits"] for s in seeds],
               [2] * 4)
    out.expect("one loop recalls nothing",
               wsp.score_niah_recall(healthy, ctx_len=niah_ctx, n_loops=1)["hits"], 0)

    tasks = wsp.build_closed_slice(wsp.CLOSED_SLICE_STRATA, min_context=512, seed=19)
    asked = lrg.build_multi_needle_ntk4k_fixture(
        rng=random.Random(10815), ctx_len=niah_ctx, shuffle_values=True)
    even, odd = ([n for n in asked.needles if n.value_id % 2 == parity] for parity in (0, 1))
    bad = fires_on(even[0].key_id)  # the suppression only reaches even values
    gate = wsp.run_gates(healthy, directions=bad, slice_tasks=tasks, niah_ctx=niah_ctx,
                         patch=wsp.build_lora_patch(healthy, bad))["gates"]
    out.expect("edit that breaks one key",
               [gate["niah_recall_nonregression"][k] for k in ("edit", "lost_keys", "pass")],
               [0.75, [even[0].label], False])
    out.expect("edit that breaks one key: slice untouched",
               gate["closed_slice_nonregression"]["pass"], True)
    dirs, overshoot = closing_edit(drifted, strength=2.0)
    gate = wsp.run_gates(drifted, directions=dirs, patch=overshoot, slice_tasks=tasks,
                         niah_ctx=niah_ctx)["gates"]["niah_recall_nonregression"]
    out.expect("edit that trades two keys for two others at equal recall",
               [gate[k] for k in ("base", "edit", "lost_keys", "pass")],
               [0.5, 0.5, [n.label for n in odd], False])
    out.expect("a model that guesses each value from its key recalls nothing",
               [wsp.score_niah_recall(KeyGuesser(), ctx_len=niah_ctx, seed=s)["hits"]
                for s in (10815, *seeds)], [0] * 5)
    return out


CURVES = (
    # name, recall per lattice point, chosen index, passes
    ("interior peak", (0.2, 0.6, 0.5, 0.4, 0.3), 1, True),
    ("interior peak, positive side", (0.1, 0.2, 0.4, 0.9, 0.5), 3, True),
    ("peak at the lower bound", (0.9, 0.5, 0.3, 0.2, 0.1), 0, False),
    ("peak at the upper bound", (0.1, 0.2, 0.3, 0.5, 0.9), 4, False),
    ("peak behind a dip", (0.5, 0.1, 0.4, 0.9, 0.3), 3, False),
    ("flat curve chooses no edit", (0.5,) * 5, 2, True),
    ("tie goes to the smaller offset", (0.1, 0.2, 0.3, 0.9, 0.9), 3, True),
    ("tie across zero, dip between", (0.1, 0.9, 0.2, 0.9, 0.1), 1, False),
    ("second bump above the peak", (0.1, 0.9, 0.3, 0.7, 0.2), 1, False),
    ("second bump below the peak", (0.2, 0.7, 0.3, 0.9, 0.1), 3, False),
    ("a flat step is not a bump", (0.1, 0.5, 0.9, 0.5, 0.5), 2, True),
)


def monotonic_suite(closed_ctx: int, niah_ctx: int, n_tasks: int) -> Suite:
    """Sweeps with a known optimum, on curves and on the model itself."""
    out = Suite()
    offsets = (-0.25, -0.125, 0.0, 0.125, 0.25)
    for name, recall, chosen, passes in CURVES:
        curve = [{"offset": o, "recall": r} for o, r in zip(offsets, recall)]
        index, gate = wsp.judge_dt_curve(curve)
        out.expect(name, [index, gate["pass"]], [chosen, passes])
    for bad in (math.nan, math.inf):
        for at in range(5):
            recall = [0.1, 0.5, 0.3, 0.2, 0.1]
            recall[at] = bad
            out.refuses(f"{bad} at point {at}", lambda r=recall: wsp.judge_dt_curve(
                [{"offset": o, "recall": v} for o, v in zip(offsets, r)]))

    peak_at_bound = [{"offset": o, "recall": r} for o, r in zip(offsets, CURVES[3][1])]
    out.refuses("a shuffled curve that hides a peak at the bound", lambda: wsp.judge_dt_curve(
        [peak_at_bound[i] for i in (0, 1, 4, 3, 2)]))

    sweeps = {}
    for name, dt, chosen, passes in (("optimum inside the range", 0.125, 1, True),
                                     ("optimum at the lower bound", 0.25, 0, False),
                                     ("optimum at the upper bound", -0.25, 4, False),
                                     ("optimum out of range", 1.0, 2, True)):
        sweeps[name] = wsp.gdn_dt_sweep(planted_model(dt), slice_recall)
        out.expect(f"model sweep, {name}",
                   [sweeps[name]["chosen_index"], sweeps[name]["monotonic_gate"]["pass"]],
                   [chosen, passes])

    model, inside = planted_model(), sweeps["optimum inside the range"]
    tasks = wsp.build_closed_slice(n_tasks, min_context=closed_ctx, seed=29)
    report = wsp.run_gates(model, dt_patch=inside, slice_tasks=tasks, niah_ctx=niah_ctx)
    out.expect("dt patch alone: verdict and scores",
               [report["verdict"], report["gates"]["closed_slice_nonregression"]["edit"],
                report["gates"]["niah_recall_nonregression"]["edit"]],
               [clean_verdict(closed_ctx, niah_ctx), 1.0, 1.0])
    blind = planted_model()
    lo, span = closed_ctx // 64, closed_ctx // 8 - closed_ctx // 64
    with torch.no_grad():  # no position code, so nothing in the farthest stratum can be read
        blind.pos.weight[lo:lo + span // wsp.CLOSED_SLICE_STRATA] = 0.0
    report = wsp.run_gates(blind, dt_patch=wsp.gdn_dt_sweep(blind, slice_recall),
                           slice_tasks=tasks, niah_ctx=niah_ctx)
    clean = clean_verdict(closed_ctx, niah_ctx)
    out.expect("dt patch that repairs every depth but one that neither model reads",
               [report["verdict"],
                report["gates"]["closed_slice_nonregression"]["unmeasured_strata"]],
               ["pass-unmeasured-depth" if clean == "pass" else clean, [0]])
    out.refuses("a sweep that chose no edit", lambda: wsp.run_gates(
        planted_model(1.0), dt_patch=sweeps["optimum out of range"], slice_tasks=tasks))
    out.refuses("a dt patch from another model", lambda: wsp.run_gates(
        planted_model(0.0), dt_patch=inside, slice_tasks=tasks))
    out.refuses("a dt patch that ignores its own curve", lambda: wsp.run_gates(
        model, dt_patch={**inside, "per_param_offsets": {"looped.block.dt_bias": 0.2}},
        slice_tasks=tasks))
    lower = wsp.gdn_dt_sweep(planted_model(0.25), slice_recall)
    lower["monotonic_gate"] = {"pass": True}
    out.expect("a forged pass is judged again from the curve", wsp.run_gates(
        planted_model(0.25), dt_patch=lower, slice_tasks=tasks[:wsp.CLOSED_SLICE_STRATA],
        niah_ctx=niah_ctx)["gates"]["dt_monotonic"]["pass"], False)
    return out


def outlier_suite(closed_ctx: int, niah_ctx: int, n_tasks: int) -> Suite:
    """A one-hot direction scales one column of the layer by 1 + scale, so
    the ratio after the edit is known before the gate runs."""
    out = Suite()
    out.expect("max over median of 1, 1, 2, 8",
               wsp.weight_outlier_ratio(torch.tensor([1.0, -1.0, 2.0, -8.0])), 8.0)
    out.expect("a tensor that is mostly zero has no ratio",
               wsp.weight_outlier_ratio(torch.tensor([0.0, 0.0, 0.0, 5.0])), None)
    for bad in (math.nan, math.inf):
        out.refuses(f"a tensor with a {bad} in it",
                    lambda b=bad: wsp.weight_outlier_ratio(torch.tensor([1.0, 1.0, 2.0, b])))
    model = dense_model()
    target = wsp.DEFAULT_TARGETS[0]
    name = f"{target}.weight"
    weight = dict(model.named_parameters())[name].detach()
    spike = torch.zeros(weight.shape[1])
    spike[int(weight.abs().max(dim=0).values.argmax())] = 1.0  # the largest weight's column
    dirs = wsp.DirectionSet(spike, spike.clone(), {"planted": "one-hot"})
    for scale, passes in ((0.5, True), (1.5, False)):
        edited = copy.deepcopy(model)
        wsp.apply_lora_patch(edited, wsp.build_lora_patch(model, dirs, scale=scale,
                                                          targets=[target]))
        gate = wsp.weight_outlier_gate(model, edited, [name])
        growth = gate["per_tensor"][name]["growth"]
        # the scaled column is 1/64 of the tensor, so the median barely moves
        out.expect(f"largest column scaled by {1 + scale}: growth and verdict",
                   [0.95 * (1 + scale) < growth <= 1.001 * (1 + scale), gate["pass"]],
                   [True, passes])
    return out


SUITES = {"orthogonal": orthogonal_suite, "export": export_suite, "closed_5k": closed_suite,
          "niah": niah_suite, "monotonic": monotonic_suite, "outlier": outlier_suite}


def run_suite(name: str, **sizes) -> dict:
    checks = SUITES[name](**sizes)
    return {"checks": len(checks), "failed": [c for c in checks if not c["ok"]],
            "pass": bool(checks) and all(c["ok"] for c in checks)}


def _sabotages() -> dict[str, tuple[str, object, str, Callable]]:
    """name -> (suite that must notice, owner, attribute, broken version)."""
    build_slice, recall_gate = wsp.build_closed_slice, lrg.recall_regression_gate
    monotonic, save = wsp.monotonic_effort_gate, wsp.save_lora_patch
    closed_gate, outlier_gate = wsp.closed_slice_gate, wsp.weight_outlier_gate
    paired_gate, load, apply = wsp.paired_seed_gate, wsp.load_lora_patch, wsp.apply_lora_patch

    def total_only(base, edit):
        return {**closed_gate(base, edit), "regressed_strata": [],
                "pass": edit["solved"] >= max(base["solved"], 1)}

    def no_limit(base, edited, tensors, **_):
        return outlier_gate(base, edited, tensors, limit=math.inf)

    def unjudged_hidden(base, edited, tensors, **kwargs):
        return {**outlier_gate(base, edited, tensors, **kwargs), "unmeasured": []}

    def placebo_only(effect_fn, seeds=(0, 1)):
        return paired_gate(lambda seed: {key: value for key, value in effect_fn(seed).items()
                                         if key != "base"}, seeds=seeds)

    def config_unread(adapter_dir):
        with mock.patch.object(wsp, "_check_adapter_config", lambda *_: None):
            return load(adapter_dir)

    def merge_unchecked(model, patch):
        with mock.patch.object(wsp, "MERGE_TOLERANCE", math.inf):
            return apply(model, patch)

    def no_question(*args, **kwargs):
        return [{**task, "tokens": [*task["tokens"][:-1], 3]}
                for task in build_slice(*args, **kwargs)]

    def key_cut_off(model, *, ctx_len=4096, n_loops=None, seed=10815):
        fixture = lrg.build_multi_needle_ntk4k_fixture(rng=random.Random(seed), ctx_len=ctx_len)
        policy = wsp.lt2_policy(model, n_loops)
        return lrg.score_needle_hits(fixture, {
            n.label: policy(fixture.tokens[:q])
            for n, q in zip(fixture.needles, fixture.query_positions)}, seed=seed)

    def values_follow_keys(model, *, ctx_len=4096, n_loops=None, seed=10815):
        fixture = lrg.build_multi_needle_ntk4k_fixture(rng=random.Random(seed), ctx_len=ctx_len)
        return lrg.probe_lt2_model(
            lambda ids: model.head(model.forward_hidden(ids, n_loops=n_loops)), fixture, seed=seed)

    def rate_only(base, edit, **_):
        report = recall_gate(base, edit)
        return {**report, "ok": report["candidate_hits"] >= report["baseline_hits"]}

    def upper_bound_only(quality, chosen, effort=None):
        gate = monotonic(quality, chosen, effort)
        at_top = chosen == len(quality) - 1
        return {**gate, "at_boundary": at_top,
                "pass": gate["monotone_rise"] and gate["monotone_fall"] and not at_top
                        and gate["effort_dominates"]}

    def rising_side_only(quality, chosen, effort=None):
        gate = monotonic(quality, chosen, effort)
        return {**gate, "pass": gate["monotone_rise"] and not gate["at_boundary"]
                                and gate["effort_dominates"]}

    def blind_depth_hidden(base, edit):
        return {**closed_gate(base, edit), "unmeasured_strata": []}

    def direction_norm_only(model, directions, patch, seed):
        return wsp.build_lora_patch(model, wsp.placebo_directions(directions, seed),
                                    scale=patch["scale"], targets=patch["targets"])

    def scale_twice(patch, out):
        save(patch, out)
        config = json.loads((out / "adapter_config.json").read_text())
        (out / "adapter_config.json").write_text(json.dumps(
            {**config, "lora_alpha": patch["scale"]}))
        return out

    return {
        "closed slice without a question": ("closed_5k", wsp, "build_closed_slice", no_question),
        "closed gate on the total alone": ("closed_5k", wsp, "closed_slice_gate", total_only),
        "blind depth not reported": ("closed_5k", wsp, "closed_slice_gate", blind_depth_hidden),
        "depth read from the label": ("closed_5k", wsp, "contract_stratum",
                                      lambda task: task["stratum"]),
        "outlier gate without a limit": ("outlier", wsp, "weight_outlier_gate", no_limit),
        "unjudged weights not reported": ("orthogonal", wsp, "weight_outlier_gate",
                                          unjudged_hidden),
        "paired gate that ignores the unedited model": ("orthogonal", wsp, "paired_seed_gate",
                                                        placebo_only),
        "adapter config not read": ("export", wsp, "load_lora_patch", config_unread),
        "merge into any precision": ("export", wsp, "apply_lora_patch", merge_unchecked),
        "NIAH prompt without its key": ("niah", wsp, "score_niah_recall", key_cut_off),
        "NIAH gate on the rate alone": ("niah", lrg, "recall_regression_gate", rate_only),
        "NIAH values that follow their keys": ("niah", wsp, "score_niah_recall",
                                               values_follow_keys),
        "only the upper bound checked": ("monotonic", wsp, "monotonic_effort_gate",
                                         upper_bound_only),
        "only the rising side checked": ("monotonic", wsp, "monotonic_effort_gate",
                                         rising_side_only),
        "placebo that is the edit itself": ("orthogonal", wsp, "placebo_directions",
                                            lambda directions, seed: directions),
        "placebo matched on the direction alone": ("orthogonal", wsp, "placebo_lora_patch",
                                                   direction_norm_only),
        "paired gate that always passes": ("orthogonal", wsp, "paired_seed_gate",
                                           lambda effect_fn, seeds=(0, 1): {"pass": True}),
        "adapter that applies scale twice": ("export", wsp, "save_lora_patch", scale_twice),
    }


def negative_control(**sizes) -> dict:
    """Break one gate at a time; the suite that covers it must fail."""
    caught = {}
    for name, (suite, owner, attribute, broken) in _sabotages().items():
        with mock.patch.object(owner, attribute, broken):
            caught[name] = not run_suite(suite, **sizes)["pass"]
    honest = {suite: run_suite(suite, **sizes)["pass"] for suite in SUITES}
    return {"sabotage_caught": caught, "honest_pass": honest,
            "gate_caught": all(caught.values()) and all(honest.values())}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--suite", choices=SUITES, action="append",
                        help="run only this suite; repeat for more (default: all)")
    parser.add_argument("--closed-ctx", type=int, default=wsp.CLOSED_SLICE_MIN_CONTEXT)
    parser.add_argument("--niah-ctx", type=int, default=lrg.NTK_4K_CTX)
    parser.add_argument("--tasks", type=int, default=8, help="closed-slice tasks per arm")
    parser.add_argument("--negative-control", action="store_true",
                        help="break each gate and require the benchmark to notice")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    torch.set_num_threads(1)  # the thread count changes float reductions
    sizes = {"closed_ctx": args.closed_ctx, "niah_ctx": args.niah_ctx, "n_tasks": args.tasks}
    if args.negative_control:
        body = negative_control(**sizes)
        passed = body["gate_caught"]
    else:
        body = {"suites": {name: run_suite(name, **sizes) for name in args.suite or SUITES}}
        passed = all(suite["pass"] for suite in body["suites"].values())
    report = {"schema": SCHEMA, "torch": torch.__version__, **sizes, **body,
              "verdict": "pass" if passed else "fail"}
    text = json.dumps(report, indent=2)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n")
    print(text)
    return 0 if passed else FAILED


if __name__ == "__main__":
    sys.exit(main())
