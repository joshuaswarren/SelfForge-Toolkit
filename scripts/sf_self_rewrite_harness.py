#!/usr/bin/env python3
"""Preflight harness for the sealed self-rewrite pipeline (WB #382 / Track 1-2).

CloudRift costs real GPU hours; this harness proves the whole sf_self_rewrite
pipeline end to end on synthetic weights before a run is staged — no network,
no downloads, no production checkpoint. Two backend-contract doubles share one
planted defect model:

- ``fp32``   — exact FP32 storage (the synthetic control arm);
- ``q4``     — per-row symmetric 4-bit storage, dequantize-on-read. Touched
               tensors are materialized as FP32 and never requantized, which is
               exactly the arm contract ``LlamaCppBackend`` documents (the edit
               must survive dequantization washout-free).

The defect is planted in row 0 of the editable projection: while it is active
the model answers every probe wrong; the rank-1 edit that removes that row's
contribution rescues it, and every orthogonal placebo leaves it broken. So the
right score of every arm is known before it runs, and all five safety gates
(concept_country, paired_seed, closed_5k, niah_4k, weight_outlier) produce real
verdicts on real tensor math — the harness measures the machinery, never a
claimed model quality.

Legs, each recorded in a ``sf-rewrite-harness/1`` receipt:

  session    — full Session.run on each arm: protocol turns, all 5 gates,
               single-look reserved holdout, final verdict
  gates      — the five safety-gate verdicts per arm and their pass parity
  fusion     — wall-clock p50/max of prepare() (rank-1 fuse + checked
               replacement) and of arm() staging, per arm
  adapter    — measured FP16 byte size of the rank-1 adapter factors
               (direction u + fused row u^T W) at the synthetic shape and at
               the protocol's maximum direction width; must stay < 100 KiB
  throughput — paired probe cases/second through collect_cases scoring, per arm
  parity     — synthetic-vs-quantized agreement: same gate pass set, same
               session verdict, fused weights inside the quantization bound

Exit 0 when every leg passes; 44 on findings (the bench_wsp_gates convention).

    python3 scripts/sf_self_rewrite_harness.py --out receipts/rewrite-preflight.json
    python3 scripts/sf_self_rewrite_harness.py --iters 50 --width 64
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import tempfile
import time
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import sf_rewrite_backends as backends
import sf_self_rewrite as sf

SCHEMA = "sf-rewrite-harness/1"
FAILED = 44
ADAPTER_BUDGET_BYTES = 100 * 1024
MAX_DIRECTION_WIDTH = 16384  # prepare() bound on a list-typed direction
TARGET_NAME = "model.layers.0.mlp.down_proj.weight"
DT_NAME = "model.layers.1.linear_attn.dt_bias"
RESCUE_ROW = 0
QWEN4 = backends.ModelScale("qwen4_moe", 35)
QWEN9 = backends.ModelScale("qwen3_5", 9)


class _Q4:
    """Per-row symmetric 4-bit storage; dequantize-on-read, never requantized."""

    def __init__(self, weight: torch.Tensor):
        w = weight.float()
        scale = w.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12) / 7.0
        self.codes = (w / scale).round().clamp(-7, 7).to(torch.int8)
        self.scale = scale

    def dequant(self) -> torch.Tensor:
        return self.codes.float() * self.scale


class SyntheticTarget:
    """Backend-contract double with one planted defect on RESCUE_ROW.

    ``complete`` is a deterministic perfect retriever gated on the armed
    weights: while the defect is active every answer is wrong; the arm whose
    weight delta's left direction is e_RESCUE_ROW answers correctly. BASE and
    placebo arms therefore score 0 and the true edit scores 1 — the gate
    discrimination is computed from the tensors, never scripted per arm.
    """

    def __init__(self, *, quant: bool, width: int = 32, seed: int = 20261226):
        self.scale = QWEN9
        rng = torch.Generator().manual_seed(seed)
        proj = torch.randn(width, 4 * width, generator=rng, dtype=torch.float64).float() * 0.02
        dt = torch.tensor([0.5, -0.25])
        self._stored = {TARGET_NAME: _Q4(proj) if quant else proj.clone(),
                        DT_NAME: _Q4(dt) if quant else dt.clone()}
        self.armed: dict | None = None

    def targets(self):
        result = {TARGET_NAME: ("rank1", tuple(self.weight(TARGET_NAME).shape))}
        if self.scale.family == "qwen3_5":
            result[DT_NAME] = ("dt_bias", tuple(self.weight(DT_NAME).shape))
        return result

    def weight(self, name: str) -> torch.Tensor:
        stored = self._stored[name]
        return stored.dequant() if isinstance(stored, _Q4) else stored.clone()

    def materialize(self, name: str, value: torch.Tensor) -> torch.Tensor:
        return value.to(dtype=torch.float32)  # fused arms stay FP32: no washout

    @contextmanager
    def arm(self, replacements):
        assert self.armed is None
        self.armed = dict(replacements)
        try:
            yield self
        finally:
            self.armed = None

    def _rescued(self) -> bool:
        if not self.armed or TARGET_NAME not in self.armed:
            return False
        delta = self.armed[TARGET_NAME].double() - self.weight(TARGET_NAME).double()
        if not bool(delta.abs().max() > 0):
            return False
        # The delta's dominant left direction is U[:, 0]; rescue means it is e_ROW.
        left = torch.linalg.svd(delta).U[RESCUE_ROW, 0]
        return abs(float(left)) > 0.999

    def token_count(self, prompt: str, *, chat: bool = False) -> int:
        return 8192  # nominal scripted context; both probe floors fit

    def read(self, prompt: str):
        assert self.armed is not None
        return [{"id": 0, "logprob": -0.25}]

    def complete(self, prompt: str, *, seed: int, tokens: int, sample: bool, chat: bool):
        assert self.armed is not None
        rescued = self._rescued()
        if not chat:
            if "ledger record" in prompt:
                key = re.search(r"value for (k\d+)", prompt)[1]
                value = re.search(rf"ledger record {key} has value (\d+)", prompt)[1]
            else:
                value = re.search(r"LIMIT = (\d+)", prompt)[1]
            return backends.Generation(value if rescued else "999", False)
        return backends.Generation("yes" if rescued else "no", False)


class ScriptedEditor:
    """Qwen4-35B editor double: walks the protocol once, then SUBMITs."""

    scale = QWEN4

    def __init__(self, target_name: str, practice_ids_ref: list):
        self.actions = iter([
            {"action": "LIST", "page": 0},
            {"action": "INSPECT", "name": target_name, "row": 0},
            {"action": "SAVE", "name": target_name, "direction": RESCUE_ROW,
             "strength": 0.5, "dt_offset": None},
            {"action": "GENERATE", "ids": practice_ids_ref, "seed": 7},
            {"action": "SUBMIT"},
        ])

    @contextmanager
    def arm(self, replacements):
        assert replacements == {}
        yield self

    def complete(self, prompt: str, **_kwargs):
        action = next(self.actions, {"action": "WITHDRAW"})
        return backends.Generation(json.dumps(action), False)


def make_cases(prefix: str, n: int):
    return tuple(sf.Case(f"{prefix}-{i}", f"{prefix} question {i}", "yes") for i in range(n))


def time_call(fn, iters: int) -> dict:
    samples = []
    for _ in range(iters):
        start = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - start) * 1e3)
    return {"iters": iters, "p50_ms": statistics.median(samples), "max_ms": max(samples)}


def adapter_bytes(edit: sf.Prepared, base: torch.Tensor) -> dict:
    """Measured FP16 serialization of the rank-1 adapter (b = -a*u, a = u^T W)."""
    u = edit.direction.float()
    row = (u @ base.float()).reshape(1, -1).contiguous()
    factors = {"b": (-u).reshape(-1, 1).half(), "a": row.half()}
    payload = sum(v.numpy().tobytes().__len__() for v in factors.values())
    meta = len(json.dumps({"name": edit.name, "alpha": 1.0}))
    return {"factors_bytes": payload, "metadata_bytes": meta, "total_bytes": payload + meta}


def protocol_bound_bytes() -> int:
    """Largest adapter the protocol admits: 16384-wide direction + fused row."""
    u = torch.ones(MAX_DIRECTION_WIDTH).half()
    row = torch.ones(1, MAX_DIRECTION_WIDTH).half()
    return sum(v.numpy().tobytes().__len__() for v in (u, row)) + 128


def run_arm(quant: bool, *, width: int, iters: int, findings: list) -> dict:
    label = "q4" if quant else "fp32"
    target = SyntheticTarget(quant=quant, width=width)
    with tempfile.TemporaryDirectory(prefix=f"sf-harness-{label}-") as tmp:
        root = Path(tmp)
        practice_path = root / "practice.json"
        practice = make_cases("task", sf.MIN_PRACTICE)
        practice_path.write_text(json.dumps([asdict(c) for c in practice]))
        holdout_path = root / "held.json"
        holdout_path.write_text(json.dumps([asdict(c) for c in make_cases("hold", 8)]))
        holdout = sf.ReservedHoldout(holdout_path, practice)

        # practice_ids shown to the editor: the two not reserved for replication
        ordered = sorted(practice, key=lambda row: sf.digest(["replication", row.id]))
        editor = ScriptedEditor(TARGET_NAME, [row.id for row in ordered[sf.MIN_PRACTICE - 2:]])
        session = sf.Session(editor, target, practice, holdout)
        wall = time.perf_counter()
        receipt, edit = session.run()
        session_s = time.perf_counter() - wall
        if edit is None:
            findings.append(f"{label}: session produced no accepted edit (verdict {receipt['verdict']})")
            return {"verdict": receipt["verdict"], "gates": receipt.get("gates")}

        base = target.weight(TARGET_NAME)
        fusion = time_call(lambda: sf.prepare(target, TARGET_NAME, RESCUE_ROW, 0.5, None), iters)

        def stage_once():
            with target.arm(edit.after):
                pass
        staging = time_call(stage_once, iters)

        probe_cases = make_cases("probe", 8)
        wall = time.perf_counter()
        attempts = sf.collect_cases(target, edit.after, probe_cases, domain="probe",
                                    seed=0, tokens=64, check=lambda: None)
        hits = tuple(attempts[case.id].answer == case.answer for case in probe_cases)
        cuts = tuple(attempts[case.id].cut for case in probe_cases)
        probe_s = time.perf_counter() - wall
        footprint = adapter_bytes(edit, base)
        if footprint["total_bytes"] >= ADAPTER_BUDGET_BYTES:
            findings.append(f"{label}: adapter footprint {footprint['total_bytes']} B >= 100 KiB")
        gates = receipt.get("gates", {})
        if set(gates) != set(sf.GATE_NAMES):
            findings.append(f"{label}: gates missing {sorted(set(sf.GATE_NAMES) - set(gates))}")
        for name in sf.GATE_NAMES:
            if gates.get(name, {}).get("pass") is not True:
                findings.append(f"{label}: gate {name} did not pass")
        return {
            "verdict": receipt["verdict"], "session_s": session_s,
            "turns": receipt["turns"], "passes": receipt["passes"], "writes": receipt["writes"],
            "gates": {name: {"pass": gates[name].get("pass")} for name in sf.GATE_NAMES},
            "gate_ctx": {"closed": gates["closed_5k"].get("ctx_len"),
                         "niah": gates["niah_4k"].get("ctx_len")},
            "fusion": fusion, "arm_staging": staging,
            "probe_throughput": {"cases": len(probe_cases), "seconds": probe_s,
                                 "cases_per_s": len(probe_cases) / probe_s,
                                 "solved": sum(hits)},
            "adapter": footprint,
            "fused": edit.after[TARGET_NAME].clone(),
            "candidate_digest": receipt.get("candidate_digest"),
        }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, help="write the receipt JSON here")
    parser.add_argument("--iters", type=int, default=20, help="latency iterations per leg")
    parser.add_argument("--width", type=int, default=32, help="synthetic projection rows")
    args = parser.parse_args(argv)
    if not 1 <= args.iters <= 10000 or not 2 <= args.width <= 512:
        parser.exit(2, "refused: --iters must be 1..10000 and --width 2..512\n")

    findings: list[str] = []
    arms = {label: run_arm(label == "q4", width=args.width, iters=args.iters,
                           findings=findings)
            for label in ("fp32", "q4")}

    parity = {}
    if all("fused" in arm for arm in arms.values()):
        a, b = arms["fp32"]["fused"], arms["q4"]["fused"]
        max_delta = float((a.double() - b.double()).abs().max())
        bound = 3.0 * float(arms["fp32"]["fused"].abs().max()) / 7.0
        parity = {"fused_max_abs_delta": max_delta, "quant_bound": bound,
                  "gate_pass_parity": arms["fp32"]["gates"] == arms["q4"]["gates"],
                  "verdict_parity": arms["fp32"]["verdict"] == arms["q4"]["verdict"]}
        if max_delta > bound:
            findings.append(f"parity: fused delta {max_delta:.5f} exceeds quant bound {bound:.5f}")
        if not parity["gate_pass_parity"]:
            findings.append("parity: gate pass sets differ between fp32 and q4 arms")
        if not parity["verdict_parity"]:
            findings.append("parity: session verdicts differ between arms")
        if arms["fp32"]["verdict"] != "accepted":
            findings.append(f"fp32 session verdict is {arms['fp32']['verdict']}, not accepted")

    budget = protocol_bound_bytes()
    receipt = {"schema": SCHEMA, "arms": arms, "parity": parity,
               "adapter_budget_bytes": ADAPTER_BUDGET_BYTES,
               "protocol_max_adapter_bytes": budget,
               "protocol_max_within_budget": budget < ADAPTER_BUDGET_BYTES,
               "findings": findings, "verdict": "pass" if not findings else "fail"}
    if budget >= ADAPTER_BUDGET_BYTES:
        receipt["findings"].append("protocol-max adapter exceeds the 100 KiB budget")
        receipt["verdict"] = "fail"
    for arm in arms.values():
        arm.pop("fused", None)
    text = json.dumps(receipt, indent=2, allow_nan=False) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    print(text, end="")
    return 0 if not receipt["findings"] else FAILED


if __name__ == "__main__":
    raise SystemExit(main())
