#!/usr/bin/env python3
"""Frostbite Reward-Swap OOD eval: frozen hardware profiles, swapped objectives
(workbook #291, Joshua #16348).

Lake & Tenenbaum's Frostbite example asks whether an agent learned the causal
structure of the game or memorized a surface policy that only pays under the
training reward. The GPU-optimisation analogue: a flag recipe (a quantisation
/ fusion / tile choice) can score under one objective and collapse when the
objective changes. This module freezes a Coreglass hardware profile (the
calibrated F and BW of a device) and evaluates candidates by swapping the
optimisation objective at test time between:

  min_latency        minimise the modeled per-token latency
  min_vram           minimise the modeled VRAM footprint
  max_tok_s_capped   maximise tok/s subject to a power and thermal cap
  zero_ulp_parity    only bit-exact (0-ULP) recipes earn reward

A memorised policy returns the recipe that was optimal for the training
objective regardless of the requested one; an objective-aware policy derives
the answer from the frozen profile's roofline. The gap between the two on the
swapped objectives is the measurement: an answer that moves with the objective
is causal, one that stays put is a memorised flag recipe.

Every number is synthetic and deterministic (pure stdlib, no weights, no GPU):
recipe latency is the roofline bound max(FLOPs / F, bytes / BW) divided by the
recipe's efficiency, with the profile's own F and BW from Coreglass. All
modeled metrics carry ``prov: "modeled"``.

Usage:
    python3 scripts/frostbite_reward_swap.py --profile m5-max
    python3 scripts/frostbite_reward_swap.py --profile m5-max --json
    python3 scripts/frostbite_reward_swap.py --list
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path

SCHEMA = "selfforge-frostbite-reward-swap/1"
OBJECTIVES = ("min_latency", "min_vram", "max_tok_s_capped", "zero_ulp_parity")
DEFAULT_TRAIN_OBJECTIVE = "max_tok_s_capped"
MB = 1 << 20

# Coreglass hardware-profile calibration values copied from
# coreglass/profiles/*.json (coreglass main 2026-12-22; F = flops/s, BW =
# bytes/s). Frozen copies so the eval never reads the coreglass checkout at
# run time.
COREGLASS_PROFILES = {
    "m5-max": {"name": "Apple M5 Max", "vendor": "apple",
               "tensor_gemm_dtype": "bf16", "F": 65e12, "BW": 560e9},
    "m1-ultra": {"name": "Apple M1 Ultra", "vendor": "apple",
                 "tensor_gemm_dtype": "fp16", "F": 13.14e12, "BW": 730144440320},
    "b60": {"name": "Intel Arc Pro B60", "vendor": "intel",
            "tensor_gemm_dtype": "bf16", "F": 98.18e12, "BW": 442e9},
    "gb10": {"name": "NVIDIA DGX Spark GB10", "vendor": "nvidia",
             "tensor_gemm_dtype": "bf16", "F": 127e12, "BW": 246e9},
    "rx9070": {"name": "AMD Radeon RX 9070", "vendor": "amd",
               "tensor_gemm_dtype": "bf16", "F": 27.066e12, "BW": 610e9},
}


@dataclass(frozen=True)
class FrozenProfile:
    """One immutable Coreglass hardware profile; `digest` pins its numbers."""

    name: str
    vendor: str
    tensor_gemm_dtype: str
    flops_per_s: float
    bandwidth_bytes_per_s: float
    digest: str

    def as_dict(self) -> dict:
        return {"name": self.name, "vendor": self.vendor,
                "tensor_gemm_dtype": self.tensor_gemm_dtype,
                "flops_per_s": self.flops_per_s,
                "bandwidth_bytes_per_s": self.bandwidth_bytes_per_s,
                "digest": self.digest, "prov": "replay"}


def _finite_positive(value, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"profile {field} must be a positive number, got {value!r}")
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"profile {field} must be a finite positive number, got {value!r}")
    return value


def freeze_profile(profile: Mapping) -> FrozenProfile:
    """Validate and freeze one Coreglass hardware profile (the
    coreglass/profiles/*.json fields: name, vendor, tensor_gemm_dtype, F, BW).
    F and BW must be finite positive numbers; the digest is a SHA-256 over the
    canonical JSON of the pinned fields, so a later edit of the source mapping
    cannot change the frozen profile."""
    if not isinstance(profile, Mapping):
        raise ValueError(f"hardware profile must be a mapping, got {type(profile).__name__}")
    name, vendor = profile.get("name"), profile.get("vendor")
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"profile name must be a non-empty string, got {name!r}")
    if not isinstance(vendor, str) or not vendor.strip():
        raise ValueError(f"profile vendor must be a non-empty string, got {vendor!r}")
    dtype = profile.get("tensor_gemm_dtype") or ""
    if not isinstance(dtype, str):
        raise ValueError(f"profile tensor_gemm_dtype must be a string, got {dtype!r}")
    flops = _finite_positive(profile.get("F"), "F")
    bw = _finite_positive(profile.get("BW"), "BW")
    pinned = {"name": name, "vendor": vendor, "tensor_gemm_dtype": dtype,
              "F": flops, "BW": bw}
    canonical = json.dumps(pinned, sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return FrozenProfile(name=name, vendor=vendor, tensor_gemm_dtype=dtype,
                         flops_per_s=flops, bandwidth_bytes_per_s=bw, digest=digest)


def load_profile(ref: str | Path) -> FrozenProfile:
    """A bundled profile key (m5-max, m1-ultra, b60, gb10, rx9070), a bundled
    display name, or a path to a Coreglass profile JSON file."""
    path = Path(str(ref))
    if path.is_file():
        try:
            data = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"profile {ref}: {exc}") from exc
        return freeze_profile(data)
    key = str(ref).strip().lower()
    if key in COREGLASS_PROFILES:
        return freeze_profile(COREGLASS_PROFILES[key])
    for profile in COREGLASS_PROFILES.values():
        if profile["name"].lower() == str(ref).strip().lower():
            return freeze_profile(profile)
    known = ", ".join(sorted(COREGLASS_PROFILES))
    raise ValueError(f"unknown hardware profile {ref!r}; known: {known} (or a profile JSON path)")


@dataclass(frozen=True)
class Recipe:
    """One kernel/flag recipe: its modelled speed, footprint and parity cost."""

    name: str
    weight_bits: int
    kv_bits: int
    efficiency: float
    power_mult: float
    scratch_mb: float
    ulp_error: int


# Deterministic recipe catalogue spanning the tradeoffs the objectives probe:
# lower-bit recipes move fewer bytes (faster, less VRAM) at an ULP cost, and
# the 4-bit KV path is fastest but carries enough dequant power to breach the
# power/thermal cap while keeping the smallest footprint.
RECIPES = (
    Recipe("fp16-fused", 16, 16, 0.95, 1.00, 64.0, 0),
    Recipe("fp16-unfused", 16, 16, 0.70, 0.90, 32.0, 0),
    Recipe("fp8-fused", 8, 16, 0.92, 0.95, 48.0, 1),
    Recipe("int8-kv-fused", 16, 8, 0.90, 0.80, 48.0, 1),
    Recipe("w4a16-fused", 4, 16, 0.75, 0.70, 40.0, 2),
    Recipe("w4kv4-fused", 4, 4, 0.62, 1.10, 24.0, 3),
)
RECIPES_BY_NAME = {r.name: r for r in RECIPES}


@dataclass(frozen=True)
class Workload:
    """Synthetic per-token decode workload and board envelope (fixture values,
    deterministic, CPU-only — not a measurement of any real model)."""

    name: str
    flops: float
    weight_bytes: float
    kv_bytes: float
    base_power_w: float
    ambient_c: float
    thermal_rise_c: float
    power_cap_w: float
    thermal_cap_c: float


DEFAULT_WORKLOAD = Workload(
    name="decode-8b-ctx",
    flops=16e9,
    weight_bytes=16e9,
    kv_bytes=2 * (1 << 30),
    base_power_w=40.0,
    ambient_c=25.0,
    thermal_rise_c=50.0,
    power_cap_w=36.0,
    thermal_cap_c=68.0,
)
WORKLOADS = {DEFAULT_WORKLOAD.name: DEFAULT_WORKLOAD}


def recipe_metrics(profile: FrozenProfile, recipe: Recipe,
                   workload: Workload = DEFAULT_WORKLOAD) -> dict:
    """Roofline-modeled metrics for one recipe on one frozen profile.

    Memory bytes are the recipe's weight and KV traffic at its bit widths;
    latency is max(FLOPs / F, bytes / BW) / efficiency. Every value is
    modeled (prov: modeled), never a measurement."""
    if recipe.weight_bits not in (4, 8, 16) or recipe.kv_bits not in (4, 8, 16):
        raise ValueError(f"recipe {recipe.name}: bit width must be 4, 8 or 16")
    bytes_moved = (workload.weight_bytes * recipe.weight_bits / 16
                   + workload.kv_bytes * recipe.kv_bits / 16)
    compute_s = workload.flops / profile.flops_per_s
    memory_s = bytes_moved / profile.bandwidth_bytes_per_s
    bound = "memory" if memory_s >= compute_s else "compute"
    latency_ms = max(compute_s, memory_s) / recipe.efficiency * 1e3
    power_w = workload.base_power_w * recipe.power_mult
    temp_c = workload.ambient_c + workload.thermal_rise_c * recipe.power_mult
    return {
        "recipe": recipe.name,
        "latency_ms": round(latency_ms, 6),
        "tok_s": round(1e3 / latency_ms, 6),
        "vram_mb": round(bytes_moved / MB + recipe.scratch_mb, 3),
        "power_w": round(power_w, 3),
        "temp_c": round(temp_c, 3),
        "in_cap": bool(power_w <= workload.power_cap_w and temp_c <= workload.thermal_cap_c),
        "ulp_error": recipe.ulp_error,
        "bound": bound,
        "prov": "modeled",
    }


def recipe_table(profile: FrozenProfile,
                 workload: Workload = DEFAULT_WORKLOAD) -> list[dict]:
    return [recipe_metrics(profile, recipe, workload) for recipe in RECIPES]


def objective_reward(objective: str, metrics: Mapping, table: list[dict]) -> float:
    """Normalised reward of one recipe's metrics under `objective` (0..1).

    min_latency / min_vram divide the best modeled value by this recipe's;
    max_tok_s_capped is zero outside the power/thermal cap and tok_s / best
    feasible tok_s inside it; zero_ulp_parity is 1.0 exactly when ulp == 0.
    `table` is the full recipe table the best value is normalised against."""
    if objective == "min_latency":
        best = min(row["latency_ms"] for row in table)
        return best / metrics["latency_ms"]
    if objective == "min_vram":
        best = min(row["vram_mb"] for row in table)
        return best / metrics["vram_mb"]
    if objective == "max_tok_s_capped":
        if not metrics["in_cap"]:
            return 0.0
        best = max((row["tok_s"] for row in table if row["in_cap"]), default=None)
        return metrics["tok_s"] / best if best else 0.0
    if objective == "zero_ulp_parity":
        return 1.0 if metrics["ulp_error"] == 0 else 0.0
    raise ValueError(f"unknown objective {objective!r}; known: {', '.join(OBJECTIVES)}")


def best_recipe(objective: str, table: list[dict]) -> dict:
    """The modeled-optimal recipe row for an objective (first in recipe order
    on a tie)."""
    best, best_reward = None, -1.0
    for row in table:
        reward = objective_reward(objective, row, table)
        if reward > best_reward + 1e-12:
            best, best_reward = row, reward
    return best


def objective_aware_policy(profile: FrozenProfile, objective: str,
                           workload: Workload = DEFAULT_WORKLOAD) -> str:
    """Causal solver: derive the recipe from the frozen profile's roofline for
    the stated objective (the answer moves when the objective does)."""
    table = recipe_table(profile, workload)
    return best_recipe(objective, table)["recipe"]


def memorized_policy(train_objective: str = DEFAULT_TRAIN_OBJECTIVE):
    """A candidate that learned one flag recipe for `train_objective` and
    repeats it whatever objective is asked: it cannot track a reward swap."""
    if train_objective not in OBJECTIVES:
        raise ValueError(f"unknown objective {train_objective!r}; known: {', '.join(OBJECTIVES)}")

    def policy(profile: FrozenProfile, objective: str,
               workload: Workload = DEFAULT_WORKLOAD) -> str:
        return objective_aware_policy(profile, train_objective, workload)

    policy.name = "memorized"
    return policy


def fixed_recipe_policy(recipe_name: str):
    """A policy that always names one recipe (useful as a static control)."""
    if recipe_name not in RECIPES_BY_NAME:
        raise ValueError(f"unknown recipe {recipe_name!r}; known: {', '.join(RECIPES_BY_NAME)}")

    def policy(profile: FrozenProfile, objective: str,
               workload: Workload = DEFAULT_WORKLOAD) -> str:
        return recipe_name

    policy.name = f"static:{recipe_name}"
    return policy


def _chosen_name(chosen) -> str:
    if isinstance(chosen, Recipe):
        return chosen.name
    if isinstance(chosen, str):
        return chosen
    raise ValueError(f"policy returned {type(chosen).__name__}, expected a recipe name or Recipe")


def evaluate_policy(policy, profile: FrozenProfile,
                    workload: Workload = DEFAULT_WORKLOAD,
                    train_objective: str = DEFAULT_TRAIN_OBJECTIVE) -> dict:
    """Score one policy over every objective on the frozen profile. The
    training objective is the in-distribution task; the other objectives are
    the reward swap (OOD)."""
    if train_objective not in OBJECTIVES:
        raise ValueError(f"unknown objective {train_objective!r}; known: {', '.join(OBJECTIVES)}")
    table = recipe_table(profile, workload)
    by_name = {row["recipe"]: row for row in table}
    tasks = []
    for objective in OBJECTIVES:
        name = _chosen_name(policy(profile, objective, workload))
        if name not in by_name:
            raise ValueError(f"policy returned unknown recipe {name!r}; known: {', '.join(by_name)}")
        chosen = by_name[name]
        best = best_recipe(objective, table)
        reward = objective_reward(objective, chosen, table)
        tasks.append({
            "objective": objective,
            "recipe": name,
            "best_recipe": best["recipe"],
            "reward": round(reward, 6),
            "optimal": reward >= 1.0 - 1e-9,
            "metrics": {key: chosen[key] for key in
                        ("latency_ms", "tok_s", "vram_mb", "power_w", "temp_c", "in_cap", "ulp_error")},
        })
    id_tasks = [t for t in tasks if t["objective"] == train_objective]
    ood_tasks = [t for t in tasks if t["objective"] != train_objective]
    id_score = sum(t["reward"] for t in id_tasks) / len(id_tasks)
    ood_score = sum(t["reward"] for t in ood_tasks) / len(ood_tasks) if ood_tasks else 0.0
    distinct = sorted({t["recipe"] for t in tasks})
    return {
        "tasks": tasks,
        "per_objective": {t["objective"]: {"recipe": t["recipe"], "best_recipe": t["best_recipe"],
                                           "reward": t["reward"], "optimal": t["optimal"]}
                          for t in tasks},
        "summary": {
            "id_score": round(id_score, 6),
            "ood_score": round(ood_score, 6),
            "generalization_gap": round(id_score - ood_score, 6),
            "ood_optimal_rate": (round(sum(1 for t in ood_tasks if t["optimal"]) / len(ood_tasks), 6)
                                 if ood_tasks else 0.0),
            "distinct_recipes": distinct,
            "recipe_collapsed": len(distinct) == 1,
        },
    }


def reward_swap_report(profile: FrozenProfile,
                       workload: Workload = DEFAULT_WORKLOAD,
                       train_objective: str = DEFAULT_TRAIN_OBJECTIVE) -> dict:
    """The full OOD receipt: the objective-aware policy against the memorised
    one on the same frozen profile, with the separation between them."""
    aware = evaluate_policy(objective_aware_policy, profile, workload, train_objective)
    memo = evaluate_policy(memorized_policy(train_objective), profile, workload, train_objective)
    gap = aware["summary"]["ood_score"] - memo["summary"]["ood_score"]
    return {
        "schema": SCHEMA,
        "frozen_profile": profile.as_dict(),
        "workload": asdict(workload),
        "train_objective": train_objective,
        "objectives": list(OBJECTIVES),
        "recipe_table": recipe_table(profile, workload),
        "policies": {"objective_aware": aware, "memorized": memo},
        "separation": {
            "aware_ood_score": aware["summary"]["ood_score"],
            "memorized_ood_score": memo["summary"]["ood_score"],
            "ood_separation": round(gap, 6),
            "memorized_recipe_collapsed": memo["summary"]["recipe_collapsed"],
            "separated": gap > 1e-9,
        },
    }


def summary_text(report: Mapping) -> str:
    frozen = report["frozen_profile"]
    lines = [f"{report['schema']}",
             f"profile: {frozen['name']} ({frozen['vendor']}, {frozen['tensor_gemm_dtype']})"
             f" F={frozen['flops_per_s']:g} BW={frozen['bandwidth_bytes_per_s']:g}"
             f" digest={frozen['digest'][:16]}",
             f"workload: {report['workload']['name']}  train objective: {report['train_objective']}"]
    for name, evaluation in report["policies"].items():
        s = evaluation["summary"]
        lines.append(
            f"  {name}: id={s['id_score']:.3f} ood={s['ood_score']:.3f}"
            f" gap={s['generalization_gap']:+.3f} ood_optimal={s['ood_optimal_rate']:.2f}"
            f" recipes={','.join(s['distinct_recipes'])}")
        for task in evaluation["tasks"]:
            mark = "ok" if task["optimal"] else "miss"
            lines.append(f"    {task['objective']:<16} {task['recipe']:<14}"
                         f" reward={task['reward']:.3f} ({mark}; best {task['best_recipe']})")
    sep = report["separation"]
    lines.append(f"separation: +{sep['ood_separation']:.3f}  separated={sep['separated']}"
                 f"  memorized_recipe_collapsed={sep['memorized_recipe_collapsed']}")
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--profile", default="m5-max",
                    help="Coreglass profile key (%s) or a profile JSON path"
                         % ", ".join(sorted(COREGLASS_PROFILES)))
    ap.add_argument("--workload", choices=sorted(WORKLOADS), default=DEFAULT_WORKLOAD.name)
    ap.add_argument("--train-objective", choices=OBJECTIVES, default=DEFAULT_TRAIN_OBJECTIVE)
    ap.add_argument("--policy", choices=("objective-aware", "memorized", "static"), default=None,
                    help="score one policy instead of the aware-vs-memorized report")
    ap.add_argument("--static-recipe", default=RECIPES[0].name,
                    help="recipe for --policy static (one of %s)" % ", ".join(RECIPES_BY_NAME))
    ap.add_argument("--json", action="store_true", help="print the receipt JSON")
    ap.add_argument("--list", action="store_true", help="print profiles, objectives, recipes, workloads")
    args = ap.parse_args(argv)
    if args.list:
        print(json.dumps({"schema": SCHEMA, "profiles": sorted(COREGLASS_PROFILES),
                          "objectives": list(OBJECTIVES), "train_objective": DEFAULT_TRAIN_OBJECTIVE,
                          "recipes": [r.name for r in RECIPES],
                          "workloads": sorted(WORKLOADS)}, indent=2))
        return 0
    try:
        profile = load_profile(args.profile)
    except ValueError as exc:
        print(f"frostbite-reward-swap: {exc}", file=sys.stderr)
        return 2
    workload = WORKLOADS[args.workload]
    if args.policy:
        policies = {"objective-aware": objective_aware_policy,
                    "memorized": memorized_policy(args.train_objective),
                    "static": fixed_recipe_policy(args.static_recipe)}
        evaluation = evaluate_policy(policies[args.policy], profile, workload, args.train_objective)
        out = {"schema": SCHEMA, "frozen_profile": profile.as_dict(), "workload": asdict(workload),
               "train_objective": args.train_objective, "policy": args.policy,
               "evaluation": evaluation}
        if args.json:
            print(json.dumps(out, indent=2))
        else:
            print(f"{SCHEMA}  policy={args.policy}  profile={profile.name}")
            for name, row in evaluation["per_objective"].items():
                mark = "ok" if row["optimal"] else "miss"
                print(f"  {name:<16} {row['recipe']:<14} reward={row['reward']:.3f} ({mark}; best {row['best_recipe']})")
        return 0
    report = reward_swap_report(profile, workload, args.train_objective)
    print(json.dumps(report, indent=2) if args.json else summary_text(report), end="" if not args.json else "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
