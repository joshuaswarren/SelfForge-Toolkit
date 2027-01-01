#!/usr/bin/env python3
"""CI gate that blocks publishing until all three Gen-8.3 sizes pass (G54).

The release gate in ``scripts/gen83_compare_and_promote.py`` decides a batch
from evidence receipts; this gate is its CI enforcement. A pull request that
touches the Gen-8.3 publishing surface - the candidate receipts, the pinned
Gen-8.2 baseline receipts, or the Gen-8.3 model card - is failed unless every
one of the three sizes (``12B-Dense``, ``30B-Dense``, ``35B-A3B``)

1. strictly beats its pinned Gen-8.2 baseline on both paired OptBench suites
   (``optbench_v4`` and ``optbench_v5h``). This is stricter than the release
   gate's non-regression policy: a tie is not a strict win and fails too;
2. scores >= 48/50 on the coding canary (and 5/5 on General-5); and
3. shows zero prefix leaks - the training-corpus contamination audit must
   report zero contaminated rows and zero hits on every indexed benchmark.

Receipt paths are pinned in ``configs/gen83-promotion-ci.json``. The policy
numbers are combined as the stricter of the built-in defaults, the base
commit's config and this change's config, so a pull request cannot lower the
bar it is judged by.

PRs that touch no Gen-8.3 publishing surface pass vacuously while the eval
receipts are still pending, the same diff-scoped contract the RSI-2 promotion
gate uses; receipts that do exist are re-verified on every run even when the
change does not touch them.

Usage:
    python3 scripts/gen83_ci_gate.py check --base origin/main
    python3 scripts/gen83_ci_gate.py check --require-all --bundle-out out/
    python3 scripts/gen83_ci_gate.py negative-control

Exit status: 0 no blocked promotion (including a vacuous pass); 1 blocked;
2 the gate could not run. One JSON row per family lands on stdout, a table
lands in ``$GITHUB_STEP_SUMMARY``, and ``decision`` / ``promoted`` land in
``$GITHUB_OUTPUT`` (``promoted=true`` only when all three sizes promote).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

if __package__:
    from . import gen83_compare_and_promote as promote
    from . import gen83_promotion_pipeline as pipeline
else:
    import gen83_compare_and_promote as promote  # run as a plain file from scripts/
    import gen83_promotion_pipeline as pipeline

SCHEMA = "gen83-promotion-ci/1"
CONFIG = Path("configs") / "gen83-promotion-ci.json"
FAMILIES = promote.FAMILIES
GENERAL, CANARY, V4, V5H = promote.GENERAL, promote.CANARY, promote.V4, promote.V5H
PAIRED = promote.PAIRED

# The publishing surface: where the promotion receipts and the release-facing
# card live. Editing any of it publishes Gen-8.3, so the whole batch must
# pass. This gate's own config is deliberately not part of the surface: the
# change that introduces the gate has no receipts yet, and wiring CI must not
# wait on the evals.
SURFACE = ("data/receipts/gen83/", "data/receipts/gen82/", "docs/model_cards/gen8.3/")

# CI policy floors, combined as the stricter of default, base and head.
DEFAULT_POLICY = {"min_optbench_delta_passes": 1, "min_coding_canary_50": promote.FLOORS[CANARY]}
POLICY_COMBINE = {"min_optbench_delta_passes": max, "min_coding_canary_50": max}


class GateError(ValueError):
    """The gate could not run (unreadable config, broken git): exit 2, not a verdict."""


def _pinned_path(value: Any, label: str) -> str:
    promote._require(isinstance(value, str) and bool(value), f"{label} must be a repo-relative path")
    path = Path(value)
    promote._require(not path.is_absolute() and ".." not in path.parts,
                     f"{label} must stay inside the repository")
    return path.as_posix()


def load_config(text: str, where: str) -> dict[str, Any]:
    """Parse and validate the pinned receipt paths and policy. Duplicate JSON
    keys and non-finite constants are refused by the shared strict loader."""
    data = promote._object(text)
    promote._require(data.get("schema") == SCHEMA, f"{where}: expected {SCHEMA}")
    for key in ("candidates", "baselines"):
        table = data.get(key)
        promote._require(isinstance(table, dict) and set(table) == set(FAMILIES),
                         f"{where}: {key} must pin exactly {', '.join(FAMILIES)}")
        data[key] = {family: _pinned_path(table[family], f"{key}.{family}") for family in FAMILIES}
    policy = data.get("policy", {})
    promote._require(isinstance(policy, dict), f"{where}: policy must be an object")
    for key, floor in DEFAULT_POLICY.items():
        value = policy.get(key, floor)
        promote._require(type(value) is int and value >= floor,
                         f"{where}: policy.{key} must be an integer >= {floor}")
        policy[key] = value
    data["policy"] = policy
    return data


def effective_policy(base: dict[str, Any] | None, own: dict[str, Any]) -> dict[str, int]:
    """The stricter of the defaults, the base commit's policy and this
    change's policy: a pull request cannot lower the bar it is judged by."""
    policy: dict[str, int] = dict(DEFAULT_POLICY)
    for layer in (base or {}, own):
        policy = {key: POLICY_COMBINE[key](policy[key], layer.get(key, policy[key])) for key in policy}
    return policy


def git(repo: Path, *args: str) -> str:
    proc = subprocess.run(("git", "-C", str(repo), *args), capture_output=True, text=True)
    if proc.returncode != 0:
        raise GateError(f"git {' '.join(args)} failed: {proc.stderr.strip()}")
    return proc.stdout


def _resolves(repo: Path, base: str) -> bool:
    return bool(base) and subprocess.run(
        ("git", "-C", str(repo), "rev-parse", "--verify", f"{base}^{{commit}}"),
        capture_output=True).returncode == 0


def changed_paths(repo: Path, base: str) -> frozenset[str]:
    """Files the change touches. An unresolvable base (branch creation, manual
    dispatch) diffs nothing; receipts already in the tree are still verified."""
    if not _resolves(repo, base):
        return frozenset()
    out = git(repo, "diff", "--name-only", "--no-renames", "-z", f"{base}...HEAD")
    return frozenset(p for p in out.split("\0") if p)


def base_config(repo: Path, base: str) -> dict[str, Any] | None:
    """The config as the base commit pins it, so the judged bar comes from
    the base, not from this change. Only the change that introduces the gate
    has a base without one."""
    if not _resolves(repo, base) or not git(repo, "ls-tree", "--name-only", base, "--", CONFIG.as_posix()).strip():
        return None
    try:
        return load_config(git(repo, "show", f"{base}:{CONFIG.as_posix()}"), f"{base}:{CONFIG}")
    except ValueError as exc:
        raise GateError(str(exc)) from exc


def evaluate_family(family: str, candidate: Path, baseline: Path,
                    policy: dict[str, int]) -> dict[str, Any]:
    """One size's promotion row: the release gate's verdict, then the
    stricter CI policy layered on top."""
    if not candidate.is_file():
        return {"family": family, "state": "unevaluated", "decision": "hold",
                "reasons": [f"no candidate receipt at the pinned path {candidate}"],
                "optbench": {}, "floors": {}, "prefix_leaks": None,
                "artifact_sha256": None, "receipt_sha256": None}
    report = promote.build_gate({family: candidate}, {family: baseline} if baseline.is_file() else {})
    model = report["models"][family]
    reasons = list(model["reasons"])

    optbench: dict[str, Any] = {}
    for suite in PAIRED:
        pair = model["comparisons"].get(suite)
        if pair is None:
            optbench[suite] = None
            continue
        delta = pair["delta_passes"]
        strict = delta >= policy["min_optbench_delta_passes"]
        optbench[suite] = {**pair, "min_delta_passes": policy["min_optbench_delta_passes"],
                           "strict_win": strict}
        if 0 <= delta < policy["min_optbench_delta_passes"]:
            # A regression already has its own release-gate reason above.
            reasons.append(f"{suite}: {delta:+d} vs Gen-8.2 is not a strict win "
                           f"(CI requires at least +{policy['min_optbench_delta_passes']})")

    floors: dict[str, Any] = {}
    for suite, score in model["floors"].items():
        floor = max(score["min_passed"], policy["min_coding_canary_50"]) if suite == CANARY else score["min_passed"]
        ok = score["passed"] >= floor
        floors[suite] = {**score, "min_passed": floor, "ok": ok}
        if suite == CANARY and score["ok"] and not ok:
            reasons.append(f"{suite}: {score['passed']}/{score['total']} meets the release floor "
                           f"but not the CI floor {floor}/{score['total']}")

    # A passing audit IS the zero prefix-leak evidence: zero contaminated rows
    # and zero hits on every indexed benchmark, enforced by the release gate.
    audit = model["contamination_audit"]
    evidence = model["candidate"] or {}
    return {"family": family, "state": "evaluated",
            "decision": "hold" if reasons else "promote", "reasons": reasons,
            "optbench": optbench, "floors": floors,
            "prefix_leaks": 0 if audit else None,
            "artifact_sha256": evidence.get("artifact_sha256"),
            "receipt_sha256": evidence.get("receipt_sha256")}


def batch_decision(rows: list[dict[str, Any]],
                   surface_changed: bool,
                   *,
                   require_all: bool = False) -> tuple[str, list[str]]:
    """(decision, blocked reasons). A publishing change (or ``--require-all``
    before HF publish) needs all three sizes evaluated and promoted. Any
    evaluated receipt that holds fails the run wherever the change touched -
    stale broken evidence must not hide behind an unrelated diff."""
    blocked: list[str] = []
    for row in rows:
        if row["state"] == "unevaluated":
            if surface_changed or require_all:
                why = ("publishing requires all three sizes evaluated" if require_all
                       else "a publishing change needs all three sizes evaluated")
                blocked.append(f"{row['family']}: {row['reasons'][0]} - {why}")
        elif row["decision"] != "promote":
            blocked.append(f"{row['family']}: " + "; ".join(row["reasons"]))
    if blocked:
        return "hold", blocked
    evaluated = [row for row in rows if row["state"] == "evaluated"]
    if not evaluated:
        return "pending", []
    if len(evaluated) == len(rows):
        return "promote", []
    return "partial", []


def write_outputs(decision: str) -> None:
    """Emit GitHub Actions step outputs; ``promoted`` is true ONLY when all
    three sizes pass (never on a vacuous ``pending`` or ``partial`` run)."""
    target = os.environ.get("GITHUB_OUTPUT")
    if target:
        promoted = "true" if decision == "promote" else "false"
        with open(target, "a", encoding="utf-8") as handle:
            handle.write(f"decision={decision}\npromoted={promoted}\n")


def _write_bundle(bundle_out: Path, repo: Path, own: dict[str, Any]) -> None:
    """Write the verified ``gen83-promotion-gate/1`` receipt and comparison
    markdown for downstream HF publishing."""
    candidates = {family: repo / own["candidates"][family] for family in FAMILIES}
    baselines = {family: repo / own["baselines"][family] for family in FAMILIES}
    try:
        report = promote.build_gate(candidates, baselines)
        promote._require(report["decision"] == "promote", "release gate held while writing publish bundle")
        bundle_out.mkdir(parents=True, exist_ok=False)
        (bundle_out / "comparison.md").write_text(promote.render_markdown(report), encoding="utf-8")
        pending = bundle_out / ".receipt.json.tmp"
        pending.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        pending.replace(bundle_out / "receipt.json")
    except (OSError, ValueError) as exc:
        raise GateError(str(exc)) from exc


def _pair_cell(pair: dict[str, Any] | None) -> str:
    if pair is None:
        return "n/a"
    text = (f"{pair['candidate_passed']}/{pair['n_paired']} vs {pair['baseline_passed']}/{pair['n_paired']}; "
            f"{pair['delta_passes']:+d} ({pair['delta_percentage_points']:+.2f} pp)")
    return text + ("; strict win" if pair["strict_win"] else "; not a strict win")


def summarize(decision: str, rows: list[dict[str, Any]], blocked: list[str]) -> None:
    lines = ["# Gen-8.3 promotion gate (CI)", "", f"**Batch decision: {decision.upper()}**", "",
             "| Model | Decision | OptBench-v4 (8.3 vs 8.2) | OptBench-v5h (8.3 vs 8.2) |"
             " Canary-50 | General-5 | Prefix leaks |",
             "|---|---|---|---|---:|---:|---:|"]
    for row in rows:
        floors = row["floors"]
        canary, general = floors.get(CANARY), floors.get(GENERAL)
        state = row["decision"].upper() if row["state"] == "evaluated" else row["state"].upper()
        cells = [row["family"], state,
                 _pair_cell(row["optbench"].get(V4)), _pair_cell(row["optbench"].get(V5H)),
                 f"{canary['passed']}/{canary['total']} (floor {canary['min_passed']})" if canary else "n/a",
                 f"{general['passed']}/{general['total']}" if general else "n/a",
                 str(row["prefix_leaks"]) if row["prefix_leaks"] is not None else "n/a"]
        lines.append("| " + " | ".join(cells) + " |")
    if blocked:
        lines += ["", "Blocked:"] + [f"- {line}" for line in blocked]
    target = os.environ.get("GITHUB_STEP_SUMMARY")
    if target:
        with open(target, "a", encoding="utf-8") as handle:
            handle.write("\n".join(lines) + "\n")


STATUS_LINES = {
    "pending": "no Gen-8.3 promotion evidence in the tree and the publishing surface is untouched",
    "partial": "promotion evidence is partial; publishing Gen-8.3 stays blocked until all three sizes pass",
    "promote": "all three Gen-8.3 sizes pass the promotion gates",
}


def run_check(repo: Path, base: str, *, require_all: bool = False,
              bundle_out: Path | None = None) -> int:
    try:
        config_path = repo / CONFIG
        promote._require(config_path.is_file(),
                         f"{CONFIG} is missing; the gate cannot run without its pinned receipt paths")
        own = load_config(config_path.read_text(encoding="utf-8"), str(CONFIG))
    except (OSError, ValueError) as exc:
        raise GateError(str(exc)) from exc
    pinned = base_config(repo, base)
    policy = effective_policy(pinned["policy"] if pinned else None, own["policy"])
    changed = changed_paths(repo, base)
    manifest_rel = pipeline.DEFAULT_MANIFEST.as_posix()
    manifest_path = repo / pipeline.DEFAULT_MANIFEST
    manifest_errors: list[str] = []
    if manifest_path.is_file() or manifest_rel in changed:
        ok, report = pipeline.verify_manifest(repo, manifest_path)
        if not ok:
            manifest_errors = [f"artifact manifest: {err}" for err in report["errors"]]
    surface_changed = any(path.startswith(surface) for path in changed for surface in SURFACE)
    rows = [evaluate_family(family, repo / own["candidates"][family], repo / own["baselines"][family], policy)
            for family in FAMILIES]
    decision, blocked = batch_decision(rows, surface_changed, require_all=require_all)
    if manifest_errors:
        decision = "hold"
        blocked = [*manifest_errors, *blocked]
    for row in rows:
        print(json.dumps(row, allow_nan=False))
    summarize(decision, rows, blocked)
    if bundle_out is not None and decision == "promote":
        _write_bundle(bundle_out, repo, own)
    write_outputs(decision)
    for line in blocked:
        print(f"gen83_ci_gate: {line}", file=sys.stderr)
    if decision in STATUS_LINES:
        print(f"gen83_ci_gate: {STATUS_LINES[decision]}", file=sys.stderr)
    return 1 if decision == "hold" else 0


def _bundle(root: Path, family: str, generation: str, *, v4: int, v5h: int,
            canary: int = 48, general: int = 5, leaks: int = 0) -> Path:
    """A receipt bundle in the full-157 evaluator's on-disk format: the first
    ``n`` task IDs of every suite pass, and the training-corpus audit reports
    ``leaks`` hits on each indexed benchmark."""
    root.mkdir(parents=True)
    eval_dir = root / "eval"
    eval_dir.mkdir()

    def outcomes(suite: str, passing: int) -> None:
        id_key = "task_id" if suite in PAIRED else "id"
        rows = []
        for i, tid in enumerate(sorted(promote.EXPECTED[suite])):
            row = {id_key: tid, "passed": i < passing}
            if suite in PAIRED:
                row.update(verdict="pass" if row["passed"] else "fail", speedup=1.5)
            rows.append(row)
        (eval_dir / f"{suite}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    receipt: dict[str, Any] = {"schema": promote.INPUT_SCHEMA, "family": family, "generation": generation,
                               "artifact_sha256": sha256(f"{family}/{generation}".encode()).hexdigest(),
                               "eval_summary": "eval/summary.json"}
    summary: dict[str, Any] = {"name": "eval"}
    # A Gen-8.2 baseline carries only the two OptBench legs.
    suites = ((V4, v4), (V5H, v5h))
    if generation == "8.3":
        suites += ((GENERAL, general), (CANARY, canary))
    for suite, passed in suites:
        outcomes(suite, passed)
        summary[suite] = {"total": len(promote.EXPECTED[suite]), "passed": passed}
    if generation == "8.3":
        corpus = sha256(f"corpus/{family}".encode()).hexdigest()
        receipt.update(corpus_sha256=corpus, holdout="holdout.json")
        (root / "holdout.json").write_text(json.dumps({
            "sha256": corpus, "counts": {"input": 101, "clean": 101, "contaminated": 0},
            "suite": {suite: sorted(ids) for suite, ids in promote.EXPECTED.items()}, "rejections": [],
            "benches": {name: {"task_ids": len(promote.EXPECTED[suite]), "hits": leaks,
                               "docs": len(promote.EXPECTED[suite]), "gram_count": 10,
                               "grams_sha256": "a" * 64} for suite, name in promote.AUDIT_BENCHES.items()},
        }, indent=2) + "\n", encoding="utf-8")
    (eval_dir / "summary.json").write_text(json.dumps(summary) + "\n", encoding="utf-8")
    path = root / "receipt.json"
    path.write_text(json.dumps(receipt) + "\n", encoding="utf-8")
    return path


def negative_control() -> int:
    """Plant one broken bundle per gate rule and require every one to hold
    before the honest batch is believed. Run after every edit to the gate."""
    failures: list[str] = []
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        policy = dict(DEFAULT_POLICY)
        cases = [
            ("honest", dict(v4=26, v5h=26), "", False, True),
            ("optbench-v4-tie", dict(v4=20, v5h=26), "not a strict win", True, True),
            ("optbench-v5h-tie", dict(v4=26, v5h=20), "not a strict win", True, True),
            ("optbench-v4-regression", dict(v4=18, v5h=26), "solve-count regression", True, True),
            ("canary-47", dict(v4=26, v5h=26, canary=47), "below 48/50", True, True),
            ("canary-holds-without-a-publishing-change", dict(v4=26, v5h=26, canary=47),
             "below 48/50", True, False),
            ("general-4", dict(v4=26, v5h=26, general=4), "4/5 below 5/5", True, True),
            ("prefix-leak", dict(v4=26, v5h=26, leaks=1), "zero hits", True, True),
            ("baseline-missing", dict(v4=26, v5h=26), "missing Gen-8.2 receipt", True, True),
            ("receipt-missing", dict(v4=26, v5h=26), "no candidate receipt", True, True),
        ]

        def bundles(name: str, params: dict[str, int], drop_baseline: bool = False,
                    drop_candidate: bool = False) -> tuple[dict[str, Path], dict[str, Path]]:
            candidates = {family: _bundle(root / name / "candidates" / family.lower(), family, "8.3", **params)
                          for family in FAMILIES}
            baselines = {family: _bundle(root / name / "baselines" / family.lower(), family, "8.2",
                                         v4=20, v5h=20) for family in FAMILIES}
            if drop_candidate:
                candidates.pop(FAMILIES[0])
            if drop_baseline:
                baselines.pop(FAMILIES[0])
            return candidates, baselines

        for name, params, want_reason, want_blocked, surface in cases:
            candidates, baselines = bundles(name, params,
                                            drop_baseline=name == "baseline-missing",
                                            drop_candidate=name == "receipt-missing")
            rows = [evaluate_family(family, candidates.get(family, root / name / "absent" / f"{family}.json"),
                                    baselines.get(family, root / name / "absent-base" / f"{family}.json"),
                                    policy) for family in FAMILIES]
            decision, blocked = batch_decision(rows, surface)
            ok = ((decision == "hold") == want_blocked
                  and (not want_reason or any(want_reason in line for line in blocked)))
            if name == "honest":
                ok = decision == "promote" and not blocked
            if not ok:
                failures.append(f"{name}: decision={decision} blocked={blocked}")
                print(f"FAIL {name}: decision={decision} blocked={blocked}")
            else:
                print(f"ok {name}: decision={decision}")

        # A tree without any receipts and without a publishing change is a
        # vacuous pass on PRs, but ``--require-all`` (pre-publish) MUST hold.
        absent = root / "vacuous" / "absent.json"
        rows = [evaluate_family(family, absent, root / "vacuous" / "absent-base.json", policy)
                for family in FAMILIES]
        decision, blocked = batch_decision(rows, False)
        if decision != "pending" or blocked:
            failures.append(f"vacuous: decision={decision} blocked={blocked}")
            print(f"FAIL vacuous: decision={decision} blocked={blocked}")
        else:
            print(f"ok vacuous: decision={decision}")

        decision, blocked = batch_decision(rows, False, require_all=True)
        if decision != "hold" or len(blocked) != len(FAMILIES):
            failures.append(f"require-all-pending: decision={decision} blocked={blocked}")
            print(f"FAIL require-all-pending: decision={decision} blocked={blocked}")
        else:
            print(f"ok require-all-pending: decision={decision}")

        partial_cand, partial_base = bundles("require-all-partial", dict(v4=26, v5h=26), drop_candidate=True)
        partial_rows = [
            evaluate_family(family, partial_cand.get(family, root / "require-all-partial" / "absent" / f"{family}.json"),
                            partial_base[family], policy)
            for family in FAMILIES
        ]
        decision, blocked = batch_decision(partial_rows, False, require_all=True)
        if decision != "hold" or not any("no candidate receipt" in line for line in blocked):
            failures.append(f"require-all-partial: decision={decision} blocked={blocked}")
            print(f"FAIL require-all-partial: decision={decision} blocked={blocked}")
        else:
            print(f"ok require-all-partial: decision={decision}")
    if failures:
        print(f"gen83_ci_gate: negative-control found {len(failures)} broken case(s)", file=sys.stderr)
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("check", help="judge the Gen-8.3 receipts between --base and HEAD")
    check.add_argument("--base", default="",
                       help="commit or ref the change is compared with (empty: verify the tree only)")
    check.add_argument("--repo", type=Path, default=Path.cwd(), help="repository checkout (default: cwd)")
    check.add_argument("--require-all", action="store_true",
                       help="require all three sizes evaluated and promoted (blocks pending/partial before publish)")
    check.add_argument("--bundle-out", type=Path, default=None,
                       help="when all three sizes promote, write receipt.json and comparison.md to this new dir")
    commands.add_parser("negative-control", help="plant one broken bundle per rule; every one must hold")
    args = parser.parse_args(argv)
    try:
        if args.command == "negative-control":
            return negative_control()
        return run_check(args.repo, args.base, require_all=args.require_all, bundle_out=args.bundle_out)
    except GateError as exc:
        print(f"gen83_ci_gate: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
