#!/usr/bin/env python3
"""CI regression gate for 12B q/o r=6/8 combined OptBench score (G44).

Fails CI if any evaluated 12B-Dense q/o r=6 or r=8 candidate receipt (or the
pinned 12B-Dense baseline) drops below 133/157 on the combined full-157
OptBench evaluation (general_5 + coding_canary_50 + optbench_v4 + optbench_v5h).

Every receipt is validated against its four sibling per-task JSONL files via
``scripts/gen83_compare_and_promote.py``, so a tampered summary cannot spoof
133/157. The threshold is combined as the max of the built-in floor (133),
the base commit's config, and this change's config, so a pull request cannot
lower the bar it is judged by.

Usage:
    python3 scripts/g44_optbench_ci_gate.py check --base origin/main
    python3 scripts/g44_optbench_ci_gate.py negative-control

Exit status: 0 pass; 1 regression or invalid receipt; 2 gate/config error.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

if __package__:
    from . import gen83_ci_gate as ci
    from . import gen83_compare_and_promote as promote
else:
    import gen83_ci_gate as ci
    import gen83_compare_and_promote as promote

SCHEMA = "g44-12b-qo-optbench-ci/1"
CONFIG = Path("configs") / "g44-12b-qo-optbench-ci.json"
FAMILY = "12B-Dense"
SURFACE = "data/receipts/g44/"
COMBINED = "combined_157"
COMBINED_TOTAL = sum(len(ids) for ids in promote.EXPECTED.values())
DEFAULT_MIN_COMBINED_157 = 133
REQUIRED_TARGETS = ("q_proj", "o_proj")
REQUIRED_VARIANTS = {"12b-qo-r6": 6, "12b-qo-r8": 8}
_BAD_STATUSES = frozenset({"skip", "skipped", "error", "errored", "incomplete", "aborted", "timeout"})
_FIXTURE_KINDS = frozenset({"fixture", "synthetic", "mock", "negative-control"})


def _check_targets(
    value: Any, label: str, *, expected: tuple[str, ...] | list[str] = REQUIRED_TARGETS
) -> list[str]:
    want = list(expected)
    promote._require(
        isinstance(value, list) and len(value) == len(want)
        and all(isinstance(t, str) for t in value) and set(value) == set(want),
        f"{label} must be exactly {want}",
    )
    return list(value)


def _is_nonzero_count_or_flag(value: Any) -> bool:
    if value is None or value is False:
        return False
    if type(value) is int:
        return value != 0
    if isinstance(value, (list, dict, str)):
        return bool(value)
    return True


def _check_status_and_counts(doc: dict[str, Any], where: str) -> None:
    status = doc.get("status")
    promote._require(
        not (isinstance(status, str) and status.strip().lower() in _BAD_STATUSES),
        f"{where}: invalid status {status!r} (skipped or errored)",
    )
    verdict = doc.get("verdict")
    promote._require(
        not (isinstance(verdict, str) and verdict.strip().lower() in _BAD_STATUSES),
        f"{where}: invalid verdict {verdict!r} (skipped or errored)",
    )
    for key in ("skipped", "skip"):
        promote._require(
            not _is_nonzero_count_or_flag(doc.get(key)),
            f"{where}: skipped case(s) not allowed ({key}={doc.get(key)!r})",
        )
    for key in ("errored", "errors", "error"):
        promote._require(
            not _is_nonzero_count_or_flag(doc.get(key)),
            f"{where}: errored case(s) not allowed ({key}={doc.get(key)!r})",
        )


def _check_no_skipped_or_errored(run: promote.EvalRun) -> None:
    _check_status_and_counts(run.receipt, "receipt")
    _check_status_and_counts(run.summary, "eval_summary")
    for key in (*promote.EXPECTED, COMBINED):
        section = run.summary.get(key)
        if isinstance(section, dict):
            _check_status_and_counts(section, f"eval_summary.{key}")
    for suite, suite_rows in run.rows.items():
        for task_id, row in suite_rows.items():
            _check_status_and_counts(row, f"{suite}:{task_id}")


def _is_fixture(receipt: dict[str, Any], summary: dict[str, Any]) -> bool:
    for doc in (receipt, summary):
        for key in ("fixture", "synthetic", "is_fixture"):
            val = doc.get(key)
            if val is True or (isinstance(val, str) and val.strip().lower() not in ("", "false", "0", "no")):
                return True
        for key in ("evidence_kind", "kind", "source"):
            val = doc.get(key)
            if isinstance(val, str) and val.strip().lower() in _FIXTURE_KINDS:
                return True
    return False


def load_config(text: str, where: str) -> dict[str, Any]:
    """Parse and validate the pinned G44 receipt paths and 133/157 floor."""
    data = promote._object(text)
    promote._require(data.get("schema") == SCHEMA, f"{where}: expected {SCHEMA}")
    promote._require(data.get("family") == FAMILY, f"{where}: family must be {FAMILY}")
    data["baseline"] = ci._pinned_path(data.get("baseline"), f"{where}: baseline")

    raw_candidates = data.get("candidates")
    promote._require(
        isinstance(raw_candidates, dict) and set(raw_candidates) == set(REQUIRED_VARIANTS),
        f"{where}: candidates must pin exactly {', '.join(REQUIRED_VARIANTS)}",
    )
    candidates: dict[str, dict[str, Any]] = {}
    for variant, expected_rank in REQUIRED_VARIANTS.items():
        entry = raw_candidates[variant]
        promote._require(isinstance(entry, dict), f"{where}: candidates.{variant} must be an object")
        rank = entry.get("lora_rank")
        promote._require(
            type(rank) is int and rank == expected_rank,
            f"{where}: candidates.{variant}.lora_rank must be {expected_rank}",
        )
        candidates[variant] = {
            "receipt": ci._pinned_path(entry.get("receipt"), f"{where}: candidates.{variant}.receipt"),
            "lora_rank": rank,
            "lora_targets": _check_targets(entry.get("lora_targets"), f"{where}: candidates.{variant}.lora_targets"),
        }
    data["candidates"] = candidates
    pinned_paths = [data["baseline"], *(c["receipt"] for c in candidates.values())]
    promote._require(len(set(pinned_paths)) == len(pinned_paths), f"{where}: receipt paths must be distinct")

    policy = data.get("policy")
    promote._require(isinstance(policy, dict), f"{where}: policy must be an object")
    total = policy.get("combined_total")
    promote._require(type(total) is int and total == COMBINED_TOTAL,
                     f"{where}: policy.combined_total must be {COMBINED_TOTAL}")
    min_score = policy.get("min_combined_157")
    promote._require(
        type(min_score) is int and DEFAULT_MIN_COMBINED_157 <= min_score <= COMBINED_TOTAL,
        f"{where}: policy.min_combined_157 must be an int in [{DEFAULT_MIN_COMBINED_157}, {COMBINED_TOTAL}]",
    )
    data["policy"] = {"min_combined_157": min_score, "combined_total": total}
    return data


def base_config(repo: Path, base: str) -> dict[str, Any] | None:
    if not ci._resolves(repo, base) or not ci.git(repo, "ls-tree", "--name-only", base, "--", CONFIG.as_posix()).strip():
        return None
    try:
        return load_config(ci.git(repo, "show", f"{base}:{CONFIG.as_posix()}"), f"{base}:{CONFIG}")
    except ValueError as exc:
        raise ci.GateError(str(exc)) from exc


def effective_min_score(base_cfg: dict[str, Any] | None, own_cfg: dict[str, Any]) -> int:
    layers = [DEFAULT_MIN_COMBINED_157, own_cfg["policy"]["min_combined_157"]]
    if base_cfg is not None:
        layers.append(base_cfg["policy"]["min_combined_157"])
    return max(layers)


def _pinned_baseline_sha(repo: Path, base: str, pinned: dict[str, Any] | None) -> str | None:
    if pinned is None or not ci._resolves(repo, base):
        return None
    rel = pinned["baseline"]
    if not ci.git(repo, "ls-tree", "--name-only", base, "--", rel).strip():
        return None
    try:
        receipt = promote._object(ci.git(repo, "show", f"{base}:{rel}"))
        return promote._digest(receipt.get("artifact_sha256"), "pinned baseline artifact")
    except (ValueError, ci.GateError):
        return None


def _check_bundle_containment(path: Path, summary_rel: Any) -> None:
    promote._require(not path.parent.is_symlink(), "receipt directory must not be a symlink")
    promote._require(
        isinstance(summary_rel, str) and ".." not in Path(summary_rel).parts,
        "eval_summary must stay inside the receipt directory",
    )
    receipt_dir = path.parent.resolve()
    summary_path = path.parent / summary_rel
    promote._require(
        path.resolve().is_relative_to(receipt_dir) and summary_path.resolve().is_relative_to(receipt_dir),
        "eval_summary must stay inside the receipt directory",
    )
    for suite in promote.EXPECTED:
        promote._require(
            summary_path.with_name(f"{suite}.jsonl").resolve().is_relative_to(receipt_dir),
            f"{suite} rows must stay inside the receipt directory",
        )


def evaluate_receipt(
    name: str,
    path: Path,
    *,
    min_score: int,
    lora_rank: int | None = None,
    lora_targets: tuple[str, ...] | list[str] | None = None,
    disallow_artifact_sha256s: dict[str, str] | None = None,
    allow_fixture: bool = False,
) -> dict[str, Any]:
    """Validate one full-157 receipt bundle and enforce the combined score floor."""
    reasons: list[str] = []
    suites: dict[str, int] = {}
    combined: int | None = None
    artifact_sha: str | None = None
    receipt_sha: str | None = None
    evidence_kind: str | None = None

    if not path.is_file():
        return {
            "name": name, "state": "missing", "decision": "fail", "evidence_kind": None,
            "combined_157": None, "min_combined_157": min_score, "combined_total": COMBINED_TOTAL,
            "suites": {}, "reasons": [f"missing receipt at {path}"],
            "artifact_sha256": None, "receipt_sha256": None,
        }

    try:
        run = promote.load_eval_run(path)
        artifact_sha = run.evidence["artifact_sha256"]
        receipt_sha = run.evidence["receipt_sha256"]
        is_fixture = _is_fixture(run.receipt, run.summary)
        evidence_kind = "fixture" if is_fixture else "measured"
        if is_fixture and not allow_fixture:
            raise ValueError("fixture receipt cannot be reported as a measured 12B score")
        promote._require(
            run.receipt.get("schema") == promote.INPUT_SCHEMA,
            f"expected schema {promote.INPUT_SCHEMA}, got {run.receipt.get('schema')!r}",
        )
        _check_bundle_containment(path, run.receipt.get("eval_summary"))
        _check_no_skipped_or_errored(run)
        promote._require(run.receipt.get("family") == FAMILY, f"expected family {FAMILY}, got {run.receipt.get('family')!r}")
        if disallow_artifact_sha256s and artifact_sha in disallow_artifact_sha256s:
            raise ValueError(f"candidate artifact_sha256 must differ from {disallow_artifact_sha256s[artifact_sha]}")
        if lora_rank is not None:
            got_rank = run.receipt.get("lora_rank")
            promote._require(type(got_rank) is int and got_rank == lora_rank,
                             f"lora_rank must be {lora_rank}, got {got_rank!r}")
        if lora_targets is not None:
            _check_targets(run.receipt.get("lora_targets"), "lora_targets", expected=lora_targets)
        suites = {suite: run.summary[suite]["passed"] for suite in promote.EXPECTED}
        combined = sum(suites.values())
        promote.check_counts(run.summary.get(COMBINED), COMBINED, COMBINED_TOTAL, combined)
    except ValueError as exc:
        reasons.append(str(exc))

    if combined is not None and combined < min_score:
        reasons.append(f"combined_157 regression: {combined}/{COMBINED_TOTAL} < {min_score}/{COMBINED_TOTAL}")

    return {
        "name": name, "state": "evaluated", "decision": "fail" if reasons else "pass",
        "evidence_kind": evidence_kind,
        "combined_157": combined, "min_combined_157": min_score, "combined_total": COMBINED_TOTAL,
        "suites": suites, "reasons": reasons,
        "artifact_sha256": artifact_sha, "receipt_sha256": receipt_sha,
    }


def _variant_touched(touched: frozenset[str], receipt_rel: str) -> bool:
    parent = Path(receipt_rel).parent.as_posix() + "/"
    return any(p == receipt_rel or p.startswith(parent) for p in touched)


def summarize(rows: list[dict[str, Any]], failed: list[str]) -> None:
    overall = "FAIL" if failed else "PASS"
    lines = [
        "# G44 12B q/o r=6/8 OptBench gate (CI)", "",
        f"**Decision: {overall}**", "",
        "| Target | State | Decision | Combined-157 | Floor | Notes |",
        "|---|---|---|---:|---:|---|",
    ]
    for row in rows:
        if row.get("evidence_kind") == "fixture":
            score = "fixture (not measured)"
        elif row["combined_157"] is not None:
            score = f"{row['combined_157']}/{row['combined_total']}"
        else:
            score = "n/a"
        notes = "; ".join(row["reasons"]) if row["reasons"] else "ok"
        lines.append(
            f"| {row['name']} | {row['state']} | {row['decision'].upper()} | "
            f"{score} | {row['min_combined_157']}/{row['combined_total']} | {notes} |"
        )
    if failed:
        lines += ["", "Failed:"] + [f"- {line}" for line in failed]
    target = os.environ.get("GITHUB_STEP_SUMMARY")
    if target:
        with open(target, "a", encoding="utf-8") as handle:
            handle.write("\n".join(lines) + "\n")


def run_check(repo: Path, base: str) -> int:
    try:
        config_path = repo / CONFIG
        promote._require(config_path.is_file(), f"{CONFIG} is missing; cannot run G44 gate")
        own = load_config(config_path.read_text(encoding="utf-8"), str(CONFIG))
    except (OSError, ValueError) as exc:
        raise ci.GateError(str(exc)) from exc

    pinned = base_config(repo, base)
    min_score = effective_min_score(pinned, own)
    touched = ci.changed_paths(repo, base)

    baseline_row = evaluate_receipt("baseline", repo / own["baseline"], min_score=DEFAULT_MIN_COMBINED_157)
    disallowed_shas: dict[str, str] = {}
    if baseline_row["artifact_sha256"]:
        disallowed_shas[baseline_row["artifact_sha256"]] = "the Gen-8.2 baseline"
    if pinned and pinned["baseline"] != own["baseline"]:
        pinned_sha = _pinned_baseline_sha(repo, base, pinned)
        if pinned_sha and pinned_sha not in disallowed_shas:
            disallowed_shas[pinned_sha] = "the pinned Gen-8.2 baseline"
    rows: list[dict[str, Any]] = [baseline_row]
    for variant in REQUIRED_VARIANTS:
        spec = own["candidates"][variant]
        receipt_rel = spec["receipt"]
        receipt_path = repo / receipt_rel
        pinned_rel = pinned["candidates"][variant]["receipt"] if pinned else receipt_rel
        retargeted = pinned_rel != receipt_rel
        if receipt_path.is_file():
            row = evaluate_receipt(
                variant, receipt_path, min_score=min_score,
                lora_rank=spec["lora_rank"], lora_targets=spec["lora_targets"],
                disallow_artifact_sha256s=disallowed_shas,
            )
            if row["artifact_sha256"] and row["artifact_sha256"] not in disallowed_shas:
                disallowed_shas[row["artifact_sha256"]] = variant
            rows.append(row)
        elif _variant_touched(touched, receipt_rel) or retargeted:
            reason = (
                f"retargeted {variant} from {pinned_rel} to missing {receipt_rel}"
                if retargeted
                else f"touched {Path(receipt_rel).parent.as_posix()}/ without {receipt_rel}"
            )
            rows.append({
                "name": variant, "state": "missing", "decision": "fail", "evidence_kind": None,
                "combined_157": None, "min_combined_157": min_score, "combined_total": COMBINED_TOTAL,
                "suites": {}, "reasons": [reason],
                "artifact_sha256": None, "receipt_sha256": None,
            })
        else:
            rows.append({
                "name": variant, "state": "pending", "decision": "pending", "evidence_kind": None,
                "combined_157": None, "min_combined_157": min_score, "combined_total": COMBINED_TOTAL,
                "suites": {}, "reasons": [], "artifact_sha256": None, "receipt_sha256": None,
            })

    failed = [f"{r['name']}: {'; '.join(r['reasons'])}" for r in rows if r["decision"] == "fail"]
    surface_touched = any(p.startswith(SURFACE) for p in touched)
    if surface_touched and not any(r["name"] != "baseline" and r["state"] == "evaluated" for r in rows) and not failed:
        failed.append(f"touched {SURFACE} with no evaluated G44 candidate receipt")

    for row in rows:
        print(json.dumps(row, allow_nan=False))
    summarize(rows, failed)
    for line in failed:
        print(f"g44_optbench_ci_gate: {line}", file=sys.stderr)
    return 1 if failed else 0


def _split_combined(combined: int) -> dict[str, int]:
    """Allocate a combined solve count across the four full-157 suites."""
    promote._require(0 <= combined <= COMBINED_TOTAL, f"combined must be in [0, {COMBINED_TOTAL}]")
    remaining = combined
    counts: dict[str, int] = {}
    for suite in promote.EXPECTED:
        cap = len(promote.EXPECTED[suite])
        take = min(remaining, cap)
        counts[suite] = take
        remaining -= take
    return counts


def _bundle(
    root: Path,
    *,
    combined: int,
    family: str = FAMILY,
    lora_rank: int | None = None,
    lora_targets: list[str] | None = None,
    fixture: bool = True,
) -> Path:
    """Write a full-157 receipt bundle for negative-control fixtures and tests.

    By default ``fixture=True`` stamps explicit synthetic-fixture metadata so
    fixtures are labelled as fixtures and rejected if submitted as measured
    12B scores.
    """
    eval_dir = root / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    counts = _split_combined(combined)
    summary: dict[str, Any] = {"name": "fixture-eval" if fixture else "eval"}
    if fixture:
        summary["fixture"] = True
        summary["evidence_kind"] = "fixture"
    for suite, passing in counts.items():
        id_key = "task_id" if suite in promote.PAIRED else "id"
        suite_rows = []
        for idx, tid in enumerate(sorted(promote.EXPECTED[suite])):
            row: dict[str, Any] = {id_key: tid, "passed": idx < passing}
            if suite in promote.PAIRED:
                row.update(verdict="pass" if row["passed"] else "fail", speedup=1.5)
            suite_rows.append(row)
        (eval_dir / f"{suite}.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in suite_rows), encoding="utf-8"
        )
        summary[suite] = {"total": len(promote.EXPECTED[suite]), "passed": passing}
    summary[COMBINED] = {"total": COMBINED_TOTAL, "passed": combined}
    (eval_dir / "summary.json").write_text(json.dumps(summary) + "\n", encoding="utf-8")

    receipt: dict[str, Any] = {
        "schema": promote.INPUT_SCHEMA,
        "family": family,
        "artifact_sha256": sha256(f"{root}/{family}/{combined}/{lora_rank}".encode()).hexdigest(),
        "eval_summary": "eval/summary.json",
    }
    if fixture:
        receipt["fixture"] = True
        receipt["evidence_kind"] = "fixture"
        receipt["fixture_label"] = "synthetic negative-control fixture (not a measured 12B score)"
    if lora_rank is not None:
        receipt["lora_rank"] = lora_rank
    if lora_targets is not None:
        receipt["lora_targets"] = list(lora_targets)
    path = root / "receipt.json"
    path.write_text(json.dumps(receipt) + "\n", encoding="utf-8")
    return path


def negative_control() -> int:
    """Plant synthetic fixture bundles per rule and verify each passes or fails as required.

    All cases use synthetic fixtures labelled as fixtures, never measured 12B scores.
    """
    failures: list[str] = []
    print("# G44 negative-control (synthetic fixtures only — not measured 12B scores)")
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        checks: list[tuple[str, bool, str, dict[str, Any]]] = []

        def run_case(name: str, receipt_path: Path, *, want_pass: bool, want_reason: str = "",
                     rank: int | None = 6, targets: tuple[str, ...] | None = REQUIRED_TARGETS,
                     disallow: dict[str, str] | None = None, allow_fixture: bool = True) -> None:
            row = evaluate_receipt(name, receipt_path, min_score=DEFAULT_MIN_COMBINED_157,
                                   lora_rank=rank, lora_targets=targets,
                                   disallow_artifact_sha256s=disallow, allow_fixture=allow_fixture)
            checks.append((name, want_pass, want_reason, row))

        h133 = _bundle(root / "h133", combined=133, lora_rank=6, lora_targets=list(REQUIRED_TARGETS), fixture=True)
        run_case("fixture:valid-133", h133, want_pass=True)
        run_case("fixture:valid-134",
                 _bundle(root / "h134", combined=134, lora_rank=8, lora_targets=list(REQUIRED_TARGETS), fixture=True),
                 want_pass=True, rank=8)
        run_case("fixture:score-132",
                 _bundle(root / "s132", combined=132, lora_rank=6, lora_targets=list(REQUIRED_TARGETS), fixture=True),
                 want_pass=False, want_reason="132/157 < 133/157")
        run_case("fixture:missing-receipt", root / "absent" / "receipt.json",
                 want_pass=False, want_reason="missing receipt")

        skipped_row = _bundle(root / "skipped-row", combined=133, lora_rank=6,
                              lora_targets=list(REQUIRED_TARGETS), fixture=True)
        skipped_jsonl = skipped_row.parent / "eval" / "optbench_v4.jsonl"
        s_rows = [json.loads(line) for line in skipped_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
        s_rows[-1]["skipped"] = True
        skipped_jsonl.write_text("".join(json.dumps(r) + "\n" for r in s_rows), encoding="utf-8")
        run_case("fixture:skipped-row", skipped_row, want_pass=False, want_reason="skipped")

        skipped_sum = _bundle(root / "skipped-summary", combined=133, lora_rank=6,
                              lora_targets=list(REQUIRED_TARGETS), fixture=True)
        skipped_sum_file = skipped_sum.parent / "eval" / "summary.json"
        ss = json.loads(skipped_sum_file.read_text(encoding="utf-8"))
        ss[COMBINED]["skipped"] = 1
        skipped_sum_file.write_text(json.dumps(ss) + "\n", encoding="utf-8")
        run_case("fixture:skipped-summary", skipped_sum, want_pass=False, want_reason="skipped")

        errored_row = _bundle(root / "errored-row", combined=133, lora_rank=6,
                              lora_targets=list(REQUIRED_TARGETS), fixture=True)
        errored_jsonl = errored_row.parent / "eval" / "optbench_v5h.jsonl"
        e_rows = [json.loads(line) for line in errored_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
        e_rows[-1]["error"] = "verifier worker timeout"
        errored_jsonl.write_text("".join(json.dumps(r) + "\n" for r in e_rows), encoding="utf-8")
        run_case("fixture:errored-row", errored_row, want_pass=False, want_reason="errored")

        errored_sum = _bundle(root / "errored-summary", combined=133, lora_rank=6,
                              lora_targets=list(REQUIRED_TARGETS), fixture=True)
        errored_sum_file = errored_sum.parent / "eval" / "summary.json"
        es = json.loads(errored_sum_file.read_text(encoding="utf-8"))
        es["optbench_v4"]["errored"] = 1
        errored_sum_file.write_text(json.dumps(es) + "\n", encoding="utf-8")
        run_case("fixture:errored-summary", errored_sum, want_pass=False, want_reason="errored")

        run_case("fixture:rejected-as-measured", h133, want_pass=False,
                 want_reason="fixture receipt cannot be reported as a measured 12B score", allow_fixture=False)

        tampered = _bundle(root / "tampered", combined=132, lora_rank=6,
                           lora_targets=list(REQUIRED_TARGETS), fixture=True)
        summary_file = tampered.parent / "eval" / "summary.json"
        summary = json.loads(summary_file.read_text(encoding="utf-8"))
        summary[COMBINED]["passed"] = 133
        summary_file.write_text(json.dumps(summary) + "\n", encoding="utf-8")
        run_case("fixture:tampered-summary", tampered, want_pass=False, want_reason="combined_157")

        wrong_schema = _bundle(root / "schema", combined=140, lora_rank=6,
                               lora_targets=list(REQUIRED_TARGETS), fixture=True)
        schema_doc = json.loads(wrong_schema.read_text(encoding="utf-8"))
        schema_doc["schema"] = "other/1"
        wrong_schema.write_text(json.dumps(schema_doc) + "\n", encoding="utf-8")
        run_case("fixture:wrong-schema", wrong_schema, want_pass=False, want_reason=promote.INPUT_SCHEMA)

        symlinked = _bundle(root / "symlink", combined=133, lora_rank=6,
                            lora_targets=list(REQUIRED_TARGETS), fixture=True)
        sym_summary = symlinked.parent / "eval" / "summary.json"
        sym_summary.unlink()
        sym_summary.symlink_to(h133.parent / "eval" / "summary.json")
        run_case("fixture:symlink-escape", symlinked, want_pass=False, want_reason="inside the receipt directory")

        h133_sha = json.loads(h133.read_text(encoding="utf-8"))["artifact_sha256"]
        run_case("fixture:duplicate-artifact-sha", h133, want_pass=False, want_reason="artifact_sha256 must differ",
                 disallow={h133_sha: "12b-qo-r6"})

        run_case("fixture:wrong-family", _bundle(root / "fam", combined=140, family="30B-Dense",
                                                 lora_rank=6, lora_targets=list(REQUIRED_TARGETS), fixture=True),
                 want_pass=False, want_reason="12B-Dense")
        run_case("fixture:wrong-rank", _bundle(root / "rank", combined=140, lora_rank=16,
                                               lora_targets=list(REQUIRED_TARGETS), fixture=True),
                 want_pass=False, want_reason="lora_rank")
        run_case("fixture:wrong-targets", _bundle(root / "targets", combined=140, lora_rank=6,
                                                  lora_targets=["q_proj", "k_proj", "v_proj", "o_proj"], fixture=True),
                 want_pass=False, want_reason="lora_targets")

        incomplete = _bundle(root / "incomplete", combined=133, lora_rank=6,
                             lora_targets=list(REQUIRED_TARGETS), fixture=True)
        (incomplete.parent / "eval" / "optbench_v4.jsonl").write_text("", encoding="utf-8")
        run_case("fixture:missing-suite-rows", incomplete, want_pass=False, want_reason="incomplete task coverage")

        run_case("fixture:baseline-132", _bundle(root / "base132", combined=132, fixture=True),
                 want_pass=False, want_reason="132/157 < 133/157", rank=None, targets=None)

        for name, want_pass, want_reason, row in checks:
            passed = row["decision"] == "pass"
            joined = "; ".join(row["reasons"])
            ok = (passed == want_pass) and (not want_reason or want_reason in joined)
            if ok:
                print(f"ok {name}: decision={row['decision']} (synthetic fixture, not a measured 12B score)")
            else:
                failures.append(f"{name}: decision={row['decision']} reasons={row['reasons']}")
                print(f"FAIL {name}: decision={row['decision']} reasons={row['reasons']}")

    if failures:
        print(f"g44_optbench_ci_gate: negative-control found {len(failures)} broken case(s)", file=sys.stderr)
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("check", help="verify 12B q/o r=6/8 receipts meet the 133/157 OptBench floor")
    check.add_argument("--base", default="", help="base commit or ref to diff against (empty: verify tree only)")
    check.add_argument("--repo", type=Path, default=Path.cwd(), help="repository checkout (default: cwd)")
    commands.add_parser("negative-control", help="plant broken bundles per rule; every one must fail")
    args = parser.parse_args(argv)
    try:
        if args.command == "negative-control":
            return negative_control()
        return run_check(args.repo, args.base)
    except ci.GateError as exc:
        print(f"g44_optbench_ci_gate: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
