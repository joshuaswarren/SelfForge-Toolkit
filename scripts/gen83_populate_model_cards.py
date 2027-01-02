#!/usr/bin/env python3
"""Populate the three Gen-8.3 fact-only HF model cards from verified gate receipts (G54).

Bridges the Gen-8.3 promotion gate (``scripts/gen83_ci_gate.py`` /
``scripts/gen83_compare_and_promote.py``) to the fixed fact-only model-card
template (``selfforge/model_card.py``) and the Gen-8.3 scaffold
(``docs/model_cards/gen8.3/model_card.md``).

Rules enforced in code:
- All three Gen-8.3 families (``35B-A3B``, ``30B-Dense``, ``12B-Dense``) must
  pass the strict CI promotion gate (OptBench-v4 and OptBench-v5h strict wins
  over Gen-8.2, General-5 = 5/5, Coding canary >= 48/50, zero prefix leaks /
  contamination hits) before any card is written.
- When any family is unevaluated or held, ``populate`` exits 1 and writes zero
  card files; it never fabricates scores or falls back to Gen-8.2 or example
  numbers.
- Every populated card is rendered exclusively through ``selfforge.model_card``
  (zero manual edits, zero subjective claims) and cross-checked byte-for-byte
  against both ``selfforge.model_card.verify`` and the corresponding block in
  ``docs/model_cards/gen8.3/model_card.md``.

Usage:
    python3 scripts/gen83_populate_model_cards.py status
    python3 scripts/gen83_populate_model_cards.py populate --out-dir data/run/gen83-cards
    python3 scripts/gen83_populate_model_cards.py verify-receipt data/receipts/gen83_model_cards_population_receipt.json
    python3 scripts/gen83_populate_model_cards.py negative-control
"""
from __future__ import annotations

import argparse
from contextlib import redirect_stdout
from hashlib import sha256
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import gen83_ci_gate as ci_gate  # noqa: E402
import gen83_compare_and_promote as promote  # noqa: E402
import release_tag as rt  # noqa: E402
from selfforge import model_card  # noqa: E402

SCHEMA = "selfforge-gen83-model-cards-population/1"
# Goal order, flagship first; matches docs/model_cards/gen8.3/model_card.md.
FAMILIES = ("35B-A3B", "30B-Dense", "12B-Dense")
RELEASE_MODEL = {
    "35B-A3B": "35B",
    "30B-Dense": "30B-Dense",
    "12B-Dense": "12B-Dense",
}
DEFAULT_SCAFFOLD = Path("docs") / "model_cards" / "gen8.3" / "model_card.md"
DEFAULT_STANDING_DIR = Path("data") / "model-cards"

PROVENANCE_FILES = {
    "35B-A3B": {
        "run_config": Path("configs") / "gen83-35b-a3b-run.json",
        "forge_receipt": Path("data") / "receipts" / "gen83_35b_a3b_forge_receipt.json",
        "quant_smoke": Path("data") / "receipts" / "gen83_35b_a3b_quant_smoke.json",
    },
    "30B-Dense": {
        "run_config": Path("configs") / "gen83-30b-dense-run.json",
        "forge_receipt": Path("data") / "receipts" / "gen83_30b_dense_forge_receipt.json",
        "quant_smoke": None,
    },
    "12B-Dense": {
        "run_config": Path("configs") / "gen83-12b-dense-run.json",
        "forge_receipt": Path("data") / "receipts" / "gen83_12b_dense_forge_receipt.json",
        "quant_smoke": Path("data") / "receipts" / "gen83_12b_dense_quant_smoke.json",
    },
}


class PopulatorError(ValueError):
    """Configuration or I/O error (exit 2, distinct from a gate hold exit 1)."""


def _sha256_text(text: str) -> str:
    return sha256(text.encode("utf-8")).hexdigest()


def _sha256_file(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def _read_json_optional(path: Path | None) -> tuple[dict[str, Any] | None, str | None]:
    if path is None or not path.is_file():
        return None, None
    raw = path.read_bytes()
    return promote._object(raw.decode("utf-8")), sha256(raw).hexdigest()


def render_scaffold_block(
    scaffold_text: str,
    family: str,
    *,
    candidate_score: int,
    canary_passed: int,
    prefix_leaks: int,
) -> str:
    """Extract and fill one family block from docs/model_cards/gen8.3/model_card.md."""
    lines = scaffold_text.splitlines()
    heading = f"# SelfForge-{family}"
    try:
        start = lines.index(heading)
    except ValueError as exc:
        raise PopulatorError(f"scaffold is missing heading {heading!r}") from exc
    after = [i for i in range(start + 1, len(lines)) if lines[i].startswith("# ")]
    block = "\n".join(lines[start : after[0] if after else len(lines)]).rstrip("\n")
    return (
        block.replace("{{candidate_score}}", str(candidate_score))
        .replace("{{canary_passed}}", str(canary_passed))
        .replace("{{prefix_leaks}}", str(prefix_leaks))
    )


def _provenance_for_family(repo: Path, family: str) -> dict[str, Any]:
    """Read committed Gen-8.3 config, Forge training receipt, and quant smoke."""
    spec = PROVENANCE_FILES[family]
    cfg_path = repo / spec["run_config"]
    forge_path = repo / spec["forge_receipt"]
    quant_rel = spec["quant_smoke"]
    quant_path = (repo / quant_rel) if quant_rel is not None else None

    cfg, cfg_sha = _read_json_optional(cfg_path)
    forge, forge_sha = _read_json_optional(forge_path)
    quant, quant_sha = _read_json_optional(quant_path)

    release_model = RELEASE_MODEL[family]
    architecture = "Mixture of experts" if release_model == "35B" else "Dense"
    parameters = release_model.split("-")[0]

    base_model = None
    corpus = None
    if cfg is not None:
        bm = cfg.get("base_model", {})
        ds = cfg.get("dataset", {})
        base_model = {
            "repo": bm.get("repo"),
            "revision": bm.get("revision"),
            "license": bm.get("license"),
            "architectures": (forge or {}).get("base_model", {}).get("architectures") or bm.get("architectures"),
            "model_type": (forge or {}).get("base_model", {}).get("model_type") or bm.get("model_type"),
        }
        corpus = {
            "path": ds.get("path"),
            "sha256": ds.get("sha256"),
            "rows": ds.get("rows"),
            "train_rows": ds.get("train_rows"),
            "val_rows": ds.get("val_rows"),
            "supersedes_sha256": ds.get("supersedes_sha256"),
            "sources": ds.get("sources"),
        }

    forge_run = None
    if forge is not None:
        tr = forge.get("training", {})
        ds_f = forge.get("dataset", {})
        ckpt = forge.get("checkpoint", {})
        forge_run = {
            "receipt_path": spec["forge_receipt"].as_posix(),
            "receipt_sha256": forge_sha,
            "forge_job_id": forge.get("forge_job_id"),
            "adapter_sha256": ckpt.get("adapter_model_safetensors_sha256"),
            "trained_corpus_sha256": ds_f.get("sha256"),
            "corpus_matches_run_config": (
                corpus is not None and ds_f.get("sha256") == corpus.get("sha256")
            ),
            "final_train_loss": tr.get("final_train_loss"),
            "eval_loss": tr.get("eval_loss"),
            "optimizer_steps": tr.get("optimizer_steps"),
        }

    quant_info = None
    if quant is not None and quant_rel is not None:
        quants = quant.get("quants", {})
        quant_info = {
            "receipt_path": quant_rel.as_posix(),
            "receipt_sha256": quant_sha,
            "adapter_sha256": quant.get("adapter_sha256"),
            "mlx_exit_code": (quants.get("mlx") or {}).get("build_exit_code"),
            "gguf_exit_code": (quants.get("gguf") or {}).get("build_exit_code"),
        }

    return {
        "family": family,
        "release_model": release_model,
        "parameters": parameters,
        "architecture": architecture,
        "run_config_path": spec["run_config"].as_posix() if cfg is not None else None,
        "run_config_sha256": cfg_sha,
        "base_model": base_model,
        "training_corpus": corpus,
        "forge_run": forge_run,
        "quant_smoke": quant_info,
    }


def _standing_card_status(repo: Path, family: str, candidate_receipt_sha: str | None) -> dict[str, Any]:
    """Inspect the committed standing card in data/model-cards/<release_model>."""
    release_model = RELEASE_MODEL[family]
    facts_path = repo / DEFAULT_STANDING_DIR / f"{release_model}.facts.json"
    card_path = repo / DEFAULT_STANDING_DIR / release_model / "README.md"
    if not facts_path.is_file() or not card_path.is_file():
        return {
            "facts_path": facts_path.relative_to(repo).as_posix(),
            "card_path": card_path.relative_to(repo).as_posix(),
            "present": False,
            "template_verified": False,
            "verified_gen83_eval": False,
            "facts_source": None,
        }
    raw_facts = promote._object(facts_path.read_text(encoding="utf-8"))
    facts = model_card.facts_from_file(facts_path, release_model)
    card_text = card_path.read_text(encoding="utf-8")
    problems = model_card.verify(card_text, release_model, facts)
    source = str(raw_facts.get("facts_source", ""))
    # A standing card only carries verified Gen-8.3 eval scores when a passing
    # candidate receipt exists and its SHA-256 is cited in facts_source.
    verified_gen83 = bool(candidate_receipt_sha and candidate_receipt_sha in source)
    return {
        "facts_path": facts_path.relative_to(repo).as_posix(),
        "card_path": card_path.relative_to(repo).as_posix(),
        "present": True,
        "template_verified": not problems,
        "card_sha256": _sha256_text(card_text),
        "verified_gen83_eval": verified_gen83,
        "facts_source": source,
    }


def _combined_157_score(row: dict[str, Any], candidate_path: Path) -> int:
    """Derive exact Combined-157 pass count from verified gate row + summary."""
    general_p = row["floors"][promote.GENERAL]["passed"]
    canary_p = row["floors"][promote.CANARY]["passed"]
    v4_p = row["optbench"][promote.V4]["candidate_passed"]
    v5h_p = row["optbench"][promote.V5H]["candidate_passed"]
    total = general_p + canary_p + v4_p + v5h_p

    # Cross-check against eval/summary.json combined_157 when present.
    receipt_obj = promote._object(candidate_path.read_text(encoding="utf-8"))
    summary_path = promote.relative_path(
        candidate_path.parent, receipt_obj.get("eval_summary"), "eval summary"
    )
    summary_obj = promote._object(summary_path.read_text(encoding="utf-8"))
    if "combined_157" in summary_obj:
        c157 = summary_obj["combined_157"]
        if not isinstance(c157, dict) or c157.get("passed") != total:
            raise PopulatorError(
                f"{row['family']}: summary.json combined_157.passed ({c157}) "
                f"does not equal suite sum {total}"
            )
    return total


def _build_facts_payload(
    family: str,
    row: dict[str, Any],
    candidate_path: Path,
    provenance: dict[str, Any],
) -> dict[str, Any]:
    """Build a selfforge-model-card-facts/1 payload from a promoted gate row."""
    release_model = RELEASE_MODEL[family]
    score = _combined_157_score(row, candidate_path)
    canary = row["floors"][promote.CANARY]["passed"]
    leaks = row["prefix_leaks"]
    if leaks != 0:
        raise PopulatorError(f"{family}: cannot populate card with prefix_leaks={leaks!r}")

    v4 = row["optbench"][promote.V4]
    v5h = row["optbench"][promote.V5H]
    general = row["floors"][promote.GENERAL]
    cand_receipt = promote._object(candidate_path.read_text(encoding="utf-8"))
    corpus_sha = cand_receipt.get("corpus_sha256", "")
    bm = provenance.get("base_model") or {}
    base_ref = f"{bm['repo']}@{bm['revision']}" if bm.get("repo") and bm.get("revision") else "pinned-base"

    source = (
        f"Gen-8.3 promotion gate pass ({family}): "
        f"receipt_sha256={row['receipt_sha256']} "
        f"artifact_sha256={row['artifact_sha256']} "
        f"corpus_sha256={corpus_sha} "
        f"base={base_ref} "
        f"general_5={general['passed']}/{general['total']} "
        f"coding_canary_50={canary}/{model_card.CANARY_N} "
        f"optbench_v4={v4['candidate_passed']}/{v4['n_paired']}({v4['delta_passes']:+d}) "
        f"optbench_v5h={v5h['candidate_passed']}/{v5h['n_paired']}({v5h['delta_passes']:+d})"
    )
    return {
        "schema": model_card.FACTS_SCHEMA,
        "model": release_model,
        "candidate_score": score,
        "coding_canary": canary,
        "prefix_leaks": leaks,
        "facts_source": source,
    }


def evaluate_repo(repo: Path, config_rel: Path = ci_gate.CONFIG) -> dict[str, Any]:
    """Audit promotion-gate state, committed Gen-8.3 provenance, and standing cards."""
    config_path = repo / config_rel
    if not config_path.is_file():
        raise PopulatorError(f"{config_rel} is missing under {repo}")
    try:
        own = ci_gate.load_config(config_path.read_text(encoding="utf-8"), str(config_rel))
    except (OSError, ValueError) as exc:
        raise PopulatorError(str(exc)) from exc

    policy = ci_gate.effective_policy(None, own["policy"])
    repo_prefixes = {f"{repo.as_posix().rstrip('/')}/", f"{repo.resolve().as_posix().rstrip('/')}/"}

    def _scrub(text: str) -> str:
        for prefix in repo_prefixes:
            text = text.replace(prefix, "")
        return text

    rows_by_family: dict[str, dict[str, Any]] = {}
    ordered_rows: list[dict[str, Any]] = []
    for family in FAMILIES:
        cand_path = repo / own["candidates"][family]
        base_path = repo / own["baselines"][family]
        row = ci_gate.evaluate_family(family, cand_path, base_path, policy)
        row["reasons"] = [_scrub(reason) for reason in row["reasons"]]
        rows_by_family[family] = row
        ordered_rows.append(row)

    # Populating model cards is a publishing action: all three sizes must pass.
    decision, blocked = ci_gate.batch_decision(ordered_rows, surface_changed=True)
    blocked = [_scrub(line) for line in blocked]
    families: dict[str, Any] = {}
    for family in FAMILIES:
        row = rows_by_family[family]
        prov = _provenance_for_family(repo, family)
        cand_sha = row["receipt_sha256"] if row["decision"] == "promote" else None
        families[family] = {
            **prov,
            "pinned_candidate_receipt": own["candidates"][family],
            "pinned_baseline_receipt": own["baselines"][family],
            "promotion_gate": row,
            "standing_card": _standing_card_status(repo, family, cand_sha),
        }

    return {
        "schema": SCHEMA,
        "goal": "G54",
        "config": config_rel.as_posix(),
        "config_sha256": _sha256_file(config_path),
        "policy": policy,
        "decision": decision,
        "populated": False,
        "blocked": blocked,
        "families": families,
        "populated_cards": {},
        "next_step": (
            "Once all three Gen-8.3 candidate bundles (data/receipts/gen83/<family>/receipt.json) "
            "and Gen-8.2 baseline bundles (data/receipts/gen82/<family>/receipt.json) pass "
            "scripts/gen83_ci_gate.py, run: "
            "python3 scripts/gen83_populate_model_cards.py populate --out-dir <dir>"
        ),
    }


def populate_cards(
    repo: Path,
    out_dir: Path,
    *,
    scaffold_path: Path,
    config_rel: Path = ci_gate.CONFIG,
) -> tuple[dict[str, Any], int]:
    """Populate all three model cards into a new ``out_dir`` iff the gate promotes."""
    if out_dir.exists():
        raise PopulatorError(f"output directory already exists: {out_dir}")
    if not scaffold_path.is_file():
        raise PopulatorError(f"scaffold file not found: {scaffold_path}")

    report = evaluate_repo(repo, config_rel)
    if report["decision"] != "promote":
        return report, 1

    scaffold_text = scaffold_path.read_text(encoding="utf-8")
    if model_card.banned_text(scaffold_text) is not None:
        raise PopulatorError("scaffold contains banned model-card text")

    own = ci_gate.load_config((repo / config_rel).read_text(encoding="utf-8"), str(config_rel))
    staged: list[tuple[Path, str]] = []
    populated_cards: dict[str, Any] = {}

    for family in FAMILIES:
        release_model = RELEASE_MODEL[family]
        entry = report["families"][family]
        row = entry["promotion_gate"]
        cand_path = repo / own["candidates"][family]
        payload = _build_facts_payload(family, row, cand_path, entry)
        facts = model_card.facts_of(payload)
        release_card = model_card.render(facts)
        problems = model_card.verify(release_card, release_model, facts)
        if problems:
            raise PopulatorError(f"{family}: rendered card failed verification: {problems}")

        scaffold_card = render_scaffold_block(
            scaffold_text,
            family,
            candidate_score=payload["candidate_score"],
            canary_passed=payload["coding_canary"],
            prefix_leaks=payload["prefix_leaks"],
        )
        expected_family_card = release_card.replace(
            f"# SelfForge-{release_model}\n", f"# SelfForge-{family}\n", 1
        )
        if scaffold_card != expected_family_card:
            raise PopulatorError(
                f"{family}: scaffold rendering drifted from selfforge.model_card:TEMPLATE"
            )
        if model_card.banned_text(scaffold_card) is not None:
            raise PopulatorError(f"{family}: populated scaffold card contains banned text")

        facts_rel = Path(f"{release_model}.facts.json")
        readme_rel = Path(release_model) / "README.md"
        family_rel = Path("gen8.3") / f"{family}.md"

        facts_text = json.dumps(payload, indent=2, allow_nan=False) + "\n"
        staged.extend([
            (out_dir / facts_rel, facts_text),
            (out_dir / readme_rel, release_card),
            (out_dir / family_rel, scaffold_card),
        ])
        populated_cards[family] = {
            "release_model": release_model,
            "facts_file": facts_rel.as_posix(),
            "release_card": readme_rel.as_posix(),
            "family_card": family_rel.as_posix(),
            "release_card_sha256": _sha256_text(release_card),
            "family_card_sha256": _sha256_text(scaffold_card),
            "candidate_score": payload["candidate_score"],
            "coding_canary": payload["coding_canary"],
            "prefix_leaks": payload["prefix_leaks"],
        }

    # Write only after every family rendered and passed every verification check.
    for dest, text in staged:
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(text, encoding="utf-8")

    # Cross-check the written standing layout with release_tag.py's own verifier.
    with redirect_stdout(io.StringIO()):
        cards_rc = rt.main(["cards", "--facts-dir", str(out_dir)])
    if cards_rc != 0:
        raise PopulatorError("release_tag.py cards failed to verify written output")

    report["populated"] = True
    report["populated_cards"] = populated_cards
    return report, 0


def verify_receipt(receipt_path: Path, repo: Path) -> int:
    """Recompute the checkout's status receipt and require an exact match."""
    if not receipt_path.is_file():
        print(f"gen83_populate_model_cards: receipt not found: {receipt_path}", file=sys.stderr)
        return 2
    try:
        committed = promote._object(receipt_path.read_text(encoding="utf-8"))
        recomputed = evaluate_repo(repo)
    except (OSError, ValueError) as exc:
        print(f"gen83_populate_model_cards: {exc}", file=sys.stderr)
        return 2
    if committed != recomputed:
        print(
            "gen83_populate_model_cards: committed receipt does not match current checkout",
            file=sys.stderr,
        )
        return 1
    return 0


def negative_control(scaffold_path: Path) -> int:
    """Prove honest promotion populates clean cards and broken bundles write nothing."""
    cases = [
        ("honest-promote", dict(v4=26, v5h=26, canary=48, general=5, leaks=0), None, 0),
        ("missing-candidate", dict(v4=26, v5h=26, canary=48, general=5, leaks=0), "12B-Dense", 1),
        ("canary-47", dict(v4=26, v5h=26, canary=47, general=5, leaks=0), None, 1),
        ("optbench-tie", dict(v4=20, v5h=26, canary=48, general=5, leaks=0), None, 1),
        ("prefix-leak", dict(v4=26, v5h=26, canary=48, general=5, leaks=1), None, 1),
    ]
    failures: list[str] = []
    with TemporaryDirectory(prefix="gen83-card-control-") as tmp:
        root = Path(tmp)
        for name, params, drop_cand, want_rc in cases:
            case_repo = root / name / "repo"
            candidates: dict[str, str] = {}
            baselines: dict[str, str] = {}
            for family in FAMILIES:
                slug = family.lower()
                candidates[family] = f"data/receipts/gen83/{slug}/receipt.json"
                baselines[family] = f"data/receipts/gen82/{slug}/receipt.json"
                if family != drop_cand:
                    ci_gate._bundle(case_repo / f"data/receipts/gen83/{slug}", family, "8.3", **params)
                ci_gate._bundle(case_repo / f"data/receipts/gen82/{slug}", family, "8.2", v4=20, v5h=20)
            cfg = {
                "schema": ci_gate.SCHEMA,
                "candidates": candidates,
                "baselines": baselines,
                "policy": dict(ci_gate.DEFAULT_POLICY),
            }
            cfg_path = case_repo / ci_gate.CONFIG
            cfg_path.parent.mkdir(parents=True, exist_ok=True)
            cfg_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

            out_dir = root / name / "cards"
            report, rc = populate_cards(case_repo, out_dir, scaffold_path=scaffold_path)
            if want_rc == 0:
                ok = (
                    rc == 0
                    and report["populated"] is True
                    and all((out_dir / "gen8.3" / f"{f}.md").is_file() for f in FAMILIES)
                    and all((out_dir / RELEASE_MODEL[f] / "README.md").is_file() for f in FAMILIES)
                )
            else:
                ok = rc == 1 and report["populated"] is False and not out_dir.exists()
            if ok:
                print(f"ok {name}: decision={report['decision']} populated={report['populated']}")
            else:
                failures.append(f"{name}: rc={rc} decision={report['decision']} populated={report['populated']}")
                print(f"FAIL {failures[-1]}")
    return 1 if failures else 0


def _write_receipt(path: Path | None, report: dict[str, Any]) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_status = sub.add_parser("status", help="audit checkout provenance and promotion-gate readiness")
    p_status.add_argument("--repo", type=Path, default=Path.cwd())
    p_status.add_argument("--receipt-out", type=Path, default=None)

    p_pop = sub.add_parser("populate", help="populate all three Gen-8.3 cards iff the gate promotes")
    p_pop.add_argument("--repo", type=Path, default=Path.cwd())
    p_pop.add_argument("--scaffold", type=Path, default=ROOT / DEFAULT_SCAFFOLD)
    p_pop.add_argument("--out-dir", type=Path, required=True)
    p_pop.add_argument("--receipt-out", type=Path, default=None)

    p_verify = sub.add_parser("verify-receipt", help="verify a committed status receipt against checkout")
    p_verify.add_argument("receipt", type=Path)
    p_verify.add_argument("--repo", type=Path, default=Path.cwd())

    p_nc = sub.add_parser("negative-control", help="run built-in honest and broken-bundle controls")
    p_nc.add_argument("--scaffold", type=Path, default=ROOT / DEFAULT_SCAFFOLD)

    args = parser.parse_args(argv)
    try:
        if args.command == "status":
            report = evaluate_repo(args.repo)
            _write_receipt(args.receipt_out, report)
            print(json.dumps(report, indent=2, allow_nan=False))
            return 0
        if args.command == "populate":
            report, rc = populate_cards(args.repo, args.out_dir, scaffold_path=args.scaffold)
            _write_receipt(args.receipt_out, report)
            print(json.dumps(report, indent=2, allow_nan=False))
            return rc
        if args.command == "verify-receipt":
            return verify_receipt(args.receipt, args.repo)
        return negative_control(args.scaffold)
    except PopulatorError as exc:
        print(f"gen83_populate_model_cards: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
