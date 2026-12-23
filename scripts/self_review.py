#!/usr/bin/env python3
"""Self-review before a claim, and a ledger that decides what is closed (WB #295).

``log`` records every failed attempt as one line:

    cause -> next variant -> open|close

``close`` needs numbers that show the target is out of reach: measured samples
whose noise-adjusted best case still misses it, or a physical limit that does.
Lack of time and "looks impossible" cannot be expressed that way, so they
cannot close an idea; it stays open with its next variant.

``propose`` searches earlier failures before a variant is tried. Every matching
dead end must be answered: the same idea needs an evidence file that the
closure did not already cite, and a similar one needs a one-line difference.
Three open failures of the same idea park it as ``retry-exhausted``, which also
needs new evidence.

``claim`` runs the pre-claim checklist: each check records an attempt to break
the claim, with an evidence file, and the claim's idea goes through ``propose``.

State lives in a campaign directory (see campaign_state.py). Open failures go
to failures.jsonl; closed ones go to the deadends.jsonl that campaign_state
already owns, with the proof attached. Proofs are recomputed on every read, so
an edited row fails the command instead of closing an idea.

    python3 scripts/self_review.py log --campaign gen9-fp8-a1b2 \\
        --hypothesis "split KV loads" \\
        --entry "extra barrier per load -> fuse the loads -> open"
    python3 scripts/self_review.py log --campaign gen9-fp8-a1b2 \\
        --hypothesis "transpose KV before quant" \\
        --entry "transpose costs more than it saves -> quantize in place -> close" \\
        --samples 396 394 397 395 --target 412 --better higher --unit tok/s \\
        --condition "prefill, batch 1, 8k context" --evidence bench/kv.json
    python3 scripts/self_review.py propose --hypothesis "KV transpose, then quantize"
    python3 scripts/self_review.py claim --file claim.json
    python3 scripts/self_review.py negative-control

Stdlib only. Exit codes: 0 clear, 1 blocked or rejected, 2 usage.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import secrets
import sys
import tempfile
from pathlib import Path
from typing import Any, Mapping, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent))
import campaign_state as cs  # noqa: E402
import winners_curse as wc  # noqa: E402

MAX_LINE = 240
MIN_SAMPLES = 4
MAX_RETRIES = 3
SIMILAR = 0.5

CHECKS = {
    "counterexample": "What would be visible if the claim were wrong, and was it looked for?",
    "recompute": "Does a second method reproduce the key number?",
    "sensitivity": "Does the conclusion hold when the threshold, period or filter changes?",
    "same_baseline": "Do both sides share the baseline, metric definition and interventions?",
    "noise_floor": "Does the threshold come from measured noise, with a full sample near it?",
    "effect_size": "Was the size of the change measured, not only a clean exit?",
    "reaches_runtime": "Does the change reach the path that actually runs?",
    "mock_gap": "Is everything that mocks or local runs do not cover written down?",
    "edge_inputs": "Do empty, odd and very large inputs still work?",
    "distribution": "For classifier output: was the full distribution read and sampled?",
    "hard_limits": "Are all memory, time, size and required-file limits met?",
    "sources": "Do quoted numbers have a checked source and baseline?",
    "current_baseline": "Were the baseline and requirements re-read just before the claim?",
}
ALWAYS = {"counterexample", "recompute"}

_STOP = {"a", "an", "and", "by", "for", "in", "is", "of", "on", "the", "then", "to", "with"}


class ReviewError(ValueError):
    """An entry, closure, proposal or claim that does not hold up."""


# ---- fields ---------------------------------------------------------------------


def _words(text: str) -> list[str]:
    return re.findall(r"[^\W_]+", text.casefold())


def _stems(text: str) -> set[str]:
    """Words cut to five characters, so quantize, quantized and quant agree."""
    words = _words(text)
    return {word[:5] for word in words if word not in _STOP} or set(words)


def _one_line(name: str, text: Any) -> str:
    if not isinstance(text, str) or not _words(text):
        raise ReviewError(f"{name} is empty")
    text = text.strip()
    if len(text.splitlines()) > 1 or len(text) > MAX_LINE:
        raise ReviewError(f"{name} must be one line of at most {MAX_LINE} characters")
    return text


def _number(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ReviewError(f"{name} must be a finite number, got {value!r}")
    return value


def _evidence_digest(path: Any) -> str:
    """sha256 of the evidence file; tells a new file from one already cited."""
    if not isinstance(path, (str, Path)) or not Path(path).is_file():
        raise ReviewError(f"evidence file {path!r} does not exist")
    data = Path(path).read_bytes()
    if not data.strip():
        raise ReviewError(f"evidence file {path!r} is empty")
    return hashlib.sha256(data).hexdigest()


def parse_entry(entry: str) -> tuple[str, str, bool]:
    """(cause, next variant, closed) from ``cause -> next variant -> open|close``."""
    parts = re.split(r"\s+->\s+", _one_line("entry", entry))
    if len(parts) != 3 or parts[2] not in ("open", "close"):
        raise ReviewError("entry must read 'cause -> next variant -> open|close'")
    return (_one_line("cause", parts[0]), _one_line("next variant", parts[1]),
            parts[2] == "close")


# ---- closure proof ---------------------------------------------------------------


def check_closure(closure: Mapping[str, Any]) -> None:
    """Raise unless the numbers put the target out of reach.

    Measured: the sample mean moved by two sample standard deviations towards
    the target still misses it. Physical: the limit itself misses it."""
    if not isinstance(closure, Mapping):
        raise ReviewError(f"closure must be an object, got {closure!r}")
    for name in ("condition", "next_variant"):
        _one_line(name, closure.get(name))
    unit = closure.get("unit")
    if not isinstance(unit, str) or not unit.strip():
        raise ReviewError("unit is empty")
    target = _number("target", closure.get("target"))
    better = closure.get("better")
    if better not in ("higher", "lower"):
        raise ReviewError("better must be 'higher' or 'lower'")
    if ("samples" in closure) == ("limit" in closure):
        raise ReviewError("a closure needs either measured samples or a physical limit")
    if "limit" in closure:
        best = _number("limit", closure["limit"])
    else:
        samples = closure["samples"]
        if not isinstance(samples, list) or len(samples) < MIN_SAMPLES:
            raise ReviewError(f"a measured closure needs at least {MIN_SAMPLES} samples")
        samples = [_number("sample", value) for value in samples]
        noise = wc.aa_noise_floor(wc.sigma_null(samples))
        best = sum(samples) / len(samples) + (noise if better == "higher" else -noise)
    if not (best < target if better == "higher" else best > target):
        raise ReviewError(f"best case {best:g} {unit} still reaches the target "
                          f"{target:g}: leave it open")


# ---- ledger -----------------------------------------------------------------------


def failures_path(root: Path) -> Path:
    return root / "failures.jsonl"


def load_ledger(root: Path) -> list[dict[str, Any]]:
    """Open failures and dead ends, with every recorded proof recomputed.

    A directory without a campaign raises: a search over nothing is not a clear."""
    if not cs.load_registry(root):
        raise ReviewError(f"no campaign under {root}")
    rows = cs._jsonl_rows(failures_path(root)) + cs._jsonl_rows(cs.deadends_path(root))
    for row in rows:
        if "closure" in row:
            check_closure(row["closure"])
    return rows


def propose(root: Path, hypothesis: str, new_evidence: str | Path | None = None,
            distinct: Mapping[str, str] | None = None) -> dict[str, Any]:
    """Search the ledger for `hypothesis`; blocked while a match is unanswered.

    `distinct` maps a row id to the one-line difference from that idea. It
    cannot answer the same idea when that is proven closed or retry-exhausted."""
    words, stems = _words(_one_line("hypothesis", hypothesis)), _stems(hypothesis)
    digest = _evidence_digest(new_evidence) if new_evidence else None
    distinct = {rid: _one_line(f"difference from {rid}", why)
                for rid, why in (distinct or {}).items()}
    rows = load_ledger(root)
    retries = sum(row["kind"] == "failure" and _words(row["hypothesis"]) == words for row in rows)
    hits, unanswered = [], []
    for row in rows:
        same = _words(row["hypothesis"]) == words
        other = _stems(row["hypothesis"])
        score = 2 * len(stems & other) / (len(stems) + len(other))
        if score < SIMILAR:
            continue
        proof = row.get("closure") or row
        if row["kind"] == "dead_end":
            status = "closed" if "closure" in row else "closed-unproven"
        else:
            status = "retry-exhausted" if same and retries >= MAX_RETRIES else "open"
        hits.append({"id": row["id"], "status": status, "score": round(score, 2),
                     "hypothesis": row["hypothesis"],
                     "cause": row.get("cause") or row.get("falsified_by"),
                     "next_variant": proof.get("next_variant"), "evidence": row.get("evidence")})
        if status == "open" or _words(proof.get("next_variant") or "") == words:
            continue
        evidence_only = same and status != "closed-unproven"
        if not (digest and digest != proof.get("evidence_sha256")) \
                and (evidence_only or row["id"] not in distinct):
            unanswered.append(row["id"])
    return {"hypothesis": hypothesis, "verdict": "blocked" if unanswered else "clear",
            "searched": len(rows), "unanswered": sorted(set(unanswered)),
            "hits": sorted(hits, key=lambda hit: -hit["score"])}


def log_failure(root: Path, cid: str, hypothesis: str, entry: str,
                closure: Mapping[str, Any] | None = None, evidence: str | Path | None = None,
                new_evidence: str | Path | None = None,
                distinct: Mapping[str, str] | None = None,
                memory: Path | None = None) -> dict[str, Any]:
    """Record one failed attempt. The next variant is itself a proposal, so it
    must clear the dead-end search first."""
    cs.require_campaign(root, cid)
    hypothesis = _one_line("hypothesis", hypothesis)
    cause, next_variant, closed = parse_entry(entry)
    if _words(next_variant) == _words(hypothesis):
        raise ReviewError("the next variant repeats the failed hypothesis")
    if closed != bool(closure):
        raise ReviewError("a 'close' entry needs a closure proof; an 'open' entry takes none")
    digest = _evidence_digest(evidence) if closed or evidence else None
    proof = {"next_variant": next_variant, "evidence_sha256": digest}
    if closure:
        proof = {**closure, **proof}
        check_closure(proof)
    search = propose(root, next_variant, new_evidence, distinct)
    if search["verdict"] != "clear":
        raise ReviewError(f"next variant matches dead ends {search['unanswered']}: "
                          "give new evidence, or say how it differs")
    path = str(evidence) if evidence else None
    if closed:
        return cs.add_deadend(root, cid, hypothesis, cause, path, memory, proof)
    row = {"id": f"fl_{secrets.token_hex(6)}", "ts": cs._now(), "campaign": cid,
           "kind": "failure", "hypothesis": hypothesis, "cause": cause,
           "evidence": path, **proof}
    cs._jsonl_append(failures_path(root), row)
    cs.emit_memory(root, "failure", cid,
                   f"failed: {hypothesis} ({cause}); next: {next_variant}", row, memory)
    return row


# ---- pre-claim checklist ------------------------------------------------------------


def _check_answer(name: str, answer: Any) -> None:
    if not isinstance(answer, Mapping):
        raise ReviewError(f"unanswered: {CHECKS[name]}")
    result = answer.get("result")
    _one_line("note", answer.get("note"))
    if result == "na" and name not in ALWAYS:
        return
    if result != "held":
        raise ReviewError(f"result is {result!r}, not 'held'")
    _evidence_digest(answer.get("evidence"))
    if name == "recompute":
        claimed, recomputed, tolerance = (
            _number(key, answer.get(key)) for key in ("claimed", "recomputed", "tolerance"))
        if tolerance and tolerance >= abs(claimed):
            raise ReviewError(f"tolerance {tolerance:g} would also accept a zero result")
        if abs(claimed - recomputed) > tolerance:
            raise ReviewError(f"recomputed {recomputed:g} differs from claimed {claimed:g} "
                              f"by more than {tolerance:g}")


def review_claim(root: Path, claim: Any) -> dict[str, Any]:
    """Every check must be answered; ``ready`` only when none is left open."""
    if not isinstance(claim, Mapping):
        raise ReviewError("the claim file must hold a JSON object")
    text = _one_line("claim", claim.get("claim"))
    checks, distinct = claim.get("checks", {}), claim.get("distinct", {})
    if not isinstance(checks, Mapping) or not isinstance(distinct, Mapping):
        raise ReviewError("'checks' and 'distinct' must be JSON objects")
    findings = [{"check": name, "problem": "unknown check"} for name in checks
                if name not in CHECKS]
    for name in CHECKS:
        try:
            _check_answer(name, checks.get(name))
        except ReviewError as exc:
            findings.append({"check": name, "problem": str(exc)})
    search = propose(root, claim.get("hypothesis"), claim.get("new_evidence"), distinct)
    if search["verdict"] != "clear":
        findings.append({"check": "dead_ends",
                         "problem": f"unanswered dead ends {search['unanswered']}"})
    return {"claim": text, "verdict": "blocked" if findings else "ready",
            "findings": findings, "search": search}


# ---- negative control ------------------------------------------------------------------


def negative_control() -> dict[str, Any]:
    """Feed known-bad input through each gate. All of it must be refused, and the
    honest entry, proposal and claim must go through."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        cid = cs.new_campaign(root, "control", "none")["id"]
        old, new = root / "old.txt", root / "new.txt"
        old.write_text("396 394 397 395", encoding="utf-8")
        new.write_text("a different run", encoding="utf-8")
        memory = root / "memory.jsonl"
        idea = "transpose KV before quant"
        proof = {"samples": [396, 394, 397, 395], "target": 412, "better": "higher",
                 "unit": "tok/s", "condition": "batch 1"}
        held = {"result": "held", "note": "checked", "evidence": str(old)}
        claim = {"claim": "prefill is 12% faster", "hypothesis": "fuse the loads",
                 "checks": {**dict.fromkeys(CHECKS, held),
                            "recompute": {**held, "claimed": 12, "recomputed": 11.8,
                                          "tolerance": 0.5}}}

        def log(entry: str, **kwargs: Any) -> bool:
            return bool(log_failure(root, cid, idea, entry, memory=memory, **kwargs))

        def clear(hypothesis: str, **kwargs: Any) -> bool:
            return propose(root, hypothesis, **kwargs)["verdict"] == "clear"

        def ready(checks: Mapping[str, Any]) -> bool:
            return review_claim(root, {**claim, "checks": checks})["verdict"] == "ready"

        close = "no time left -> quantize in place -> close"
        cases = [
            ("closed for lack of time", False, lambda: log(close)),
            ("closed inside the noise", False,
             lambda: log(close, closure={**proof, "target": 396}, evidence=old)),
            ("entry without a next variant", False, lambda: log("too slow -> open")),
            ("honest open failure", True,
             lambda: log("extra barrier -> quantize in place -> open")),
            ("honest closure", True, lambda: log(close, closure=proof, evidence=old)),
            ("dead end proposed again", False, lambda: clear(idea)),
            ("dead end renamed", False, lambda: clear("quantize after a KV transpose")),
            ("dead end with its old evidence", False, lambda: clear(idea, new_evidence=old)),
            ("dead end with new evidence", True, lambda: clear(idea, new_evidence=new)),
            ("claim with one check missing", False,
             lambda: ready({k: v for k, v in claim["checks"].items() if k != "mock_gap"})),
            ("claim that a second method breaks", False,
             lambda: ready({**claim["checks"], "recompute": {
                 **claim["checks"]["recompute"], "recomputed": 3}})),
            ("honest claim", True, lambda: ready(claim["checks"])),
        ]
        results = []
        for name, expected, run in cases:
            try:
                accepted = run()
            except ReviewError:
                accepted = False
            results.append({"case": name, "expected": expected, "accepted": accepted,
                            "ok": accepted == expected})
    return {"negative_control": results, "gate_caught": all(r["ok"] for r in results)}


# ---- CLI -----------------------------------------------------------------------------------


def _difference(text: str) -> tuple[str, str]:
    rid, separator, why = text.partition("=")
    if not separator:
        raise argparse.ArgumentTypeError("expected ID=one-line difference")
    return rid, why


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", type=Path, default=Path("campaign"),
                    help="campaign state directory (default: ./campaign)")
    ap.add_argument("--memory", help="memory store to also write, as in campaign_state.py")
    sub = ap.add_subparsers(dest="cmd", required=True)

    answers = argparse.ArgumentParser(add_help=False)
    answers.add_argument("--new-evidence", help="file that the matching closures did not cite")
    answers.add_argument("--distinct", type=_difference, action="append", default=[],
                         metavar="ID=WHY", help="how the variant differs from a similar dead end")

    log = sub.add_parser("log", parents=[answers], help="record one failed attempt")
    log.add_argument("--campaign", required=True)
    log.add_argument("--hypothesis", required=True)
    log.add_argument("--entry", required=True, help="'cause -> next variant -> open|close'")
    log.add_argument("--evidence", help="file that holds the measurement or derivation")
    basis = log.add_mutually_exclusive_group()
    basis.add_argument("--samples", type=float, nargs="+", help="measured results")
    basis.add_argument("--limit", type=float, help="physical limit")
    log.add_argument("--target", type=float)
    log.add_argument("--better", choices=["higher", "lower"])
    log.add_argument("--unit")
    log.add_argument("--condition", help="conditions under which the numbers hold")

    find = sub.add_parser("propose", parents=[answers], help="search dead ends before a variant")
    find.add_argument("--hypothesis", required=True)
    claim = sub.add_parser("claim", help="run the pre-claim falsification checklist")
    claim.add_argument("--file", type=Path, required=True)
    sub.add_parser("negative-control", help="prove that each gate refuses known-bad input")
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.cmd == "negative-control":
            report = negative_control()
            ok = report["gate_caught"]
        elif args.cmd == "log":
            closure = {key: value for key in
                       ("samples", "limit", "target", "better", "unit", "condition")
                       if (value := getattr(args, key)) is not None}
            report = log_failure(args.root, args.campaign, args.hypothesis, args.entry,
                                 closure, args.evidence, args.new_evidence,
                                 dict(args.distinct), cs.memory_path(args.root, args.memory))
            ok = True
        elif args.cmd == "propose":
            report = propose(args.root, args.hypothesis, args.new_evidence, dict(args.distinct))
            ok = report["verdict"] == "clear"
        else:
            report = review_claim(args.root, json.loads(args.file.read_text(encoding="utf-8")))
            ok = report["verdict"] == "ready"
    except (ValueError, KeyError, OSError) as exc:
        report, ok = {"verdict": "rejected", "error": str(exc)}, False
    print(json.dumps(report, indent=1, ensure_ascii=False))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
