#!/usr/bin/env python3
"""Gen-7 Apple Silicon specialist benchmark harness (#14189).

Frozen curated pairs -> keyword-recall fixture for base vs LoRA smoke.
No network, no weights required for validate/fixture/score-answers paths.

Usage:
    python3 scripts/applesilicon_gen7_eval.py validate --pairs data/...jsonl
    python3 scripts/applesilicon_gen7_eval.py fixture --pairs ... --out fixture.json
    python3 scripts/applesilicon_gen7_eval.py score-answers --fixture ... --answers ...
    python3 scripts/applesilicon_gen7_eval.py check --baseline b.json --candidate c.json
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import applesilicon_specialist_corpus as asc  # noqa: E402

SCHEMA = "applesilicon-gen7-eval/1"
FIXTURE_SCHEMA = "applesilicon-gen7-fixture/1"
REFUSE = 44
_TOKEN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._%+-]{2,}")


def default_recall_keywords(pair: dict) -> list[str]:
    if pair.get("recall_keywords"):
        return list(pair["recall_keywords"])
    resp = pair["response"]
    picks: list[str] = []
    for m in _TOKEN.finditer(resp):
        tok = m.group(0)
        if any(c.isdigit() for c in tok) or tok.isupper() or "/" in tok:
            picks.append(tok)
    seen: set[str] = set()
    out: list[str] = []
    for t in picks:
        key = t.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(t)
        if len(out) >= 6:
            break
    if len(out) < 2:
        words = [w for w in re.findall(r"[a-z]{4,}", resp.lower()) if w not in ("with", "that", "this")]
        for w in words[:4]:
            if w not in seen:
                out.append(w)
                seen.add(w)
    return out[:6]


def build_fixture(pairs_path: Path) -> dict:
    pairs = asc.load_pairs(pairs_path)
    probes = []
    for p in pairs:
        kws = default_recall_keywords(p)
        if not kws:
            raise ValueError(f"pair {p['id']}: no recall keywords derivable")
        probes.append({
            "pair_id": p["id"],
            "topic": p["topic"],
            "prompt": p["prompt"],
            "recall_keywords": kws,
            "gold_response": p["response"],
        })
    return {
        "schema": FIXTURE_SCHEMA,
        "pairs_source": str(pairs_path),
        "probe_count": len(probes),
        "probes": probes,
    }


def keyword_hits(answer: str, keywords: list[str]) -> tuple[int, list[str]]:
    low = answer.lower()
    matched = [k for k in keywords if k.lower() in low]
    return len(matched), matched


def score_answers(fixture: dict, answers: dict[str, str]) -> dict:
    hits_total = 0
    kw_total = 0
    per_probe = []
    for probe in fixture["probes"]:
        pid = probe["pair_id"]
        ans = answers.get(pid, "")
        n_hit, matched = keyword_hits(ans, probe["recall_keywords"])
        n_kw = len(probe["recall_keywords"])
        hits_total += n_hit
        kw_total += n_kw
        per_probe.append({
            "pair_id": pid,
            "hits": n_hit,
            "keywords": n_kw,
            "matched": matched,
            "hit": n_hit >= max(1, (n_kw + 1) // 2),
        })
    hit_rate = hits_total / max(kw_total, 1)
    probe_pass = sum(1 for p in per_probe if p["hit"])
    return {
        "schema": SCHEMA,
        "probe_pass": probe_pass,
        "probe_count": len(per_probe),
        "keyword_hit_rate": round(hit_rate, 4),
        "per_probe": per_probe,
    }


def regression_gate(baseline: dict, candidate: dict, *, min_probe_pass_delta: int = 0) -> dict:
    b_pass = baseline.get("probe_pass", 0)
    c_pass = candidate.get("probe_pass", 0)
    ok = c_pass >= b_pass + min_probe_pass_delta
    return {
        "schema": SCHEMA,
        "baseline_probe_pass": b_pass,
        "candidate_probe_pass": c_pass,
        "baseline_hit_rate": baseline.get("keyword_hit_rate"),
        "candidate_hit_rate": candidate.get("keyword_hit_rate"),
        "ok": ok,
    }


def load_answers(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        pid = row.get("pair_id") or row.get("id")
        if not pid:
            raise ValueError("answers row needs pair_id")
        out[str(pid)] = row.get("answer") or row.get("response") or ""
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd")
    v = sub.add_parser("validate", help="JSONL quality + dedup via corpus loader")
    v.add_argument("--pairs", type=Path, default=asc.DEFAULT_PAIRS)
    f = sub.add_parser("fixture", help="emit frozen Gen-7 probe fixture")
    f.add_argument("--pairs", type=Path, default=asc.DEFAULT_PAIRS)
    f.add_argument("--out", type=Path, required=True)
    s = sub.add_parser("score-answers", help="score answer file against fixture")
    s.add_argument("--fixture", type=Path, required=True)
    s.add_argument("--answers", type=Path, required=True)
    s.add_argument("--out", type=Path)
    c = sub.add_parser("check", help="regression gate baseline vs candidate scores")
    c.add_argument("--baseline", type=Path, required=True)
    c.add_argument("--candidate", type=Path, required=True)
    c.add_argument("--min-probe-pass-delta", type=int, default=0)
    a = ap.parse_args(argv)

    if a.cmd == "validate":
        pairs = asc.load_pairs(a.pairs)
        report = asc.validate_pairs_quality(pairs)
        report["schema"] = SCHEMA
        report["ok"] = True
        print(json.dumps(report, indent=2))
        return 0

    if a.cmd == "fixture":
        fix = build_fixture(a.pairs)
        a.out.write_text(json.dumps(fix, indent=2, sort_keys=True) + "\n")
        print(json.dumps({"ok": True, "probe_count": fix["probe_count"], "out": str(a.out)}))
        return 0

    if a.cmd == "score-answers":
        fix = json.loads(a.fixture.read_text())
        answers = load_answers(a.answers)
        score = score_answers(fix, answers)
        score["ok"] = score["probe_pass"] >= score["probe_count"] // 2
        if a.out:
            a.out.write_text(json.dumps(score, indent=2, sort_keys=True) + "\n")
        print(json.dumps(score, indent=2))
        return 0 if score["ok"] else REFUSE

    if a.cmd == "check":
        baseline = json.loads(a.baseline.read_text())
        candidate = json.loads(a.candidate.read_text())
        receipt = regression_gate(
            baseline, candidate, min_probe_pass_delta=a.min_probe_pass_delta)
        print(json.dumps(receipt, indent=2))
        return 0 if receipt["ok"] else REFUSE

    ap.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
