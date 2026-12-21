#!/usr/bin/env python3
"""Tier-2 multi-turn tool-calling canary over the vendored tool-eval-bench.

Wraps the vendored `tool_eval_bench` package (SeraphimSerapis/
tool-eval-bench, MIT — vendor/tool-eval-bench, see PROVENANCE.md) so a
SelfForge endpoint gets scored on the deterministic multi-turn
tool-calling scenarios through any OpenAI-compatible server
(llama-server, vLLM, sglang, mlx-serve).

The default `tier2` cohort is the standard multi-turn subset: every
non-hardmode scenario that scripts follow-up user turns (currently 9:
TC-26, TC-46..50, TC-60, TC-62, TC-63). Each scenario is graded by its
own machine-checkable evaluator — no LLM judge, no file access.

    python3 scripts/tool_call_bench.py run \
        --base-url http://127.0.0.1:8220/v1 --model muse-glimmer-1.5 \
        --receipt out/muse-tier2-toolcall.json

    python3 scripts/tool_call_bench.py run --cohort short ...   # core 15
    python3 scripts/tool_call_bench.py run --scenarios TC-46,TC-63 ...
    python3 scripts/tool_call_bench.py cohorts                  # list packs
    python3 scripts/tool_call_bench.py compare a.json b.json    # A/B matrix

The vendored package imports lazily (its deps — httpx/httpx2, pyyaml,
rich — are runtime-only), so importing this module and running the
unit tests needs none of them.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VENDOR_SRC = ROOT / "vendor" / "tool-eval-bench"

# cohort name -> (registry attribute, restrict to scripted multi-turn)
COHORTS: dict[str, tuple[str, bool]] = {
    "tier2": ("ALL_SCENARIOS", True),
    "short": ("SCENARIOS", False),
    "extended": ("EXTENDED_SCENARIOS", False),
    "agentic": ("AGENTIC_SCENARIOS", False),
    "planning": ("PLANNING_SCENARIOS", False),
    "adversarial": ("ADVERSARIAL_SCENARIOS", False),
    "structured": ("STRUCTURED_SCENARIOS", False),
    "large-toolset": ("LARGE_TOOLSET_SCENARIOS", False),
    "all": ("ALL_SCENARIOS_WITH_HARDMODE", False),
}
DEFAULT_COHORT = "tier2"


def _load_bench():
    """Import the vendored package; clear error when deps are missing."""
    sys.path.insert(0, str(VENDOR_SRC))
    try:
        import httpx  # noqa: F401
    except ImportError:
        try:
            import httpx2
        except ImportError:
            pass
        else:
            sys.modules["httpx"] = httpx2
    try:
        from tool_eval_bench import api as _api
        from tool_eval_bench.evals import scenarios as _scen
    except ImportError as exc:  # pragma: no cover - exercised on bare venvs
        raise SystemExit(
            f"tool-eval-bench import failed: {exc}. The vendored package at "
            f"{VENDOR_SRC} needs httpx>=0.28 (or httpx2), pyyaml and rich."
        ) from exc
    return _api, _scen


def resolve_cohort(scenarios_mod, cohort: str, ids: list[str] | None = None):
    """Map a cohort name (or explicit TC-ids) to ScenarioDefinitions."""
    if ids:
        want = {i.strip().upper() for i in ids}
        pool = list(getattr(scenarios_mod, "ALL_SCENARIOS_WITH_HARDMODE"))
        picked = [s for s in pool if s.id.upper() in want]
        missing = sorted(want - {s.id.upper() for s in picked})
        if missing:
            raise SystemExit(f"unknown scenario id(s): {', '.join(missing)}")
        return picked
    attr, multiturn_only = COHORTS[cohort]
    pool = list(getattr(scenarios_mod, attr))
    if multiturn_only:
        pool = [s for s in pool if getattr(s, "follow_up_messages", None)]
    return pool


def _field(result, name, default=None):
    """Read a field off a scenario_result whether dict or dataclass."""
    if isinstance(result, dict):
        return result.get(name, default)
    return getattr(result, name, default)


def scenario_rows(result: dict) -> list[dict]:
    """Flatten a run_benchmark envelope into per-scenario rows."""
    scores = result.get("scores") or {}
    rows = []
    for r in scores.get("scenario_results") or []:
        raw_status = _field(r, "status", "")
        # Enum members (ScenarioStatus.PASS) expose their canonical lowercase
        # value; str() on one yields "ScenarioStatus.PASS", and to_dict() rows
        # already carry the value — normalize all three shapes to lowercase.
        status = getattr(raw_status, "value", raw_status)
        rows.append(
            {
                "id": _field(r, "scenario_id"),
                "status": str(status).split(".")[-1].lower(),
                "points": _field(r, "points"),
                "turns": _field(r, "turn_count"),
                "secs": round(_field(r, "duration_seconds", 0.0) or 0.0, 2),
                "prompt_tokens": _field(r, "prompt_tokens", 0),
                "completion_tokens": _field(r, "completion_tokens", 0),
                "failure_kind": _field(r, "failure_kind"),
            }
        )
    return rows


def run(args: argparse.Namespace) -> dict:
    api, scen = _load_bench()
    ids = [s.strip() for s in args.scenarios.split(",")] if args.scenarios else None
    selected = resolve_cohort(scen, args.cohort, ids)
    if not selected:
        raise SystemExit(f"cohort {args.cohort!r} resolved to zero scenarios")
    api_key = os.environ.get(args.api_key_env) if args.api_key_env else None

    t0 = time.time()
    result = asyncio.run(
        api.run_benchmark(
            model=args.model,
            base_url=args.base_url,
            backend=args.backend,
            api_key=api_key,
            scenarios=selected,
            short=False,
            temperature=args.temperature,
            max_turns=args.max_turns,
            seed=args.seed,
            concurrency=args.concurrency,
            timeout_seconds=args.timeout,
            persist=False,
            probe_engine=not args.no_probe,
        )
    )
    wall_secs = round(time.time() - t0, 2)
    receipt = {
        "suite": "tool-call-bench",
        "cohort": args.cohort,
        "model": args.model,
        "base_url": args.base_url,
        "backend": args.backend,
        "scenario_ids": [s.id for s in selected],
        "wall_secs": wall_secs,
        "result": result,
        "rows": scenario_rows(result),
    }
    if args.receipt:
        Path(args.receipt).parent.mkdir(parents=True, exist_ok=True)
        Path(args.receipt).write_text(json.dumps(receipt, indent=2) + "\n")
    passed = sum(1 for r in receipt["rows"] if r["status"] == "pass")
    print(
        f"final_score={result.get('final_score')} rating={result.get('rating')} "
        f"scenarios={len(receipt['rows'])} pass={passed} wall={wall_secs}s"
    )
    return receipt


def compare(paths: list[str]) -> int:
    """Per-scenario A/B matrix over two+ receipts (same cohort)."""
    receipts = [json.loads(Path(p).read_text()) for p in paths]
    names = [r.get("model") or Path(p).stem for r, p in zip(receipts, paths)]
    row_maps = [{r["id"]: r for r in rec.get("rows") or scenario_rows(rec.get("result") or {})}
                for rec in receipts]
    ids = sorted({i for m in row_maps for i in m})
    width = max(len(n) for n in names)
    header = "scenario".ljust(8) + "  " + "  ".join(n.rjust(width) for n in names)
    print(header)
    print("-" * len(header))
    deltas = []
    for sid in ids:
        cells = []
        for m in row_maps:
            row = m.get(sid)
            cells.append("-" if row is None else str(row["status"]).rjust(width))
        print(sid.ljust(8) + "  " + "  ".join(cells))
    print("-" * len(header))
    scores = []
    for n, rec in zip(names, receipts):
        res = rec.get("result") or {}
        s = res.get("final_score", rec.get("final_score"))
        scores.append(s)
        print(f"{n}: final_score={s} wall={rec.get('wall_secs')}s")
    if len(scores) >= 2 and all(s is not None for s in scores[:2]):
        deltas.append(scores[1] - scores[0])
        print(f"delta final_score: {scores[1] - scores[0]:+d}")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)

    rp = sub.add_parser("run", help="run a cohort against an endpoint")
    rp.add_argument("--base-url", required=True, help="OpenAI-compatible server URL")
    rp.add_argument("--model", required=True)
    rp.add_argument("--cohort", default=DEFAULT_COHORT, choices=sorted(COHORTS))
    rp.add_argument("--scenarios", default=None,
                    help="comma-separated TC ids; overrides --cohort")
    rp.add_argument("--backend", default="unknown",
                    help="vllm|sglang|llamacpp|openai|anthropic|gemini|unknown")
    rp.add_argument("--api-key-env", default=None,
                    help="env var holding the API key (never passed on CLI)")
    rp.add_argument("--temperature", type=float, default=0.0)
    rp.add_argument("--max-turns", type=int, default=8)
    rp.add_argument("--concurrency", type=int, default=1)
    rp.add_argument("--timeout", type=float, default=120.0)
    rp.add_argument("--seed", type=int, default=None)
    rp.add_argument("--no-probe", action="store_true",
                    help="skip the engine capability probe")
    rp.add_argument("--receipt", default=None, help="write receipt JSON here")

    sub.add_parser("cohorts", help="list cohorts and their scenario ids")

    cp = sub.add_parser("compare", help="A/B matrix over receipt JSONs")
    cp.add_argument("receipts", nargs="+", help="two or more receipt files")

    args = p.parse_args(argv)
    if args.cmd == "run":
        run(args)
        return 0
    if args.cmd == "cohorts":
        _, scen = _load_bench()
        for name in sorted(COHORTS):
            sel = resolve_cohort(scen, name)
            print(f"{name}: {len(sel)} scenarios — {', '.join(s.id for s in sel)}")
        return 0
    return compare(args.receipts)


if __name__ == "__main__":
    raise SystemExit(main())
