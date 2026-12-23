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


# ---------------------------------------------------------------------------
# tool_choice="auto" protocol gate (#15709 catch)
#
# Before a cohort score means anything, the endpoint must parse the wire
# protocol instead of leaking it: a response that emits raw
# <atem:function_calls>/<atem:invoke> markup in message.content, or a
# tool_calls entry with no function name (the to=<fn_name> recipient), is a
# failed endpoint for this bench — score it, and every scenario reads as a
# model failure when the fault is the protocol. The gate is mandatory for
# `run` (opt out with --skip-protocol-gate) and standalone via `gate`.
# ---------------------------------------------------------------------------

# Raw call markup that must never survive into message.content once the
# server has parsed the turn. The atem family covers the vendored harness's
# function_calls/invoke envelope; the template markers cover the
# Muse-Glimmer header family the model may echo unparsed.
RAW_MARKUP_MARKERS = (
    "<atem:function_calls",
    "<atem:invoke",
    "</atem:",
    "<|start|>",
    "<|message|>",
    "<|eot|>",
    "<|eom|>",
)


def _tool_call_name(call) -> str | None:
    """The call's recipient (protocol `to=<fn_name>`), dict- or object-shaped."""
    if isinstance(call, dict):
        fn = call.get("function") or {}
        name = fn.get("name") if isinstance(fn, dict) else call.get("name")
    else:
        name = getattr(call, "name", None)
    return name if isinstance(name, str) and name.strip() else None


def _tool_call_arguments(call):
    """Raw arguments payload, dict- or object-shaped; None when absent."""
    if isinstance(call, dict):
        fn = call.get("function") or {}
        if isinstance(fn, dict) and "arguments" in fn:
            return fn["arguments"]
        return call.get("arguments")
    if hasattr(call, "arguments_str"):
        return getattr(call, "arguments_str")
    return getattr(call, "arguments", None)


def message_violations(content, tool_calls, *, min_calls: int, label: str) -> list[str]:
    """Protocol checks on one assistant message.

    A message is valid only when every parsed tool_calls entry carries its
    to=<fn_name> recipient with JSON-decodable arguments AND message.content
    holds zero raw call markup. Both halves are required: a leak the parser
    missed can coexist with valid-looking parsed calls.
    """
    violations: list[str] = []
    text = content or ""
    for marker in RAW_MARKUP_MARKERS:
        if marker in text:
            violations.append(
                f"{label}: raw markup {marker!r} leaked into message.content"
            )
    calls = list(tool_calls or [])
    if len(calls) < min_calls:
        violations.append(
            f"{label}: expected >= {min_calls} parsed tool_calls under "
            f"tool_choice=auto, got {len(calls)}"
        )
    offered_names = {tool["function"]["name"] for tool in _GATE_TOOLS}
    for index, call in enumerate(calls):
        name = _tool_call_name(call)
        if name is None:
            violations.append(
                f"{label}: tool_calls[{index}] is missing its to=<fn_name> "
                "recipient (no function.name)"
            )
        elif name not in offered_names:
            violations.append(
                f"{label}: tool_calls[{index}] tool name {name!r} was not offered"
            )
        raw_args = _tool_call_arguments(call)
        if raw_args is None:
            violations.append(
                f"{label}: tool_calls[{index}] arguments are missing"
            )
        else:
            if isinstance(raw_args, str):
                try:
                    parsed = json.loads(raw_args)
                except (ValueError, TypeError):
                    violations.append(
                        f"{label}: tool_calls[{index}] arguments are not valid JSON"
                    )
                    continue
                if not isinstance(parsed, dict):
                    violations.append(
                        f"{label}: tool_calls[{index}] arguments are not a JSON object"
                    )
            elif not isinstance(raw_args, dict):
                violations.append(
                    f"{label}: tool_calls[{index}] arguments are not a JSON object"
                )
    return violations


_GATE_WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_current_weather",
        "description": "Get the current weather for a city.",
        "parameters": {
            "type": "object",
            "properties": {
                "location": {"type": "string", "description": "City name"},
            },
            "required": ["location"],
        },
    },
}
_GATE_CONVERT_TOOL = {
    "type": "function",
    "function": {
        "name": "convert_temperature",
        "description": "Convert a temperature between celsius and fahrenheit.",
        "parameters": {
            "type": "object",
            "properties": {
                "value": {"type": "number"},
                "to_unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
            },
            "required": ["value", "to_unit"],
        },
    },
}
_GATE_TOOLS = [_GATE_WEATHER_TOOL, _GATE_CONVERT_TOOL]


async def _gate_probes(call) -> list[str]:
    """The three mandatory probe shapes. `call` is an async fn taking
    (messages, tools, parallel_tool_calls) and returning a message-like
    object with .content/.tool_calls (or a dict of the same fields)."""
    violations: list[str] = []
    fields = lambda m: (  # noqa: E731
        _field(m, "content"),
        _field(m, "tool_calls"),
    )

    # 1. single: one call expected.
    content, calls = fields(await call(
        messages=[{"role": "user", "content":
                   "What is the weather in Paris right now? You must call "
                   "the get_current_weather tool — do not answer from memory."}],
        tools=_GATE_TOOLS,
        parallel_tool_calls=None,
    ))
    violations += message_violations(content, calls, min_calls=1, label="single")

    # 2. parallel: two calls in one message expected.
    content, calls = fields(await call(
        messages=[{"role": "user", "content":
                   "Check the weather in Paris AND Tokyo right now — issue "
                   "two get_current_weather calls in this one response, one "
                   "per city."}],
        tools=_GATE_TOOLS,
        parallel_tool_calls=True,
    ))
    violations += message_violations(content, calls, min_calls=2, label="parallel")

    # 3. multi-turn: a fresh call after a completed call/result exchange.
    content, calls = fields(await call(
        messages=[{"role": "user", "content":
                   "What is the weather in Berlin right now? You must call "
                   "the get_current_weather tool."}],
        tools=_GATE_TOOLS,
        parallel_tool_calls=None,
    ))
    violations += message_violations(content, calls, min_calls=1, label="multi-turn[1]")
    follow_up = [
        {"role": "user", "content":
         "What is the weather in Berlin right now?"},
        {"role": "assistant", "content": None, "tool_calls": [{
            "id": "gate_call_0",
            "type": "function",
            "function": {"name": "get_current_weather",
                         "arguments": "{\"location\": \"Berlin\"}"}}]},
        {"role": "tool", "tool_call_id": "gate_call_0",
         "content": "{\"temp_c\": 12, \"conditions\": \"overcast\"}"},
        {"role": "user", "content":
         "Now convert 12 celsius to fahrenheit — you must call the "
         "convert_temperature tool."},
    ]
    content, calls = fields(await call(
        messages=follow_up,
        tools=_GATE_TOOLS,
        parallel_tool_calls=None,
    ))
    violations += message_violations(content, calls, min_calls=1, label="multi-turn[2]")
    return violations


def gate(args: argparse.Namespace) -> dict:
    """Run the mandatory tool_choice='auto' protocol gate; exit 1 on violations."""
    _load_bench()  # vendored package onto sys.path
    from tool_eval_bench.adapters.factory import build_adapter

    api_key = os.environ.get(args.api_key_env) if args.api_key_env else None
    adapter = build_adapter(args.base_url)

    async def _call(messages, tools, parallel_tool_calls):
        return await adapter.chat_completion(
            model=args.model,
            messages=messages,
            tools=tools,
            tool_choice="auto",
            temperature=0.0,
            max_tokens=512,
            timeout_seconds=args.timeout,
            api_key=api_key,
            base_url=args.base_url,
            parallel_tool_calls=parallel_tool_calls,
        )

    violations = asyncio.run(_gate_probes(_call))
    report = {"suite": "tool-call-gate", "model": args.model,
              "base_url": args.base_url, "violations": violations}
    if args.receipt:
        Path(args.receipt).parent.mkdir(parents=True, exist_ok=True)
        Path(args.receipt).write_text(json.dumps(report, indent=2) + "\n")
    if violations:
        for violation in violations:
            print(f"GATE FAIL {violation}", file=sys.stderr)
        print(f"protocol gate: {len(violations)} violation(s)", file=sys.stderr)
        raise SystemExit(1)
    print("protocol gate: single + parallel + multi-turn all clean "
          "(tool_calls parsed, zero markup leak)")
    return report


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
    if not args.skip_protocol_gate:
        # Mandatory by default (#15709): a leaking or unparsed protocol makes
        # the cohort score meaningless. `gate` exits 1 on any violation.
        gate(args)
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
    rp.add_argument("--skip-protocol-gate", action="store_true",
                    help="skip the mandatory tool_choice=auto protocol gate "
                         "(single/parallel/multi-turn) before the cohort")
    rp.add_argument("--receipt", default=None, help="write receipt JSON here")

    gp = sub.add_parser("gate", help="run only the tool_choice=auto protocol gate")
    gp.add_argument("--base-url", required=True, help="OpenAI-compatible server URL")
    gp.add_argument("--model", required=True)
    gp.add_argument("--api-key-env", default=None,
                    help="env var holding the API key (never passed on CLI)")
    gp.add_argument("--timeout", type=float, default=60.0)
    gp.add_argument("--receipt", default=None, help="write gate report JSON here")

    sub.add_parser("cohorts", help="list cohorts and their scenario ids")

    cp = sub.add_parser("compare", help="A/B matrix over receipt JSONs")
    cp.add_argument("receipts", nargs="+", help="two or more receipt files")

    args = p.parse_args(argv)
    if args.cmd == "run":
        run(args)
        return 0
    if args.cmd == "gate":
        gate(args)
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
