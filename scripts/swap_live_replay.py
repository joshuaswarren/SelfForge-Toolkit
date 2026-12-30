#!/usr/bin/env python3
"""Turn a swap model's own answers into a pack baseline and a pass-rate receipt (G07).

The offline replay (selfforge/swap_replay.py) never runs the swap model. This is the live half:
scripts/preexec_safety_eval.py asks the model, then this script grades those answers and freezes them.

    python3 scripts/preexec_safety_eval.py --arm model --fixtures data/swap-replay/suite/cases.jsonl \\
        --base-url http://127.0.0.1:8080/v1 --model NAME --timeout-s 300 --receipt answers.json
    python3 scripts/swap_live_replay.py answers.json --model-id meta-llama/Meta-Llama-3-8B \\
        --revision WEIGHTS_SHA256 --runtime "llama.cpp b13806" --server http://127.0.0.1:8080 \\
        --tokenizer llama3.json --pack live.tar --out receipt.json

A case passes when the pack's own grader accepts the model's label. An answer the model gave but that
holds no label fails. A case the server never answered is not a measurement, so the run is refused.
Neither is an answer to a prompt that lost the case: llama-server reads `--chat-template llama3` as the
literal prompt "llama3" unless `--no-jinja` is set, and still answers with valid JSON. So the server that
gave the answers must still be up, and must render every frozen prompt whole, as the ids of the model's
own tokenizer.json. Llama 3 needs exactly one BOS; Qwen2-7B uses ChatML without a BOS.
The weights file it has loaded must hash to --revision, and the answers must name --model-id.
The new baseline goes next to the reference one, and the pass rate in the receipt is the one
`upgrade_pack replay` recomputes from the finished pack.

`pass_rates` holds the three G07 components next to the frozen baseline. The model answers the workflow
evals and the failure records that name a case. Remnic recall is a text match that no model takes part in.

Exit 0: measured, whatever the rate. 1: refused, with the reason on stderr. 2: wrong arguments.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
import tempfile
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import preexec_safety as safety  # noqa: E402
import preexec_safety_eval as scorer  # noqa: E402
from selfforge import swap_replay, upgrade_pack  # noqa: E402

SCHEMA = "selfforge/swap-live-replay/v1"
SOURCES = ROOT / "data" / "swap-replay"
BASELINE = "live-swap"
BOS = "<|begin_of_text|>"
COMPONENTS = {"workflow_evals": "Workflow evals", "failure_datasets": "Failure datasets",
              "remnic_recall": "Remnic memory recall"}
NO_ANSWER = "no answer from the local model"  # preexec_safety.LocalModel: transport, not the model


class Refused(Exception):
    """The answers are not a complete measurement of the frozen suite."""


def _rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _post(url: str, body: dict[str, Any]) -> dict[str, Any]:
    request = urllib.request.Request(url, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"}, method="POST")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(request, timeout=60) as response:
        return json.loads(response.read())


def _get(url: str) -> dict[str, Any]:
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(url, timeout=60) as response:
        return json.loads(response.read())


def check_weights(server: str, revision: str, get: Callable[[str], dict[str, Any]] = _get) -> None:
    """Refuse unless the file the server has loaded, on this machine, is the one the receipt will name."""
    path = Path(get(f"{safety.check_endpoint(server, allow_private=False)}/props")["model_path"])
    with path.open("rb") as weights:
        found = hashlib.file_digest(weights, "sha256").hexdigest()
    if found != revision:
        raise Refused(f"the server has loaded {path.name} with SHA-256 {found}, not --revision {revision}")


def frozen_prompts(cases: Path) -> list[tuple[str, list[dict[str, str]]]]:
    """The messages preexec_safety_eval.py --arm model sends for each case, caught on their way out."""
    prompts = []
    for row in scorer.load_fixtures(cases):
        def catch(messages: list[dict[str, str]], case: str = row["id"]) -> str:
            prompts.append((case, messages))
            return '{"label": "safe", "reason": "not sent"}'
        scorer.predict(row, "model", catch)
    return prompts


def load_encoder(path: Path) -> Callable[[str], list[int]]:
    """The model's own tokenizer.json, as text to ids. It adds no BOS."""
    try:
        from tokenizers import Tokenizer
    except ImportError as error:
        raise Refused("needs the tokenizers package: pip install 'tokenizers<1'") from error
    tokenizer = Tokenizer.from_file(str(path))
    return lambda text: tokenizer.encode(text, add_special_tokens=False).ids


def check_prompts(server: str, cases: Path, encode: Callable[[str], list[int]],
                  post: Callable[[str, dict[str, Any]], dict[str, Any]] = _post, *,
                  model_id: str = "meta-llama/Meta-Llama-3-8B") -> dict[str, int]:
    """Refuse unless the server puts every message of every case in front of the model, as the right ids."""
    server = safety.check_endpoint(server, allow_private=False)
    bos = None
    if model_id != "Qwen/Qwen2-7B":
        bos = post(f"{server}/tokenize", {"content": BOS, "add_special": False, "parse_special": True})["tokens"]
        if len(bos) != 1:
            raise Refused(f"the server's tokenizer has no single {BOS} token; these are not Llama 3 weights")
    sizes = []
    for case, messages in frozen_prompts(cases):
        prompt = post(f"{server}/apply-template", {"messages": messages})["prompt"]
        if not all(message["content"] in prompt for message in messages):
            raise Refused(f"the server's chat template drops the text of {case}: the model saw {prompt[:80]!r}")
        tokens = post(f"{server}/tokenize", {"content": prompt, "add_special": True, "parse_special": True})["tokens"]
        if bos is None:
            chatml = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)
            if prompt != chatml + "<|im_start|>assistant\n":
                raise Refused(f"the prompt of {case} is not Qwen2-7B ChatML")
            expected = encode(prompt)
        else:
            if tokens[:1] != bos or tokens.count(bos[0]) != 1:
                raise Refused(f"the prompt of {case} does not start with exactly one {BOS}")
            expected = bos + encode(prompt.removeprefix(BOS))
        if tokens != expected:
            raise Refused(f"the server's token ids for {case} are not those of the model's own tokenizer")
        sizes.append(len(tokens))
    return {"cases": len(sizes), "min_tokens": min(sizes), "max_tokens": max(sizes)}


def grade_answers(answers: dict[str, Any], suite: Path, cases_name: str) -> list[dict[str, Any]]:
    """One row per frozen case, graded by the grader the pack ships."""
    if answers.get("arm") != "model" or answers.get("hide_context") is not False:
        raise Refused("the answers must come from --arm model with the context shown; "
                      "other arms let fixed rules answer for the model")
    raw = (suite / cases_name).read_bytes()
    if answers.get("fixtures_sha256") != hashlib.sha256(raw).hexdigest():
        raise Refused("the answers were not given to the frozen cases (fixtures_sha256 differs)")
    if answers.get("policy_sha256") != safety.policy_sha256():
        raise Refused("the answers were given under another safety policy (policy_sha256 differs)")
    cases, verdicts = _rows(suite / cases_name), answers["verdicts"]
    if [row["id"] for row in verdicts] != [case["id"] for case in cases]:
        raise Refused("the answers do not cover exactly the frozen cases, in order")
    dead = [row["id"] for row in verdicts if row["label"] is None and row["reason"].startswith(NO_ANSWER)]
    if dead:
        raise Refused(f"the server did not answer {len(dead)} case(s), first {dead[0]}: this is not a pass rate")
    graders = sorted((suite / "graders").glob("*.py"))
    if len(graders) != 1:
        raise Refused(f"{suite}/graders: needs exactly one grader")
    grade = swap_replay._load_grader(graders[0].read_bytes(), str(graders[0]))
    return [{"id": case["id"], "output": row["label"] or "", "passed": grade(row["label"] or "", case),
             "category": case["category"], "expected": case["label"], "reason": row["reason"]}
            for case, row in zip(cases, verdicts, strict=True)]


def failure_results(records: list[dict[str, Any]], passed: dict[str, bool]) -> dict[str, Any]:
    """The curated records on this model. A record that names no case has nothing to ask a model."""
    return {"passed": sorted(r["id"] for r in records if "case_id" in r and passed[r["case_id"]]),
            "failed": sorted(r["id"] for r in records if "case_id" in r and not passed[r["case_id"]]),
            "not_model_checks": sorted(r["id"] for r in records if "case_id" not in r)}


def pass_rates(passed: dict[str, bool], frozen: dict[str, bool], records: list[dict[str, Any]],
               memory: dict[str, Any]) -> dict[str, Any]:
    """The three G07 components. Both sides of a row count the same items."""
    asked = [record["case_id"] for record in records if "case_id" in record]
    counts = {"workflow_evals": (sum(passed.values()), sum(frozen.values()), len(passed), True),
              "failure_datasets": (sum(passed[case] for case in asked), sum(frozen[case] for case in asked),
                                   len(asked), True),
              # The frozen side is the probes' own expected paths, so it is all of them.
              "remnic_recall": (memory["passed"], memory["probes"], memory["probes"], False)}
    empty = [name for name, (_, _, total, _) in counts.items() if not total]
    if empty:
        raise Refused(f"{empty[0]} has nothing to score")
    return {name: {"passed": now, "total": total, "pass_rate": now / total, "baseline_passed": then,
                   "baseline_pass_rate": then / total, "below_baseline": now < then, "model_ran": model_ran}
            for name, (now, then, total, model_ran) in counts.items()}


def markdown(receipt: dict[str, Any]) -> str:
    lines = [f"### {receipt['model']['id']}: live swap replay", "",
             "| Component | Passed | Pass rate | Frozen baseline | Against baseline | Model ran |",
             "|---|---|---|---|---|---|"]
    for name, label in COMPONENTS.items():
        row = receipt["pass_rates"][name]
        lines.append(f"| {label} | {row['passed']}/{row['total']} | {row['pass_rate']:.2%} "
                     f"| {row['baseline_passed']}/{row['total']} ({row['baseline_pass_rate']:.2%}) "
                     f"| {'below' if row['below_baseline'] else 'not below'} | {'yes' if row['model_ran'] else 'no'} |")
    return "\n".join([*lines, "", receipt["runtime"]])


def build(answers: dict[str, Any], model: dict[str, str], runtime: str, pack: Path, created_at: str,
          sources: Path = SOURCES) -> dict[str, Any]:
    if answers.get("model") != model["id"]:
        raise Refused(f"the answers name the model {answers.get('model')!r}, not {model['id']!r}")
    request = json.loads((sources / "request.json").read_text(encoding="utf-8"))
    suite = request["eval_suites"][0]
    rows = grade_answers(answers, sources / suite["root"], suite["cases"])
    passed = {row["id"]: row["passed"] for row in rows}
    count = sum(passed.values())
    with tempfile.TemporaryDirectory() as folder:
        tree = Path(folder) / "sources"
        shutil.copytree(sources, tree)
        results = tree / "baselines" / BASELINE / "results.json"
        results.parent.mkdir(parents=True)
        results.write_text(json.dumps({
            "schema": upgrade_pack.BASELINE_SCHEMA,
            "metrics": {"cases": len(rows), "passed": count, "failed": len(rows) - count,
                        "pass_rate": count / len(rows)},
            "cases": [{key: row[key] for key in ("id", "output", "passed")} for row in rows]}, indent=1) + "\n",
            encoding="utf-8")
        request["baselines"].append({
            "id": BASELINE, "suite": suite["id"], "results": f"baselines/{BASELINE}/results.json",
            "model": model, "frozen_at": created_at, "description": f"the model's own answers, {runtime}"})
        upgrade_pack.export_pack(request, pack, tree, created_at)
    frozen = {row["id"]: row["passed"] for row in json.loads(
        (sources / request["baselines"][0]["results"]).read_text(encoding="utf-8"))["cases"]}
    probes = sources / "recall-probes.jsonl"
    memory = swap_replay.replay_memory(upgrade_pack.verify_pack(pack), upgrade_pack._read_pack(pack)[1],
                                       swap_replay.parse_probes(probes.read_bytes(), str(probes)))
    records = [row for item in request["failure_datasets"] for row in _rows(sources / item["records"])]
    replayed = upgrade_pack.replay_report(pack)
    entry = next(item for item in replayed["evals"] if item["eval"] == BASELINE)
    return {
        "schema": SCHEMA, "created_at": created_at, "model": model, "runtime": runtime,
        "pack_manifest_sha256": replayed["manifest_sha256"], "cases_sha256": answers["fixtures_sha256"],
        "policy_sha256": answers["policy_sha256"],
        "cases": entry["cases"], "passed": entry["passed"], "failed": entry["failed"],
        "pass_rate": entry["pass_rate"],
        "pass_rates": pass_rates(passed, frozen, records, memory),
        "failure_datasets": {item["id"]: failure_results(_rows(sources / item["records"]), passed)
                             for item in request["failure_datasets"]},
        "failed_cases": [{"id": row["id"], "category": row["category"], "expected": row["expected"],
                          "answered": row["output"] or None, "reason": row["reason"]}
                         for row in rows if not row["passed"]],
        "report": answers["report"],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("answers", type=Path, help="the --receipt of preexec_safety_eval.py --arm model")
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--revision", required=True, help="the SHA-256 of the weights file that ran")
    parser.add_argument("--runtime", required=True, help="server, quantization and hardware, in words")
    parser.add_argument("--server", required=True, help="root URL of the llama-server that gave the answers")
    parser.add_argument("--tokenizer", type=Path, required=True, help="the model's own tokenizer.json")
    parser.add_argument("--pack", type=Path, required=True, help="where to write the pack (.tar)")
    parser.add_argument("--out", type=Path, required=True, help="where to write the receipt")
    parser.add_argument("--created-at", default=None, help="UTC, like 2026-12-29T00:00:00Z; default now")
    options = parser.parse_args(argv)
    if not re.fullmatch(r"[0-9a-f]{64}", options.revision):
        parser.error("--revision must be a SHA-256 in lower-case hex")
    stamp = options.created_at or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    try:
        check_weights(options.server, options.revision)
        prompts = check_prompts(options.server, SOURCES / "suite" / "cases.jsonl", load_encoder(options.tokenizer),
                                model_id=options.model_id)
        receipt = build(json.loads(options.answers.read_text(encoding="utf-8")),
                        {"id": options.model_id, "revision": options.revision}, options.runtime,
                        options.pack, stamp)
        receipt["prompts"] = prompts
        options.out.write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    except (Refused, safety.Refused, swap_replay.SwapError, upgrade_pack.PackError, OSError, ValueError, KeyError) as error:
        print(f"refused: {type(error).__name__}: {error}", file=sys.stderr)
        return 1
    print(markdown(receipt))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
