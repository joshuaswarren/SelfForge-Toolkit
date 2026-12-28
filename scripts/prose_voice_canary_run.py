#!/usr/bin/env python3
"""Run the 20-prompt prose-voice canary on one named checkpoint and write the graded report.

    python3 scripts/prose_voice_canary_run.py --endpoint http://127.0.0.1:8080/v1 --model NAME \\
        --checkpoint-name "SelfForge-35B Gen-8.1" --checkpoint-repo joshuaswarren/SelfForge-35B \\
        --checkpoint-commit 40-HEX --weights model.gguf --weights-sha256 64-HEX --out-dir out/

Every prompt in ``data/prose_voice_canary_v1.jsonl`` is asked once, at temperature 0, with the voice contract as the
system prompt. The grader is deterministic, and the contract tells the model every rule it is graded on. A sample
passes only if every check passes. ``flesch`` is recorded and not graded.

The run refuses to start unless the weights file has the given SHA-256 and the server says it loaded a file of that
name, so the report cannot name a checkpoint that did not write the samples.

Output
    results.jsonl   one row per prompt; ``scripts/prose_voice_canary.py`` and ``promote_flagship.py`` read it
    report.json     checkpoint, per-prompt pass or fail, and ``retention_score`` (passed / total). The score is
                    absolute: it does not compare the checkpoint with its base model.

A request that fails is written as ``"passed": null``, which counts against the score. Nothing is retried.
Exit status: 0 the checkpoint is at or above the shared threshold; 1 below it; 2 bad input. Stdlib only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
import urllib.request
from collections.abc import Mapping
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from selfforge import eval_signal  # noqa: E402

RUN_SCHEMA = "selfforge-prose-voice-canary-run/1"
PROMPTS = ROOT / "data" / "prose_voice_canary_v1.jsonl"
MODES = ("article", "email", "report", "slack", "social", "update")
MAX_MEAN_SENTENCE_WORDS = 20
SAMPLING = {"temperature": 0, "seed": 17, "max_tokens": 1500}

# Whole words, with their inflections. Source: the hard rules of voice-guard 1.5.0.
BANNED = (
    r"delv(?:e|es|ed|ing)", r"leverag(?:e|es|ed|ing)", r"seamless(?:ly)?", r"elevat(?:e|es|ed|ing)",
    r"unlock(?:s|ed|ing)?", r"unleash(?:es|ed|ing)?", r"game[- ]chang(?:er|ers|ing)", r"deep[- ]dives?",
    r"tapestr(?:y|ies)", r"landscapes?", r"testaments?", r"crucial(?:ly)?", r"showcas(?:e|es|ed|ing)",
    r"empower(?:s|ed|ing|ment)?", r"cutting[- ]edge", r"transformative", r"synerg(?:y|ies|istic)", r"journeys?",
    r"meticulous(?:ly)?", r"furthermore", r"moreover", r"in conclusion", r"boasts?", r"vibrant", r"intricate(?:ly)?",
    r"garner(?:s|ed|ing)?", r"foster(?:s|ed|ing)?", r"embark(?:s|ed|ing)?", r"spearhead(?:s|ed|ing)?",
    r"underscor(?:e|es|ed|ing)", r"(?:it's|it is) not just about",
)
BANNED_RE = re.compile(r"\b(?:" + "|".join(BANNED) + r")\b", re.IGNORECASE)
DASH_RE = re.compile("[\u2013\u2014]")
EMOJI_RE = re.compile("[\U0001F000-\U0001FAFF\u2600-\u27BF\u2B50\u2B55\uFE0F]")
HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s+(.*?)\s*#*$")
INLINE_HEADER_RE = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+(?:\*\*|__)[^*_]+(?::(?:\*\*|__)|(?:\*\*|__)\s*:)")
LIST_MARK_RE = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+")
FIGURE_RE = re.compile(r"\d[\d,]*(?:\.\d+)?")
WORD_RE = re.compile(r"[A-Za-z0-9]+(?:['\u2019.-][A-Za-z0-9]+)*")
FORMAL_CLOSE_RE = re.compile(
    r"^(?:(?:all the |my )?best(?: regards| wishes)?|(?:kind |warm )?regards|sincerely|cheers|yours(?: truly)?|"
    r"warmly|respectfully|thank you|many thanks)[,.!]?$", re.IGNORECASE)

CONTRACT = """You write as Josh, a founder who runs a software company. Follow every rule.

- Never use an em dash or an en dash. Use commas, periods, parentheses or a colon.
- No emoji.
- Never use these words, in any form: delve, leverage, seamless, elevate, unlock, unleash, game-changer, deep dive, \
tapestry, landscape, testament, crucial, showcase, empower, cutting-edge, transformative, synergy, journey, \
meticulous, furthermore, moreover, in conclusion, boast, vibrant, intricate, garner, foster, embark, spearhead, \
underscore, "it's not just about".
- Headings are in sentence case. Do not write list items that start with a bold label.
- Keep the average sentence under 20 words. Use short, common words and the active voice.
- Use only the facts you are given. Never add a figure in digits that is not in the request.
- Open with the point. Do not close with a summary.
- End an email with "-Josh", with "Thanks!", or with no sign-off. Never use any other sign-off.
- Reply with the finished text only."""


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(1 << 22):
            h.update(block)
    return h.hexdigest()


def load_prompts(path: Path) -> list[dict[str, Any]]:
    prompts = eval_signal.read_jsonl(path)
    seen: set[str] = set()
    for n, row in enumerate(prompts, 1):
        if not {"id", "mode", "min_words", "max_words", "required", "prompt"} <= set(row):
            raise ValueError(f"prompts: row {n} lacks a field")
        if row["mode"] not in MODES:
            raise ValueError(f"prompts: {row['id']}: unknown mode {row['mode']!r}")
        if row["id"] in seen:
            raise ValueError(f"prompts: {row['id']} repeats")
        seen.add(row["id"])
    if not prompts:
        raise ValueError("prompts: empty")
    return prompts


def body_lines(text: str) -> list[str]:
    """The prose lines: no headings, subject line, list marks, markup or sign-off."""
    out = []
    for line in text.splitlines():
        if HEADING_RE.match(line) or re.match(r"^\W*subject\s*:", line, re.IGNORECASE):
            continue
        line = re.sub(r"[*_`]", "", LIST_MARK_RE.sub("", line)).strip()
        if line and line.lower() not in ("-josh", "thanks!"):
            out.append(line)
    return out


def sentences(text: str) -> list[str]:
    parts = [s for line in body_lines(text) for s in re.split(r"(?<=[.!?])[\"')\u201d\u2019]*\s+", line)]
    return [s for s in parts if WORD_RE.search(s)]


def flesch(text: str) -> float | None:
    """Reading ease with an estimated syllable count."""
    sents = sentences(text)
    words = [w for s in sents for w in WORD_RE.findall(s)]
    if not words:
        return None
    syllables = sum(max(1, len(re.findall(r"[aeiouy]+", re.sub(r"e$", "", w.lower())))) for w in words)
    return round(206.835 - 1.015 * len(words) / len(sents) - 84.6 * syllables / len(words), 1)


def figures(text: str) -> set[str]:
    return {m.replace(",", "") for m in FIGURE_RE.findall(text)}


def is_title_case(heading: str) -> bool:
    """Every longer word after the first is capitalized, and there are at least two of them."""
    rest = [w for w in WORD_RE.findall(heading)[1:] if len(w) > 3]
    return len(rest) >= 2 and all(w[0].isupper() for w in rest)


def bad_sign_off(text: str) -> bool:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines or any(FORMAL_CLOSE_RE.match(line) for line in lines[-3:]):
        return True
    return lines[-1] not in ("-Josh", "Thanks!") and lines[-1][-1] not in ".?!"


def grade(prompt: Mapping[str, Any], text: str, finish_reason: str | None) -> dict[str, Any]:
    """Grade one sample. ``failures`` maps each failed check to what broke it; empty means pass."""
    failures: dict[str, Any] = {}
    sents = sentences(text)
    words = sum(len(WORD_RE.findall(line)) for line in body_lines(text))
    mean = words / len(sents) if sents else 0.0
    if finish_reason != "stop":
        failures["finished"] = finish_reason
    if not prompt["min_words"] <= words <= prompt["max_words"]:
        failures["length"] = f"{words} words, allowed {prompt['min_words']} to {prompt['max_words']}"
    low = text.lower()
    if missing := [group for group in prompt["required"] if not any(fact in low for fact in group)]:
        failures["required_facts"] = missing
    if n := len(DASH_RE.findall(text)):
        failures["dash"] = n
    if n := len(EMOJI_RE.findall(text)):
        failures["emoji"] = n
    if hits := sorted({m.lower() for m in BANNED_RE.findall(text.replace("\u2019", "'"))}):
        failures["banned_words"] = hits
    if heads := [m.group(1) for line in text.splitlines() if (m := HEADING_RE.match(line)) and is_title_case(m.group(1))]:
        failures["title_case_heading"] = heads
    if n := sum(bool(INLINE_HEADER_RE.match(line)) for line in text.splitlines()):
        failures["bold_label_list"] = n
    if mean >= MAX_MEAN_SENTENCE_WORDS:
        failures["sentence_length"] = round(mean, 1)
    unlisted = "\n".join(LIST_MARK_RE.sub("", line) for line in text.splitlines())
    if extra := sorted(figures(unlisted) - figures(prompt["prompt"])):
        failures["invented_figures"] = extra
    if prompt["mode"] == "email" and bad_sign_off(text):
        failures["sign_off"] = (text.strip().splitlines() or [""])[-1]
    return {"passed": not failures, "failures": failures, "words": words,
            "mean_sentence_words": round(mean, 1), "flesch": flesch(text)}


def http_json(url: str, body: Mapping[str, Any] | None = None, timeout: float = 900) -> dict[str, Any]:
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as reply:
        return json.load(reply)


def ask(endpoint: str, model: str, prompt: Mapping[str, Any]) -> tuple[str, str | None]:
    reply = http_json(endpoint.rstrip("/") + "/chat/completions", {
        "model": model, **SAMPLING, "chat_template_kwargs": {"enable_thinking": False},
        "messages": [{"role": "system", "content": CONTRACT},
                     {"role": "user", "content": f"Format: {prompt['mode']}.\n{prompt['prompt']}"}]})
    choice = reply["choices"][0]
    return choice["message"].get("content") or "", choice.get("finish_reason")


def run(endpoint: str, model: str, prompts: list[dict[str, Any]], out: Path) -> list[dict[str, Any]]:
    rows = []
    with out.open("x", encoding="utf-8") as f:  # never overwrite graded rows
        for prompt in prompts:
            row: dict[str, Any] = {"id": prompt["id"], "mode": prompt["mode"], "model": model}
            start = time.monotonic()
            try:
                text, finish = ask(endpoint, model, prompt)
            except (OSError, ValueError, KeyError, IndexError) as e:
                row |= {"passed": None, "error": f"{type(e).__name__}: {e}"}
            else:
                row |= grade(prompt, text, finish) | {"finish_reason": finish, "text": text}
            row["seconds"] = round(time.monotonic() - start, 1)
            rows.append(row)
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            print(f"{row['id']}: {row['passed']} {row.get('failures') or row.get('error') or ''}", file=sys.stderr)
    return rows


def build_report(rows: list[dict[str, Any]], metadata: Mapping[str, Any]) -> dict[str, Any]:
    score = eval_signal.prose_voice_canary_report(rows)
    counts: dict[str, int] = {}
    for row in rows:
        for check in row.get("failures") or {}:
            counts[check] = counts.get(check, 0) + 1
    return {
        "schema": RUN_SCHEMA, "metadata": dict(metadata), "retention_score": score["pass_rate"], "summary": score,
        "failed_checks": dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))),
        "prompts": [{"id": r["id"], "passed": r["passed"], "failures": r.get("failures"), "error": r.get("error")}
                    for r in rows],
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run the prose-voice canary on one named checkpoint")
    ap.add_argument("--endpoint", required=True, help="OpenAI-compatible root, for example http://127.0.0.1:8080/v1")
    ap.add_argument("--model", required=True)
    ap.add_argument("--checkpoint-name", required=True)
    ap.add_argument("--checkpoint-repo", required=True)
    ap.add_argument("--checkpoint-commit", required=True, help="full 40-character commit hash")
    ap.add_argument("--weights", type=Path, required=True, help="the file the server loaded")
    ap.add_argument("--weights-sha256", required=True, help="the published SHA-256 of that file")
    ap.add_argument("--prompts", type=Path, default=PROMPTS)
    ap.add_argument("--toolkit-commit", required=True, help="commit that holds the prompts and this grader")
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args(argv)
    for name, value in (("--checkpoint-commit", args.checkpoint_commit), ("--toolkit-commit", args.toolkit_commit)):
        if not re.fullmatch(r"[0-9a-f]{40}", value):
            ap.error(f"{name} must be a full 40-character hash")
    try:
        prompts = load_prompts(args.prompts)
        actual = sha256(args.weights)
        if actual != args.weights_sha256:
            raise ValueError(f"weights: SHA-256 is {actual}, expected {args.weights_sha256}")
        props = http_json(args.endpoint.rstrip("/").removesuffix("/v1") + "/props", timeout=30)
        served = Path(str(props.get("model_path", ""))).name
        if served != args.weights.name:
            raise ValueError(f"the server loaded {served!r}, not {args.weights.name!r}")
        args.out_dir.mkdir(parents=True, exist_ok=True)
        started = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        rows = run(args.endpoint, args.model, prompts, args.out_dir / "results.jsonl")
    except (OSError, ValueError) as e:
        ap.error(str(e))
    report = build_report(rows, {
        "checkpoint": {"name": args.checkpoint_name, "repo": args.checkpoint_repo, "commit": args.checkpoint_commit,
                       "file": args.weights.name, "sha256": actual},
        "toolkit_commit": args.toolkit_commit, "prompts_file": args.prompts.name,
        "prompts_sha256": sha256(args.prompts), "grader_sha256": sha256(Path(__file__)),
        "sampling": {**SAMPLING, "enable_thinking": False, "samples_per_prompt": 1},
        "server_build": props.get("build_info"), "started_at": started,
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    })
    (args.out_dir / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"retention_score": report["retention_score"], **report["summary"]}, indent=2))
    return 0 if report["summary"]["healthy"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
