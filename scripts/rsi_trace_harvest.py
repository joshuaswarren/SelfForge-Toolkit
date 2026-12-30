#!/usr/bin/env python3
"""Local trace harvest for the three-model RSI loop (Goal G43).

``selfforge.rsi.MODELS`` names the loop's three models: 30B-Dense, 35B and 12B-Dense. This tool asks each
one where it is served locally (an OpenAI-compatible ``/v1`` endpoint) and appends one RSI-3 attempt row per
request to a JSONL file: the shape ``trace_verifier.py``, ``role_lora --rsi`` and ``clean_trace_loader.py
--rsi`` read. The answer is also written as ``response``, so the same file loads as inference pairs
(``clean_trace_loader.py --inference``) and ``replay_curator.py`` keeps it as general replay: the curator reads
``response`` from a row that has no verdict.

The harvester runs no verifier, so it writes no ``verdict``: in this format a ``pass`` means a verifier passed
the candidate. ``finish_reason`` and ``usage`` are copied from the reply and never filled in. A row that would
not clear the local trace verifier (no answer, a blank answer) or that carries secret-shaped text is not
written; it is counted under ``dropped``.

Which model answered is checked twice: ``GET /models`` must name one model whose id names the slug
(``selfforge-30b-dense-gen7`` names ``30B-Dense``; ``selfforge-135b-gen6`` does not name ``35B``), and every
reply's ``model`` must be that id. A front door that renames the model takes ``served_as``. Anything else
refuses the run before a row is written.

    python3 scripts/rsi_trace_harvest.py collect --out traces.jsonl \\
        --serve 30B-Dense=http://127.0.0.1:8231/v1 --serve 35B=http://127.0.0.1:8235/v1
    python3 scripts/rsi_trace_harvest.py collect --config configs/rsi-trace-harvest.json --out traces.jsonl
    python3 scripts/rsi_trace_harvest.py verify traces.jsonl
    python3 scripts/rsi_trace_harvest.py corpus --out-dir corpus traces.jsonl

``collect`` resumes: a (model, prompt) pair that already has a row in the file is not asked again, and a file
that holds rows of one model from another server is refused rather than mixed. ``verify`` runs the local trace
verifier over the files and counts rows per model; it passes only when no row has a finding and every model in
``--models`` (default: all three) has more than zero rows.

``corpus`` is the training trigger's input: it verifies the files, then writes one Gen-6 corpus per model under
``<out-dir>/<model>/`` from that model's own rows. ``train.jsonl`` holds the replay rows ``replay_curator.py``
keeps (its gate drops a cut-off answer or a loop, counted under ``dropped``); ``rl_prompts.jsonl`` holds the
prompts of the kept traces with ``verifier.kind`` ``none``, because the harvest is not graded and Stage-2 RL
has nothing to verify yet. The scheduled Colab G4 trigger hands each corpus to ``colab_g4_notebook.py`` and the
Fireworks trigger names the same files as the dataset of the next RSI iteration. A model without a kept row is
``ok`` false and nothing is written; two proposer names behind one model's rows are refused.

A failed request, or a reply without the shape of a chat completion, is counted under ``errors`` and never
written; five in a row refuse the run.

Exit 0 done, 1 incomplete (a model without a row or a kept row, or a finding), 44 refused (bad arguments, another
model answered, a damaged file). One JSON object on stdout. Stdlib only.

Limits: the model is what the server says it is; this tool cannot check which weights answered. An answer is
not checked for being right.
"""
from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
import re
import shutil
import sys
import tempfile
import time
import urllib.parse
import urllib.request
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import commontraces_watch as privacy  # noqa: E402
import replay_curator as curator  # noqa: E402
import trace_verifier as tv  # noqa: E402
from selfforge import rsi  # noqa: E402

SCHEMA = "selfforge-rsi-trace-harvest/1"
REFUSE = 44
MAX_ERRORS = 5  # in a row
MODELS = rsi.MODELS
CONFIG_KEYS = ("endpoint", "served_as", "proposer_model", "proposer_quant")
# General prompts, two per topic of the general replay log. None of them is kernel work, so a kept answer is
# general replay rather than a kernel answer without a verifier.
PROMPTS: tuple[dict[str, str], ...] = (
    {"id": "coding-1", "topic": "coding",
     "prompt": "Write a Python function that returns the n-th Fibonacci number using iteration, with a docstring."},
    {"id": "coding-2", "topic": "coding",
     "prompt": "Explain the difference between a list and a tuple in Python, and when to use each."},
    {"id": "reasoning-1", "topic": "reasoning",
     "prompt": "A train leaves a station at 3:15 pm travelling at 80 km/h. A second train leaves the same station at"
               " 4:00 pm at 100 km/h on the same track. At what time does the second train catch up? Show the reasoning."},
    {"id": "reasoning-2", "topic": "reasoning",
     "prompt": "Three switches outside a room control three bulbs inside it. You may enter the room only once. How do"
               " you tell which switch controls which bulb?"},
    {"id": "instruction-1", "topic": "instruction",
     "prompt": "Summarize the water cycle in five sentences for a ten-year-old."},
    {"id": "instruction-2", "topic": "instruction",
     "prompt": "Write a short, friendly message to a colleague asking them to review a pull request by Friday."},
)
Asker = Callable[[str, Mapping[str, Any]], dict[str, Any]]
Lister = Callable[[str], Sequence[str]]
# What a request can raise without the server being wrong about which model it is: the transport, a reply
# that is not JSON, and a reply without the shape of a chat completion.
REQUEST_ERRORS = (OSError, ValueError, LookupError, TypeError, AttributeError, http.client.HTTPException)


class Refused(ValueError):
    """The arguments, the file or the server are not what was asked for."""


@dataclass(frozen=True)
class Target:
    """One model of the loop and where it is served."""
    slug: str
    endpoint: str
    served_as: str | None = None  # the id the server reports; discovered and checked against the slug when None
    proposer_model: str | None = None  # the name the rows carry; SelfForge-<slug> when None
    proposer_quant: str | None = None  # recorded when known, never guessed

    @property
    def proposer(self) -> str:
        return self.proposer_model or f"SelfForge-{self.slug}"

    @property
    def where(self) -> str:
        return safe_endpoint(self.endpoint)


# ---- which model answered --------------------------------------------------------------


def names_slug(slug: str, model_id: str) -> bool:
    """Whether a model id names a slug. ``selfforge-30b-dense-gen7`` and ``SelfForge-30B-Dense-Gen7`` name
    ``30B-Dense``; ``selfforge-135b-gen6`` does not name ``35B``, and no 35B id names ``12B-Dense``."""
    return re.search(rf"(?<![a-z0-9]){re.escape(slug.lower())}(?![a-z0-9])", model_id.lower()) is not None


def safe_endpoint(endpoint: str) -> str:
    """The endpoint without user info, query or fragment, so a key in the URL never reaches a trace."""
    parts = urllib.parse.urlsplit(endpoint)
    host = parts.hostname or ""
    if ":" in host:
        host = f"[{host}]"
    return urllib.parse.urlunsplit((parts.scheme, f"{host}:{parts.port}" if parts.port else host, parts.path, "", ""))


def served_id(target: Target, listed: Sequence[str]) -> str:
    """The id the server reports for ``target``, after checking that it names the slug."""
    if target.served_as is not None:
        if target.served_as not in listed:
            raise Refused(f"{target.slug}: {target.served_as!r} is not served at {target.where}: {sorted(listed)}")
        ident = target.served_as
    elif len(listed) == 1:
        ident = listed[0]
    else:
        raise Refused(f"{target.slug}: {target.where} lists {len(listed)} models {sorted(listed)}; pass served_as")
    if not names_slug(target.slug, ident):
        raise Refused(f"{target.slug}: the server at {target.where} answers as {ident!r}, which does not name it")
    return ident


# ---- over HTTP -------------------------------------------------------------------------


def _json(endpoint: str, path: str, body: Mapping[str, Any] | None, timeout: float) -> dict[str, Any]:
    request = urllib.request.Request(f"{endpoint.rstrip('/')}/{path}",
                                     data=None if body is None else json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as reply:
        return json.load(reply)


def list_models(endpoint: str, timeout: float) -> list[str]:
    return [str(model["id"]) for model in _json(endpoint, "models", None, timeout)["data"]]


def ask(endpoint: str, body: Mapping[str, Any], timeout: float) -> dict[str, Any]:
    return _json(endpoint, "chat/completions", body, timeout)


# ---- rows -------------------------------------------------------------------------------


def seed_of(slug: str, prompt_id: str) -> int:
    return int(hashlib.sha256(f"{slug}:{prompt_id}".encode()).hexdigest()[:7], 16)


def trace_row(target: Target, prompt: Mapping[str, str], reply: Mapping[str, Any], *, sampling: Mapping[str, Any],
              seed: int, started: float, elapsed: float) -> dict[str, Any]:
    """The RSI-3 attempt row of one request. Every server field is copied; a missing one stays None."""
    choice = reply["choices"][0]
    message = choice["message"]
    answer = message.get("content")
    digest = hashlib.sha256(json.dumps([target.slug, prompt["id"], answer], ensure_ascii=False).encode()).hexdigest()
    row: dict[str, Any] = {
        "schema": SCHEMA, "trace_id": f"{target.slug}-{prompt['id']}-{digest[:10]}", "task_id": prompt["id"],
        "prompt": prompt["prompt"], "source": answer, "response": answer,
        "proposer_model": target.proposer, "turn": 1,
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(started)) + f".{int(started % 1 * 1e6):06d}Z",
        "elapsed_s": round(elapsed, 2),
        "meta": {"model_slug": target.slug, "served_model": reply.get("model"), "endpoint": target.where,
                 "finish_reason": choice.get("finish_reason"), "usage": reply.get("usage"),
                 "topic": prompt.get("topic"), "sampling": {**sampling, "seed": seed}},
    }
    if target.proposer_quant:
        row["proposer_quant"] = target.proposer_quant
    if message.get("reasoning_content"):
        row["reasoning_content"] = message["reasoning_content"]
    if reply.get("system_fingerprint"):
        row["system_fingerprint"] = reply["system_fingerprint"]
    return row


def row_problem(row: Mapping[str, Any]) -> str | None:
    """Why a row is not written, or None. A written row always clears the local trace verifier."""
    answer = row["source"]
    if not isinstance(answer, str):
        return "no answer in the reply"
    if not answer.strip():
        return "empty answer"
    findings = tv.rsi_findings(row, "row")
    if findings:  # cannot happen to a row without a verdict; the backstop stays
        return f"verifier: {findings[0]['code']}: {findings[0]['detail']}"
    if privacy.scan_text(f"{row['prompt']}\n{answer}"):
        return "private data"
    return None


def slug_of(row: Mapping[str, Any]) -> str | None:
    """The loop model a row belongs to: ``meta.model_slug`` when the harvester wrote it, else the one model
    the proposer name names."""
    meta = row.get("meta") if isinstance(row.get("meta"), Mapping) else {}
    if meta.get("model_slug") in MODELS:
        return meta["model_slug"]
    proposer = row.get("proposer_model")
    if isinstance(proposer, str):
        hits = [model for model in MODELS if names_slug(model, proposer)]
        if len(hits) == 1:
            return hits[0]
    return None


def finish_reason(row: Mapping[str, Any]) -> Any:
    return row["meta"].get("finish_reason") if isinstance(row.get("meta"), Mapping) else None


def answered(out: Path) -> dict[tuple[str, str], str | None]:
    """(model, prompt id) -> the server that answered it, for every row already in ``out``.

    Only rows this tool wrote are accepted, so a log of the loop is never appended to. A file that ends in a
    half line, or holds a damaged row, is refused instead of guessed at.
    """
    if not out.exists():
        return {}
    data = out.read_bytes()
    if data and not data.endswith(b"\n"):
        raise Refused(f"{out} ends in a half line; repair it before collecting into it again")
    done: dict[tuple[str, str], str | None] = {}
    for line, row in tv.jsonl_rows(data, str(out)):
        meta = row.get("meta") if isinstance(row.get("meta"), Mapping) else {}
        served = meta.get("served_model")
        if row.get("schema") != SCHEMA or meta.get("model_slug") not in MODELS or not isinstance(row.get("task_id"), str):
            raise Refused(f"{out}:{line}: not a row this tool wrote; give a new --out")
        key = (meta["model_slug"], row["task_id"])
        served = served if isinstance(served, str) else None
        if key in done and done[key] != served:
            raise Refused(f"{out}:{line}: {key[0]} {key[1]!r} is answered by {done[key]!r} and by {served!r};"
                          f" give a new --out")
        done[key] = served
    return done


def file_counts(out: Path, models: Sequence[str]) -> dict[str, dict[str, Any]]:
    """Rows per model in the file, with their finish reasons."""
    rows: Counter[str] = Counter()
    reasons: dict[str, Counter[str]] = {model: Counter() for model in models}
    if out.exists():
        for _, row in tv.jsonl_rows(out.read_bytes(), str(out)):
            slug = slug_of(row)
            if slug in reasons:
                rows[slug] += 1
                reasons[slug][str(finish_reason(row))] += 1
    return {model: {"rows": rows[model], "finish_reasons": dict(reasons[model])} for model in models}


# ---- inputs -----------------------------------------------------------------------------


def read_prompts(path: Path | None, limit: int | None = None) -> list[dict[str, str]]:
    """The prompts to ask: the built-in set, or a JSONL file of ``id``/``prompt`` rows (``topic`` optional)."""
    rows = [dict(prompt) for prompt in PROMPTS] if path is None else [
        json.loads(line) for line in path.read_text().split("\n") if line.strip()]
    if limit is not None:
        if limit < 1:
            raise Refused("--limit must be positive")
        rows = rows[:limit]
    seen: set[str] = set()
    for row in rows:
        problem = prompt_problem(row, seen)
        if problem:
            raise Refused(f"{path}: {problem}" if path else problem)
    return rows


def prompt_problem(row: Any, seen: set[str]) -> str | None:
    """Why a prompt row cannot be asked, or None; a seen id is added to ``seen``."""
    if not isinstance(row, dict) or not isinstance(row.get("id"), str) or not row["id"].strip():
        return "every prompt needs a non-empty id"
    if not isinstance(row.get("prompt"), str) or not row["prompt"].strip():
        return f"prompt {row['id']!r} needs a non-empty prompt"
    if row["id"] in seen:
        return f"prompt id {row['id']!r} is used twice"
    seen.add(row["id"])
    if row.get("topic") is not None and not isinstance(row["topic"], str):
        return f"prompt {row['id']}: topic must be a string"
    return None


def read_config(path: Path) -> dict[str, Target]:
    """Targets from a JSON object keyed by model slug."""
    try:
        data = json.loads(path.read_text())
    except ValueError as error:
        raise Refused(f"{path}: not JSON: {error}") from None
    if not isinstance(data, dict):
        raise Refused(f"{path}: expected one JSON object keyed by model")
    targets: dict[str, Target] = {}
    for slug, spec in data.items():
        if slug not in MODELS:
            raise Refused(f"{path}: {slug!r} is not one of {MODELS}")
        if not isinstance(spec, dict) or set(spec) - set(CONFIG_KEYS) or not isinstance(spec.get("endpoint"), str) \
                or not spec["endpoint"].strip():
            raise Refused(f"{path}: {slug}: expected an object of {CONFIG_KEYS} with an endpoint")
        for key in CONFIG_KEYS[1:]:
            if spec.get(key) is not None and not isinstance(spec[key], str):
                raise Refused(f"{path}: {slug}: {key} must be a string")
        targets[slug] = Target(slug, spec["endpoint"], spec.get("served_as"), spec.get("proposer_model"),
                               spec.get("proposer_quant"))
    return targets


def parse_serve(items: Sequence[str]) -> dict[str, Target]:
    """``SLUG=ENDPOINT`` arguments, keyed by model. A model given twice is refused, not silently replaced."""
    targets: dict[str, Target] = {}
    for item in items:
        slug, sep, endpoint = item.partition("=")
        if not sep or slug not in MODELS or not endpoint.strip():
            raise Refused(f"--serve {item!r} must look like {MODELS[0]}=http://127.0.0.1:8000/v1")
        if slug in targets:
            raise Refused(f"--serve {slug} is given twice; keep one endpoint per model")
        targets[slug] = Target(slug, endpoint.strip())
    return targets


# ---- collect ----------------------------------------------------------------------------


def collect(targets: Sequence[Target], prompts: Sequence[Mapping[str, str]], out: Path, *, sampling: Mapping[str, Any],
            timeout: float, asker: Asker = ask, lister: Lister = list_models) -> dict[str, Any]:
    """Ask every target every prompt it has not answered and append the rows. One JSON summary.

    ``ok`` is true only when every target has more than zero rows in the file afterwards. ``asker`` and
    ``lister`` are the HTTP seams; the tests replace them. Nothing to ask is refused, never a vacuous pass.
    """
    if not targets or not prompts:
        raise Refused("nothing to collect: give at least one model and one prompt")
    done = answered(out)
    # Every server proves which model it serves before the file is touched.
    served = {target.slug: served_id(target, lister(target.endpoint, timeout)) for target in targets}
    dropped: Counter[str] = Counter()
    errors: Counter[str] = Counter()
    asked: Counter[str] = Counter()
    written: Counter[str] = Counter()
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a", encoding="utf-8") as fh:
        for target in targets:
            ident = served[target.slug]
            failed = 0
            for prompt in prompts:
                key = (target.slug, prompt["id"])
                if key in done:
                    if done[key] not in (None, ident):
                        raise Refused(f"{out} already holds {target.slug} rows answered by {done[key]!r}, not"
                                       f" {ident!r}; give a new --out")
                    continue
                seed = seed_of(*key)
                body = {"model": ident, "messages": [{"role": "user", "content": prompt["prompt"]}],
                        **sampling, "seed": seed}
                started = time.time()
                asked[target.slug] += 1
                try:
                    reply = asker(target.endpoint, body, timeout)
                    if not isinstance(reply, Mapping):
                        raise TypeError(f"the reply is {type(reply).__name__}, not an object")
                    if reply.get("model") != ident:
                        raise Refused(f"asked {ident} for {target.slug}, but {reply.get('model')!r} answered"
                                      f" {prompt['id']}")
                    row = trace_row(target, prompt, reply, sampling=sampling, seed=seed, started=started,
                                    elapsed=time.time() - started)
                except Refused:
                    raise
                except REQUEST_ERRORS as error:  # the transport, or a reply without choices/message: not written
                    errors[f"{type(error).__name__}: {error}"] += 1
                    failed += 1
                    if failed == MAX_ERRORS:
                        raise Refused(f"{MAX_ERRORS} requests in a row failed, the last with"
                                       f" {type(error).__name__}: {error}") from None
                    continue
                failed = 0
                problem = row_problem(row)
                if problem:
                    dropped[problem] += 1
                    continue
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                fh.flush()
                os.fsync(fh.fileno())
                done[key] = ident  # the same pair is not asked twice in one run either
                written[target.slug] += 1
    models = file_counts(out, [target.slug for target in targets])
    for target in targets:
        models[target.slug].update(served_model=served[target.slug], proposer_model=target.proposer,
                                   endpoint=target.where, asked_now=asked[target.slug], written_now=written[target.slug])
        if target.proposer_quant:
            models[target.slug]["proposer_quant"] = target.proposer_quant
    missing = [target.slug for target in targets if not models[target.slug]["rows"]]
    return {"schema": SCHEMA, "command": "collect", "ok": not missing, "missing": missing, "out": str(out),
            "sha256": hashlib.sha256(out.read_bytes()).hexdigest() if out.exists() else None,
            "models": models, "dropped": dict(dropped.most_common()), "errors": dict(errors.most_common())}


# ---- verify -----------------------------------------------------------------------------


def verify(paths: Sequence[Path], models: Sequence[str] = MODELS) -> dict[str, Any]:
    """Run the local trace verifier over the files and count rows per model.

    ``ok`` is true only when no row has a finding and every model in ``models`` has more than zero rows.
    """
    files: dict[str, str] = {}
    findings: list[dict[str, str]] = []
    counts: Counter[str] = Counter()
    reasons: dict[str, Counter[str]] = {model: Counter() for model in MODELS}
    unattributed = 0
    for path in paths:
        data = path.read_bytes()
        files[str(path)] = hashlib.sha256(data).hexdigest()
        for line, row in tv.jsonl_rows(data, str(path)):
            found = tv.rsi_findings(row, f"{path}:{line}")
            if found:
                findings.extend(found)
                continue
            slug = slug_of(row)
            if slug is None:
                unattributed += 1
                continue
            counts[slug] += 1
            reasons[slug][str(finish_reason(row))] += 1
    missing = [model for model in models if not counts[model]]
    return {"schema": SCHEMA, "command": "verify", "ok": not findings and not missing, "files": files,
            "models": {model: {"rows": counts[model], "finish_reasons": dict(reasons[model])} for model in models},
            "unattributed_rows": unattributed, "findings": findings, "missing": missing}


# ---- corpus ------------------------------------------------------------------------------

CORPUS_SCHEMA = "selfforge-rsi-trace-harvest-corpus/1"
# gen6_pipeline.py needs both shards under --corpus: Stage-1 SFT reads train.jsonl, Stage-2 RL reads rl_prompts.jsonl.
TRAIN, RL_PROMPTS = "train.jsonl", "rl_prompts.jsonl"
# The harvest runs no verifier, so nothing in it is graded. gen6_rl_dryrun.py reads ``verifier.kind`` and counts
# a row it cannot grade under ``no_verifier``; the kind says why instead of leaving the shard empty.
NO_VERIFIER = {"kind": "none", "reason": "the local trace harvest runs no verifier; attach one before Stage-2 RL"}


def iteration_after(rows: Iterable[Mapping[str, Any]]) -> int:
    """The RSI loop turn after the latest one the rows were harvested at (a row without ``turn`` counts as 1)."""
    turns = [row["turn"] for row in rows if type(row.get("turn")) is int]
    return (max(turns) if turns else 1) + 1


def proposer_of(rows: Sequence[Mapping[str, Any]], slug: str) -> str:
    """The one model name behind a model's rows: the base its next iteration trains.

    Two names mean two generations of the model are mixed (gen7 and gen8 of 30B-Dense), and which one the next
    iteration trains cannot be read off the file; that is refused, not guessed.
    """
    names = sorted({row["proposer_model"] for row in rows if isinstance(row.get("proposer_model"), str)})
    if len(names) != 1:
        raise Refused(f"{slug}: rows name {len(names)} proposer models {names}; harvest one generation per file")
    return names[0]


def rl_prompt_row(row: Mapping[str, Any], slug: str, proposer: str) -> dict[str, Any]:
    """The prompt of a kept trace in the shape ``gen6_rl_dryrun.py`` reads, with no verifier to grade a rollout."""
    meta = row.get("meta") if isinstance(row.get("meta"), Mapping) else {}
    return {"task_id": row["task_id"], "family": str(meta.get("topic") or "general"), "split": "train",
            "verifier": dict(NO_VERIFIER), "prompt": row["prompt"], "rollouts": {},
            "trace_id": row.get("trace_id"), "model_slug": slug, "proposer_model": proposer}


def _jsonl(rows: Iterable[Mapping[str, Any]]) -> str:
    return "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _values(rows: Sequence[Mapping[str, Any]], key: str) -> list[str]:
    """The sorted distinct string values of a meta key or a top-level key across the rows."""
    found = set()
    for row in rows:
        meta = row.get("meta")
        value = row.get(key) if isinstance(row.get(key), str) else (
            meta.get(key) if isinstance(meta, Mapping) else None)
        if isinstance(value, str):
            found.add(value)
    return sorted(found)


def curate_model(rows: Sequence[Mapping[str, Any]], proposer: str) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """The replay rows the curator keeps of a model's own rows, and why it dropped the rest.

    The same gate as ``replay_curator.py curate`` -- ``trace_problem``, ``replay_row`` and ``screen`` per kind
    -- run over the rows in memory, so a model that keeps nothing still reports what was dropped. Only this
    model's rows go in: a proposer name shared with another model can never pull that model's rows in.
    """
    dropped: Counter[str] = Counter()
    kept: dict[str, list[dict[str, Any]]] = {kind: [] for kind in curator.KINDS}
    for row in rows:
        problem = curator.trace_problem(row, proposer)
        if problem:
            dropped[problem] += 1
        else:
            kept[curator.kind_of(row, curator.messages_of(row))].append(curator.replay_row(row, proposer))
    train: list[dict[str, Any]] = []
    for kind in curator.KINDS:
        if kept[kind]:
            kept[kind], lost = curator.screen(kept[kind], kind)
            dropped.update({f"{kind}: {reason}": count for reason, count in lost.items()})
            train.extend(kept[kind])
    return train, dict(dropped.most_common())


def _model_corpus(slug: str, rows: Sequence[Mapping[str, Any]], work: Path) -> dict[str, Any]:
    """Build ``<work>/corpus`` for one model from its own rows, and describe it. ``work`` must not exist."""
    proposer = proposer_of(rows, slug)
    train, dropped = curate_model(rows, proposer)
    work.mkdir(parents=True)
    kept_ids = {kept["task_id"] for kept in train if isinstance(kept.get("task_id"), str) and kept["task_id"]}
    rl: list[dict[str, Any]] = []
    seen: set[str] = set()
    for row in rows:  # harvest order
        ident = row.get("task_id")
        if isinstance(ident, str) and ident in kept_ids and ident not in seen:
            rl.append(rl_prompt_row(row, slug, proposer))
            seen.add(ident)
    corpus = work / "corpus"
    corpus.mkdir()
    (corpus / TRAIN).write_text(_jsonl(train))
    (corpus / RL_PROMPTS).write_text(_jsonl(rl))
    return {
        "proposer_model": proposer, "served_models": _values(rows, "served_model"),
        "proposer_quant": _values(rows, "proposer_quant"), "rows": len(rows), "kept_rows": len(train),
        "dropped": dropped, "rl_prompts_verifiable": 0,
        "rl_prompts_without_task_id": len(train) - len(kept_ids),
        "train_jsonl": {"path": f"{slug}/{TRAIN}", "sha256": _digest(corpus / TRAIN), "rows": len(train)},
        "rl_prompts_jsonl": {"path": f"{slug}/{RL_PROMPTS}", "sha256": _digest(corpus / RL_PROMPTS), "rows": len(rl)},
    }


def build_corpus(paths: Sequence[Path], out_dir: Path, models: Sequence[str] = MODELS) -> dict[str, Any]:
    """One training corpus per loop model under ``out_dir/<model>/`` from the verified harvest in ``paths``.

    Every file is verified first. A finding, a model without a row, or a model without a kept row is ``ok``
    false and nothing is written; the summary still says what each model had. ``out_dir`` must not exist, so a
    corpus is never mixed with an earlier one. ``next_rsi_iteration`` is the loop turn after the latest one the
    rows were harvested at: the iteration this corpus is the input of.
    """
    if not paths:
        raise Refused("nothing to build from: give at least one harvest file")
    if out_dir.exists():
        raise Refused(f"{out_dir} exists already; give a new --out-dir")
    report = verify(paths, models)
    summary: dict[str, Any] = {"schema": CORPUS_SCHEMA, "command": "corpus", "out_dir": str(out_dir),
                               "files": report["files"], "verify": report, "models": {}}
    if not report["ok"]:
        return summary | {"ok": False, "without_kept_rows": [], "next_rsi_iteration": None}
    rows_by_model: dict[str, list[dict[str, Any]]] = {model: [] for model in models}
    for path in paths:
        for _, row in tv.jsonl_rows(path.read_bytes(), str(path)):
            slug = slug_of(row)
            if slug in rows_by_model:
                rows_by_model[slug].append(dict(row))
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=f".{out_dir.name}-", dir=out_dir.parent))
    try:
        summary["models"] = {model: _model_corpus(model, rows, work / model) for model, rows in rows_by_model.items()}
        summary["next_rsi_iteration"] = iteration_after(
            row for rows in rows_by_model.values() for row in rows)
        summary["without_kept_rows"] = [model for model, built in summary["models"].items() if not built["kept_rows"]]
        summary["ok"] = not summary["without_kept_rows"]
        if not summary["ok"]:
            shutil.rmtree(work, ignore_errors=True)
            return summary
        for model, built in summary["models"].items():
            (work / model / "corpus" / "harvest.json").write_text(
                json.dumps({"schema": CORPUS_SCHEMA, "model": model, "files": report["files"],
                            "next_rsi_iteration": summary["next_rsi_iteration"], **built}, indent=2) + "\n")
        out_dir.mkdir()  # the check above and this mkdir decide together that the directory is new
    except BaseException:
        shutil.rmtree(work, ignore_errors=True)
        raise
    try:
        for model in summary["models"]:
            os.rename(work / model / "corpus", out_dir / model)
    except BaseException:
        shutil.rmtree(out_dir, ignore_errors=True)
        raise
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return summary


# ---- CLI --------------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Harvest RSI-3 attempt rows from the locally served SelfForge models")
    sub = ap.add_subparsers(dest="command", required=True)
    c = sub.add_parser("collect", help="ask each model and append its rows to --out")
    c.add_argument("--out", type=Path, required=True)
    c.add_argument("--config", type=Path, help="JSON object keyed by model: endpoint, served_as, proposer_model, proposer_quant")
    c.add_argument("--serve", action="append", default=[], metavar="SLUG=ENDPOINT",
                   help="a model's endpoint; replaces only the endpoint of a --config model")
    c.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS), help="default: all three")
    c.add_argument("--prompts", type=Path, help="JSONL of id/prompt rows; default: the built-in six")
    c.add_argument("--limit", type=int, help="only the first N prompts")
    c.add_argument("--max-tokens", type=int, default=512)
    c.add_argument("--temperature", type=float, default=1.0)
    c.add_argument("--top-p", type=float, default=0.95)
    c.add_argument("--timeout", type=float, default=900)
    v = sub.add_parser("verify", help="verify the files and count rows per model")
    v.add_argument("paths", nargs="+", type=Path)
    v.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS), help="default: all three")
    k = sub.add_parser("corpus", help="write one Gen-6 training corpus per model from the verified harvest")
    k.add_argument("paths", nargs="+", type=Path)
    k.add_argument("--out-dir", type=Path, required=True, help="new directory; one <model>/ corpus per model")
    k.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS), help="default: all three")
    args = ap.parse_args(argv)
    try:
        if args.command == "verify":
            result = verify(args.paths, args.models)
        elif args.command == "corpus":
            result = build_corpus(args.paths, args.out_dir, args.models)
        else:
            targets = read_config(args.config) if args.config else {}
            for slug, served in parse_serve(args.serve).items():  # the endpoint alone overrides a configured model
                targets[slug] = replace(targets[slug], endpoint=served.endpoint) if slug in targets else served
            missing = [model for model in args.models if model not in targets]
            if missing:
                raise Refused(f"no endpoint for {missing}; pass --serve or --config")
            result = collect([targets[model] for model in dict.fromkeys(args.models)],
                             read_prompts(args.prompts, args.limit), args.out,
                             sampling={"max_tokens": args.max_tokens, "temperature": args.temperature, "top_p": args.top_p},
                             timeout=args.timeout, asker=ask, lister=list_models)
    except REQUEST_ERRORS as error:  # Refused is a ValueError; a bad shape anywhere is a refusal, never a traceback
        print(json.dumps({"schema": SCHEMA, "command": args.command, "ok": False, "refused": str(error)}))
        return REFUSE
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
