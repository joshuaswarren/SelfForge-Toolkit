"""Distillation data exporter: verified 594B teacher rollouts -> SFT JSONL.

Consumes a rollout batch in the ``selfforge-teacher-rollout/1`` contract
(see :mod:`selfforge.teacher_rollout_verifier`), fail-closed re-verifies every
row, and renders each accepted trace into SFT-ready JSONL in the exact chat
token format of the requested SelfForge configuration:

* ``SelfForge-12B`` — ``google/gemma-4-12B-it`` (``gemma4_unified``):
  ``<bos>`` + one ``<|turn>{role}\\n{content}<turn|>\\n`` block per message
  (assistant renders as ``model``). The generation context ends with the
  ``<|channel>thought\\n<channel|>`` empty-thought block, which stays out of
  the supervised completion — the same splice ``train_qlora.answer_only``
  performs ("keep it masked, not in the answer").
* ``SelfForge-35B`` — ``Qwen/Qwen4-35B-A3B`` (``qwen4_moe``): Qwen3.5/4
  ChatML with the last-turn ``<think>`` quirk (history turns render the
  empty ``<think>\\n</think>`` scaffold), byte-identical to
  ``scripts/gen8_data_template_hygiene.render_qwen35`` (pinned by
  ``tests/test_distill_export.py::test_qwen4_renderer_matches_gen8_hygiene``).

Exported rows are answer-only SFT examples: ``prompt`` is the generation
context the student conditions on, ``completion`` is the supervised teacher
span, and ``text`` is the training sequence (``prompt + completion``).

Trace payload fields (sealed by the trace's ``trace_sha256`` receipt, because
the canonical digest covers every key except ``trace_sha256``):

* ``messages`` — the rollout prompt, ``[{"role", "content"}, ...]``;
* ``response`` — the teacher response text (required, non-empty);
* ``reasoning`` — optional teacher reasoning, rendered in the final turn's
  think block for Qwen4.

Fail-closed policy: rows the verifier rejects are skipped and counted (the
exporter audits, it does not trust a "verified" label); a verified trace with
an unusable payload (missing/empty response, malformed messages, duplicate
``trace_id``) refuses the whole run with exit 44 and a strict JSON receipt.
A verified trace whose prompt roles a family cannot render (e.g. ``system``
under ``gemma4_unified``) is counted per family as ``unrenderable``.

Oracle gate (G21). A verified rollout is exported only beside a passing score
from each local oracle that grades Inkling 2 Small rollouts, supplied as a
ledger (``selfforge-594b-oracle-scores/1``, one JSON object per line) and
bound to the rollout by ``trace_id`` *and* the ``trace_sha256`` of the exact
bytes that were graded:

* ``kernel`` — the OptBench-v5 (CUDA), OptBench-Apple (Metal) or bugfix
  gauntlet (unit) oracle that owns the prompt, as the
  ``selfforge-594b-rollout-receipt/1`` row ``scripts/verify_594b_rollouts.py``
  emits: a measured pass carries its ``speedup`` and ``max_abs_err``;
* ``inference`` — the CUDA/Metal teacher-rollout verifier
  (``selfforge-teacher-rollout-verify/1``); the score must agree with what
  the exporter re-verifies in-process, so it cannot be copied between rows;
* ``rsi`` — the RSI-3 attempt oracle (``scripts/trace_verifier.py``): a
  ``pass`` that finished with ``finish_reason: stop``;
* ``remnic`` — the Remnic memory-export oracle (``scripts/trace_verifier.py``):
  the export the rollout drew on verified, named by its bundle digest.

A verified rollout with no ledger row, a row graded for other bytes, or a
failing or mis-shaped score in any oracle refuses the whole run before any
SFT file is written: a partially graded batch is not exportable. Ledger rows
for rollouts the verifier rejected are not consulted (nothing of theirs is
exported); a row naming a rollout the batch does not hold refuses the run.
The ledger comes from the local oracles, never from the sampler: the exporter
checks coverage, binding and evidence shape, not the origin of the file.

Usage::

    python3 -m selfforge.distill_export batch.jsonl --model both --out-dir out \\
        --oracle-scores oracle-scores.jsonl
    python3 scripts/distill_export.py batch.jsonl --model SelfForge-12B \\
        --oracle-scores oracle-scores.jsonl --json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from selfforge.teacher_rollout_verifier import VerificationReport, verify_teacher_rollout

SCHEMA = "selfforge-distill-export/1"
REFUSE = 44  # same refuse convention as gen8_data_template_hygiene / sft_overfit_guard
ORACLE_SCHEMA = "selfforge-594b-oracle-scores/1"
# The local oracles that grade Inkling 2 Small rollouts, in ledger and receipt order.
ORACLES = ("kernel", "inference", "rsi", "remnic")
KERNEL_VERIFIERS = ("cuda", "metal", "unit")
_SHA256_RE = re.compile(r"[0-9a-f]{64}\Z")

# --- Qwen3.5/4 (SelfForge-35B) chat tokens, pinned to gen8 hygiene ---------
IM_START = "<|im_start|>"
IM_END = "<|im_end|>"
THINK_OPEN = "<think>"
THINK_CLOSE = "</think>"
QWEN_CHAT_ROLES = ("system", "user", "assistant", "tool")

# --- Gemma4 unified (SelfForge-12B) chat tokens, pinned to train_qlora -----
GEMMA_BOS = "<bos>"
GEMMA_TURN = "<|turn>"
GEMMA_TURN_END = "<turn|>"
# Generation-time-only empty-thought block; masked out of the completion.
GEMMA_EMPTY_THOUGHT = "<|channel>thought\n<channel|>"
GEMMA_CHAT_ROLES = ("user", "assistant")

TEMPLATES = {
    "SelfForge-12B": "gemma4-unified-last-turn/1",
    "SelfForge-35B": "qwen4-chatml-last-turn-think/1",
}


class DistillExportError(ValueError):
    """A verified rollout batch that cannot be exported; refuses the run."""


def _finite_number(value: Any) -> bool:
    """A JSON number (never a bool) that is finite and fits binary64."""
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:  # an int too large for binary64 is not a measurement
        return False


def _families() -> dict[str, dict[str, str]]:
    """Model ids come from configs/five-domain.json, the training source of
    truth; the exporter never ships its own copy of them."""
    config = json.loads(
        (Path(__file__).resolve().parents[1] / "configs/five-domain.json").read_text()
    )
    models = config["models"]
    return {
        family: {
            "model": models[family]["model"],
            "model_type": models[family]["model_type"],
            "template": TEMPLATES[family],
        }
        for family in TEMPLATES
    }


# ---------------------------------------------------------------------------
# Renderers
# ---------------------------------------------------------------------------

def render_qwen4(messages: Sequence[dict[str, Any]], *, add_generation_prompt: bool = False) -> str:
    """Qwen3.5/4 ChatML with the last-turn ``<think>`` quirk.

    Byte-identical to ``gen8_data_template_hygiene.render_qwen35``: only the
    last assistant turn emits its ``reasoning_content``; history assistant
    turns render the empty ``<think>\\n</think>`` scaffold; the generation
    prompt opens the final assistant turn's think block.
    """
    if not isinstance(messages, list):
        raise DistillExportError("messages must be a list")
    parts: list[str] = []
    last = len(messages) - 1
    for i, msg in enumerate(messages):
        if not isinstance(msg, dict):
            raise DistillExportError(f"messages[{i}] is not an object")
        role = msg.get("role")
        if role not in QWEN_CHAT_ROLES:
            raise DistillExportError(f"messages[{i}]: unknown role {role!r}")
        if role == "assistant":
            content = msg.get("content") or ""
            if i == last:
                thinking = msg.get("reasoning_content")
                if not isinstance(thinking, str):
                    thinking = msg.get("thinking") or ""
                parts.append(
                    f"{IM_START}assistant\n{THINK_OPEN}\n{thinking}{THINK_CLOSE}\n\n"
                    f"{content}{IM_END}\n"
                )
            else:
                parts.append(
                    f"{IM_START}assistant\n{THINK_OPEN}\n\n{THINK_CLOSE}\n\n{content}{IM_END}\n"
                )
        else:
            parts.append(f"{IM_START}{role}\n{msg.get('content') or ''}{IM_END}\n")
    if add_generation_prompt:
        parts.append(f"{IM_START}assistant\n{THINK_OPEN}\n")
    return "".join(parts)


def render_gemma4(messages: Sequence[dict[str, Any]], *, add_generation_prompt: bool = False) -> str:
    """Gemma4 unified chat render for SelfForge-12B.

    ``<bos>`` plus one ``<|turn>{role}\\n{content}<turn|>\\n`` block per
    message, assistant rendered as ``model``. ``add_generation_prompt``
    appends the generation-time-only empty-thought block (no trailing
    newline), exactly the prefix ``train_qlora.answer_only`` masks out.
    """
    if not isinstance(messages, list):
        raise DistillExportError("messages must be a list")
    rendered = [GEMMA_BOS]
    for i, msg in enumerate(messages):
        if not isinstance(msg, dict):
            raise DistillExportError(f"messages[{i}] is not an object")
        role = msg.get("role")
        gemma_role = "model" if role == "assistant" else role
        if role not in GEMMA_CHAT_ROLES:
            raise DistillExportError(f"messages[{i}]: gemma4_unified cannot render role {role!r}")
        content = msg.get("content")
        if not isinstance(content, str):
            raise DistillExportError(f"messages[{i}]: content must be a string")
        rendered.append(f"{GEMMA_TURN}{gemma_role}\n{content}{GEMMA_TURN_END}\n")
    if add_generation_prompt:
        rendered.append(f"{GEMMA_TURN}model\n{GEMMA_EMPTY_THOUGHT}")
    return "".join(rendered)


RENDERERS = {"SelfForge-12B": render_gemma4, "SelfForge-35B": render_qwen4}
PROMPT_ROLES = {"SelfForge-12B": GEMMA_CHAT_ROLES, "SelfForge-35B": QWEN_CHAT_ROLES}


# ---------------------------------------------------------------------------
# Batch loading and payload validation
# ---------------------------------------------------------------------------

def _no_duplicate_keys(pairs: Iterable[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def load_batch(path: Path) -> list[dict[str, Any]]:
    """Load one JSON object or a JSONL batch, refusing duplicate keys."""
    text = path.read_text()
    stripped = text.strip()
    if not stripped:
        raise DistillExportError(f"{path}: batch file is empty")
    if stripped.startswith("{"):
        try:
            return [json.loads(stripped, object_pairs_hook=_no_duplicate_keys)]
        except json.JSONDecodeError:
            pass  # pretty-printed multi-object files fall through to JSONL
    traces: list[dict[str, Any]] = []
    for number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            traces.append(json.loads(line, object_pairs_hook=_no_duplicate_keys))
        except (json.JSONDecodeError, ValueError) as exc:
            raise DistillExportError(f"{path}: line {number} is not strict JSON: {exc}") from exc
    return traces


def _payload_problem(trace: dict[str, Any]) -> str | None:
    """A verified trace still needs a renderable SFT payload; one problem
    string or ``None`` when the payload is usable."""
    messages = trace.get("messages")
    if not isinstance(messages, list) or not messages:
        return "messages must be a non-empty list"
    for i, msg in enumerate(messages):
        if not isinstance(msg, dict):
            return f"messages[{i}] is not an object"
        if not isinstance(msg.get("role"), str) or not isinstance(msg.get("content"), str):
            return f"messages[{i}] needs string role and content"
    response = trace.get("response")
    if not isinstance(response, str) or not response.strip():
        return "response must be a non-empty string"
    reasoning = trace.get("reasoning")
    if reasoning is not None and not isinstance(reasoning, str):
        return "reasoning must be a string when present"
    return None


def export_row(
    trace: dict[str, Any], family: str, config: dict[str, str], *, oracles: Mapping[str, str]
) -> dict[str, Any]:
    """Render one verified trace as an answer-only SFT row for ``family``.

    ``oracles`` maps each name in :data:`ORACLES` to the verdict the ledger
    holds for this trace, so every exported row carries its own gate record.
    """
    if set(oracles) != set(ORACLES):
        raise DistillExportError(f"trace {trace.get('trace_id')!r}: expected one verdict per oracle")
    messages = trace["messages"]
    final = {"role": "assistant", "content": trace["response"]}
    if isinstance(trace.get("reasoning"), str) and family == "SelfForge-35B":
        final["reasoning_content"] = trace["reasoning"]

    try:
        if family == "SelfForge-35B":
            prompt = render_qwen4(messages, add_generation_prompt=True)
            text = render_qwen4(messages + [final])
        else:
            prompt = render_gemma4(messages, add_generation_prompt=True)
            text = render_gemma4(messages + [final])
    except DistillExportError as exc:
        raise DistillExportError(f"trace {trace.get('trace_id')!r}: {exc}") from exc

    # As in train_qlora.answer_only, use the shorter prefix only to locate
    # the answer when Gemma's full render omits the generation-only block.
    # The student always conditions on the complete generation prompt.
    prefix = prompt if text.startswith(prompt) else prompt.removesuffix(GEMMA_EMPTY_THOUGHT)
    if not text.startswith(prefix) or len(text) == len(prefix):
        raise DistillExportError(
            f"trace {trace.get('trace_id')!r}: cannot isolate the {family} completion"
        )
    completion = text[len(prefix):]
    target = trace.get("target")
    return {
        "trace_id": trace.get("trace_id"),
        "family": family,
        "model": config["model"],
        "model_type": config["model_type"],
        "template": config["template"],
        "teacher": trace.get("teacher", {}).get("model"),
        "target": target,
        "trace_sha256": trace.get("trace_sha256"),
        "oracles": dict(oracles),
        "text": prompt + completion,
        "prompt": prompt,
        "completion": completion,
    }


# ---------------------------------------------------------------------------
# Oracle-score ledger (G21)
# ---------------------------------------------------------------------------

def _reject_constant(token: str) -> Any:
    raise ValueError(f"{token} is not strict JSON")


def _strict_json(raw: str) -> dict[str, Any]:
    return json.loads(raw, object_pairs_hook=_no_duplicate_keys, parse_constant=_reject_constant)


def load_oracle_scores(path: Path) -> list[dict[str, Any]]:
    """Load the oracle-score ledger beside a batch: one JSON object per line
    (or a single object), refusing duplicate keys, NaN/Infinity and blanks."""
    text = path.read_text(encoding="utf-8")
    stripped = text.strip()
    if not stripped:
        raise DistillExportError(f"{path}: oracle-score ledger is empty")
    if stripped.startswith("{"):
        try:
            return [_strict_json(stripped)]
        except json.JSONDecodeError:
            pass  # pretty-printed multi-object files fall through to JSONL
    scores: list[dict[str, Any]] = []
    for number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            scores.append(_strict_json(line))
        except (json.JSONDecodeError, ValueError) as exc:
            raise DistillExportError(
                f"{path}: line {number} is not strict JSON: {exc}") from exc
    return scores


def index_oracle_scores(scores: Sequence[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Index the ledger by ``trace_id``, refusing every row that could not be
    trusted: a mis-shaped row, a duplicate rollout, or a score that is not an
    object. The scores themselves are checked against the rollout they bind
    to, in :func:`_oracle_problem`."""
    indexed: dict[str, dict[str, Any]] = {}
    for index, row in enumerate(scores):
        where = f"oracle scores line {index}: "
        if not isinstance(row, dict):
            raise DistillExportError(f"{where}not a JSON object")
        if set(row) != {"schema", "trace_id", "trace_sha256", "oracles"}:
            raise DistillExportError(
                f"{where}a ledger row must hold exactly schema, trace_id, trace_sha256, oracles")
        if row["schema"] != ORACLE_SCHEMA:
            raise DistillExportError(f"{where}schema must be {ORACLE_SCHEMA}")
        trace_id, sha = row["trace_id"], row["trace_sha256"]
        if not isinstance(trace_id, str) or not trace_id.strip():
            raise DistillExportError(f"{where}trace_id must be a non-empty string")
        if not isinstance(sha, str) or not _SHA256_RE.fullmatch(sha):
            raise DistillExportError(
                f"{where}trace_sha256 must be a lowercase 64-character hex digest")
        oracles = row["oracles"]
        if not isinstance(oracles, dict) or set(oracles) != set(ORACLES):
            raise DistillExportError(
                f"{where}oracles must hold exactly one score for each of {', '.join(ORACLES)}")
        for name in ORACLES:
            if not isinstance(oracles[name], dict):
                raise DistillExportError(f"{where}{name} score is not an object")
        if trace_id in indexed:
            raise DistillExportError(f"{where}duplicate oracle scores for trace_id {trace_id!r}")
        indexed[trace_id] = row
    return indexed


def _kernel_problem(score: Mapping[str, Any], target: str | None) -> str | None:
    """Why a kernel score does not prove a pass, or ``None``.

    Shaped as the ``selfforge-594b-rollout-receipt/1`` row the local kernel
    oracle emits: a CUDA or Metal pass carries the measured ``speedup`` and
    ``max_abs_err``, a bugfix-gauntlet ``unit`` pass carries neither. The
    per-task speedup threshold (1.5x on both pinned suites) is the receipt
    producer's check; under 1x is a slowdown and can never be a pass. A
    measured pass must come from the accelerator the rollout names, the
    same rule the oracle applies ("kernel target does not match task").
    """
    if score.get("verdict") != "pass":
        return f"verdict is {score.get('verdict')!r}"
    verifier = score.get("verifier")
    if verifier not in KERNEL_VERIFIERS:
        return f"verifier {verifier!r} is not one of {', '.join(KERNEL_VERIFIERS)}"
    if verifier != "unit" and verifier != target:
        return f"verifier {verifier!r} does not match the rollout's {target!r} target"
    fields = {"verdict", "verifier", "task_id"} | (set() if verifier == "unit" else {"speedup", "max_abs_err"})
    if set(score) != fields:
        return f"a {verifier} score must hold exactly {', '.join(sorted(fields))}"
    task_id = score["task_id"]
    if not isinstance(task_id, str) or not task_id.strip():
        return f"task_id {task_id!r} is not a non-empty string"
    if verifier != "unit":
        speedup, error = score["speedup"], score["max_abs_err"]
        if not _finite_number(speedup) or speedup < 1:
            return f"speedup {speedup!r} is not a finite speedup of at least 1"
        if not _finite_number(error) or error < 0:
            return f"max_abs_err {error!r} is not a finite non-negative error"
    return None


def _inference_problem(score: Mapping[str, Any], report: VerificationReport) -> str | None:
    """Why an inference score does not prove a pass, or ``None``.

    The score is the ``selfforge-teacher-rollout-verify/1`` result for this
    rollout. It must agree with what the exporter just re-verified from the
    bytes, so a result copied from another rollout, or from these bytes
    before they changed, never passes.
    """
    if score.get("verdict") != "pass":
        return f"verdict is {score.get('verdict')!r}"
    if set(score) != {"verdict", "target", "token_count", "logit_rows", "vocab_size"}:
        return "an inference score must hold exactly verdict, target, token_count, logit_rows, vocab_size"
    for key, value in (("target", report.target), ("token_count", report.token_count),
                       ("logit_rows", report.logit_rows), ("vocab_size", report.vocab_size)):
        if type(score[key]) is not type(value) or score[key] != value:
            return f"{key} is {score[key]!r}, but the rollout re-verifies as {value!r}"
    return None


def _rsi_problem(score: Mapping[str, Any]) -> str | None:
    """Why an RSI score does not prove a pass, or ``None``: the
    ``trace_verifier.rsi_findings`` rule that a ``pass`` must have finished
    with ``finish_reason: stop`` — a truncated attempt is not a verified win."""
    if score.get("verdict") != "pass":
        return f"verdict is {score.get('verdict')!r}"
    if set(score) != {"verdict", "finish_reason"}:
        return "an rsi score must hold exactly verdict, finish_reason"
    if score["finish_reason"] != "stop":
        return (f"verdict is pass but finish_reason is {score['finish_reason']!r}: "
                "a truncated attempt is not a verified win")
    return None


def _remnic_problem(score: Mapping[str, Any]) -> str | None:
    """Why a Remnic score does not prove a pass, or ``None``: the memory
    export the rollout drew on verified under ``trace_verifier.verify_remnic_export``,
    which needs at least one record, and is named by its bundle digest."""
    if score.get("verdict") != "pass":
        return f"verdict is {score.get('verdict')!r}"
    if set(score) != {"verdict", "records", "bundle_sha256"}:
        return "a remnic score must hold exactly verdict, records, bundle_sha256"
    records = score["records"]
    if type(records) is not int or records < 1:
        return f"records {records!r} is not a positive count: an export with no record does not verify"
    sha = score["bundle_sha256"]
    if not isinstance(sha, str) or not _SHA256_RE.fullmatch(sha):
        return f"bundle_sha256 {sha!r} is not a lowercase 64-character hex digest"
    return None


def _oracle_problem(
    entry: Mapping[str, Any] | None, trace: Mapping[str, Any], report: VerificationReport
) -> str | None:
    """Why a verified rollout may not be exported, or ``None`` when every
    oracle passed it. One reason per failing oracle, so a fix does not reveal
    the next problem one re-run at a time."""
    if entry is None:
        return "no kernel, inference, rsi or remnic oracle score"
    if entry["trace_sha256"] != trace.get("trace_sha256"):
        return "the scores were computed for different rollout bytes (trace_sha256 mismatch)"
    oracles = entry["oracles"]
    problems = {
        "kernel": _kernel_problem(oracles["kernel"], report.target),
        "inference": _inference_problem(oracles["inference"], report),
        "rsi": _rsi_problem(oracles["rsi"]),
        "remnic": _remnic_problem(oracles["remnic"]),
    }
    failed = [f"{name}: {problems[name]}" for name in ORACLES if problems[name] is not None]
    return "; ".join(failed) if failed else None


def _scores_sha256(scores: Sequence[dict[str, Any]]) -> str:
    """Canonical digest of the ledger as given, in input order."""
    try:
        encoded = json.dumps(list(scores), sort_keys=True, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise DistillExportError(f"oracle scores are not canonical strict JSON: {exc}") from exc
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Batch export
# ---------------------------------------------------------------------------

def export_batch(
    traces: Sequence[dict[str, Any]], families: Sequence[str], *, oracle_scores: Sequence[dict[str, Any]]
) -> dict[str, Any]:
    """Re-verify every row, gate each verified trace on its oracle scores,
    and render the traces every oracle passed.

    Returns a receipt dict with the rendered rows attached per family under
    ``"rows"``. Raises :class:`DistillExportError` (refuse, exit 44) when a
    verified trace lacks a passing kernel, inference, RSI or Remnic score,
    has an unusable payload, repeats a ``trace_id``, when the ledger names a
    rollout the batch does not hold, or when no requested family receives
    any row.
    """
    config_by_family = _families()
    ledger = index_oracle_scores(oracle_scores)
    verified = 0
    rejected = 0
    rejection_codes: dict[str, int] = {}
    kernel_verifiers: Counter[str] = Counter()
    unrenderable: dict[str, dict[str, int]] = {family: {} for family in families}
    rows: dict[str, list[dict[str, Any]]] = {family: [] for family in families}
    seen_ids: set[str] = set()
    batch_ids: set[str] = set()

    for index, trace in enumerate(traces):
        trace_id = trace.get("trace_id")
        if isinstance(trace_id, str):
            batch_ids.add(trace_id)  # every rollout the batch holds, verified or not
        report = verify_teacher_rollout(trace)
        if not report.accepted:
            rejected += 1
            for finding in report.findings:
                rejection_codes[finding.code] = rejection_codes.get(finding.code, 0) + 1
            continue
        verified += 1
        if isinstance(trace_id, str) and trace_id in seen_ids:
            raise DistillExportError(f"line {index}: duplicate trace_id {trace_id!r}")
        if isinstance(trace_id, str):
            seen_ids.add(trace_id)
        entry = ledger.get(trace_id) if isinstance(trace_id, str) else None
        problem = _oracle_problem(entry, trace, report)
        if problem is not None:
            raise DistillExportError(
                f"line {index}: rollout {trace_id!r} lacks a passing oracle score: {problem}")
        problem = _payload_problem(trace)
        if problem is not None:
            raise DistillExportError(f"line {index}: verified trace {trace_id!r}: {problem}")

        verdicts = {name: entry["oracles"][name]["verdict"] for name in ORACLES}
        kernel_verifiers[entry["oracles"]["kernel"]["verifier"]] += 1
        rendered_anywhere = False
        for family in families:
            try:
                rows[family].append(export_row(trace, family, config_by_family[family], oracles=verdicts))
                rendered_anywhere = True
            except DistillExportError as exc:
                code = "gemma4_unsupported_role" if "cannot render role" in str(exc) else "render"
                unrenderable[family][code] = unrenderable[family].get(code, 0) + 1
        if not rendered_anywhere:
            raise DistillExportError(f"line {index}: trace {trace_id!r} rendered for no family")

    orphans = sorted(set(ledger) - batch_ids)
    if orphans:
        raise DistillExportError(
            f"oracle scores for unknown rollout {orphans[0]!r}: the ledger does not match the batch")
    if verified == 0:
        raise DistillExportError(
            f"no verified rollout traces: {rejected} rejected "
            f"({', '.join(sorted(rejection_codes)) or 'no findings recorded'})"
        )
    empty = [family for family in families if not rows[family]]
    if empty:
        raise DistillExportError(f"no exportable rows for {', '.join(empty)}")

    return {
        "schema": SCHEMA,
        "ok": True,
        "batch": {
            "traces": len(traces),
            "verified": verified,
            "rejected_verifier": rejected,
            "rejection_codes": dict(sorted(rejection_codes.items())),
        },
        "oracles": {
            "required": list(ORACLES),
            "passed": {name: verified for name in ORACLES},
            "kernel_verifiers": dict(sorted(kernel_verifiers.items())),
            "scores_sha256": _scores_sha256(oracle_scores),
        },
        "answer_only": True,
        "unrenderable": {family: counts for family, counts in unrenderable.items() if counts},
        "families": {family: {"rows": rows[family]} for family in families},
    }


def _family_slug(family: str) -> str:
    return family.rsplit("-", 1)[-1].lower()


def write_outputs(receipt: dict[str, Any], families: Sequence[str], out_dir: Path) -> dict[str, Any]:
    """Write one SFT JSONL per family plus digests into the receipt."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for family in families:
        lines = [
            json.dumps(row, ensure_ascii=False, sort_keys=True)
            for row in receipt["families"][family]["rows"]
        ]
        payload = "".join(line + "\n" for line in lines)
        name = f"distill-sft-{_family_slug(family)}.jsonl"
        path = out_dir / name
        path.write_text(payload, encoding="utf-8")
        receipt["families"][family].update({
            "out": str(path),
            "sha256": hashlib.sha256(payload.encode("utf-8")).hexdigest(),
            "rows": len(lines),
        })
    return receipt


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("batch", type=Path, help="teacher-rollout batch (JSON or JSONL)")
    parser.add_argument("--model", required=True, choices=("SelfForge-12B", "SelfForge-35B", "both"))
    parser.add_argument("--out-dir", type=Path, default=Path("."), help="output directory")
    parser.add_argument("--receipt", type=Path, help="write the strict JSON receipt here")
    parser.add_argument("--json", action="store_true", help="print the receipt to stdout")
    parser.add_argument("--oracle-scores", required=True, type=Path,
                        help=f"{ORACLE_SCHEMA} ledger: kernel, inference, RSI and Remnic "
                             "scores for every rollout; no rollout is exported without all four")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    families = ["SelfForge-12B", "SelfForge-35B"] if args.model == "both" else [args.model]
    try:
        traces = load_batch(args.batch)
        receipt = export_batch(traces, families, oracle_scores=load_oracle_scores(args.oracle_scores))
        receipt = write_outputs(receipt, families, args.out_dir)
    except (OSError, ValueError) as exc:
        print(f"distill_export: {exc}", file=sys.stderr)
        refusal = {
            "schema": SCHEMA,
            "ok": False,
            "error": str(exc),
            "refuse": REFUSE,
        }
        if args.receipt is not None:
            args.receipt.parent.mkdir(parents=True, exist_ok=True)
            args.receipt.write_text(json.dumps(refusal, indent=2, sort_keys=True) + "\n")
        if args.json:
            print(json.dumps(refusal, sort_keys=True))
        return REFUSE
    if args.receipt is not None:
        args.receipt.parent.mkdir(parents=True, exist_ok=True)
        args.receipt.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    if args.json:
        print(json.dumps(receipt, sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover - exercised through main()
    raise SystemExit(main())
