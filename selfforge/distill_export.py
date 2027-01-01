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

Oracle gate: 594B "wins" reach SFT only as verified wins. A rollout is exported
only when the local verifier's receipt for it
(``scripts/verify_594b_rollouts.py``, schema
``selfforge-594b-rollout-receipt/2``) shows an overall pass *and* a pass from
each of the four oracles — kernel, inference, rsi and remnic — for the exact
trace, bound by ``trace_sha256`` and ``input_sha256``. A missing receipt, a
kernel-only ``/1`` receipt, a receipt for another trace, or any failing oracle
keeps the rollout out of SFT; a batch with no four-pass rollout refuses the run.

Every exported row records the source rollout's line digest (``input_sha256``)
and sealed-trace digest (``trace_sha256``), so each SFT row traces back to the
exact byte line it was distilled from. The output directory carries a
``SHA256SUMS`` file, and ``--verify`` rebuilds the artifact from its sources and
refuses any difference.

Usage::

    python3 -m selfforge.distill_export batch.jsonl --model both --out-dir out \\
        --oracle-receipts receipts.jsonl
    python3 scripts/distill_export.py batch.jsonl --model SelfForge-12B --json \\
        --oracle-receipts receipts.jsonl
    python3 scripts/distill_export.py batch.jsonl --model both \\
        --oracle-receipts receipts.jsonl --verify out
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import tempfile
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from selfforge.teacher_rollout_verifier import verify_teacher_rollout

SCHEMA = "selfforge-distill-export/1"
REFUSE = 44  # same refuse convention as gen8_data_template_hygiene / sft_overfit_guard
# The local verifier's per-rollout receipt (scripts/verify_594b_rollouts.py). A
# rollout reaches SFT only with a pass from every one of these four oracles.
RECEIPT_SCHEMA = "selfforge-594b-rollout-receipt/2"
ORACLES = ("kernel", "inference", "rsi", "remnic")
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


# ---------------------------------------------------------------------------
# Four-oracle receipt gate
# ---------------------------------------------------------------------------

def load_receipts(path: Path) -> list[dict[str, Any]]:
    """Load the local verifier's JSONL receipts, refusing duplicate keys."""
    receipts: list[dict[str, Any]] = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line, object_pairs_hook=_no_duplicate_keys)
        except (json.JSONDecodeError, ValueError) as exc:
            raise DistillExportError(f"{path}: receipt line {number} is not strict JSON: {exc}") from exc
        if not isinstance(row, dict):
            raise DistillExportError(f"{path}: receipt line {number} is not a JSON object")
        receipts.append(row)
    return receipts


def four_pass_oracles(receipt: Mapping[str, Any] | None) -> dict[str, str] | None:
    """The per-oracle verdicts of a four-pass receipt, else ``None``.

    A receipt admits a rollout only when it is the local verifier's ``/2``
    schema, its overall ``verdict`` is ``pass``, and every one of the four
    oracles reports ``pass``. A kernel-only ``/1`` receipt, a resealed but
    unreceipted rollout, and a receipt whose oracles are merely present all fail
    here, because presence is not a pass.
    """
    if not isinstance(receipt, Mapping):
        return None
    if receipt.get("schema") != RECEIPT_SCHEMA or receipt.get("verdict") != "pass":
        return None
    oracles = receipt.get("oracles")
    if not isinstance(oracles, Mapping):
        return None
    verdicts: dict[str, str] = {}
    for name in ORACLES:
        line = oracles.get(name)
        verdict = line.get("verdict") if isinstance(line, Mapping) else None
        if verdict != "pass":
            return None
        verdicts[name] = "pass"
    return verdicts


def failing_oracles(receipt: Mapping[str, Any] | None) -> list[str]:
    """Why a receipt is not a four-pass one: each oracle that did not pass, or
    ``verdict`` when all four did but the verifier still refused the rollout
    (no local reference owned its prompt)."""
    oracles = receipt.get("oracles") if isinstance(receipt, Mapping) else None
    if not isinstance(oracles, Mapping):
        return list(ORACLES)
    failed = [
        name for name in ORACLES
        if not isinstance(oracles.get(name), Mapping) or oracles[name].get("verdict") != "pass"
    ]
    return failed or ["verdict"]


def oracle_index(receipts: Iterable[Mapping[str, Any]]) -> dict[str, Mapping[str, Any]]:
    """Receipts keyed by the ``trace_sha256`` they are bound to.

    Two receipts for one trace digest are ambiguous about which verdict applies,
    so that refuses the run rather than picking one. A receipt without a
    ``trace_sha256`` binds to nothing (the teacher verifier rejected that
    rollout), so it cannot admit anything.
    """
    index: dict[str, Mapping[str, Any]] = {}
    for receipt in receipts:
        digest = receipt.get("trace_sha256")
        if not isinstance(digest, str):
            continue
        if digest in index:
            raise DistillExportError(f"duplicate oracle receipt for trace_sha256 {digest}")
        index[digest] = receipt
    return index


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


def export_row(trace: dict[str, Any], family: str, config: dict[str, str],
               oracles: Mapping[str, str] | None = None,
               input_sha256: str | None = None) -> dict[str, Any]:
    """Render one verified, four-pass trace as an answer-only SFT row for ``family``.

    ``oracles`` is the four-pass verdict map the row was admitted on and
    ``input_sha256`` the digest of the source rollout line, so the SFT row keeps
    the provenance of the win it distills.
    """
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
        "input_sha256": input_sha256,
        "oracles": dict(oracles) if oracles else {},
        "text": prompt + completion,
        "prompt": prompt,
        "completion": completion,
    }


# ---------------------------------------------------------------------------
# Batch export
# ---------------------------------------------------------------------------

def _receipt_digests(receipt: Mapping[str, Any]) -> tuple[str, str] | None:
    """The ``(trace_sha256, input_sha256)`` a receipt is bound to, when both are
    well-formed digests; otherwise ``None``. A rollout line digest is what ties
    an SFT row back to one exact line of the source batch."""
    values = (receipt.get("trace_sha256"), receipt.get("input_sha256"))
    if not all(isinstance(value, str) and _SHA256_RE.fullmatch(value) for value in values):
        return None
    return values[0], values[1]


def export_batch(traces: Sequence[dict[str, Any]], families: Sequence[str], *,
                 oracle_receipts: Sequence[Mapping[str, Any]] | None = None,
                 source_digests: Sequence[str] | None = None,
                 prescreened: str | None = None) -> dict[str, Any]:
    """Re-verify every row, keep only the four-oracle wins, and render those.

    Returns a receipt dict with the rendered rows attached per family under
    ``"rows"``. A verified trace reaches SFT only with a local-verifier receipt
    that passes all four oracles for it; anything else is excluded and counted.

    ``source_digests`` are the SHA-256 of each batch line, in order. They are
    required with receipts: each admitted receipt's ``input_sha256`` must equal
    the digest of the line it is exported for, so a receipt for a different line
    cannot admit this one.

    ``prescreened`` is the one escape from the four-oracle gate, for a caller
    that already ran the per-unit oracle itself and says so by name. It must be
    a non-empty string, may not be combined with receipts (which evidence
    admitted the row?), is recorded under ``oracle.prescreened``, and the rows
    carry no ``oracles`` passes because none were produced. It is not a way to
    export a plain batch silently.

    Raises :class:`DistillExportError` (refuse, exit 44) when no receipts are
    given, an admitted trace has an unusable payload, ``trace_id`` values
    repeat, no rollout passed all four oracles, or no requested family receives
    any row. Those are producer bugs, not data to skip.
    """
    if prescreened is not None and (not isinstance(prescreened, str) or not prescreened.strip()):
        raise DistillExportError("prescreened must name the oracle that graded the batch")
    if prescreened is not None and oracle_receipts is not None:
        # Ambiguous: which evidence admitted the row? Pick one, never both.
        raise DistillExportError("pass prescreened or oracle receipts, not both")
    if oracle_receipts is None and prescreened is None:
        raise DistillExportError(
            "no oracle receipts: a rollout reaches SFT only with a pass from each of "
            + ", ".join(ORACLES)
            + " (scripts/verify_594b_rollouts.py)"
        )
    if oracle_receipts is not None and source_digests is None:
        # Without the source line digests nothing can be checked against the
        # receipt's `input_sha256`, and a row would carry a provenance claim
        # that was never verified.
        raise DistillExportError("oracle receipts need the source line digests")
    if source_digests is not None and len(source_digests) != len(traces):
        raise DistillExportError("source digests do not line up with the batch rows")
    index = oracle_index(oracle_receipts or ())
    config_by_family = _families()
    verified = 0
    rejected = 0
    rejection_codes: dict[str, int] = {}
    excluded: dict[str, int] = {}
    failing: dict[str, int] = {}
    admitted = 0
    unrenderable: dict[str, dict[str, int]] = {family: {} for family in families}
    rows: dict[str, list[dict[str, Any]]] = {family: [] for family in families}
    seen_ids: set[str] = set()

    for index_, trace in enumerate(traces):
        report = verify_teacher_rollout(trace)
        if not report.accepted:
            rejected += 1
            for finding in report.findings:
                rejection_codes[finding.code] = rejection_codes.get(finding.code, 0) + 1
            continue
        verified += 1
        trace_id = trace.get("trace_id")
        if isinstance(trace_id, str) and trace_id in seen_ids:
            raise DistillExportError(f"line {index_}: duplicate trace_id {trace_id!r}")
        if isinstance(trace_id, str):
            seen_ids.add(trace_id)

        oracles: dict[str, str] | None = None
        input_digest: str | None = None
        if prescreened is None:
            trace_digest = trace.get("trace_sha256")
            receipt = index.get(trace_digest) if isinstance(trace_digest, str) else None
            digests = _receipt_digests(receipt) if receipt is not None else None
            if digests is None:
                # Nothing is bound to this rollout: no receipt names its trace,
                # or the one that does carries no usable digests. Either way it
                # cannot admit a win, and no oracle evidence exists to attribute.
                excluded["no_oracle_receipt"] = excluded.get("no_oracle_receipt", 0) + 1
                continue
            oracles = four_pass_oracles(receipt)
            if oracles is None:
                excluded["oracle_fail"] = excluded.get("oracle_fail", 0) + 1
                for name in failing_oracles(receipt):
                    failing[name] = failing.get(name, 0) + 1
                continue
            if digests[1] != source_digests[index_]:
                raise DistillExportError(
                    f"line {index_ + 1}: oracle receipt input_sha256 {digests[1]} "
                    f"does not match the source rollout line {source_digests[index_]}"
                )
            input_digest = digests[1]

        problem = _payload_problem(trace)
        if problem is not None:
            raise DistillExportError(f"line {index_}: verified trace {trace_id!r}: {problem}")

        admitted += 1
        rendered_anywhere = False
        for family in families:
            try:
                rows[family].append(export_row(
                    trace, family, config_by_family[family],
                    oracles=oracles, input_sha256=input_digest,
                ))
                rendered_anywhere = True
            except DistillExportError as exc:
                code = "gemma4_unsupported_role" if "cannot render role" in str(exc) else "render"
                unrenderable[family][code] = unrenderable[family].get(code, 0) + 1
        if not rendered_anywhere:
            raise DistillExportError(f"line {index_}: trace {trace_id!r} rendered for no family")

    if verified == 0:
        raise DistillExportError(
            f"no verified rollout traces: {rejected} rejected "
            f"({', '.join(sorted(rejection_codes)) or 'no findings recorded'})"
        )
    if admitted == 0:
        raise DistillExportError(
            f"no rollout passed all four oracles: {verified} verified, "
            f"{', '.join(f'{count} {code}' for code, count in sorted(excluded.items()))}"
            if prescreened is None else f"no rollout admitted: {verified} verified"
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
        "oracle": {
            "schema": RECEIPT_SCHEMA,
            "oracles": list(ORACLES),
            "receipts": sum(1 for receipt in (oracle_receipts or ()) if _receipt_digests(receipt)),
            "prescreened": prescreened,
            "admitted": admitted,
            "excluded": dict(sorted(excluded.items())),
            "failing": dict(sorted(failing.items())),
        },
        "answer_only": True,
        "unrenderable": {family: counts for family, counts in unrenderable.items() if counts},
        "families": {family: {"rows": rows[family]} for family in families},
    }


def _family_slug(family: str) -> str:
    return family.rsplit("-", 1)[-1].lower()


def source_digests(batch: Path) -> list[str]:
    """SHA-256 of every non-blank source rollout line, in source order."""
    return [
        hashlib.sha256(line.rstrip(b"\r\n")).hexdigest()
        for line in batch.read_bytes().splitlines()
        if line.strip()
    ]


def write_outputs(receipt: dict[str, Any], families: Sequence[str], out_dir: Path) -> dict[str, Any]:
    """Write one SFT JSONL per family, ``receipt.json`` and ``SHA256SUMS``.

    Paths recorded in the receipt are file names, never absolute paths, so the
    same source batch always produces the same artifact bytes and ``--verify``
    can compare a rebuild with what was published. ``SHA256SUMS`` is sorted and
    ``sha256sum -c``-readable, so integrity can be checked without the sources.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    for family in families:
        rows = receipt["families"][family]["rows"]
        payload = "".join(
            json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows
        )
        name = f"distill-sft-{_family_slug(family)}.jsonl"
        (out_dir / name).write_text(payload, encoding="utf-8")
        receipt["families"][family].update({
            # Both keys hold the artifact-relative name, so the receipt bytes
            # never depend on where the artifact was built. A caller that reads
            # the files back joins this with the directory it asked for.
            "file": name,
            "out": name,
            "sha256": hashlib.sha256(payload.encode("utf-8")).hexdigest(),
            "rows": len(rows),
            # Repeated samples of one prompt can agree; report it rather than
            # let the row count imply more distinct distillation data than exists.
            "distinct_texts": len({row["text"] for row in rows}),
        })
    (out_dir / "receipt.json").write_text(
        json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_sums(out_dir, artifact_files(families))
    return receipt


def write_sums(out_dir: Path, names: Sequence[str]) -> None:
    """Write ``SHA256SUMS`` over ``names`` in ``out_dir``, sorted by name."""
    entries = []
    for name in sorted(names):
        digest = hashlib.sha256((out_dir / name).read_bytes()).hexdigest()
        entries.append(f"{digest}  {name}\n")
    (out_dir / "SHA256SUMS").write_text("".join(entries), encoding="utf-8")


def artifact_files(families: Sequence[str]) -> list[str]:
    """Every file a complete artifact holds, ready for ``sha256sum -c``."""
    return sorted([f"distill-sft-{_family_slug(family)}.jsonl" for family in families]
                  + ["receipt.json"])


def compare_artifact(expected: Path, actual: Path, families: Sequence[str]) -> None:
    """Refuse unless ``actual`` holds exactly the rebuilt artifact, byte for byte.

    Only the artifact's own files are compared, so an artifact directory may
    also hold the source batch and receipts. The bytes come from a rebuild over
    the source batch, so a row edited in place with recomputed digests still
    fails here.
    """
    names = [*artifact_files(families), "SHA256SUMS"]
    missing = [name for name in names if not (actual / name).is_file()]
    if missing:
        raise DistillExportError(f"artifact is missing {', '.join(missing)}")
    changed = [
        name for name in names
        if (expected / name).read_bytes() != (actual / name).read_bytes()
    ]
    if changed:
        raise DistillExportError(f"artifact does not match its source rollouts: {', '.join(changed)}")
    # The published SHA256SUMS must describe the files actually present, so a
    # hand-edited checksum file cannot pass while claiming integrity.
    listed: dict[str, str] = {}
    for line in (actual / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        digest, _, name = line.partition("  ")
        if name:
            listed[name] = digest
    if set(listed) != set(artifact_files(families)):
        raise DistillExportError("SHA256SUMS does not list exactly the artifact files")
    for name, digest in listed.items():
        if hashlib.sha256((actual / name).read_bytes()).hexdigest() != digest:
            raise DistillExportError(f"SHA256SUMS does not match {name}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("batch", type=Path, help="teacher-rollout batch (JSON or JSONL)")
    parser.add_argument("--model", required=True, choices=("SelfForge-12B", "SelfForge-35B", "both"))
    parser.add_argument("--oracle-receipts", type=Path,
                        help="scripts/verify_594b_rollouts.py output; only four-pass rollouts are exported")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--out-dir", type=Path, default=Path("."),
                      help="output directory (default: .)")
    mode.add_argument("--verify", type=Path, metavar="DIR",
                      help="rebuild from the batch and receipts, then compare every byte with DIR")
    parser.add_argument("--receipt", type=Path, help="also write the strict JSON receipt here")
    parser.add_argument("--json", action="store_true", help="print the receipt to stdout")
    return parser


def _refusal(message: str, args: argparse.Namespace) -> int:
    print(f"distill_export: {message}", file=sys.stderr)
    refusal = {
        "schema": SCHEMA,
        "ok": False,
        "error": message,
        "refuse": REFUSE,
    }
    # A refusal is recorded only where the caller asked for it: writing into a
    # default ``--out-dir`` would litter the working tree on every bad batch.
    if args.receipt is not None:
        args.receipt.parent.mkdir(parents=True, exist_ok=True)
        args.receipt.write_text(json.dumps(refusal, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if args.json:
        print(json.dumps(refusal, sort_keys=True))
    return REFUSE


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    families = ["SelfForge-12B", "SelfForge-35B"] if args.model == "both" else [args.model]
    try:
        traces = load_batch(args.batch)
        receipts = None if args.oracle_receipts is None else load_receipts(args.oracle_receipts)
        receipt = export_batch(
            traces, families,
            oracle_receipts=receipts,
            source_digests=source_digests(args.batch),
        )
        # Stage the artifact beside its destination, then publish it whole.
        parent = (args.verify or args.out_dir).parent
        parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=parent) as tmp:
            stage = Path(tmp) / "artifact"
            receipt = write_outputs(receipt, families, stage)
            if args.verify is not None:
                compare_artifact(stage, args.verify, families)
            elif args.out_dir.is_dir() and any(args.out_dir.iterdir()):
                # A populated target cannot be swapped by rename, so move the
                # files in one pass; every file is written before any replace.
                for name in [*artifact_files(families), "SHA256SUMS"]:
                    os.replace(stage / name, args.out_dir / name)
            else:
                # Otherwise the whole directory appears at once, or not at all.
                args.out_dir.parent.mkdir(parents=True, exist_ok=True)
                stage.rename(args.out_dir)
    except (OSError, ValueError) as exc:
        return _refusal(str(exc), args)
    if args.receipt is not None:
        args.receipt.parent.mkdir(parents=True, exist_ok=True)
        args.receipt.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if args.json:
        print(json.dumps(receipt, sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover - exercised through main()
    raise SystemExit(main())
