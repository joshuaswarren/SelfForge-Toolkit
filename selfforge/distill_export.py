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

Oracle gate: a trace is exported only when its receipt from the local verifier
(``scripts/verify_594b_rollouts.py``, schema ``selfforge-594b-rollout-receipt/2``,
bound to the trace by ``trace_sha256``) shows a pass from each of the four
oracles — kernel, inference, rsi and remnic — and an overall pass. A trace
without such a receipt is excluded and counted; a batch with no receipts at all
refuses the run. Every exported row carries the four oracle verdicts it was
admitted on.

Fail-closed policy: rows the verifier rejects are skipped and counted (the
exporter audits, it does not trust a "verified" label); a verified trace with
an unusable payload (missing/empty response, malformed messages, duplicate
``trace_id``) refuses the whole run with exit 44 and a strict JSON receipt.
A verified trace whose prompt roles a family cannot render (e.g. ``system``
under ``gemma4_unified``) is counted per family as ``unrenderable``.

Usage::

    python3 -m selfforge.distill_export batch.jsonl --model both --out-dir out \
        --oracle-receipts receipts.jsonl
    python3 scripts/distill_export.py batch.jsonl --model SelfForge-12B --json \
        --oracle-receipts receipts.jsonl
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from selfforge.teacher_rollout_verifier import verify_teacher_rollout

SCHEMA = "selfforge-distill-export/1"
REFUSE = 44  # same refuse convention as gen8_data_template_hygiene / sft_overfit_guard
# The local verifier's per-rollout receipt (scripts/verify_594b_rollouts.py): a
# rollout reaches SFT only with a pass from every one of these four oracles.
RECEIPT_SCHEMA = "selfforge-594b-rollout-receipt/2"
ORACLES = ("kernel", "inference", "rsi", "remnic")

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


def four_pass(receipt: Any) -> bool:
    """True only for a local-verifier receipt whose four oracle lines and overall verdict all pass."""
    oracles = receipt.get("oracles") if isinstance(receipt, dict) else None
    return (isinstance(receipt, dict) and receipt.get("schema") == RECEIPT_SCHEMA
            and receipt.get("verdict") == "pass" and isinstance(oracles, dict)
            and all(isinstance(oracles.get(o), dict) and oracles[o].get("verdict") == "pass" for o in ORACLES))


def failing_oracles(receipt: Any) -> list[str]:
    """Why a receipt is not a four-pass one: each oracle that did not pass, or ``verdict`` when they all
    did but the verifier still refused the rollout (no reference owns its prompt)."""
    oracles = receipt.get("oracles") if isinstance(receipt, dict) else None
    if not isinstance(oracles, dict):
        return list(ORACLES)
    failed = [o for o in ORACLES if not isinstance(oracles.get(o), dict) or oracles[o].get("verdict") != "pass"]
    return failed or ["verdict"]


def load_receipts(path: Path) -> list[dict[str, Any]]:
    """Load the local verifier's JSONL receipts, refusing duplicate keys and anything but objects."""
    receipts: list[dict[str, Any]] = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line, object_pairs_hook=_no_duplicate_keys)
        except json.JSONDecodeError as exc:
            raise DistillExportError(f"{path}: line {number} is not strict JSON: {exc}") from exc
        if not isinstance(row, dict):
            raise DistillExportError(f"{path}: line {number} is not a JSON object")
        receipts.append(row)
    return receipts


def oracle_index(receipts: Sequence[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Receipts by the ``trace_sha256`` they are bound to; a digest that appears twice refuses the run."""
    index: dict[str, dict[str, Any]] = {}
    for receipt in receipts:
        digest = receipt.get("trace_sha256")
        if not isinstance(digest, str):
            continue  # a receipt for a rollout the teacher verifier rejected binds to nothing
        if digest in index:
            raise DistillExportError(f"duplicate oracle receipt for trace_sha256 {digest}")
        index[digest] = receipt
    return index


def export_row(trace: dict[str, Any], family: str, config: dict[str, str],
               oracles: Mapping[str, str] | None = None) -> dict[str, Any]:
    """Render one verified trace as an answer-only SFT row for ``family``."""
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
        "oracles": dict(oracles) if oracles else {},
        "family": family,
        "model": config["model"],
        "model_type": config["model_type"],
        "template": config["template"],
        "teacher": trace.get("teacher", {}).get("model"),
        "target": target,
        "trace_sha256": trace.get("trace_sha256"),
        "text": prompt + completion,
        "prompt": prompt,
        "completion": completion,
    }


# ---------------------------------------------------------------------------
# Batch export
# ---------------------------------------------------------------------------

def export_batch(traces: Sequence[dict[str, Any]], families: Sequence[str], *,
                 oracle_receipts: Sequence[dict[str, Any]] | None = None) -> dict[str, Any]:
    """Re-verify every row, keep only the rollouts with four oracle passes, and render those.

    Returns a receipt dict with the rendered rows attached per family under
    ``"rows"`` and the oracle gate counted under ``"oracle"``. Raises
    :class:`DistillExportError` (refuse, exit 44) when no oracle receipts are
    given, a verified trace has an unusable payload, ``trace_id`` values repeat,
    no requested family receives any row, or no rollout passed all four oracles.
    """
    if oracle_receipts is None:
        raise DistillExportError(
            "no oracle receipts: a rollout reaches SFT only with a pass from each of "
            + ", ".join(ORACLES))
    index = oracle_index(oracle_receipts)
    config_by_family = _families()
    verified = 0
    rejected = 0
    rejection_codes: dict[str, int] = {}
    unrenderable: dict[str, dict[str, int]] = {family: {} for family in families}
    rows: dict[str, list[dict[str, Any]]] = {family: [] for family in families}
    seen_ids: set[str] = set()
    admitted = 0
    excluded: dict[str, int] = {}
    failing: dict[str, int] = {}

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
        problem = _payload_problem(trace)
        if problem is not None:
            raise DistillExportError(f"line {index_}: verified trace {trace_id!r}: {problem}")

        # The oracle gate: the receipt is bound to this exact trace by its sealed
        # digest, and must show a pass from every oracle. Anything else stays out.
        receipt = index.get(trace.get("trace_sha256")) if isinstance(trace.get("trace_sha256"), str) else None
        if receipt is None or receipt.get("trace_id") != trace_id:
            excluded["no_oracle_receipt"] = excluded.get("no_oracle_receipt", 0) + 1
            continue
        if not four_pass(receipt):
            excluded["oracle_fail"] = excluded.get("oracle_fail", 0) + 1
            for oracle in failing_oracles(receipt):
                failing[oracle] = failing.get(oracle, 0) + 1
            continue
        admitted += 1
        verdicts = {oracle: "pass" for oracle in ORACLES}

        rendered_anywhere = False
        for family in families:
            try:
                rows[family].append(export_row(trace, family, config_by_family[family], verdicts))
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
            f"{', '.join(f'{v} {k}' for k, v in sorted(excluded.items()))}")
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
            "receipts": len(oracle_receipts),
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
    parser.add_argument("--oracle-receipts", type=Path, required=True,
                        help="scripts/verify_594b_rollouts.py output; only four-pass rollouts are exported")
    parser.add_argument("--json", action="store_true", help="print the receipt to stdout")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    families = ["SelfForge-12B", "SelfForge-35B"] if args.model == "both" else [args.model]
    try:
        traces = load_batch(args.batch)
        oracle_receipts = load_receipts(args.oracle_receipts)
        receipt = export_batch(traces, families, oracle_receipts=oracle_receipts)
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
