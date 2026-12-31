"""Verify Fireworks Inkling 2 Small (594B) sampler output before distillation.

One sampler call returns one rollout: a sequence of independently sealed
teacher units (one prompt, sampled answer and sparse logits per step). Pass a
sampler to sample_and_export, or replay its captured JSONL files locally::

    python -m selfforge.fireworks_rollouts --rollouts a.jsonl b.jsonl --out-dir runs/sft
    python -m selfforge.fireworks_rollouts --dry-run --out-dir runs/g21

Neither CLI mode makes API requests. FireworksFreeClient is training-only;
a free training session does not authorize sampling.
"""
from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Sequence
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from typing import Any, TypeVar

from . import distill_export, teacher_rollout_verifier as verifier

Request = TypeVar("Request")
# Named as the preset oracle in the export receipt, so a sampler export is never
# mistaken for a four-oracle (kernel/inference/rsi/remnic) gated dataset.
PRESCREENED_ORACLE = "selfforge.fireworks_rollouts.teacher_verifier"
Trace = dict[str, Any]


def sample_and_export(
    requests: Iterable[Request],
    sample: Callable[[Request], Iterable[Trace]],
    out_dir: Path,
    *,
    families: Sequence[str] = tuple(distill_export.TEMPLATES),
) -> dict[str, Any]:
    """Verify each step as the sampler yields it. Never repair sampler receipts.

    Unlike a best-effort batch export, a broken or empty rollout stops sampling
    and refuses the entire run before any SFT output is written.
    """
    selected = set(families)
    if not selected or len(selected) != len(families) or not selected.issubset(distill_export.TEMPLATES):
        raise ValueError("select one or more distinct supported student families")
    traces: list[Trace] = []
    sizes = []
    targets = Counter()
    for number, request in enumerate(requests, 1):
        start = len(traces)
        for trace in sample(request):
            report = verifier.verify_teacher_rollout(trace)
            report.require()
            targets[report.target] += 1
            traces.append(trace)
        if len(traces) == start:
            raise ValueError(f"rollout {number} returned no teacher units")
        sizes.append(len(traces) - start)

    # The exporter independently re-verifies the exact traces, including the
    # messages and responses covered by the sampler's original digests. The
    # sampler is its own oracle here: every unit was graded by the teacher
    # verifier above before it was kept, which is recorded on the receipt
    # rather than dressed up as four local-oracle passes it never produced.
    receipt = distill_export.export_batch(
        traces, families, prescreened=PRESCREENED_ORACLE,
    )
    if receipt["batch"]["verified"] != len(traces) or receipt["unrenderable"]:
        raise ValueError("not all sampled units verified and rendered for every requested model")
    receipt["sampler"] = {
        "rollouts": len(sizes),
        "units_per_rollout": sizes,
        "targets": dict(targets),
    }
    return distill_export.write_outputs(receipt, families, out_dir)


# Each synthetic trajectory walks a different buffer. One answer becomes the
# starting offset of the next step; no row is duplicated to meet the CI floor.
_DRY_RUN = (("cuda", "sm_89", 4), ("metal", "apple-m4-max", 8), ("cuda", "sm_90", 16))


def _synthetic_rollout(request: tuple[str, str, int]) -> Iterator[Trace]:
    backend, arch, stride = request
    offset = 1024 * stride
    for step in range(100):
        prompt = (
            f"The byte offset is {offset}. Advance by {stride} bytes. "
            "Return only the new byte offset."
        )
        offset += stride
        response = str(offset)
        # Deterministic byte tokens and a two-entry probe head, not real logits.
        tokens = list(response.encode("ascii"))
        yield verifier.seal_teacher_rollout({
            "schema": verifier.SCHEMA,
            "trace_id": f"synthetic-594b-{arch}-{step:03d}",
            "teacher": {
                "model": verifier.INKLING_2_SMALL_594B_MODEL,
                "parameter_count": verifier.TEACHER_PARAMETER_COUNT,
            },
            "target": {"backend": backend, "arch": arch},
            "vocab_size": 262144,
            "tokens": tokens,
            "logits": [{"indices": [0, token], "values": [-1.25, 8.5]} for token in tokens],
            "messages": [{"role": "user", "content": prompt}],
            "response": response,
        })


def _check_dry_run(receipt: dict[str, Any], out_dir: Path) -> None:
    """Check the files on disk, not just the exporter's in-memory counts."""
    sampler = receipt["sampler"]
    if sampler["rollouts"] != 3 or set(sampler["targets"]) != {"cuda", "metal"}:
        raise ValueError("dry-run requires three rollouts covering CUDA and Metal")
    for family, output in receipt["families"].items():
        data = (out_dir / output["out"]).read_bytes()
        if hashlib.sha256(data).hexdigest() != output["sha256"]:
            raise ValueError(f"{family}: SFT file does not match export receipt")
        rows = [json.loads(line) for line in data.splitlines()]
        if not (len(rows) == output["rows"] == receipt["batch"]["verified"] >= 300):
            raise ValueError(f"{family}: expected all verified units and at least 300 rows")
        if len({row["text"] for row in rows}) != len(rows):
            raise ValueError(f"{family}: duplicate synthetic training examples")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--rollouts", nargs="+", type=Path,
                        help="sealed sampler JSONL, one file per rollout")
    source.add_argument("--dry-run", action="store_true",
                        help="sample three synthetic 100-step rollouts offline")
    parser.add_argument("--model", choices=(*distill_export.TEMPLATES, "both"), default="both")
    parser.add_argument("--out-dir", required=True, type=Path, help="new or empty output directory")
    args = parser.parse_args(argv)
    families = tuple(distill_export.TEMPLATES) if args.model == "both" else (args.model,)
    try:
        # Publish both students and the receipt together, never a partial run.
        out = args.out_dir
        out.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=out.parent) as tmp:
            stage = Path(tmp)
            if args.dry_run:
                receipt = sample_and_export(_DRY_RUN, _synthetic_rollout, stage, families=families)
                _check_dry_run(receipt, stage)
            else:
                receipt = sample_and_export(
                    args.rollouts, verifier.load_traces, stage, families=families
                )
            receipt["sampler"]["dry_run"] = args.dry_run
            for output in receipt["families"].values():
                output["out"] = str(out / Path(output["out"]).name)
            result = json.dumps(receipt, sort_keys=True, indent=2)
            (stage / "receipt.json").write_text(result + "\n", encoding="utf-8")
            stage.rename(out)
    except (OSError, ValueError) as exc:
        print(f"fireworks_rollouts: {exc}", file=sys.stderr)
        return distill_export.REFUSE
    print(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
