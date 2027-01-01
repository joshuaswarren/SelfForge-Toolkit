#!/usr/bin/env python3
"""Build or verify the G21 SFT artifact: a gated 594B batch -> SelfForge-12B and 35B SFT.

    python3 scripts/g21_sft_artifact.py --samples samples.jsonl --receipts receipts.jsonl --out-dir out
    python3 scripts/g21_sft_artifact.py --samples samples.jsonl --receipts receipts.jsonl --verify out
    (cd out && sha256sum -c SHA256SUMS)      # integrity only, without the source batch

The inputs are the two files scripts/g21_rollout_gate.py checks: the original sampler output and
the local verifier's receipts. The whole batch must clear that gate (300+ rollouts, a pass for every
line), and every rollout must render for both students. Otherwise nothing is written.

The artifact holds distill-sft-12b.jsonl, distill-sft-35b.jsonl, receipt.json and SHA256SUMS.
receipt.json carries the SHA-256 of both source files, and each rollout's input_sha256 (its original
line) and trace_sha256 (its sealed trace) in source order. SFT rows follow the same order and carry
the same trace_sha256. The build is deterministic, so --verify rebuilds the artifact from the source
files and compares every byte.

Local receipts are unsigned: this proves which rollouts the SFT came from, not who sampled or graded
them. Exit 0 on success, 44 on refusal.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import g21_rollout_gate as gate  # noqa: E402
import verify_594b_rollouts as local  # noqa: E402
from selfforge import distill_export  # noqa: E402

SCHEMA = "selfforge-g21-sft-artifact/1"
FAMILIES = tuple(distill_export.TEMPLATES)


# Recorded on the export receipt so a prescreened artifact is never mistaken for
# a four-oracle (kernel/inference/rsi/remnic) gated one.
GATE_ORACLE = "scripts.g21_rollout_gate.local_verifier"


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def build(samples: bytes, receipts: bytes, out: Path) -> dict[str, Any]:
    """Gate, export and bind one batch into the existing directory ``out``."""
    counts = gate.check(io.BytesIO(samples), io.BytesIO(receipts))
    # The gate has matched each binding below to its receipt, so these are the approved rollouts.
    rollouts = [{key: binding[key] for key in ("line", "trace_id", "input_sha256", "trace_sha256", "verifier")}
                for binding, _, _ in local.prepared_samples(io.BytesIO(samples))]
    traces = [local.decode_row(line) for line in io.BytesIO(samples) if line.strip()]
    # ``gate.check`` above already refused anything without a passing local
    # verifier receipt for its line, so this batch is prescreened; the export
    # says so on its receipt instead of claiming four-oracle passes it never ran.
    export = distill_export.export_batch(traces, FAMILIES, prescreened=GATE_ORACLE)
    if export["batch"]["verified"] != counts.total() or export["unrenderable"]:
        raise ValueError(f"not every approved rollout renders for both students: {export['unrenderable']}")

    # Check the row order before anything is written, so a mismatch never
    # leaves a half-built artifact on disk for a caller that uses ``build``
    # directly instead of the staging ``main``.
    source_hashes = [rollout["trace_sha256"] for rollout in rollouts]
    for family in FAMILIES:
        rows = export["families"][family]["rows"]
        if [row["trace_sha256"] for row in rows] != source_hashes:
            raise ValueError(f"{family}: SFT rows do not match the source rollout hashes")

    distill_export.write_outputs(export, FAMILIES, out)

    families = {}
    for family in FAMILIES:
        # ``out`` is artifact-relative, so resolve it against the artifact dir.
        path = out / export["families"][family]["out"]
        data = path.read_bytes()
        rows = [json.loads(line) for line in io.BytesIO(data)]
        families[family] = {
            "file": path.name, "sha256": _sha(data), "rows": len(rows),
            # Repeated samples of one prompt can agree; report it instead of hiding it in the row count.
            "distinct_texts": len({row["text"] for row in rows}),
            "model": rows[0]["model"], "template": rows[0]["template"],
        }
    receipt = {
        "schema": SCHEMA, "ok": True,
        "source": {"samples_sha256": _sha(samples), "receipts_sha256": _sha(receipts),
                   "rollouts": len(rollouts), "by_verifier": dict(counts)},
        "families": families,
        "rollouts": rollouts,
    }
    (out / "receipt.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    names = sorted([entry["file"] for entry in families.values()] + ["receipt.json"])
    (out / "SHA256SUMS").write_text("".join(f"{_sha((out / name).read_bytes())}  {name}\n" for name in names),
                                    encoding="utf-8")
    return receipt


def compare(expected: Path, actual: Path) -> None:
    """Refuse unless ``actual`` holds exactly the rebuilt files, byte for byte."""
    want, have = ({path.name for path in directory.iterdir()} for directory in (expected, actual))
    if want != have:
        raise ValueError(f"artifact files differ: missing {sorted(want - have)}, unexpected {sorted(have - want)}")
    changed = [name for name in sorted(want) if (expected / name).read_bytes() != (actual / name).read_bytes()]
    if changed:
        raise ValueError(f"artifact does not match the source rollouts: {', '.join(changed)}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--samples", required=True, type=Path, help="original sampler JSONL")
    parser.add_argument("--receipts", required=True, type=Path, help="scripts/verify_594b_rollouts.py output")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--out-dir", type=Path, help="new or empty artifact directory")
    mode.add_argument("--verify", type=Path, metavar="DIR", help="rebuild and compare an existing artifact")
    args = parser.parse_args(argv)
    try:
        parent = args.out_dir.parent if args.out_dir else None
        if parent:
            parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=parent) as tmp:
            stage = Path(tmp) / "artifact"
            stage.mkdir()
            receipt = build(args.samples.read_bytes(), args.receipts.read_bytes(), stage)
            if args.verify:
                compare(stage, args.verify)
            else:
                stage.rename(args.out_dir)  # both students and the receipt appear together, or not at all
    except (OSError, ValueError) as exc:
        print(f"g21_sft_artifact: {exc}", file=sys.stderr)
        return distill_export.REFUSE
    print(json.dumps({key: receipt[key] for key in ("schema", "ok", "source", "families")}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
