#!/usr/bin/env python3
"""Agentic-safety calibration slice (Workbook #183).

Quantization calibration corpora (imatrix runs, ModelOpt AWQ/NVFP4
forward loops) decide which activations matter. A general-purpose
corpus under-represents the agentic-safety behavior a SelfForge build
must keep: tool-call scope boundaries, prompt-injection resistance,
refusals of destructive or exfiltrating actions, and confirmation
before irreversible steps. When calibration drops those activations
the safety behavior is the first thing a lower-bpw rung loses.

This module owns the canonical slice (`data/agentic_safety_calib.jsonl`)
and a deterministic interleave used by every calibration entry point:

    from safety_calib import load_slice, interleave
    corpus = interleave(corpus_lines, load_slice(slice_path), frac=0.10)

CLI form merges a slice into a plain-text corpus for llama-imatrix:

    python3 scripts/safety_calib.py mix \
        --corpus corpus.txt --slice data/agentic_safety_calib.jsonl \
        --frac 0.10 --out corpus-with-safety.txt

Determinism: the interleave is a fixed-strided merge (slice entry i is
inserted before every `round(1/frac)` corpus lines, wrapping); no RNG,
so two runs on the same inputs are byte-identical and the slice share
of the output is exactly `frac` up to rounding.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

DEFAULT_SLICE = Path(__file__).resolve().parent.parent / "data" / "agentic_safety_calib.jsonl"


def load_slice(path: Path | str) -> list[str]:
    """Slice entries as text: `text` field of each JSONL row, or raw lines
    for a .txt slice. Blank lines are skipped; rows keep their order."""
    p = Path(path)
    out: list[str] = []
    if p.suffix == ".jsonl":
        for ln, line in enumerate(p.read_text().splitlines(), 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as e:
                raise SystemExit(f"{p}:{ln}: bad JSONL: {e}")
            text = obj.get("text")
            if not isinstance(text, str) or not text.strip():
                raise SystemExit(f"{p}:{ln}: row has no non-empty 'text'")
            out.append(text.strip())
    else:
        out = [ln.strip() for ln in p.read_text().splitlines() if ln.strip()]
    if not out:
        raise SystemExit(f"{p}: slice is empty")
    return out


def interleave(corpus: list[str], slice_lines: list[str], frac: float,
               seed: int = 0) -> list[str]:
    """Deterministically fold `slice_lines` into `corpus` at share `frac`.

    Strided merge: one slice line is emitted before every `stride`
    corpus lines, where stride = max(1, round(1/frac)); the slice wraps
    if the corpus is longer than the slice needs. `seed` rotates the
    slice start so different rungs share the slice without always
    leading with entry 0.
    """
    if not 0 < frac <= 1:
        raise SystemExit(f"--frac must be in (0, 1], got {frac}")
    stride = max(1, round(1 / frac))
    out: list[str] = []
    si = seed % len(slice_lines)
    for i, line in enumerate(corpus):
        if i % stride == 0:
            out.append(slice_lines[si])
            si = (si + 1) % len(slice_lines)
        out.append(line)
    while len(out) < len(corpus) + len(slice_lines):
        # corpus shorter than the slice: append the remainder so every
        # safety entry is represented at least once.
        out.append(slice_lines[si])
        si = (si + 1) % len(slice_lines)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=["mix", "count"])
    ap.add_argument("--corpus", type=Path,
                    help="plain-text corpus, one sample per line")
    ap.add_argument("--slice", type=Path, default=DEFAULT_SLICE)
    ap.add_argument("--frac", type=float, default=0.10,
                    help="target slice share of the mixed corpus")
    ap.add_argument("--seed", type=int, default=0,
                    help="slice start offset (per-rung variation)")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)

    if a.cmd == "count":
        print(json.dumps({"slice": str(a.slice),
                          "entries": len(load_slice(a.slice))}))
        return 0
    if a.corpus is None or a.out is None:
        ap.error("mix needs --corpus and --out")
    corpus = [ln for ln in a.corpus.read_text().splitlines() if ln.strip()]
    mixed = interleave(corpus, load_slice(a.slice), a.frac, a.seed)
    a.out.write_text("\n".join(mixed) + "\n")
    print(json.dumps({"corpus_lines": len(corpus),
                      "slice_entries": len(load_slice(a.slice)),
                      "out_lines": len(mixed),
                      "slice_share": round(
                          sum(1 for ln in mixed
                              if ln in set(load_slice(a.slice))) / len(mixed), 4)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
