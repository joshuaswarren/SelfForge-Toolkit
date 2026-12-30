#!/usr/bin/env python3
"""Apply a calibrated curvature-DWM update to a local checkpoint."""
from __future__ import annotations

import argparse
import re
from pathlib import Path
from zipfile import BadZipFile

if __package__:
    from .dwm_curvature_lib import abliterate_checkpoint
else:
    from dwm_curvature_lib import abliterate_checkpoint


def _window(value: str) -> tuple[int, int]:
    if re.fullmatch(r"[0-9]+:[0-9]+", value):
        try:
            start, end = map(int, value.split(":"))
            if start <= end:
                return start, end
        except ValueError:
            pass
    raise argparse.ArgumentTypeError("expected inclusive START:END with 0 <= START <= END")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog=("Nonzero alpha requires calibration keyed by full tensor name. "
                "Directions are [d_out] vectors or [d_out, rank] column bases; "
                "Hessians are [d_in] diagonals or [d_in, d_in] dense matrices. "
                "The mlx codec uses the host NumPy FP64 solver."),
    )
    parser.add_argument("--base-model", type=Path, required=True, help="checkpoint directory, weight file, or index")
    parser.add_argument("--output", type=Path, required=True, help="new or empty output directory")
    parser.add_argument("--alpha", type=float, default=2.0, help="edit strength; 0 copies weights unchanged")
    parser.add_argument("--rho", type=float, default=10.0, help="positive input-Hessian damping multiplier")
    parser.add_argument("--cap-pct", type=float, default=7.0, help="per-matrix deployed Frobenius cap; 0 disables")
    parser.add_argument("--norm-restore", choices=("none", "row"), default="none")
    parser.add_argument("--layer-window", type=_window, metavar="START:END", help="inclusive layer filter")
    parser.add_argument("--backend", choices=("auto", "numpy", "torch", "mlx"), default="auto")
    parser.add_argument("--directions-json", type=Path, help="defaults to directions.json next to the checkpoint")
    parser.add_argument("--hessian-json", type=Path, help="defaults to hessian.json next to the checkpoint")
    args = parser.parse_args(argv)
    try:
        receipt = abliterate_checkpoint(**vars(args))
    except (OSError, ValueError, RuntimeError, BadZipFile) as exc:
        parser.exit(2, f"{parser.prog}: {exc}\n")
    print(f"Wrote {receipt['changed_tensors']} changed tensor(s) to {args.output} (curvature_dwm_receipt.json)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
