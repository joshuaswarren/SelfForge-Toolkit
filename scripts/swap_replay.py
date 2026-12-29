#!/usr/bin/env python3
"""Swap-replay a BaseModelUpgradePack (selfforge/swap_replay.py).

    python3 scripts/swap_replay.py pack.tar \
        --swap "meta-llama/Meta-Llama-3-8B" --swap "Qwen/Qwen2-7B" --probes recall-probes.jsonl \
        --tokenizer meta-llama/Meta-Llama-3-8B=tokenizer.json --run-graders

Exit 0: 100% replay parity on every swap. 1: refused, reason on stderr, stdout empty. 2: wrong
arguments. 4: the replay ran and parity is below 1.0; stdout is one JSON receipt.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from selfforge.swap_replay import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
