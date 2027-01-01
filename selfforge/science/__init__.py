"""Training-science analytical modules (NumPy/SciPy only).

Complements ``selfforge.lora_sizer``, ``selfforge.reverse_query``, and
``scripts.adapter_soup_lab`` with framework-agnostic reference math:

- ``codelength``: exact dataset code length in bits, cluster design effect
  (``n_eff``), and an arithmetic-coder verification check.
- ``rank_sizing``: spiked random-matrix LoRA detectability thresholds, rank
  budgets, optimal layer-subset selection, and empirical spectrum estimation.
- ``reverse_query``: distributional length matching, spec-likeness C2ST,
  answer-leakage detection, and diversity/MMR filters for reverse prompts.
- ``ladder``: four-rung trajectory ladder (teacher/hint/self/rl) yield math,
  Wilson-gated rung selection, and canary hint-strip leak detectors.
- ``souping``: DARE, TIES, SLERP, Karcher spherical mean, and quadratic/cubic
  soup stability bounds plus LoRA factor-averaging bias.
- ``stats``: Wilson interval, two-proportion MDE, and exact paired sign test.
"""
from __future__ import annotations

from . import codelength, ladder, rank_sizing, reverse_query, souping, stats

__all__ = [
    "codelength",
    "ladder",
    "rank_sizing",
    "reverse_query",
    "souping",
    "stats",
]
