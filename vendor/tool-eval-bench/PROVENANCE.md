# tool-eval-bench

- Upstream: https://github.com/SeraphimSerapis/tool-eval-bench
- Vendored at commit: c009c85a4483 (main, 2026-12-20; PyPI 3.3.0)
- License: MIT (LICENSE in this directory)
- Why vendored: deterministic multi-turn tool-calling benchmark —
  109 scenarios across 16 categories (69 standard TC-01..TC-69,
  categories A-O, plus 40 Hard Mode TC-70..TC-109, category P),
  machine-checkable per-scenario evaluators, OpenAI-compatible /
  vLLM / SGLang / llama.cpp / Gemini / Anthropic adapters. SelfForge
  wires it as the Tier-2 coding/tool canary (Joshua #14781):
  `scripts/tool_call_bench.py` runs a cohort against an
  OpenAI-compatible endpoint and emits a receipt JSON + A/B matrix.
- Layout: `tool_eval_bench/` is upstream `src/tool_eval_bench`
  byte-identical at the pinned commit except for the local edits below
  (the package root, not a repo
  mirror — upstream tests/, docs/, web app, and packaging live in the
  source repo).
- Local edits: `compare_reports/_html.py` leaves out its CDN styles and
  fonts when `SELFFORGE_AIRGAPPED=1` (see `docs/airgap-audit.md`).
- Runtime deps (not vendored): `httpx>=0.28` (or the `httpx2` drop-in
  that transformers>=5.27 installs), `pyyaml>=6`, `rich>=14`.
  `scripts/tool_call_bench.py` imports the package lazily so unit
  tests of the wrapper need none of them.
