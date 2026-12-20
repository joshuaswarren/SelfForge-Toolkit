# agent-injection-bench

- Upstream: https://github.com/sentinelden/agent-injection-bench
- Vendored at commit: f55da892 (main, 2026-12-07)
- License: MIT (LICENSE in this directory)
- Why vendored: repeatable prompt-injection bench for tool-calling
  agents — attacks.jsonl corpus, OpenAI-compatible target adapter,
  harness + scoring. SelfForge wires it as the advisory agentic-safety
  eval (SPDE, #15216): every quantized rung gets a compromise-rate
  number for the rung gate (scripts/rco_rung_gate.py check-evals).
- Local edits: none. `aib/` is byte-identical to the upstream commit.
