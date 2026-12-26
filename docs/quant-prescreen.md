# Quant-recipe pre-screen: fingerprint once, evaluate many (Track 1, #17938)

Mixed-precision quant-recipe search needs a sensitivity/perplexity-drop
proxy per candidate recipe. The naive loop re-reads and re-quantizes the
model for every candidate — O(recipes × model bytes). At 24 recipes over
a harvest-scale model that dominates recipe-search wall time.

`scripts/quant_prescreen.py` inverts the loop: **one streaming pass** over
the model computes a per-tensor quantization-error fingerprint (per-group
symmetric-absmax reconstruction error at each candidate bit width, group
sum-of-squares, tensor role from the name), and every recipe is then
evaluated **in closed form over the cached fingerprints** — no tensor is
touched again.

## Design

- `quantize_group_absmax(w, bits)` is the single quantizer used by *both*
  the fingerprint pass and the naive baseline, so the fast path is
  correct by construction and pinned by test (cached err == direct
  requantize err, exact to 1e-9).
- Roles (`attention` 3.0, `lm_head` 2.5, `embedding` 2.0, `norm` 4.0,
  `down_proj` 1.2, `gate_up` 1.0, `other`) are explicit table values,
  auditable — the standard mixed-precision ordering, no magic numbers.
- `proxy_penalty` = role-weighted mean relative error; `sweep_fast` ranks
  any number of recipes over the cache; `sweep_naive` is the honest
  matched baseline (re-read + re-quantize per recipe).
- Readers: GGUF (`gguf.GGUFReader`, sequential tensor access) and
  safetensors (`safe_open`, mmap-backed) — both hard requirements
  (`requirements.txt`), both streaming-style (tensor released after its
  fingerprint is taken).
- The proxy **ranks** recipes; the final perplexity always comes from
  real forward passes on the shortlist. Stated in the CLI output and the
  report JSON — this tool decides what to spend those passes on.

## Benchmark

`scripts/bench_quant_prescreen.py` builds one synthetic transformer-shaped
GGUF (64 tensors @ 256×256, deterministic seed), then runs the same
deterministic recipe set through both paths:

- **Correctness gate**: ranked lists must be identical (same penalties,
  same order, same winner) — fingerprints are only valid if they
  reproduce the naive numbers exactly.
- **Timing**: naive does `R × model` reads; fast does one pass plus R
  closed-form evaluations of microseconds each, so the ratio grows with
  the recipe count. Timing evidence is printed (`--json-out`); equality
  is what the script enforces. No wall-time ratio is claimed here — run
  the bench on your hardware.

## Tests

`tests/test_quant_prescreen.py` (CI-run):

- fingerprint-vs-direct-requantization equality (the core pin);
- group-view edge shapes (non-multiple sizes, tiny tensors);
- zero-tensor exactness; role mapping table;
- weighted-penalty closed form verified against the formula;
- unsupported-width refusal; auto-recipe determinism and coverage;
- GGUF reader round-trip (fingerprints match direct computation);
- safetensors reader parity; unknown-format refusal;
- **fast == naive sweep** on a real toy GGUF (the matched pin at unit
  scale) + CLI report shape.

## Honest scope notes

- The proxy is weight-only (no activation/imatrix data); it ranks
  candidates for the expensive measurement stage, it does not replace it.
- Bit widths are 4/8 symmetric per-group absmax — a proxy for the real
  k-quant families; the ranking objective (per-tensor relative error,
  role-weighted) transfers, the absolute error scale does not.
- The benchmark is an operator harness; CI proves the correctness claim.
