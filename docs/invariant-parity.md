# Prefill == decode parity gate (Invariant-kernel)

ByteDance [Invariant-kernel](https://github.com/bytedance/Invariant-kernel) (MIT) rewrites the inference and
training operator stacks around one fixed reduction order, so a token scored during rollout decode, during rollout
prefill and in the trainer forward has bit-identical log-probs. `scripts/invariant_kernel.py` already makes the
logp evaluation deterministic; it cannot see the stage before it (the matmul/attention that made the logits).
`scripts/invariant_parity.py` is the check for that stage and the hand-off to the real kernels.

## What it checks

For one trajectory `(prompt_ids, gen_ids)` an engine is asked for the rows that predict each generated token twice:

- `score_prefill`: one prefill over `prompt + gen[:-1]`;
- `score_decode`: prefill of the prompt, then the generated tokens fed back one at a time through the cached decode path.

Every element must be bit-identical (int bit patterns, so `-0.0 != +0.0` and NaN payloads count). The receipt
(`invariant-parity/1`) reports `bitwise`, `n_mismatch`, `max_ulp`, `max_abs` and the first mismatching index.
`verify_batch_invariance` adds the `bs=1 == bs=N` check.

## Where it is wired

| Harness | Hook | Behaviour |
|---|---|---|
| Gen-5/Gen-6 RL step | `RecipeConfig(parity_check=True, parity_engine=...)`, `PolicyRollout.prompt_ids/gen_ids` | `rl_step` adds `prefill_decode_parity` to the receipt and fails the step on any mismatch, a rollout without ids, or no engine. Off by default. |
| Held-out eval | `gen5_verify.py --parity-receipt parity.json` / `run_heldout(parity_receipt=...)` | Verdict is FAIL unless the receipt is `invariant-parity/1`, bitwise and non-empty; the receipt is embedded in the verify receipt. |
| Stock or Invariant-kernel model | `python3 scripts/invariant_parity.py --model DIR --prompt-ids .. --gen-ids .. [--invariant]` | Writes a receipt; `--invariant` loads `AutoInvariantModelForCausalLM` and fails closed (exit 2) off B200. |

## What is and is not verified

Verified on CPU (`tests/test_invariant_parity.py`):

- a toy LM whose reductions are fixed-order folds is bitwise prefill == decode at prompt/gen lengths 1..33;
- the same LM with a row-count-dependent fold order (what a tiled matmul does between `[T, K]` and `[1, K]`) is
  caught with `max_ulp >= 1`;
- a stock Hugging Face Llama (tiny, random weights, fp32, CPU) is **not** bitwise: 26 / 507 / 922 max ULP at
  9+6 / 33+9 / 64+16 prompt+generated tokens. Stock kernels carry no promise, which is the problem Invariant-kernel solves;
- the RL-step and eval gates pass and fail on those engines, and refuse unaudited steps.

Not verified here (no B200 / vLLM on the build host):

- the parity of Invariant-kernel's own kernels. `--invariant` and `load_invariant_trainer` follow upstream's public
  API (`AutoInvariantModelForCausalLM.from_pretrained`) but have only been exercised through their fail-closed path;
- vLLM rollout vs trainer (upstream's `examples/integrations/02_verify_vllm_vs_trainer_0ulp.py` is the reference
  for that comparison; a `vllm` engine for this protocol is the next step on a B200 host);
- decode through the HF cache with Invariant-kernel's trainer adapters: upstream binds those for the training
  forward, so rollout decode parity is expected to come from the vLLM side.

## Constraints to plan around

- Upstream supports **B200 (sm_100) only** and the profiles `qwen35`, `gemma4`, `qwen38`, `qwen4_35b`, `glm5`.
  SelfForge-35B (Qwen4-35B-A3B) maps to `qwen4_35b` (`UPSTREAM_PROFILES`). SelfForge-9B is not in the map: upstream's
  `qwen35` profile is validated for the 35B-A3B geometry and fails closed on unrecognised models, so the 9B Gen-5
  runs keep using the reference ops until upstream confirms it.
- The 3090 and Mac paths cannot run Invariant-kernel; they can still run the parity *check* (stock kernels), which
  is how a stock run proves it is not bitwise.
- Name clash: upstream's import name is `invariant_kernel`, same as `scripts/invariant_kernel.py`. Run the CLI as its
  own process; `import_upstream` raises a clear error when the local file already shadows the package.
- Stock vLLM 0.32.0 needs `VLLM_DISABLE_COMPILE_CACHE=1`; `apply_upstream_env()` sets it without overriding.

## The step gate and the fixed-order helper (`rollout_parity_gate.py`, `det_reduce.py`)

`rollout_parity_gate.py` is the portable form of upstream's `rollout_probs_diff_max == 0` contract and now backs the
`invariant_kernel` audit of both `gen5_recipe.rl_step` and `gen6_recipe.rl_step`. It compares each rollout's
rollout-side and trainer-side per-token log-probs and passes only if every pair is bit-identical. Compared with the
bare `(a - b).abs().max() == 0` it replaced:

- a NaN gap cannot hide: `max(0.0, nan)` is `0.0` in Python, so a NaN trainer logit used to leave the audit clean
  (`tests/test_rollout_parity_gate.py::test_recipe_step_fails_on_a_nan_trainer_logit_that_the_old_audit_missed` fails
  on the old code); any non-finite logp now fails the gate;
- shape and dtype must match (no broadcasting, no value-equal bf16 vs float32);
- equality is by bit pattern, so `-0.0` vs `0.0` is a mismatch;
- the receipt gains `rollout_probs_diff_max` (probability space, float64) next to `max_gap` (log-prob space); both
  are `inf` for a pair that cannot be compared;
- nothing audited, or a rollout with only one side, still fails.

`det_reduce.py` states the property the upstream kernels are built on, from the algorithm and without upstream code:
`fixed_tree_sum` reduces each row in an order that depends only on the row length (fixed-width blocks from column 0,
a pairwise tree over adjacent elements inside a block, block partials folded left to right), and
`triton_fixed_tree_sum` runs the same order in one Triton program per row, so the grid never enters the arithmetic.
`batch_invariant` checks that a row alone, in a split batch and in the full batch gives the same bits. The Triton
kernel is verified bit-equal to the torch reference through Triton's CPU interpreter (`TRITON_INTERPRET=1`), so no GPU
is needed.

Scope limits: this fixes the order of one reduction. It does not make a model forward batch-invariant (matmul,
attention, norms and MoE routing carry their own orders; that is what Invariant-kernel's SM100 kernels do), the
upstream `tcgen05` kernels do not run on `sm_120` / `sm_121`, and the Triton kernel has only been run in the
interpreter here, not compiled for a GPU.
