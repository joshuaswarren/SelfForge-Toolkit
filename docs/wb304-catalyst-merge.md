# LoRA-catalyzed, Fisher-masked continual learning (WB #304)

`scripts/catalyst_merge.py` teaches a post-trained model something new without running
post-training again:

```
theta_new = theta_post + lambda * (m_rho * (theta_sim_ft - theta_sim))
```

This is catalyzed finetuning (arXiv:2612.34081, Wu, Chavan and Raghunathan, 2026-12-21),
written from the paper alone. Grafting (arXiv:2610.05872) has the same formula and uses a real
pretrained checkpoint as `theta_sim`. The paper trains every weight and moves the whole
update. The LoRA catalyst, the Fisher mask and MoE support are additions, and the paper's
results do not cover them.

## The three steps

1. **Catalyst** (`simulate`): a LoRA adapter trained on pretraining-like data is added to
   `theta_post`, which makes the copy learn like a pretrained model again. The adapter is
   subtracted from the final update: it shapes how the new data is learned and nothing more.
   `scripts/catalyst_cache.py` keeps trained adapters. The key hashes the whole checkpoint,
   because two models of one architecture share every name and shape. It leaves out the new
   data, lambda and rho on purpose: one adapter serves every later data set.
2. **New-task finetune**: `theta_sim` is trained on the new data (outside these tools) to give
   `theta_sim_ft`.
3. **Transplant** (`merge`): only the second update moves, through the mask.

## The mask

`m_rho` writes the share `rho` of each tensor's entries, ranked by diagonal Fisher, which
`accumulate_fisher` measures as the mean squared per-example gradient. `--fisher-on` says what
Fisher was measured on, and the two choices rank in opposite directions:

* `retained` (default): Fisher of the skills to keep. The **lowest** entries are written, so
  the strongest retained parameters keep their exact bits.
* `new`: Fisher of the new data. The **highest** entries are written.

An entry with Fisher exactly zero never got a gradient: an expert that was never routed, or an
embedding row that never came up. That is a missing measurement, not a free weight, so it is
never written. Each tensor is ranked by itself, and so is each expert of a fused
`[experts, out, in]` tensor: Fisher grows with how often an expert is routed, and one ranking
would only compare their traffic.

## Arithmetic

Every step is FP32 and only the result is rounded to BF16. An unwritten entry keeps its exact
bits, `-0.0` included. The mask is built once and shared by every lambda, and each lambda is
written under `out/lambda-<value>/` with a `catalyst_merge.json` receipt: what was written per
tensor class, what stays unwritten, and how many updates survive the rounding. Integer buffers
pass through untouched. The merge refuses to write a model that is bit-identical to
`theta_post`, and refuses a sweep whose every update is smaller than one rounding step.

## Retention gate

`scripts/four_axis_retention_gate.py` accepts a merged model only if it kept what
`theta_post` could do, on the same items before and after:

* `math`, `coding`, `tool_use`: the pass rate (`tool_use` includes following instructions);
* `think_close`: the share of answers whose reasoning block is closed properly, counted from
  the raw answers. A forgetting model often still solves the task and only stops writing
  `</think>`, and then everything that splits on the tag gets nothing.

How much a score may drop comes from the reference model itself: at least three runs with
different seeds, and the floor is two standard deviations of those runs, never below one item.
An axis fails when the candidate's mean is below the reference mean by more than the floor.
A floor above `--max-floor` (default 0.05) is refused: a reference that noisy would let real
damage pass. With `target` scores the gate names the best passing candidate, for example the
best lambda of a sweep.

## Example

```bash
# once per post-trained model: train the catalyst on pretraining-like data
python3 scripts/catalyst_cache.py store --cache catalysts --post post/ --recipe recipe.json --adapter catalyst/
python3 scripts/catalyst_merge.py simulate --post post/ --adapter catalyst/ --out sim/

# per new data set: train sim on it, then
python3 scripts/catalyst_merge.py merge --post post/ --sim sim/ --sim-ft sim_ft/ \
    --fisher fisher.safetensors --rho 0.2 --out merged/
python3 scripts/four_axis_retention_gate.py --reference ref-*.json \
    --candidate lambda-0.25 merged/lambda-0.25/a*.json ... --candidate lambda-1 merged/lambda-1/a*.json
```

`fisher.safetensors` maps parameter names to the tensors that `accumulate_fisher` returns.
`tests/test_wb304_catalyst.py` covers the formula, the mask, the cache, the gate and the CLIs.
