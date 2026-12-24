# Nested expert order and the "All" mask (WB #333)

`scripts/nested_moe.py` orders the experts of a pretrained MoE so that one order serves every memory budget: the
model with `b` experts per layer keeps the first `b`. It follows Nested-MoE (arXiv:2612.37744), written from the
paper's equations. The authors' Apache-2.0 code was used to check the result, not copied. Numbers quoted below are
the paper's. This repo has not trained or evaluated a model with it yet.

| Part | Function | What it does |
|---|---|---|
| Signed-Gram order | `order_model`, `order_experts`, `remove_experts` | Removes the expert whose loss changes the layer's routed output least, counting how it interacts with those already gone |
| Ending floor | the same functions | Refuses a removal that hurts the positions before `</think>` and the end of the turn more than the whole response |
| Budget without an export | `restrict_routing` | Routes within a pool of experts by the router's own rule |
| "All" mask | `mask_shared_experts`, `paired_backward` | Trains two budgets together without letting the larger one write to the experts they share |

## Order the experts

```python
import nested_moe as nm

ends = [tok.convert_tokens_to_ids(t) for t in ("</think>", "<|im_end|>", "<|endoftext|>")]
batches = [({"input_ids": ids, "attention_mask": am},
            nm.calibration_masks(ids, response, ends, attention_mask=am)) for ids, am, response in traces]
order = nm.order_model(model.eval(), batches, budgets=(256, 192, 128, 64))

with nm.restrict_routing(model, order.pools(64)):   # the 64-expert model, without an export
    logits = model(**inputs).logits
```

- `response` is 1 on the assistant's tokens, from `<think>` to the end of the turn. The traces must contain endings,
  or the floor has nothing to measure and the order is refused. The paper uses 300 traces and every 4th token.
- `batches` must be a list. It is read once per budget step, because removing experts from early layers changes what
  later layers read.
- `order.removals` has the cost of each removal, both retention values, and whether no expert met the floor
  (`fallback`). Many fallbacks mean that the endings depend on experts that the budget cannot hold. The last removal
  of a layer is never one: it leaves nothing, so both retention values are 0.
- Leave `output_router_logits` off inside `restrict_routing`: the router returns one logit per kept expert, and an
  auxiliary load-balancing loss would expect all of them.
- `order.to_json()` writes the budgets, the order and the removals. The run that trains or evaluates the budgets
  reads it with `NestedOrder.from_json(text, layers=..., experts=...)`, which refuses an order that is not a
  permutation per layer or that was taken on a model of another size.
- `calibration_masks` refuses a `response` or `attention_mask` of another shape than `input_ids` (it would
  broadcast), a `stride` that is not a whole number of at least 1, and an empty `end_ids`.
- Masks that you make yourself must be `bool`. Zeros and ones of an integer type are refused: PyTorch reads them as
  row numbers.

The cost of removing `e` after the set `D` is `G[e,e] + 2 * sum(G[e,d] for d in D)`. Its sign matters: when two
experts nearly cancel and one is gone, removing the other lowers the error, and the cost is negative. The floor needs
no tuning, since each removal is compared with its own effect on the response. In the paper's ablation on
Qwen3.5-35B-A3B (frozen, mean of nine benchmarks and eight budgets), leaving out the signed cost loses 0.52 points and
leaving out the floor loses 0.60.

## Train two budgets together

```python
opt.zero_grad()
nm.paired_backward(model, order.pools(64), order.pools(128), distill_loss)
opt.step()
```

Both budgets learn from the same teacher response, and their gradients can conflict on the experts they share.
`mask_shared_experts` drops the larger budget's direct weight gradient there. It still trains its own experts, the
router and the dense layers.

This is the paper's "All" rule. The paper's default, "Verified", drops the gradient only for prompts where a sampled
answer of the smaller model passed a check, so it has to generate those answers. "All" costs 0.42 to 0.46 times as
much training on the two backbones measured, and on Qwen3.5-35B-A3B it keeps 67% of the default's gain over no mask.
On Qwen3-VL-30B-A3B the default's whole gain is 0.16 points, of which "All" keeps 0.03.

The mask refuses adapters on the expert weights (LoRA factors have no row per expert) and models whose experts are
frozen. It also refuses a pool that `restrict_routing` would refuse. `paired_backward` checks that and both pools
before its first backward pass, so those refusals leave no gradient behind. A loss that is not finite is different:
when it is the larger budget's, the smaller one's half gradient is already in `.grad`, and the error says to call
`zero_grad()` before going on. So does the note on any other error, such as out of memory, once the first backward
pass has begun. The
Gen-7 Qwen4 LoRA (`gen7_qwen4.attach`) freezes the experts, so there the pair has nothing to mask and says so.
AdamW still applies weight decay and momentum to the shared experts.

## Limits

- It works on transformers blocks whose `gate(x)` returns `(logits, weights, ids)` and whose `experts` takes
  `(x, ids, weights)`. Routers that choose groups of experts first are refused. Tested on tiny Qwen3-MoE,
  GLM-4-MoE, Qwen3.5-MoE and Qwen4-MoE models.
- Every layer keeps the same number of experts.
- A `copy.deepcopy` made inside `restrict_routing` routes within that budget by its own router, and stays that way
  after the context ends. Copy outside the context for a model with every expert.
- There is no export yet. `restrict_routing` gives the same logits as a checkpoint with only the kept rows (tested),
  but it does not save memory.
- A router that accelerate keeps on disk, or in the memory of another device, is routed within its pool like one in
  memory, and `collect_stats` still measures with the full router. This is tested on a CPU with the routers on disk.
  `paired_backward` was not tried with experts on disk.
- An order can keep the average and still lose hard reasoning: in the paper, the trained 64-expert model keeps 83% of
  the teacher's nine-benchmark mean, but 44% on GPQA-Diamond and FrontierScience. Evaluate those apart
  (`coreglass hard-strata`).

## Verification

`python3 -m pytest tests/test_nested_moe.py` runs on CPU. It compares the order with a brute-force search on the raw
outputs, the restricted model with a real export for a softmax and a biased sigmoid router, and the paired gradients
with the two budgets run apart. 25 mutants of the module (unsigned products, no floor, no replay, unmapped ids, mask on
both budgets, hooks left behind and others) all fail the suite. Outside the suite, 120 layer orders on random
statistics were equal to those of the authors' `core.py`.

`python3 -m pytest tests/test_nested_moe_wiring.py` covers the order file, the refusals above, and the module next
to an Embedding Skip Connection (`docs/esc-embedding-skip.md`) and under the Gen-7 Qwen4 LoRA on a tiny Qwen4: a
zero-init ESC changes no statistic, a trained one is measured, and the mask leaves the ESC's gradient from both
budgets alone.

`python3 -m pytest tests/test_esc_ngram_tables.py` routes and orders a tiny Qwen4 with PLE layers whose routers are
on disk, and compares the logits, the statistics and the order with those of the same model in memory.
