# Gated ERL for Gen-7 RLVR (workbook #87)

[Experiential Reinforcement Learning](https://arxiv.org/abs/2602.13949) adds an
experience–reflection–consolidation loop. **Gated** ERL triggers reflection only
when the first attempt fails (`r^(1) < 1`), so passing trajectories never enter
the reflect path (avoids off-policy collapse).

## Modules

- `scripts/gated_erl.py` — gate, experience record, `L_distill` on `x → y2`
- `scripts/gen7_recipe.py` — `rlvr_erl_step` on top of `gen5_recipe.rl_step`

## Experience tuple

`(x, y1, stderr/feedback, Delta, y2)` with `r1`, `r2`; schema `gated-erl/1`.

## Deploy

Internalization trains the base policy on `(x, y2)` without reflection tokens
at inference — see `distill_internalization_loss` + TI/TO labels from
`prompt_ids` / `y2` ids only.

## Smoke

```sh
python3 scripts/gen7_recipe.py --demo
pytest tests/test_gated_erl.py tests/test_gen7_recipe.py -q
```