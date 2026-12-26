# Gated ERL Gen-8: state-guided repair (workbook #211)

`scripts/gated_erl.py` keeps the workbook #87 surface (gate, `ErlExperience`,
`L_distill` on `x -> y2`) and adds the Gen-8 STIR layer from
[arXiv:2612.26329](https://arxiv.org/abs/2612.26329) (State-Guided Trajectory
Intervention and Repair). Clean-room implementation from the paper's text
interface; the matched-control paired-bootstrap gate follows the
pre-registered analysis in [erikcik/cad-print-lora](https://github.com/erikcik/cad-print-lora)
(Apache-2.0). No code is copied from any NO-LICENSE implementation.

## AgentState packet (8 fields)

Raw `stderr` dumps become a structured `AgentState`:

| Field | Meaning |
| --- | --- |
| `Intent` | the task/goal the agent was pursuing |
| `Control` | exit code, command, loop/budget facts |
| `Evidence` | observed facts (test output lines, error signatures) |
| `Decisions` | what was tried or chosen |
| `Artifacts` | files/tables touched or produced |
| `SideEffects` | environment mutations (writes, processes, services) |
| `Lineage` | parent attempt / repair pointers |
| `Provenance` | model, sandbox, tool and hash anchors |

```python
state = build_agent_state(intent="fix parser", control={"exit_code": 1},
                          evidence=["E AssertionError: ..."],
                          decisions=["inspect parse()"],
                          artifacts=["src/parser.py"],
                          side_effects=["wrote src/parser.py"],
                          lineage={"repair_of": "y1"},
                          provenance={"sandbox": "py312"})
packet = agent_state_packet(state)   # {"schema": "agent-state/1", "Intent": ...}
assert parse_agent_state(packet) == state
```

`agent_state_from_stderr(stderr, intent=..., command=..., exit_code=...)` wraps
legacy stderr (tail kept) as `Evidence`. `run_gated_experience_state(...)` is
the reflect path that hands the packet to the teacher instead of raw stderr;
`render_agent_state(state, public_only=True)` renders the student-visible
subset (`Intent`, `Control`, `Evidence`, `Decisions`, `Artifacts`,
`SideEffects` — `Lineage` and `Provenance` stay in the audit record).

## Context-preserving masked GRPO

The old `labels_distill_xy2` loss trains on `y2` alone. The Gen-8 mode keeps a
public-evidence `[repair_hint]` block in the student's context and masks it out
of the loss instead:

```
input_ids = prompt_ids + hint_ids + response_ids
loss_mask = 0 on prompt + hint, 1 on the positions that predict response tokens
```

- `REPAIR_HINT_MAX_TOKENS = 768` is a strict cap: `render_repair_hint(...)`,
  `repair_hint_ids(...)` and `build_masked_grpo_example(...)` raise
  `RepairHintTooLong` above it (a longer hint would be an over-helpful teacher
  answer the student can copy).
- `build_loss_mask(spans, total_len)` builds a 0/1 mask from `[start, end)`
  spans, e.g. `build_loss_mask([(2, 3), (4, 5)], 5) == (0, 0, 1, 0, 1)`.
- `masked_grpo_loss(logits, labels, loss_mask, advantages=...)` is the
  token-level loss over `loss_mask == 1` positions only; context (including the
  `[repair_hint]`) stays in the forward pass but gets zero gradient.
  The trained rows are upcast to float32, which takes
  `trained tokens x vocab x 4` bytes. A trained token with a non-finite NLL or a
  non-finite advantage raises `GatedErlError`.
  `group_relative_advantages(rewards)` gives the GRPO `(r - mean) / (std + eps)`
  per-slot advantage.

## Sparse STIRs

In sparse-success groups (at least one pass and one fail) STIRs replaces the
failed slots with teacher repairs that a checked sandbox reentry verified:

```python
result = sparse_stirs_replace(
    slots,                         # [GroupSlot(response, reward, prompt, state)]
    repair=lambda i, slot: teacher_repair(slot.state),
    verify=lambda i, slot, cand: sandbox_reentry(cand),
)
result.replaced   # slot indices that now hold verified repairs (reward = threshold)
result.rejected   # failed slots whose candidate was missing or unverified
```

`classify_group(rewards)` returns `sparse_success`, `all_fail` (shared-hint
mode, untouched) or `all_pass` (untouched). `max_replacements` caps the number
of attempts; the input group is never mutated.

## Matched-control paired-bootstrap gate (accepted G vs rejected E)

`paired_bootstrap_gate(accepted, rejected, n_boot=10_000, seed=0, alpha=0.05)`
pairs the two arms on the items both cover (unmatched items are dropped and
counted in `n_dropped`), takes the mean paired difference `d_i = G_i - E_i`,
and builds a percentile bootstrap interval over items with a fixed seed. The
gate passes only when `n >= min_items` and the interval's lower bound clears
`advantage_floor` (default `0.0`); `worse` reports an interval entirely below
zero.

## Tests

```sh
pytest tests/test_gated_erl_gen8.py tests/test_gated_erl.py -q
ruff check scripts tests
```
