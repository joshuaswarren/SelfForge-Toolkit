# OpenTeam Role-LoRAs: team recipes and Darkhorse Crew wiring (WB #316)

Transfer of the *post-training* half of OpenTeam (arXiv:2612.31619) onto our
stack: four role adapters — **planner / coder / reviewer / verifier**, the
same four-role opening OpenTeam starts its teams with — trained over **one
shared local base**, hot-swappable at serving time, evaluated against a
single-generalist adapter on the same facts.

Everything below is implemented in `scripts/role_lora_team.py` (stdlib +
torch; refusals exit 44). The paper's role structure is prompt-level; its
future-work section names post-training for teams as the open gap. This
fills that gap on our harness.

## The recipe

1. **Slice** (`build`): an OptBench corpus (v5 / v5h / Apple rows all work;
   any row with a task id and prompt/solution fields does) is routed to roles
   by deterministic section rules — verification-flavoured rows to the
   verifier, review-flavoured to the reviewer, planning-flavoured to the
   planner, the rest to the coder (the bulk role, matching the paper's
   observation that most agents own implementation work). An explicit
   `--map` JSON overrides per task id. The manifest records counts and the
   corpus digest; the generalist dataset is the same rows, each under its
   sliced role's opening, so **team and generalist train on identical facts**
   and differ only in role framing — mirroring the paper's finding that
   roles are largely framing (34.9% → 37.0% on pandoc).
2. **Train** (`role-{role}.jsonl` → `role-lora/` dirs): one small adapter
   per role — `y = W0 x + (α/r)·B(A x)`, B zero at init, A kaiming (zero/zero
   init would freeze both gradients), trained under the repo's **Kahan
   error-compensated pure-BF16 AdamW** (6 bytes/parameter of optimizer
   state; fp32 bases are refused). Real causal-LM SFT goes through
   `scripts/train_qlora.py` (it consumes these `messages` rows directly)
   with the same Kahan optimizer; `role_lora_team.train_role` pins the
   adapter-math contract itself. Receipts record per-step loss and the
   Kahan compensation norm.
3. **Serve and swap**:
   - *In-process* (`AdapterHost`): adapters load into a resident base;
     detaching is structural — the delta term is skipped and its tensors
     zeroed — so the base round trip is **bit-exact** (asserted in tests).
   - *llama-server* (`EndpointSwapper`): `GET /lora-adapters` finds the id of
     the adapter whose file stem is the requested name, then
     `POST /lora-adapters [{"id": id, "scale": 1}]` makes it the only active
     one. Every failed or refused swap is a hard stop, because a row must
     never be answered by the wrong role silently.
     `swap-check` walks all four adapters (attach → detach) before a run.
4. **Compare** (`run --generalist NAME`): the team arm swaps adapters per
   row's role; the generalist arm attaches one adapter and never swaps.
   Receipts are provenance ledgers: per row, the role, the adapter attached
   at call time, and whether the row triggered a swap. Every request is
   greedy (`temperature` 0, recorded as `sampling`), so the arms differ by
   their adapters and not by the draw. A row needs a prompt field
   (`prompt`, `problem`, `question`, `task` or `instruction`); a row without
   one is refused before the first request, because the row itself holds the
   reference answer.

## Darkhorse Crew wiring

Darkhorse already routes requests by **role**, not model: `router`,
`assistant`, `coder`, `vision`, `stt`, `tts`, `embeddings`, resolved through
the signed per-tier manifest `darkhorse/engine/darkhorse-models.json`. Crew
lanes (planner → worker handoffs, leases, merge gates) dispatch through the
daemon's engine (OpenAI-compatible, loopback). Two supported patterns:

**Pattern A — one pinned server per role (recommended for concurrent lanes).**
Launch one `llama-server` per crew role, each with the shared base plus its
role adapter:

```sh
llama-server -m <base.gguf> --lora artifacts/role-lora/planner.gguf ...
```

The crew lane's manifest entry points at its role's port. No runtime swaps,
so concurrent lanes never race on adapter state; cost is one base resident
per role in use.

**Pattern B — one shared server, swap per dispatch (the memory win).**
One base in memory; adapters registered at launch in one comma-separated
`--lora` (a repeated flag keeps only the last file):

```sh
cd artifacts/role-lora
llama-server -m <base.gguf> --lora planner.gguf,coder.gguf,reviewer.gguf,verifier.gguf
```

Before dispatching to a lane, the dispatch layer swaps (ids follow launch
order; here 2 is `reviewer`):

```sh
curl -s http://127.0.0.1:8220/lora-adapters -d '[{"id": 2, "scale": 1}]'
```

Serialization is mandatory in this pattern — `POST /lora-adapters` is server-global,
so two lanes dispatching concurrently would race. Run `role_lora_team.py
swap-check` before long runs; a failed swap must abort the dispatch, never
fall through to the wrong role. An adapter that can't attach is an incident
(exit 44), consistent with the repo's fail-closed contract.

**Verification gate**: before trusting a comparison, the receipts must show
`swaps` consistent with the role sequence and per-row adapter provenance
matching the lane map. A team arm with zero swaps is evidence the router
collapsed every row to one role.

## What is deliberately out of scope

- OpenTeam's two-dimensional scaling (parallel agents, sequential
  replacement) — adapters swap, agents do not.
- vLLM / Qwen3.8-27B serving (the paper's stack) — we target llama.cpp
  adapters for the Apple fleet; PEFT/GGUF conversion goes through the
  existing merge tooling.
- Credit assignment across team members (the paper's open problem) — our
  role slices are per-task, not per-trajectory.
