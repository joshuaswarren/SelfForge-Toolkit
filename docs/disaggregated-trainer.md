# Disaggregated Gen-5 trainer: fleet design + benchmark plan

Goal (Joshua #13561): compress the 18-36h local SelfForge-35B Gen-5 RL
loop to ~3-5h by disaggregating rollout + verification across the fleet
while one node trains. This document is the spec; `bench_disagg.py`
(in the same PR) is the measurement harness that produces the fleet's
real interconnect numbers before anything is built on top of them.

## The central design fact

35B-A3B NF4 QLoRA fits on a single 128 GB node, so **the fleet
disaggregates rollouts and verification, not weights**. There is no
model-parallel problem to solve; there is a *deltas-and-records*
problem. Adapter checkpoints are the only large payload that crosses
the network (~hundreds of MB per sync), and rollout records are JSONL
(~KB-MB per task group). That is a fundamentally friendlier problem
than weight sharding, and it is why a heterogeneous fleet — GB10
Blackwell, three Apple Silicon machines, and three dGPU worker cards —
is even a candidate topology.

## Node roles

| Node | VRAM/RAM | Role | Why |
|---|---|---|---|
| DGX Spark (GB10, 128 GB) | 128 GB unified | **Trainer of record**: holds NF4 base + LoRA, runs the optimizer, publishes adapter checkpoints | NVFP4/FP8 LoRA-update path; the only node we trust for bitwise-referenced trainer log-probs |
| Mac Studio M1 Ultra (128 GB) | 128 GB unified, ~800 GB/s | **Rollout worker + verify head**: vllm/MLX serve of the *merged* adapter, generates FineEnvs episodes | Memory bandwidth is the decode bottleneck; this is the fastest non-GB10 generator in the fleet |
| M5 Max (128 GB) | 128 GB | **Rollout worker** | Same class as M1 Ultra |
| M2 Max (96 GB) | 96 GB | **Rollout worker** (35B merged fits in bf16 at ~70 GB; tight but workable at 8-bit) | Third arm of the rollout pool |
| RTX 3090 (24 GB) | 24 GB | **Verify/secondary-rollout**: runs `gen5_verify.py` scoring legs, small-model harness judges | Cannot hold 35B; verification workloads are the honest fit |
| RX 9070 (16 GB) | 16 GB | **Verify** | Same |
| B60 (24 GB) | 24 GB | **Verify** | Same |

The 24/16 GB cards never see the policy model. They run the parts of the
loop that are cheap per episode: exact-match grading, harness verifiers,
audit isolation checks. That is where the wall-clock actually leaks in a
single-machine run — the trainer sits idle while verification serializes
behind it.

## Sync protocol

Pull-based, versioned. Workers do not poll weights; they poll a
**policy-version pointer** the trainer publishes:

```
trainer: publish adapter_v{N} -> shared store (NFS/S3-compatible or
         direct rsync over the LAN), write version pointer
worker:  notice pointer moved -> pull adapter_v{N} (~one rsync)
         -> hot-swap into its serve process (vllm/MLX both support
         LoRA-reload or restart-serve) -> resume rollouts on v{N}
```

This is staleness-tolerant by design: a rollout on policy v{N-1} is
still gradient the trainer accepts (the group's IS-ratio audit in
`gen5_recipe.py` already flags drift; the same receipt field records
the policy version per rollout — which `multi-agent-rl.md` calls out
as missing and this system adds). No synchronous barrier; a straggler
worker finishing on v{N-1} while v{N} is live does not block the step.

`mlx.distributed` over RDMA is the candidate transport for any
*tensor-shaped* traffic — but the honest reading of this topology is
that almost nothing tensor-shaped crosses the wire. Adapter deltas move
as files; rollout records move as files. RDMA matters if and only if we
later move to true weight-parallel or activation sharding, which this
design explicitly does not do.

## Where the 3-5h goal sits, and what would have to be true

Decompose one RL step:

1. **Rollout generation** — the dominant term. On one 128 GB node this
   is serial decode of the full episode batch. Three 128 GB workers
   parallelize it ~3x; adding the M2 Max pushes toward ~3.5-4x real.
   That multiplier is *not* measured yet, and the machines are not
   bandwidth-similar: Apple's published figures put the M1 Ultra at
   ~800 GB/s and the M2 Max at ~400 GB/s of memory bandwidth, so decode
   rates will differ roughly 2x across the rollout pool — the straggler
   case the risk register names is structural, not incidental.
2. **Verification** — currently serialized on the trainer node.
   Moving it to the three dGPU cards removes it from the critical path
   almost entirely.
3. **Train step** — the trainer-only term. GB10 at NVFP4 does not
   parallelize further in this design; it is the floor of the loop.

The rollout+verify-to-train ratio this arithmetic rests on (~8:1 to
12:1) is an *assumption*, not a measurement — no profile of the
single-node loop's split exists yet. Under it, ~4x rollout parallelism
plus offloaded verification lands the wall-clock at ~5-8h; the 3-5h
goal requires the optimistic end (rollout ~12:1, near-linear worker
scaling across unlike machines, no straggler tail). The honest
statement is "5-8h plausible, 3-5h best case" — the numbers to beat
are empirical, which is why the benchmark harness comes before the
coordinator.

## `bench_disagg.py` — what it actually measures

A stdlib-only Python script that emits the fleet's real interconnect
ledger before any coordinator is built. Each leg reports exactly what
it ran:

- **Adapter-sync floor**: streams a fixed random payload (default
  300 MB) to a mktemp'd file on each worker and pulls it back over ssh,
  cleaning up on every path. It first checks remote `/tmp` free space
  and SKIPs rather than fill a small tmpfs. This is an ssh-stream floor
  for the sync path — it does not exercise rsync deltas or compression,
  so real adapter sync should be faster.
- **Record throughput**: streams rollout-shaped JSONL over one ssh
  connection for a fixed duration (default 5s) to `cat | wc -c` —
  nothing lands on remote disk, and the remote returns the byte count
  on the same connection. A measured `ssh host true` baseline is
  subtracted; the leg reports bytes/s + records/s over the transfer
  window.
- **Serve-floor probe**: reports whether `mlx_lm`/`vllm` exist on each
  node. It is always `SKIP` — it produces **no decode number**. The
  rollout-parallelism multiplier this design assumes stays unmeasured
  until a coordinator smoke serves a resident model per worker.
- **Verify-leg proxy**: a local `json.loads` + normalize loop on the
  machine running the script — a CPU upper bound for the shape of
  `gen5_verify.py`'s scoring work, not a per-card measurement.

Output: `receipts/disagg-fleet-<ts>.json`. What it establishes: the
interconnect floor under the sync and record paths. What it does **not**
establish: decode floors or per-card verify rates — the two numbers the
3-5h goal most depends on.

## What this PR does NOT do

- Does not build the coordinator. The benchmark is the gate; the
  coordinator design lands once the interconnect numbers are in.
- Does not shard weights. The 35B LoRA trainer stays single-node.
- Does not add RDMA plumbing. `mlx.distributed` integration is deferred
  until a tensor-shaped traffic need exists — currently it does not.
- Does not touch the CloudRift path (`cloudrift_gen5.sh` is the remote
  fast path; this is the local fleet fast path — they coexist).

## Honest risk register

- **Hot-swap latency**: restarting a serve process per adapter version
  is ~10-30s on MLX/vllm. If the trainer steps faster than workers can
  reload, version-skew degenerates. Mitigation: LoRA-hot-reload where
  the stack supports it; versioned-audit receipts where it does not.
- **96 GB worker**: 35B merged in bf16 is ~70 GB; at 8-bit it is tight.
  If the M2 Max cannot hold the merged model it drops to verify duty.
- **Straggler tail**: heterogeneous decode rates mean the slowest
  worker sets the step boundary unless the coordinator cancels
  stragglers — a hydra-style G+S spare-attempt pattern is the planned
  answer (noted as unported infrastructure in `multi-agent-rl.md`).
