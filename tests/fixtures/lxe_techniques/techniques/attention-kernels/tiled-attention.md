---
id: tiled-attention
name: Tiled attention with shared-memory staging
category: attention-kernels
secondary_categories:
  - prefill-batching
summary: Tile the attention loop so K and V blocks are staged once per workgroup instead of once per query row.
hardware:
  - Example GPU A (sm_00)
  - Example CPU B
bottleneck: memory
projects:
  - project: demo-engine
    result: 1.4x prefill throughput at 8k context
  - project: demo-other
    result: no change at 512 context
lineage:
  source_urls:
    - https://example.invalid/tiled-attention
---

# Tiled attention

## What it does

Stage tiles through shared memory so each warp reuses the loaded K block. Stage tiles through shared memory so each warp reuses the loaded K block. Stage tiles through shared memory so each warp reuses the loaded K block. Stage tiles through shared memory so each warp reuses the loaded K block. Stage tiles through shared memory so each warp reuses the loaded K block. Stage tiles through shared memory so each warp reuses the loaded K block. Stage tiles through shared memory so each warp reuses the loaded K block. Stage tiles through shared memory so each warp reuses the loaded K block. Stage tiles through shared memory so each warp reuses the loaded K block. Stage tiles through shared memory so each warp reuses the loaded K block. Stage tiles through shared memory so each warp reuses the loaded K block. Stage tiles through shared memory so each warp reuses the loaded K block. Stage tiles through shared memory so each warp reuses the loaded K block. Stage tiles through shared memory so each warp reuses the loaded K block. Stage tiles through shared memory so each warp reuses the loaded K block. Stage tiles through shared memory so each warp reuses the loaded K block. Stage tiles through shared memory so each warp reuses the loaded K block. Stage tiles through shared memory so each warp reuses the loaded K block. Stage tiles through shared memory so each warp reuses the loaded K block. Stage tiles through shared memory so each warp reuses the loaded K block. Stage tiles through shared memory so each warp reuses the loaded K block. Stage tiles through shared memory so each warp reuses the loaded K block.

## How it works

Overlap the next tile load with the current tile's matmul to hide latency. Overlap the next tile load with the current tile's matmul to hide latency. Overlap the next tile load with the current tile's matmul to hide latency. Overlap the next tile load with the current tile's matmul to hide latency. Overlap the next tile load with the current tile's matmul to hide latency. Overlap the next tile load with the current tile's matmul to hide latency. Overlap the next tile load with the current tile's matmul to hide latency. Overlap the next tile load with the current tile's matmul to hide latency. Overlap the next tile load with the current tile's matmul to hide latency. Overlap the next tile load with the current tile's matmul to hide latency. Overlap the next tile load with the current tile's matmul to hide latency. Overlap the next tile load with the current tile's matmul to hide latency. Overlap the next tile load with the current tile's matmul to hide latency. Overlap the next tile load with the current tile's matmul to hide latency. Overlap the next tile load with the current tile's matmul to hide latency. Overlap the next tile load with the current tile's matmul to hide latency. Overlap the next tile load with the current tile's matmul to hide latency. Overlap the next tile load with the current tile's matmul to hide latency. Overlap the next tile load with the current tile's matmul to hide latency. Overlap the next tile load with the current tile's matmul to hide latency. Overlap the next tile load with the current tile's matmul to hide latency. Overlap the next tile load with the current tile's matmul to hide latency.

## Caveats

Not extracted: sections outside What it does and How it works are dropped.
