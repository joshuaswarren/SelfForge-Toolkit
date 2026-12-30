#!/usr/bin/env python3
"""OptBench-v5 held-out expansion: 42 fresh unseen GPU kernel tasks (#15848, WB #232).

A third split on the **same** harness as OptBench-v5: identical ``TaskV5``
records, ``task_prompt_v5`` prompts, ``make_inputs_v5`` input generation and
``verify_v5_pair`` deterministic parity verification — nothing here is a
new framework, it is 42 more rows through the matched pipeline.

  split ``"held_out_expansion"`` — the tasks models have not trained on.
  Task ids ``v5-hld-001`` .. ``v5-hld-042``, disjoint from ``v5-pub-*`` and
  ``v5-cfm-*`` namespaces and from every public (family, shapes) pair, so a
  held-out score cannot be inflated by OptBench-v5 memorization.

  7 new families (6 shape variants each, variant 5 = unaligned/odd):

    multi_pass_fused     ``silu_and_mul_gate``   the vLLM fused gate:
                         out = silu(x[..., :d]) * x[..., d:]
    multi_pass_fused     ``embed_lookup_scale``  Gemma-style embedding
                         lookup scaled by sqrt(hidden)
    attention_gqa_mla    ``paged_kv_gather``     vLLM-style paged KV-cache
                         block gather through a block table
    attention_gqa_mla    ``rotary_partial_apply`` partial-dim RoPE on the
                         first rotary_dim of the head only
    gdn_linear_recurrence ``gdn_decay_gate``     per-position exponential
                         decay gate on a sequence (GDN-style)
    moe_routed_combine   ``expert_offsets_cumsum`` per-expert counts ->
                         exclusive prefix offsets for grouped dispatch
    quant_kv_nvfp4_mxfp4 ``int8_per_channel_gemv`` symmetric-uint8 stored
                         weights, per-channel scale dequant GEMV

Verification is deterministic: ``verify_v5_pair`` compiles the candidate
``def forward``, runs it against the pinned ``ref_impl`` on seeded
``uniform``/``sparse``/``unaligned`` inputs and requires exact
shape/dtype parity within the family tolerance. The pinned
``HELDOUT_MANIFEST_SHA256`` makes any silent spec/shape/ref edit a
``RuntimeError`` at load time.

Usage:
    python3 scripts/optbench_v5h.py --verify-manifest
    python3 scripts/optbench_v5h.py --list
    python3 scripts/optbench_v5h.py --smoke-parity
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import optbench_v5 as v5  # noqa: E402

HELDOUT_VERSION = "OptBench-v5h.0"
HELDOUT_SPLIT = "held_out_expansion"
TASK_ID_PREFIX = "v5-hld-"

MIN_SPEEDUP_H = 1.5
DEFAULT_VRAM_MULT_H = 16.0

# ---------------------------------------------------------------------------
# Family specs: tier, inputs, dtypes, input_meta, shapes (6 variants),
# smoke_shapes (fast CPU parity check), tolerance, spec,
# ref_impl (executable def forward), bench_impl (deliberately-naive baseline).
# ---------------------------------------------------------------------------

H_FAMILY_SPECS: dict[str, dict] = {
    # ======================== multi_pass_fused ==============================
    "silu_and_mul_gate": {
        "tier": "multi_pass_fused",
        "inputs": ("x",),
        "dtypes": ("float32",),
        "shapes": (
            ([1, 4096],),
            ([16, 4096],),
            ([64, 2048],),
            ([8, 6144],),
            ([4, 8192],),
            ([7, 3074],),
        ),
        "smoke_shapes": ([4, 128],),
        "tolerance": 1e-4,
        "spec": ("Fused SiLU-and-mul gate: split the last dim in half, "
                 "out = silu(x[..., :d]) * x[..., d:]. Last dim is even."),
        "ref_impl": (
            "def forward(x):\n"
            "    d = x.shape[-1] // 2\n"
            "    return torch.nn.functional.silu(x[..., :d]) * x[..., d:]"
        ),
        "bench_impl": (
            "def forward(x):\n"
            "    d = x.shape[-1] // 2\n"
            "    out = torch.empty(*x.shape[:-1], d, dtype=x.dtype, device=x.device)\n"
            "    for i in range(d):\n"
            "        a = x[..., i]\n"
            "        out[..., i] = (a / (1.0 + torch.exp(-a))) * x[..., d + i]\n"
            "    return out"
        ),
    },
    "embed_lookup_scale": {
        "tier": "multi_pass_fused",
        "inputs": ("token_ids", "embed"),
        "dtypes": ("int64", "float32"),
        "input_meta": {
            "token_ids": {"kind": "index_of_dim", "ref_input": 1, "dim": 0},
        },
        "shapes": (
            ([8], [512, 256]),
            ([32], [1024, 256]),
            ([64], [2048, 128]),
            ([128], [1024, 512]),
            ([256], [4096, 256]),
            ([37], [777, 130]),
        ),
        "smoke_shapes": ([6], [64, 16]),
        "tolerance": 1e-5,
        "spec": ("Gemma-style embedding lookup scaled by sqrt(hidden): "
                 "out = embed[token_ids] * sqrt(embed.shape[-1])."),
        "ref_impl": (
            "def forward(token_ids, embed):\n"
            "    return embed[token_ids] * math.sqrt(embed.shape[-1])"
        ),
        "bench_impl": (
            "def forward(token_ids, embed):\n"
            "    scale = math.sqrt(embed.shape[-1])\n"
            "    rows = []\n"
            "    for i in range(token_ids.shape[0]):\n"
            "        rows.append(embed[token_ids[i].item()] * scale)\n"
            "    return torch.stack(rows)"
        ),
    },
    # ======================== attention_gqa_mla =============================
    "paged_kv_gather": {
        "tier": "attention_gqa_mla",
        "inputs": ("kv_cache", "block_table"),
        "dtypes": ("float32", "int64"),
        "input_meta": {
            "block_table": {"kind": "index_of_dim", "ref_input": 0, "dim": 0},
        },
        "shapes": (
            ([16, 4, 2, 32], [2, 8]),
            ([32, 8, 4, 32], [4, 8]),
            ([64, 8, 4, 64], [8, 16]),
            ([128, 16, 8, 32], [16, 16]),
            ([64, 16, 4, 64], [8, 32]),
            ([30, 6, 3, 40], [5, 7]),
        ),
        "smoke_shapes": ([8, 2, 2, 8], [2, 4]),
        "tolerance": 0.0,
        "spec": ("Paged KV-cache gather: out[b] = kv_cache[block_table[b]] "
                 "flattened to [B, T*block_size, kv_heads, head_dim]."),
        "ref_impl": (
            "def forward(kv_cache, block_table):\n"
            "    b, nb, h, d = kv_cache.shape[0], block_table.shape[1], kv_cache.shape[2], kv_cache.shape[3]\n"
            "    g = kv_cache[block_table]\n"
            "    return g.reshape(block_table.shape[0], nb * g.shape[2], h, d)"
        ),
        "bench_impl": (
            "def forward(kv_cache, block_table):\n"
            "    out_rows = []\n"
            "    for b in range(block_table.shape[0]):\n"
            "        blocks = []\n"
            "        for t in range(block_table.shape[1]):\n"
            "            blocks.append(kv_cache[block_table[b, t].item()])\n"
            "        out_rows.append(torch.cat(blocks, dim=0))\n"
            "    return torch.stack(out_rows)"
        ),
    },
    "rotary_partial_apply": {
        "tier": "attention_gqa_mla",
        "inputs": ("x", "cos", "sin"),
        "dtypes": ("float32", "float32", "float32"),
        "shapes": (
            ([1, 16, 64], [16, 16], [16, 16]),
            ([2, 32, 128], [32, 32], [32, 32]),
            ([4, 64, 128], [64, 32], [64, 32]),
            ([8, 128, 96], [128, 24], [128, 24]),
            ([2, 256, 160], [256, 40], [256, 40]),
            ([3, 33, 80], [33, 20], [33, 20]),
        ),
        "smoke_shapes": ([2, 8, 16], [8, 4], [8, 4]),
        "tolerance": 1e-5,
        "spec": ("Partial RoPE: rotate only the first 2*R dims of x "
                 "([B,T,D]; cos/sin [T,R]) as (x1*cos - x2*sin, "
                 "x2*cos + x1*sin); the remaining dims pass through."),
        "ref_impl": (
            "def forward(x, cos, sin):\n"
            "    r2 = cos.shape[-1]\n"
            "    x_rot, x_pass = x[..., :2 * r2], x[..., 2 * r2:]\n"
            "    x1, x2 = x_rot[..., :r2], x_rot[..., r2:]\n"
            "    c = cos.unsqueeze(0)\n"
            "    s = sin.unsqueeze(0)\n"
            "    rot = torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], dim=-1)\n"
            "    return torch.cat([rot, x_pass], dim=-1)"
        ),
        "bench_impl": (
            "def forward(x, cos, sin):\n"
            "    r2 = cos.shape[-1]\n"
            "    out = x.clone()\n"
            "    for t in range(x.shape[1]):\n"
            "        for b in range(x.shape[0]):\n"
            "            for i in range(r2):\n"
            "                a = x[b, t, i]\n"
            "                bb = x[b, t, r2 + i]\n"
            "                out[b, t, i] = a * cos[t, i] - bb * sin[t, i]\n"
            "                out[b, t, r2 + i] = bb * cos[t, i] + a * sin[t, i]\n"
            "    return out"
        ),
    },
    # ====================== gdn_linear_recurrence ===========================
    "gdn_decay_gate": {
        "tier": "gdn_linear_recurrence",
        "inputs": ("x", "log_decay"),
        "dtypes": ("float32", "float32"),
        "shapes": (
            ([1, 16, 64], [64]),
            ([2, 32, 128], [128]),
            ([4, 64, 64], [64]),
            ([8, 128, 32], [32]),
            ([2, 256, 96], [96]),
            ([3, 37, 48], [48]),
        ),
        "smoke_shapes": ([2, 8, 16], [16]),
        "tolerance": 1e-5,
        "spec": ("GDN-style exponential decay gate: per channel d, gate at "
                 "position t is exp(t * min(log_decay[d], 0)); out = x * gate[t, d]. "
                 "Non-positive log-decays pass through unchanged in effect only "
                 "via the clamp."),
        "ref_impl": (
            "def forward(x, log_decay):\n"
            "    t = torch.arange(x.shape[1], dtype=x.dtype, device=x.device)\n"
            "    g = torch.exp(t[:, None] * log_decay.clamp(max=0.0))\n"
            "    return x * g.unsqueeze(0)"
        ),
        "bench_impl": (
            "def forward(x, log_decay):\n"
            "    decay = log_decay.clamp(max=0.0)\n"
            "    out = torch.empty_like(x)\n"
            "    for t in range(x.shape[1]):\n"
            "        out[:, t, :] = x[:, t, :] * torch.exp(t * decay)\n"
            "    return out"
        ),
    },
    # ======================== moe_routed_combine ============================
    "expert_offsets_cumsum": {
        "tier": "moe_routed_combine",
        "inputs": ("expert_ids",),
        "dtypes": ("int64",),
        "input_meta": {
            "expert_ids": {"kind": "expert_ids", "num_experts": 8},
        },
        "shapes": (
            ([16],), ([64],), ([256],), ([1024],), ([512],), ([137],),
        ),
        "smoke_shapes": ([24],),
        "tolerance": 0.0,
        "spec": ("MoE grouped-GEMM dispatch offsets: count tokens per expert "
                 "over 8 experts, emit the exclusive prefix sum "
                 "[0, c0, c0+c1, ...] (8 int64 offsets)."),
        "ref_impl": (
            "def forward(expert_ids):\n"
            "    counts = torch.bincount(expert_ids, minlength=8)\n"
            "    return torch.cat([counts.new_zeros(1), counts.cumsum(0)[:-1]])"
        ),
        "bench_impl": (
            "def forward(expert_ids):\n"
            "    counts = [0] * 8\n"
            "    for i in range(expert_ids.shape[0]):\n"
            "        counts[expert_ids[i].item()] += 1\n"
            "    offsets = torch.zeros(8, dtype=torch.int64)\n"
            "    running = 0\n"
            "    for e in range(8):\n"
            "        offsets[e] = running\n"
            "        running += counts[e]\n"
            "    return offsets"
        ),
    },
    # ======================= quant_kv_nvfp4_mxfp4 ===========================
    "int8_per_channel_gemv": {
        "tier": "quant_kv_nvfp4_mxfp4",
        "inputs": ("w", "scales", "x"),
        "dtypes": ("uint8", "float32", "float32"),
        "input_meta": {
            "w": {"low": 0, "high": 256},
        },
        "shapes": (
            ([128, 256], [128], [256]),
            ([256, 512], [256], [512]),
            ([512, 1024], [512], [1024]),
            ([1024, 512], [1024], [512]),
            ([768, 1024], [768], [1024]),
            ([130, 250], [130], [250]),
        ),
        "smoke_shapes": ([32, 64], [32], [64]),
        "tolerance": 1e-3,
        "spec": ("Symmetric uint8-stored per-channel GEMV: "
                 "w_q = w.float() - 128.0; out[m] = sum_k w_q[m,k] * x[k]; "
                 "out *= scales[m]."),
        "ref_impl": (
            "def forward(w, scales, x):\n"
            "    return ((w.float() - 128.0) @ x) * scales"
        ),
        "bench_impl": (
            "def forward(w, scales, x):\n"
            "    m = w.shape[0]\n"
            "    out = torch.zeros(m, dtype=x.dtype, device=x.device)\n"
            "    for i in range(m):\n"
            "        acc = 0.0\n"
            "        for k in range(w.shape[1]):\n"
            "            acc = acc + (w[i, k].float() - 128.0) * x[k]\n"
            "        out[i] = acc * scales[i]\n"
            "    return out"
        ),
    },
}


def _canonical_h_table() -> list[v5.TaskV5]:
    tasks: list[v5.TaskV5] = []
    idx = 0
    for tier in v5.TIERS:
        tier_families = sorted(
            f for f, meta in H_FAMILY_SPECS.items() if meta["tier"] == tier
        )
        for family in tier_families:
            meta = H_FAMILY_SPECS[family]
            for variant, shapes in enumerate(meta["shapes"]):
                idx += 1
                tasks.append(v5.TaskV5(
                    task_id=f"{TASK_ID_PREFIX}{idx:03d}",
                    tier=tier,
                    family=family,
                    variant=variant,
                    regime=v5.REGIMES[variant],
                    inputs=tuple(meta["inputs"]),
                    dtypes=tuple(meta["dtypes"]),
                    shapes=tuple(tuple(int(d) for d in s) for s in shapes),
                    tolerance=float(meta["tolerance"]),
                    min_speedup=MIN_SPEEDUP_H,
                    vram_mult=DEFAULT_VRAM_MULT_H,
                    spec=str(meta["spec"]),
                    ref_impl=str(meta["ref_impl"]),
                    bench_impl=str(meta["bench_impl"]),
                    split=HELDOUT_SPLIT,
                    input_meta=meta.get("input_meta"),
                ))
    return tasks


def heldout_manifest_sha256() -> str:
    """Deterministic SHA-256 over the canonical held-out expansion table."""
    rows = [
        [
            t.task_id, t.tier, t.family, t.variant, t.regime,
            list(t.inputs), list(t.dtypes), [list(s) for s in t.shapes],
            t.tolerance, t.min_speedup, t.vram_mult, t.spec,
            t.ref_impl, t.bench_impl, t.split, t.input_meta or {},
        ]
        for t in _canonical_h_table()
    ]
    return hashlib.sha256(
        json.dumps(rows, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


# Pinned manifest SHA-256 for the 42-task held-out expansion table.
# Hardcoded so any silent edit to shapes, tolerances, or refs fails loudly.
HELDOUT_MANIFEST_SHA256 = (
    "e831a119302622b8fbb6f2116234f7cb86d749c54d6b328faef0643e8fd4cb92"
)


def load_tasks_v5h(
    *,
    tier: str | None = None,
    families=None,
    expected_sha256: str = HELDOUT_MANIFEST_SHA256,
) -> list[v5.TaskV5]:
    """Load the frozen 42-task OptBench-v5 held-out expansion split."""
    tasks = _canonical_h_table()
    got = heldout_manifest_sha256()
    if got != expected_sha256:
        raise RuntimeError(
            f"{HELDOUT_VERSION} held-out manifest drift: {got[:16]} != "
            f"pinned {expected_sha256[:16]}"
        )
    if tier is not None:
        if tier not in v5.TIERS:
            raise ValueError(f"Unknown OptBench-v5 tier: {tier!r}")
        tasks = [t for t in tasks if t.tier == tier]
    if families is not None:
        keep = set(families)
        unknown = keep - set(H_FAMILY_SPECS)
        if unknown:
            raise ValueError(f"Unknown held-out families: {sorted(unknown)}")
        tasks = [t for t in tasks if t.family in keep]
    return tasks


def validate_heldout_disjointness(h_tasks=None, pub_tasks=None) -> dict:
    """The held-out split must not shadow the public benchmark.

    Zero task-id overlap, zero (family, shapes) overlap, and zero family
    overlap with the public split — the expansion measures unseen kernels,
    not reskins of the 180.
    """
    h_tasks = h_tasks if h_tasks is not None else load_tasks_v5h()
    pub_tasks = pub_tasks if pub_tasks is not None else v5.load_tasks_v5()
    pub_ids = {t.task_id for t in pub_tasks}
    pub_fams = {t.family for t in pub_tasks}
    pub_shapes = {t.shape_key() for t in pub_tasks}
    h_ids = {t.task_id for t in h_tasks}
    overlap_ids = h_ids & pub_ids
    overlap_fams = {t.family for t in h_tasks} & pub_fams
    overlap_shapes = {t.shape_key() for t in h_tasks} & pub_shapes
    if overlap_ids:
        raise ValueError(f"held-out task ids collide with public: {sorted(overlap_ids)[:4]}")
    if overlap_fams:
        raise ValueError(f"held-out families shadow public families: {sorted(overlap_fams)}")
    if overlap_shapes:
        raise ValueError(f"held-out (family, shapes) duplicates public: {sorted(overlap_shapes)[:4]}")
    tiers = sorted({t.tier for t in h_tasks})
    if set(tiers) != set(v5.TIERS):
        raise ValueError(f"held-out expansion missing tiers: {sorted(set(v5.TIERS) - set(tiers))}")
    return {"ok": True, "heldout_tasks": len(h_tasks), "tiers_covered": tiers,
            "families": sorted({t.family for t in h_tasks})}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="OptBench-v5 held-out expansion (#15848)")
    ap.add_argument("--verify-manifest", action="store_true")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--smoke-parity", action="store_true",
                    help="CPU parity check on every held-out family (torch)")
    ap.add_argument("--tier", choices=v5.TIERS)
    args = ap.parse_args(argv)

    if args.verify_manifest:
        tasks = load_tasks_v5h()
        print(json.dumps({
            "version": HELDOUT_VERSION,
            "split": HELDOUT_SPLIT,
            "tasks": len(tasks),
            "families": len(H_FAMILY_SPECS),
            "heldout_manifest_sha256": HELDOUT_MANIFEST_SHA256,
            "disjointness": validate_heldout_disjointness(tasks),
        }, indent=2))
        return 0
    tasks = load_tasks_v5h(tier=args.tier)
    if args.list:
        for t in tasks:
            print(f"{t.task_id}  {t.tier:22s}  {t.family:26s}  v{t.variant} ({t.regime})")
        return 0
    if args.smoke_parity:
        families = sorted({t.family for t in tasks})
        fails = []
        for family in families:
            t = next(t for t in tasks if t.family == family)
            smoke = H_FAMILY_SPECS[family]["smoke_shapes"]
            verdict = v5.verify_v5_pair(t.bench_impl, t, device="cpu",
                                        shapes_override=smoke)
            status = "PASS" if verdict["verdict"] == "pass" else "FAIL"
            print(f"{status} {t.tier:22s} {family:26s} "
                  f"err={verdict.get('max_abs_err', 0.0):.2e}")
            if status != "PASS":
                fails.append((family, verdict.get("reason")))
        print(f"smoke parity: {len(families) - len(fails)}/{len(families)} families")
        return 0 if not fails else 1
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
