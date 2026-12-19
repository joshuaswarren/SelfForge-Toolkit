# lxe/inference-optimization techniques corpus (Gen-7)

Joshua #14409: fold the public `lxe/inference-optimization` technique corpus
into the Gen-7 training corpus.

## What ships here

| Artifact | Role |
|---|---|
| `data/lxe_inference_techniques_pairs.jsonl` | 798 harvested pairs — one per technique across all 20 categories (attention-kernels, gemm-gemv, low-level-gpu, methodology, quant-weights, …) |
| `scripts/build_lxe_pairs.py` | Deterministic harvester: `techniques/<cat>/<id>.md` frontmatter + section extraction → flat pairs |
| `tests/test_lxe_pairs.py` | Schema/coverage checks on the committed file, plus determinism and regeneration tests against a pinned fixture (no external checkout, no skips) |
| `tests/fixtures/lxe_techniques/` | Synthetic `techniques/` tree and its pinned `expected_pairs.jsonl` (sha256 pinned in the test) |

Extraction only, never generation: each response is the entry's own
`summary` + `## What it does` / `## How it works` opening prose + real
`projects[].result` measurements. Pairs cite
`lxe/inference-optimization:techniques/<cat>/<id>.md` plus the entry's own
`lineage.source_urls` — no private fleet paths or lane identifiers.

## Rebuild the corpus

```bash
python3 scripts/build_lxe_pairs.py          # rewrites data/lxe_inference_techniques_pairs.jsonl
python3 scripts/build_lxe_pairs.py --dry-run  # report only (counts by topic, skips)
```

Output is sorted by (category, id): same techniques tree → same sha256.

## Feed Gen-7 training

The pairs use the flat `{"prompt", "response"}` shape that
`scripts/prepare_corpus.py` already understands — mix the file into a
corpus directory alongside other rows (keep the replay floor from
`sft_overfit_guard` — this is domain data, not replay):

```bash
mkdir -p /tmp/gen7-corpus && cp data/lxe_inference_techniques_pairs.jsonl \
  data/applesilicon_m5m6_specialist_pairs.jsonl /tmp/gen7-corpus/
python3 scripts/prepare_corpus.py --corpus /tmp/gen7-corpus \
  --out ./out/gen7-with-lxe
```

Upstream technique updates land by refreshing `~/src/inference-optimization`
(`git pull` in that checkout) and re-running the builder —
`python3 scripts/build_lxe_pairs.py --check` exits 1 if the committed file
no longer matches a rebuild from that checkout; run it after refreshing. It is
not a CI test, because it needs the upstream checkout.
