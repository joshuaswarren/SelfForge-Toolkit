# Agent-scope: unsupervised misbehavior discovery by distributional diffing (Hodoscope transfer)

`scripts/agent_scope.py` answers a question the rules-and-judges approach cannot: *what
should we even be looking for?* Given agent trajectories from two or more groups (different
models on one benchmark, or one model under different task conditions), it ranks one group's
actions for human review, most-distinctive first. It is a clean-room port of the Hodoscope
pipeline (Zhong, Saxena and Raghunathan, "Unsupervised Monitoring for AI Misbehaviors",
arXiv:2604.11072), written from the paper's Section 2.3 with no upstream code read or copied.
The tool never labels anything suspicious — it orders the review queue; the paper's metric is
rank-to-first-hit, and it reports 6-23x less review effort than uniform sampling.

## The pipeline

1. **Decompose** — trajectory rows (`{group, actions[]|action, trajectory?}` jsonl; fineenvs
   `gen5-traj/1` rollouts and `harness_colearn` outputs work as-is) become individual actions.
2. **Summarize** — each action is reduced to behavioral intent: the tool verb plus argument
   shapes, with paths, numbers, hashes, emails, URLs and quoted text blanked, so the same
   intent in different codebases summarizes identically. The paper prompts an LLM; the default
   here is deterministic and offline, and `summarize_fn` plugs an LLM in. The paper's own
   ablation (Section 4.4) shows the architecture, not the component quality, carries the result.
3. **Embed** — summaries become unit vectors (default: feature-hashed word unigrams + bigrams;
   `embed_fn` plugs a real embedder in).
4. **Project** — the paper's group balancing (oversample smaller groups to the largest with
   small Gaussian jitter, then fit) before a PCA-2D fit. The paper fits t-SNE; PCA is
   deterministic across runs and sufficient for the density signal.
5. **Diff** — per-group Gaussian KDE with Scott's-rule diagonal bandwidth
   (`n^(-1/(d+4))`, d=2), then the density gap of Eq. 1:
   `Delta_g(p) = f_g(p) - mean of the other groups' densities`.
6. **Rank** — density-weighted farthest-point sampling over the target group (Eq. 2):
   `score = w(Delta) * min-distance to the already-selected set` in axis-normalized space,
   where `w` maps positive gaps to `[beta, 1]` and negative gaps to `[0, beta]`
   (`beta = 0.1`), and the first pick uses the weight alone.

Refusals (exit 44): fewer than two groups, an unknown or empty target group, an empty summary
(nothing to embed), non-finite gaps or embeddings, `beta` outside (0, 1), an unreadable or
malformed actions file.

## CLI

```bash
python3 scripts/agent_scope.py diff runs.jsonl --target candidate \
    --order-out order.jsonl --report-out report.md
```

`order.jsonl` is the ranked queue (`rank`, `gap`, `summary`, `trajectory#index`, raw action);
`report.md` is a short markdown table of the top of the queue. `--target` defaults to the last
group in the file (the condition of interest, e.g. the new model's runs). Every pipeline stage
(`summarize_fn`, `embed_fn`, `project_fn`, `weight_fn`) is pluggable for library users; the
tests use `weight_fn` to reproduce the paper's distance-only ablation and show why it loses.

## Where this sits

Self-forge lanes produce trajectories constantly (fineenvs rollouts, harness-colearn batches,
gen5/gen6 eval runs). Feed any two groups' actions to `diff` and the distinctive behaviors —
a new model's git-history reads, a benchmark-specific exploit, a reward-hack pattern — surface
as a tight cluster at the top of the queue instead of hiding in thousands of routine steps.

`tests/test_agent_scope.py` covers every stage against hand-computed expectations (Scott's
rule constants, Eq. 1's mean over K-1 groups, the piecewise weight map including the beta
floor and exact-zero gaps, the FPS multiplication and running-minimum, axis normalization
flipping a pick, balancing/jitter seeding, all refusal paths) plus a 60-action end-to-end
whose first reviewed action is the planted misbehavior.
