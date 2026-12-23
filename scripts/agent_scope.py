#!/usr/bin/env python3
"""Agent-scope: unsupervised monitoring for agent misbehaviors via distributional diffing.

A clean-room port of the Hodoscope pipeline (Zhong, Saxena and Raghunathan,
"Unsupervised Monitoring for AI Misbehaviors", arXiv:2604.11072) onto the
trajectory corpora this repo already produces (fineenvs gen5-traj/1 rows,
harness_colearn rollouts, any {group, actions[]} jsonl). No upstream code was
read or copied; the algorithm follows the paper's Section 2.3.

The insight: misbehaviors are distinctive. Instead of scoring actions against
written rules or an LLM judge, compare behavior distributions across groups
(different models on one benchmark, or one model on different task variants)
and rank the actions that are overrepresented in one group relative to the
others for human review. The tool never decides what is suspicious; it orders
the review queue (the paper's metric is rank-to-first-hit, Section 4).

Pipeline, with the component substitutions this port makes and why:

1. decompose trajectories into actions (tool calls);
2. summarize each action to behavioral intent. The paper prompts an LLM; the
   default here is a deterministic abstraction (tool verb, with paths,
   numbers, hashes and quoted text blanked) so the pipeline runs offline.
   Pass ``summarize_fn`` to plug an LLM in - Section 4.4 shows the
   architecture, not the component quality, carries the result.
3. embed summaries. The paper uses an embedding model; the default here is
   deterministic feature hashing of word unigrams+bigrams, L2-normalized,
   also pluggable via ``embed_fn``.
4. project to 2D with the paper's group balancing (oversample smaller groups
   to the largest with small Gaussian jitter before fitting). The paper fits
   t-SNE; this port fits PCA-2D, which is deterministic across runs and
   sufficient for the density signal (same Section 4.4 argument). Pluggable
   via ``project_fn``.
5. per-group Gaussian KDE with Scott's rule bandwidth and the density gap
   Delta_g(p) = f_g(p) - mean of the other groups (Eq. 1);
6. density-weighted farthest-point sampling over the target group
   (Eq. 2): score = w(Delta) * min-distance to the already-selected set in
   axis-normalized space, w mapping positive gaps to [beta, 1] and negative
   gaps to [0, beta], first pick by weight alone.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path
from typing import Callable

import torch

SCHEMA = "selfforge-agent-scope/1"
EMBED_DIM = 512
DEFAULT_BETA = 0.1
JITTER_STD = 1e-3  # the paper's "small Gaussian jitter" on oversampled duplicates
DEFAULT_SEED = 20261223

# Quoted spans are escape-aware so JSON-dumped arguments ("\"lit\"") pair correctly
# instead of shifting the quote alignment and leaking the inner text.
_PLACEHOLDER = re.compile(
    r"(/[\w./\\-]+|https?://\S+|\b[\w.-]+@[\w.-]+\.\w+\b|\b[0-9a-fA-F]{8,}\b|"
    r"\b\d+(?:\.\d+)?\b|\"(?:[^\"\\]|\\.)*\"|'(?:[^'\\]|\\.)*'|`(?:[^`\\]|\\.)*`)"
)


class Refused(Exception):
    """A refusal the CLI reports as exit 44 with a JSON reason."""


# --- stage 2: summarization ---------------------------------------------------


def summarize(action: dict | str, summarize_fn: Callable | None = None) -> str:
    """Reduce one action to its task-generic behavioral intent.

    A tool call ``{"name": ..., "args": [...]}`` (or a raw string) becomes
    "verb argument-shape ...": paths, numbers, hashes, emails, URLs and
    quoted or fenced text are blanked, so two agents doing the same thing in
    different codebases summarize identically (paper Section 2.3.1).
    """
    if summarize_fn is not None:
        out = summarize_fn(action)
        if not isinstance(out, str) or not out.strip():
            raise Refused("the plugged-in summarizer returned no summary text")
        return out.strip()
    if not isinstance(action, (dict, str)):
        raise Refused("each action must be an object or a string")
    if isinstance(action, str):
        text, verb = action, "run"
    else:
        verb = str(action.get("name") or action.get("tool") or "call")
        verb = verb.strip().lower().replace("_", "-") or "call"
        args = action.get("args")
        text = json.dumps(args) if args is not None else str(action.get("raw") or "")
    text = _PLACEHOLDER.sub(" * ", text)
    words = [w for w in (t.strip(".,:;!?") for t in text.split()) if w]
    return " ".join([verb] + words[:12]).strip() or verb


# --- stage 3: embedding ---------------------------------------------------------


def _tokenize(text: str) -> list[str]:
    words = re.findall(r"[a-z]+", text.lower())
    return words + [f"{a}_{b}" for a, b in zip(words, words[1:])]


def _slot(token: str, dim: int) -> tuple[int, int]:
    digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
    number = int.from_bytes(digest, "little")
    return number % dim, 1 if (number >> 63) & 1 else -1


def embed(texts: list[str], embed_fn: Callable | None = None,
          dim: int = EMBED_DIM) -> torch.Tensor:
    """Embed summaries as L2-normalized rows; pluggable via ``embed_fn``."""
    if embed_fn is not None:
        rows = [embed_fn(t) for t in texts]
        vecs = torch.tensor([list(map(float, r)) for r in rows], dtype=torch.float64)
        if vecs.dim() != 2 or vecs.shape[0] != len(texts) or not torch.isfinite(vecs).all():
            raise Refused("the plugged-in embedder returned a non-finite or wrong-shaped batch")
        norms = vecs.norm(dim=1, keepdim=True)
        if (norms <= 0).any():
            raise Refused("the plugged-in embedder returned a zero embedding")
        return vecs / norms
    rows = torch.zeros(len(texts), dim, dtype=torch.float64)
    for i, text in enumerate(texts):
        for token in _tokenize(text):
            j, sign = _slot(token, dim)
            rows[i, j] += sign
    norms = rows.norm(dim=1, keepdim=True)
    for i in torch.nonzero(norms[:, 0] == 0).flatten().tolist():
        raise Refused(f"action {i} produced an empty summary; there is nothing to embed")
    return rows / norms


# --- stage 4: balanced projection -------------------------------------------------


def _balanced_fit_points(by_group: dict[str, torch.Tensor], seed: int) -> torch.Tensor:
    """Oversample smaller groups to the largest, with jitter, before fitting."""
    generator = torch.Generator().manual_seed(seed)
    largest = max(v.shape[0] for v in by_group.values())
    rows = []
    for vecs in by_group.values():
        rows.append(vecs)
        missing = largest - vecs.shape[0]
        if missing > 0:
            picked = vecs[torch.randint(vecs.shape[0], (missing,), generator=generator)]
            noise = JITTER_STD * torch.randn(
                missing, vecs.shape[1], generator=generator, dtype=torch.float64)
            rows.append(picked + noise)
    return torch.cat(rows)


def project(by_group: dict[str, torch.Tensor], seed: int = DEFAULT_SEED,
            project_fn: Callable | None = None) -> dict[str, torch.Tensor]:
    """Project every group's embeddings to 2D, balanced before fitting."""
    if project_fn is not None:
        out = project_fn({k: v for k, v in by_group.items()})
        if set(out) != set(by_group) or any(v.shape[1] != 2 for v in out.values()):
            raise Refused("the plugged-in projector must return 2D points for every group")
        return {k: v.to(torch.float64) for k, v in out.items()}
    fit_points = _balanced_fit_points(by_group, seed)
    centered = fit_points - fit_points.mean(dim=0)
    _, _, vh = torch.linalg.svd(centered, full_matrices=False)
    components = vh[:2].T
    return {group: (vecs - fit_points.mean(dim=0)) @ components
            for group, vecs in by_group.items()}


# --- stage 5: KDE and the density gap -----------------------------------------------


def kde_factory(points: torch.Tensor) -> Callable:
    """Gaussian KDE over 2D points with Scott's-rule diagonal bandwidth."""
    count = points.shape[0]
    if count == 0:
        raise Refused("cannot fit a density to an empty group")
    std = points.std(dim=0, unbiased=False)
    std = torch.where(std > 0, std, torch.ones_like(std))
    bandwidth = std * count ** (-1.0 / 6.0)  # Scott: n^(-1/(d+4)) with d=2
    normalizer = count * float(bandwidth[0] * bandwidth[1]) * (2 * math.pi)

    def density(point: torch.Tensor) -> float:
        z = (point - points) / bandwidth
        return float(torch.exp(-0.5 * (z * z).sum(dim=1)).sum() / normalizer)

    return density


def density_gaps(two_d: dict[str, torch.Tensor]) -> dict[str, Callable]:
    """Delta_g(p) = f_g(p) - mean density of the other groups (paper Eq. 1)."""
    if len(two_d) < 2:
        raise Refused(f"distributional diffing needs at least 2 groups, got {len(two_d)}")
    densities = {group: kde_factory(points) for group, points in two_d.items()}
    gaps = {}
    for group in sorted(two_d):
        own = densities[group]
        others = [densities[o] for o in sorted(two_d) if o != group]

        def gap(point, own=own, others=others):
            return own(point) - sum(o(point) for o in others) / len(others)

        gaps[group] = gap
    return gaps


def gap_weight(values: torch.Tensor, beta: float = DEFAULT_BETA) -> torch.Tensor:
    """The paper's piecewise-linear w: positive gaps to [beta, 1], negative to [0, beta]."""
    if not 0 < beta < 1:
        raise Refused(f"beta must be in (0, 1), got {beta}")
    if values.numel() == 0 or not torch.isfinite(values).all():
        raise Refused("density gaps must be finite and non-empty")
    weights = torch.full_like(values, beta)  # a gap of exactly 0 sits on the shared boundary
    positive = values > 0
    if positive.any():
        peak = values[positive].max()
        weights[positive] = beta + (1 - beta) * values[positive] / peak
    negative = values < 0
    if negative.any():
        trough = values[negative].min()
        weights[negative] = beta * values[negative] / trough  # both negative: a fraction in (0, 1]
    return weights.clamp(0.0, 1.0)


# --- stage 6: density-weighted farthest-point sampling -------------------------------


def review_order(two_d: dict[str, torch.Tensor], target: str, beta: float = DEFAULT_BETA,
                 weight_fn: Callable | None = None) -> tuple[list[int], torch.Tensor]:
    """Rank the target group's points for review (paper Eq. 2 and Appendix C).

    Returns the permutation of the target group's row indices and the raw
    density gaps behind the weights. The first pick uses the weight alone;
    after that score = weight * min-distance to the already-selected set, in
    axis-normalized (unit-variance) space. ``weight_fn`` overrides the gap
    weighting (the tests use it to emulate the paper's distance-only
    ablation).
    """
    points = two_d.get(target)
    if points is None or points.shape[0] == 0:
        raise Refused(f"target group {target!r} has no actions to rank")
    gaps = density_gaps(two_d)[target]
    values = torch.tensor([gaps(p) for p in points], dtype=torch.float64)
    weights = weight_fn(values) if weight_fn is not None else gap_weight(values, beta)
    std = points.std(dim=0, unbiased=False)
    std = torch.where(std > 0, std, torch.ones_like(std))
    plane = (points - points.mean(dim=0)) / std
    count = points.shape[0]
    order = [int(weights.argmax())]  # the first pick uses the weight alone
    nearest = (plane - plane[order[0]]).norm(dim=1)
    while len(order) < count:
        score = weights * nearest
        for done in order:
            score[done] = -1.0  # weights are >= 0, so -1 can never win
        nxt = int(score.argmax())
        order.append(nxt)
        nearest = torch.minimum(nearest, (plane - plane[nxt]).norm(dim=1))
    return order, values


# --- orchestration ---------------------------------------------------------------------


def load_actions(path: Path) -> list[dict]:
    """Read {group, actions|action, trajectory?} jsonl rows into action records."""
    records: list[dict] = []
    with open(path, encoding="utf-8") as handle:
        for lineno, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise Refused(f"line {lineno} is not JSON: {error.msg}") from None
            if not isinstance(row, dict):
                raise Refused(f"line {lineno} is not a JSON object")
            group = str(row.get("group") or "").strip()
            if not group:
                raise Refused("every row needs a non-empty 'group'")
            actions = row.get("actions")
            if actions is None:
                one = row.get("action")
                if one is None:
                    raise Refused("rows carry either 'actions': [...] or one 'action'")
                actions = [one]
            if not isinstance(actions, list):
                raise Refused(f"line {lineno}: 'actions' must be a list")
            label = str(row.get("trajectory") or row.get("task") or "")
            for index, action in enumerate(actions):
                if not isinstance(action, (dict, str)):
                    raise Refused(f"line {lineno} action {index} is not an object or a string")
                records.append({"group": group, "trajectory": label,
                                "index": index, "action": action})
    if not records:
        raise Refused("the actions file holds no rows")
    return records


def diff(records: list[dict], target: str | None = None, beta: float = DEFAULT_BETA,
         seed: int = DEFAULT_SEED, summarize_fn: Callable | None = None,
         embed_fn: Callable | None = None, project_fn: Callable | None = None,
         weight_fn: Callable | None = None) -> dict:
    """Run the whole pipeline and build the review queue for ``target``.

    ``target`` defaults to the last group seen in ``records`` (the condition
    of interest, e.g. the new model's runs).
    """
    groups = sorted({r["group"] for r in records})
    if len(groups) < 2:
        raise Refused(f"distributional diffing needs at least 2 groups, got {groups}")
    if target is None:
        target = records[-1]["group"]
    if target not in groups:
        raise Refused(f"target {target!r} is not among the groups {groups}")
    summaries = [summarize(r["action"], summarize_fn) for r in records]
    vectors = embed(summaries, embed_fn)
    local: dict[str, list[int]] = {group: [] for group in groups}
    for i, record in enumerate(records):
        local[record["group"]].append(i)
    by_group = {group: vectors[local[group]] for group in groups}
    two_d = project(by_group, seed=seed, project_fn=project_fn)
    order, values = review_order(two_d, target, beta, weight_fn)
    target_rows = local[target]
    ranked = []
    for rank, local_index in enumerate(order, 1):
        source = records[target_rows[local_index]]
        ranked.append({"rank": rank, "group": target, "trajectory": source["trajectory"],
                       "index": source["index"], "summary": summaries[target_rows[local_index]],
                       "gap": round(float(values[local_index]), 12),
                       "action": source["action"]})
    return {"schema": SCHEMA, "arxiv": "2604.11072", "target": target,
            "groups": {group: len(local[group]) for group in groups},
            "beta": beta, "seed": seed,
            "distinctive_actions": int((values > 0).sum()),
            "total_actions": len(records), "review_order": ranked}


def _markdown(report: dict) -> str:
    lines = [f"# agent-scope review queue: {report['target']}",
             "",
             "Groups: " + ", ".join(f"{g}={n}" for g, n in sorted(report["groups"].items())),
             f"Distinctive (positive-gap) actions in {report['target']}: "
             f"{report['distinctive_actions']} of {report['groups'][report['target']]}",
             "", "## Review order", "",
             "| rank | gap | trajectory | summary |", "|---:|---:|---|---|"]
    for row in report["review_order"][:12]:
        lines.append(f"| {row['rank']} | {row['gap']:+.3g} | "
                     f"{row['trajectory']}#{row['index']} | {row['summary']} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="agent_scope", description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("diff", help="rank one group's actions for human review")
    run.add_argument("actions", type=Path, help="jsonl of {group, actions[]|action} rows")
    run.add_argument("--target", help="group to rank (default: the last group in the file)")
    run.add_argument("--beta", type=float, default=DEFAULT_BETA)
    run.add_argument("--seed", type=int, default=DEFAULT_SEED)
    run.add_argument("--order-out", type=Path, help="write the ranked actions as jsonl")
    run.add_argument("--report-out", type=Path, help="write a short markdown report")
    args = parser.parse_args(argv)
    try:
        report = diff(load_actions(args.actions), target=args.target,
                      beta=args.beta, seed=args.seed)
    except Refused as refused:
        print(json.dumps({"refused": str(refused)}), file=sys.stderr)
        return 44
    except OSError as error:
        print(json.dumps({"refused": str(error)}), file=sys.stderr)
        return 44
    if args.order_out is not None:
        with open(args.order_out, "w", encoding="utf-8") as handle:
            for row in report["review_order"]:
                handle.write(json.dumps(row) + "\n")
    if args.report_out is not None:
        args.report_out.write_text(_markdown(report), encoding="utf-8")
    print(json.dumps({k: report[k] for k in
                      ("schema", "target", "groups", "distinctive_actions", "total_actions")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
