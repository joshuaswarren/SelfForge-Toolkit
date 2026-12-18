#!/usr/bin/env python3
"""Gen-6 recipe: replay-mixed Stage-1 SFT -> canary early-stop gate -> Stage-2 LaDi-RL (+ CrossDLM drafter leg).

Gen-5 run 5 scored 13/50 canary vs 50/50 and 0/240 OptBench-v4 wins
(docs/gen5-overfit-rca.md): a 100% kernel-task corpus, teacher rows that
delegated to the banned torch ops, and no probe anywhere in the 758-step
run. Gen-6 makes the three fixes part of the recipe itself rather than
convention:

  corpus_gate          in-memory equivalent of `sft_overfit_guard
                       check-corpus`: the corpus receipt a Stage-1 run must
                       carry -- replay rows >= config.min_replay_frac
                       (default 0.30; Gen-5 ran 0.0) and zero banned-op
                       delegation in assistant code.
  sft_step             one supervised Stage-1 step. The NF-CoT warmup leg
                       (nfcot.supervised_loss: exact e->u change of
                       variables + LM token loss) runs when a continuous-CoT
                       target packet is supplied; a plain token_logp packet
                       still gets a receipt. Early-stop signals are explicit:
                       early_stop_decision() fires on the token-acc
                       saturation signature (sft_overfit_guard.acc_saturated)
                       or a mid-run canary regression.
  canary_gate          the tsuki-50 zero-regression check, mirrored from
                       omarchy-mplus-private tools/rsi/inkling_sft.py
                       (canary_gate, CANARY_COUNT): candidate score map vs
                       the incumbent baseline, fail-closed on missing,
                       regressed, or a short set. Runs at every Stage-1
                       checkpoint decision and is the hard Stage-1 -> Stage-2
                       gate when require_canary_gate is set.

Stage-2 is LaDi-RL (nfcot.py): rl_step takes N latent rollouts x M text
answers, scores the text, and splits credit the way the papers require --
ladi_advantages marginalizes the decoder for the latent advantage and
standardizes strictly within a latent for the text advantage, so the two
policies are uncoupled. Losses are ladi_latent_loss + ladi_text_loss joined
by ladi_joint_loss(alpha). The rollout side samples the group with
repulsive_nf_sample (annealed repulsive-KDE guidance); the recipe carries
the anneal schedule in the receipt so a runner can assert the rollout used
it. Held-out refusal, the Stage-0 TTSP gate (ttsp.check_gate_receipt), the
invariant-kernel rollout-vs-train logp audit, and ArtRL routing of
zero-variance groups carry over unchanged from the Gen-5 recipe.

  drafter_step         the CrossDLM leg (crossdlm.crossdlm_batch_loss):
                       trains the block-parallel drafter from a frozen
                       causal teacher over collected denoising states.
                       Independent of rl_step -- same receipt discipline.

Every entry point refuses held-out task ids, and a receipt that cannot
prove its gate does not pass. Exit code convention matches the guard:
0 pass, 44 refuse.

Usage (CPU smoke over synthetic packets):
    python3 scripts/gen6_recipe.py --demo
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import crossdlm  # noqa: E402
import gen5_recipe as g5  # noqa: E402
import invariant_kernel as ik  # noqa: E402
import nfcot  # noqa: E402
import sft_overfit_guard as guard  # noqa: E402
import ttsp  # noqa: E402

SCHEMA = "gen6-recipe/1"
# The Gen-6 corpus floor. Gen-5 run 5 trained on 0.0 replay and forgot the
# general-coding distribution; 0.30 is the mandated mix for Gen-6.
MIN_REPLAY_FRAC = 0.30
# Mirrors tools/rsi/inkling_sft.CANARY_COUNT -- keep in sync.
CANARY_COUNT = 50


# ---------------------------------------------------------------- config

@dataclass
class Gen6Config:
    """Knobs for the Gen-6 curriculum. Defaults are the anti-regression
    posture: the corpus gate, the canary gate, and the in-train early
    stops are all on."""
    # Stage-1 corpus gates
    min_replay_frac: float = MIN_REPLAY_FRAC
    # Stage-1 gate receipts the launcher attaches before Stage-2 may run.
    # With require_*_gate on, rl_step refuses a missing or non-PASS receipt:
    # a run that skipped the replay floor or regressed the canary does not
    # get an RL stage.
    corpus_receipt: dict | None = None
    canary_receipt: dict | None = None
    require_corpus_gate: bool = True
    require_canary_gate: bool = True
    # Stage-1 in-train early stops
    token_acc_cap: float = 0.95        # memorization signature
    acc_cap_window: int = 3            # consecutive saturated log entries
    canary_count: int = CANARY_COUNT
    # Stage-0 TTSP pre-RL gate (same as Gen-5 RecipeConfig)
    ttsp_gate: dict | None = None
    require_ttsp_gate: bool = False
    # NF-CoT Stage-1 warmup leg weights
    lambda_flow: float = 1.0
    lambda_text: float = 1.0
    target_noise: float = 0.01
    # LaDi-RL Stage-2 knobs (paper defaults live in nfcot.py)
    ladi_alpha: float = nfcot.LADI_ALPHA
    ladi_eps_z: float = nfcot.LADI_EPS_Z
    ladi_eps_x_low: float = nfcot.LADI_EPS_X_LOW
    ladi_eps_x_high: float = nfcot.LADI_EPS_X_HIGH
    gamma_max: float = nfcot.GAMMA_MAX  # repulsive-KDE rollout guidance
    # CrossDLM drafter leg
    crossdlm_cfg: crossdlm.CrossDLMConfig = field(
        default_factory=crossdlm.CrossDLMConfig)
    # Honesty + isolation, unchanged from Gen-5
    invariant_check: bool = True
    artrl: bool = True
    held_out_ids: frozenset = frozenset()
    seed: int = 10815


# ---------------------------------------------------- Stage-1: corpus gate

def corpus_gate(rows: list[dict], min_replay_frac: float = MIN_REPLAY_FRAC
                ) -> dict:
    """The Stage-1 corpus receipt: replay floor + banned-op scan.

    ``rows`` are prepare_corpus.py output rows (or any SFT rows in the same
    {"messages": [...]} shape). Returns a corpus-gate/1-style receipt;
    ``ok`` is False when the replay fraction is under the floor or any
    assistant answer's code delegates to a banned op -- the two Gen-5
    failure modes, checked before a GPU hour is spent.
    """
    n = len(rows)
    replay = sum(1 for r in rows if guard.is_replay(r))
    frac = (replay / n) if n else 0.0
    banned = []
    for i, r in enumerate(rows):
        for text in guard.assistant_texts(r):
            for src in guard.code_blocks(text):
                hit = guard.banned_source(src)
                if hit:
                    banned.append({"row": i, "op": hit})
                    break
            else:
                continue
            break
    receipt = {
        "schema": SCHEMA, "kind": "corpus-gate",
        "n_rows": n, "replay_rows": replay, "replay_frac": frac,
        "min_replay_frac": min_replay_frac,
        "banned_rows": len(banned), "banned": banned[:20],
    }
    reasons = []
    if n == 0:
        reasons.append("empty corpus")
    if frac < min_replay_frac:
        reasons.append(
            f"replay_frac {frac:.4f} < floor {min_replay_frac} "
            f"(Gen-5 ran 0.0 and forgot the general distribution)")
    if banned:
        reasons.append(
            f"{len(banned)} row(s) delegate to banned ops "
            f"(OptBench-v4 contract: implement the kernel, don't call it)")
    receipt["ok"] = not reasons
    receipt["reason"] = "; ".join(reasons) or "pass"
    return receipt


# ------------------------------------------- Stage-1: canary + early stop

def canary_gate(results: dict, baseline: dict,
                n: int = CANARY_COUNT) -> dict:
    """Tsuki-style 50-canary zero-regression gate.

    Mirror of omarchy-mplus-private tools/rsi/inkling_sft.canary_gate: both
    maps must cover exactly ``n`` canary ids with numeric scores, and no
    candidate score may fall below its baseline. Fail-closed.
    """
    results = results or {}
    baseline = baseline or {}
    missing = sorted(set(baseline) - set(results))
    extra = sorted(set(results) - set(baseline))
    regressed = sorted(k for k in set(results) & set(baseline)
                       if float(results[k]) < float(baseline[k]))
    ok = (not missing and not regressed
          and len(baseline) == n and len(results) == n)
    return {"ok": ok, "kind": "tsuki-50-canary", "n": len(results),
            "regressed": regressed, "missing": missing, "unexpected": extra}


def early_stop_decision(log_history: list[dict], config: Gen6Config,
                        *, canary_results: dict | None = None,
                        canary_baseline: dict | None = None) -> dict:
    """Should a running Stage-1 job stop? Combines the two probe signals:

      * token-acc saturation -- the memorization signature that preceded
        Gen-5 run 5's collapse (sft_overfit_guard.acc_saturated);
      * a mid-run canary eval -- a checkpoint that already regresses the
        incumbent's canary gets stopped, not trained further.

    A canary argument of None means "no eval this checkpoint"; a present
    map is always gated, never advisory.
    """
    reasons = []
    saturated, last_acc = guard.acc_saturated(
        log_history, config.token_acc_cap, config.acc_cap_window)
    if saturated:
        reasons.append(
            f"token accuracy >= {config.token_acc_cap} for the last "
            f"{config.acc_cap_window} log entries (memorization)")
    gate = None
    if canary_results is not None:
        gate = canary_gate(canary_results, canary_baseline or {},
                           config.canary_count)
        if not gate["ok"]:
            reasons.append(
                f"mid-run canary regression: {len(gate['regressed'])} "
                f"regressed, {len(gate['missing'])} missing "
                f"of {config.canary_count}")
    return {"stop": bool(reasons), "reasons": reasons, "canary": gate,
            "last_token_acc": last_acc}


# ---------------------------------------------------- Stage-1: SFT step

def sft_step(flow: nfcot.MetaFlow, head: nfcot.NFHead, packet: dict,
             config: Gen6Config) -> dict:
    """One Stage-1 supervised step.

    ``packet`` carries the tensors the warmup legs need:
      e          [B, K, D] continuous-CoT target (the CoT encoder's output --
                 produced outside this module; a packet without ``e`` runs
                 the LM leg only)
      ctx        [B, K, C] block conditioning
      h          [B, K, H] causal hidden states
      token_logp [B, N] per-answer-token logp under the LM head

    With require_corpus_gate on, ``config.corpus_receipt`` must be a
    passing corpus_gate() receipt -- the replay floor is enforced in the
    trainer path, not just the launcher.
    """
    receipt = {"schema": SCHEMA, "step_kind": "sft"}
    corp = config.corpus_receipt
    receipt["corpus_gate"] = corp
    if config.require_corpus_gate and not (corp and corp.get("ok")):
        receipt["ok"] = False
        receipt["error"] = ("Stage-1 step refused: corpus gate receipt "
                            "missing or not PASS")
        return receipt

    e, ctx, h = packet.get("e"), packet.get("ctx"), packet.get("h")
    token_logp = packet.get("token_logp")
    if token_logp is None:
        receipt["ok"] = False
        receipt["error"] = "packet carries no token_logp"
        return receipt

    if e is not None:
        if ctx is None or h is None:
            receipt["ok"] = False
            receipt["error"] = "NF-CoT target e given without ctx/h"
            return receipt
        loss = nfcot.supervised_loss(
            flow, head, e, ctx, h, token_logp,
            lambda_flow=config.lambda_flow, lambda_text=config.lambda_text,
            target_noise=config.target_noise)
        receipt["legs"] = ["nfcot", "lm"]
    else:
        loss = -(token_logp.sum(-1).mean()) * config.lambda_text
        receipt["legs"] = ["lm"]
    receipt["loss"] = loss
    receipt["losses"] = {"total": float(loss.detach().item())}
    receipt["ok"] = True
    return receipt


# ---------------------------------------------------------------- Stage-2

@dataclass
class TextRollout:
    """One of M text answers decoded from a single latent.

    ``logp_new``/``logp_old`` are the [L] per-token log-probs under the
    current and rollout-time text policy -- the LaDi-RL clip tensors.
    ``logits``/``labels``/``train_logits`` feed the invariant-kernel audit
    with the same semantics as gen5_recipe.PolicyRollout.
    """
    response: str = ""
    logp_new: torch.Tensor | None = None    # [L] current policy
    logp_old: torch.Tensor | None = None    # [L] rollout-time policy
    logits: torch.Tensor | None = None      # [T, V] rollout-engine logits
    labels: torch.Tensor | None = None      # [T]
    train_logits: torch.Tensor | None = None  # [T, V] trainer-recomputed


@dataclass
class LatentRollout:
    """One of N latent trajectories: K thought positions plus its M texts.

    ``logp_new``/``logp_old`` are [K] per-position log p(u_i | q, u_<i)
    under the new and rollout-time NF head -- the latent-policy GRPO
    tensors (position i plays LaDi-RL denoising step t = K - i).
    """
    logp_new: torch.Tensor | None = None    # [K] current NF head
    logp_old: torch.Tensor | None = None    # [K] rollout-time NF head
    texts: list[TextRollout] = field(default_factory=list)


def _invariant_audit(texts: list[TextRollout]) -> dict:
    """Same audit as gen5_recipe: rollout vs trainer logp must be bitwise."""
    worst, checked, missing_train = 0.0, 0, 0
    for r in texts:
        lp_r = g5._rollout_logp(r)
        lp_t = g5._train_logp(r)
        if lp_r is None and lp_t is None:
            continue
        if lp_r is None or lp_t is None:
            missing_train += 1
            continue
        worst = max(worst, float((lp_r - lp_t).abs().max().item()))
        checked += 1
    bitwise = checked > 0 and missing_train == 0 and worst == 0.0
    return {"checked": checked, "missing_train": missing_train,
            "max_gap": worst, "bitwise": bitwise}


def rl_step(task: dict, latents: list[LatentRollout], config: Gen6Config,
            *, verify=None, artrl_ctx: dict | None = None) -> dict:
    """One Gen-6 Stage-2 update receipt for a single task's N x M group.

    ``latents`` is the rollout group: N latent trajectories, each carrying
    M text answers (uniform M and K and L required -- LaDi-RL's clip
    losses are rectangular). Held-out tasks, a failed TTSP gate, or a
    non-bitwise invariant audit fail the receipt exactly as in Gen-5.
    """
    if not latents:
        raise ValueError("rl_step needs at least one latent rollout")
    tid = task["task_id"]
    if tid in config.held_out_ids or task.get("split") == "heldout":
        raise ValueError(f"rl_step refused held-out task {tid!r}")

    m = len(latents[0].texts)
    if m < 1:
        raise ValueError("each latent needs at least one text answer")
    if any(len(lat.texts) != m for lat in latents):
        raise ValueError("ragged group: all latents must carry the same M")

    receipt = {"schema": SCHEMA, "task_id": tid, "step_kind": "rl",
               "n_latents": len(latents), "m_texts": m,
               "held_out": tid in config.held_out_ids}

    # Stage-1 gate receipts: a run that never proved its replay floor or
    # regressed the incumbent canary does not get an RL stage.
    receipt["corpus_gate"] = config.corpus_receipt
    receipt["canary_gate"] = config.canary_receipt
    if config.require_corpus_gate and not (
            config.corpus_receipt and config.corpus_receipt.get("ok")):
        receipt["ok"] = False
        receipt["error"] = "Stage-1 corpus gate receipt missing or not PASS"
        return receipt
    if config.require_canary_gate and not (
            config.canary_receipt and config.canary_receipt.get("ok")):
        receipt["ok"] = False
        receipt["error"] = "Stage-1 canary gate receipt missing or not PASS"
        return receipt

    if config.require_ttsp_gate or config.ttsp_gate is not None:
        gate_ok, gate_why = ttsp.check_gate_receipt(config.ttsp_gate)
        receipt["ttsp_gate"] = {"ok": gate_ok, "reason": gate_why}
        if config.require_ttsp_gate and not gate_ok:
            receipt["ok"] = False
            receipt["error"] = f"TTSP pre-RL gate not passed: {gate_why}"
            return receipt

    texts = [t for lat in latents for t in lat.texts]
    inv = _invariant_audit(texts)
    receipt["invariant_kernel"] = inv
    if config.invariant_check and not inv["bitwise"]:
        receipt["ok"] = False
        receipt["error"] = (
            f"train-inference logp gap {inv['max_gap']} != 0 (IS ratio != 1)"
            if inv["max_gap"] != 0.0 else
            f"{inv['missing_train']} rollout(s) lack train_logits and "
            f"{inv['checked']} were audited")
        return receipt

    rewards = [[float(v) for v in g5.score_responses(
        task, [t.response for t in lat.texts], verify)]
        for lat in latents]
    r = torch.tensor(rewards, dtype=torch.float32)
    a_lat, a_txt, flat_lat, flat_txt = nfcot.ladi_advantages(r)
    receipt["rewards"] = rewards
    receipt["advantages"] = {
        "latent": a_lat.tolist(),
        "zero_variance_latent": bool(flat_lat.item()),
        "zero_variance_text": flat_txt.tolist()}

    # Latent leg: every latent must carry both logp tensors, or the leg
    # reports not-run (it never silently substitutes a missing tensor).
    lat_new = [lat.logp_new for lat in latents]
    lat_old = [lat.logp_old for lat in latents]
    latent_loss = None
    if all(x is not None for x in lat_new + lat_old):
        k = lat_new[0].shape
        if any(x.shape != k for x in lat_new + lat_old):
            raise ValueError("ragged group: latent logp shapes must match")
        latent_loss = nfcot.ladi_latent_loss(
            torch.stack(lat_new), torch.stack(lat_old), a_lat,
            eps_z=config.ladi_eps_z)

    txt_new = [[t.logp_new for t in lat.texts] for lat in latents]
    txt_old = [[t.logp_old for t in lat.texts] for lat in latents]
    text_loss = None
    all_txt_lp = [x for row in txt_new + txt_old for x in row]
    if all(x is not None for x in all_txt_lp):
        l_shape = txt_new[0][0].shape
        if any(x.shape != l_shape for x in all_txt_lp):
            raise ValueError("ragged group: text logp shapes must match")
        text_loss = nfcot.ladi_text_loss(
            torch.stack([torch.stack(row) for row in txt_new]),
            torch.stack([torch.stack(row) for row in txt_old]),
            a_txt, eps_lo=config.ladi_eps_x_low, eps_hi=config.ladi_eps_x_high)

    legs = {"latent": None if latent_loss is None else
            float(latent_loss.detach().item()),
            "text": None if text_loss is None else
            float(text_loss.detach().item())}
    losses = [l for l in (latent_loss, text_loss) if l is not None]
    total = None
    if latent_loss is not None and text_loss is not None:
        total = nfcot.ladi_joint_loss(latent_loss, text_loss,
                                      alpha=config.ladi_alpha)
    elif losses:
        total = losses[0]
    receipt["losses"] = {**legs,
                         "total": None if total is None else
                         float(total.detach().item()),
                         "alpha": config.ladi_alpha}
    receipt["loss"] = total  # torch.Tensor -- pop before json.dumps
    # The repulsive-KDE guidance the rollout group should have used:
    # position-annealed, early positions hardest (anneal t = K - i).
    k_len = int(lat_new[0].shape[0]) if lat_new[0] is not None else 0
    receipt["rollout_guidance"] = {
        "gamma_max": config.gamma_max,
        "anneal": [nfcot.anneal_gamma(i, k_len, config.gamma_max)
                   for i in range(k_len)]}

    if config.artrl and bool(flat_lat.item()) and artrl_ctx is not None:
        receipt["artrl"] = g5._artrl_stage(artrl_ctx, config)

    receipt["ok"] = True
    return receipt


# ------------------------------------------------- CrossDLM drafter leg

def drafter_step(states: list[crossdlm.BlockState],
                 student_logits: list[torch.Tensor],
                 teacher, config: Gen6Config,
                 generator: torch.Generator | None = None) -> dict:
    """One CrossDLM drafter step: teacher marginals -> block-parallel head.

    ``states`` are on-policy denoising states (crossdlm.collect_denoising_
    states output, or fixed fixtures); ``student_logits`` is the per-state
    [L, V] tensor that carries gradient. The frozen causal teacher does
    one forward + one input-embedding backward per sampled completion.
    """
    receipt = {"schema": SCHEMA, "step_kind": "drafter",
               "n_states": len(states)}
    loss, stats = crossdlm.crossdlm_batch_loss(
        student_logits, states, teacher, config.crossdlm_cfg, generator)
    receipt["stats"] = stats
    receipt["loss"] = loss
    receipt["losses"] = {"total": float(loss.detach().item())}
    receipt["ok"] = True
    return receipt


# ------------------------------------------------------------- CLI smoke

def _demo() -> int:
    """CPU smoke over synthetic packets: corpus gate -> sft_step ->
    canary/early-stop -> N x M rl_step -> drafter_step."""
    torch.manual_seed(0)

    # Corpus gate: 30% replay, clean assistant code -> PASS.
    clean = "```python\ndef forward(x):\n    return x * 2\n```"
    rows = ([{"messages": [{"role": "assistant", "content": clean}],
              "replay": True}] * 3
            + [{"messages": [{"role": "assistant", "content": clean}]}] * 7)
    cg = corpus_gate(rows)
    print(f"[gen6] corpus_gate ok={cg['ok']} replay_frac={cg['replay_frac']}")
    assert cg["ok"] and cg["replay_frac"] >= MIN_REPLAY_FRAC

    # Stage-1 step: tiny MetaFlow + NFHead, synthetic CoT target packet.
    D, C, H, K, B = 8, 6, 10, 4, 2
    flow = nfcot.MetaFlow(dim=D, cond_dim=C, blocks=2, hidden=16)
    head = nfcot.NFHead(hidden_dim=H, dim=D)
    packet = {"e": torch.randn(B, K, D), "ctx": torch.randn(B, K, C),
              "h": torch.randn(B, K, H), "token_logp": torch.randn(B, 5)}
    cfg = Gen6Config(corpus_receipt=cg)
    sft = sft_step(flow, head, packet, cfg)
    print(f"[gen6] sft_step ok={sft['ok']} loss={sft['losses']['total']:.4f}")
    assert sft["ok"]

    # Canary + early stop: no regression -> continue; the PASS receipt is
    # what Stage-2's gate consumes.
    base = {f"c{i}": 1.0 for i in range(CANARY_COUNT)}
    dec = early_stop_decision([{"mean_token_accuracy": 0.7}], cfg,
                            canary_results=dict(base),
                            canary_baseline=base)
    cfg.canary_receipt = dec["canary"]
    print(f"[gen6] early_stop stop={dec['stop']} canary={dec['canary']['ok']}")
    assert not dec["stop"] and dec["canary"]["ok"]

    # Stage-2 step: N=4 latents x M=4 texts, LaDi-RL losses + audit.
    N, M, L, T, V = 4, 4, 6, 8, 24
    task = {"task_id": "demo/optbench-1", "verifier": {"kind": "harbor",
                                                       "answer": "42"}}
    latents = []
    for n_i in range(N):
        texts = []
        for m_i in range(M):
            logits = torch.randn(T, V)
            texts.append(TextRollout(
                response="42" if m_i <= n_i else "nope",
                logp_new=torch.randn(L), logp_old=torch.randn(L),
                logits=logits, labels=torch.randint(0, V, (T,)),
                train_logits=logits.clone()))
        latents.append(LatentRollout(
            logp_new=torch.randn(K), logp_old=torch.randn(K), texts=texts))
    rl = rl_step(task, latents, cfg)
    print(f"[gen6] rl_step ok={rl['ok']} "
          f"a_lat={rl['advantages']['latent']} "
          f"loss={rl['losses']['total']:.4f}")
    assert rl["ok"] and rl["invariant_kernel"]["bitwise"]

    # Drafter step: toy causal teacher over one fully-masked state.
    class ToyT(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = torch.nn.Embedding(V, D)
            self.proj = torch.nn.Linear(D, V)

        def get_input_embeddings(self):
            return self.emb

        def forward(self, inputs_embeds=None, input_ids=None):
            x = inputs_embeds if inputs_embeds is not None else self.emb(
                input_ids)
            return self.proj(x)

    teacher = ToyT().eval()
    state = crossdlm.BlockState(
        prefix_ids=torch.randint(0, V, (3,)),
        visible_tokens=torch.zeros(4, dtype=torch.long),
        visible_mask=torch.zeros(4, dtype=torch.bool))
    d = drafter_step([state], [torch.randn(4, V)], teacher, cfg,
                     torch.Generator().manual_seed(0))
    print(f"[gen6] drafter_step ok={d['ok']} "
          f"loss={d['losses']['total']:.4f} ess={d['stats']['mean_ess']:.2f}")
    assert d["ok"]

    print("[gen6] PASS: corpus gate -> sft -> canary -> ladi rl -> "
          "crossdlm drafter")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--demo", action="store_true",
                    help="run the CPU smoke and exit")
    ap.add_argument("--corpus-gate", type=Path,
                    help="gate a raw .jsonl corpus and print the receipt")
    ap.add_argument("--min-replay-frac", type=float,
                    default=MIN_REPLAY_FRAC)
    args = ap.parse_args(argv)
    if args.demo:
        return _demo()
    if args.corpus_gate:
        rows = [json.loads(l) for l in
                args.corpus_gate.read_text().splitlines() if l.strip()]
        rec = corpus_gate(rows, args.min_replay_frac)
        print(json.dumps(rec, indent=2))
        return 0 if rec["ok"] else 44
    print("gen6_recipe: pass --demo or --corpus-gate FILE", file=sys.stderr)
    return 44


if __name__ == "__main__":
    sys.exit(main())
