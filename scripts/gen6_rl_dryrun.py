#!/usr/bin/env python3
"""Gen-6 Stage-2 multi-harness RL dry-run/smoke -- no GPU, no downloads.

Runs the full Gen-6 Stage-2 pipeline on CPU tensors against the REAL staged
rl_prompts.jsonl (the corpus gen6_dataset.py writes): load prompts -> build a
LaDi-RL N latent x M text rollout group per task -> score with a deterministic
stub grader -> gen6_recipe.rl_step behind the Stage-1 gate receipts (corpus +
canary + TTSP) -> invariant-kernel prefill==decode parity audit -> ArtRL
zero-variance routing on the prompts the corpus flags flat -> GPU launch
guard. The Stage-1 analogue is gen5_rl_dryrun.py; the real runners are
train_qlora.py / the RL rollout workers.

Prompt records carry ``verifier: {"kind": "harbor", "reward_kinds": [...]}``
-- test-execution graders the dry-run cannot run (no Docker/FineEnvs), so the
smoke wires ``verify`` to a deterministic stub (sha256 of task_id + response
→ reward). The stub is a shape check: it proves the reward plumbing reaches
ladi_advantages, NOT that a real grade was computed; the report names the
verifier kinds that need live graders at run time.

Usage:
    python3 scripts/gen6_rl_dryrun.py --prompts rl_prompts.jsonl \\
        [--limit 24] [--ttsp-gate gate.json] [--corpus-report report.json]
Exits 0 on a clean smoke, 1 on a check failure.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import artrl_rewriter as artrl        # noqa: E402
import crossdlm                       # noqa: E402
import gen5_rl_dryrun as g5dr         # noqa: E402  launch guard
import invariant_parity as ip         # noqa: E402
import loop_topology                  # noqa: E402
import lt2                            # noqa: E402
import maple_ladir as ml              # noqa: E402
from gen6_recipe import (Gen6Config, LatentRollout, TextRollout,  # noqa: E402
                         drafter_step, rl_step)
from speedup_coverage_reward import Grade  # noqa: E402

SCHEMA = "gen6-rl-dryrun/1"
REFUSE = 44
N_LAT, M_TXT, K_POS, L_TOK, T_SEQ, V_VOC = 4, 4, 6, 8, 10, 32


# ---------------------------------------------------------------- prompts

def load_prompts(path: Path, limit: int | None) -> tuple[list[dict], dict]:
    """Stream the staged rl_prompts.jsonl; schema-gate each record.
    --limit samples evenly per family (records sort by task_id, so a head
    slice would exercise only the alphabetically-first family)."""
    required = {"task_id", "family", "split", "verifier", "prompt", "rollouts"}
    by_family: dict[str, list[dict]] = {}
    dropped = {"malformed": 0, "heldout": 0, "no_verifier": 0}
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except ValueError:
            dropped["malformed"] += 1
            continue
        if not required <= set(r):
            dropped["malformed"] += 1
            continue
        if r["split"] == "heldout":
            dropped["heldout"] += 1
            continue
        if r["verifier"].get("kind") != "harbor":
            dropped["no_verifier"] += 1
            continue
        by_family.setdefault(r["family"], []).append(r)
    if not limit:
        return [t for fam in sorted(by_family)
                for t in by_family[fam]], dropped
    # Even per-family quota; within each quota zero-variance prompts take
    # precedence (global cap 8) so the ArtRL leg always sees flat groups
    # without starving any family.
    per = max(1, limit // max(1, len(by_family)))
    tasks, zv_budget = [], 8
    for fam in sorted(by_family):
        slots = min(per, limit - len(tasks))
        if slots <= 0:
            break
        recs = by_family[fam]
        fam_zv = [t for t in recs if t["rollouts"].get("zero_variance")]
        fam_reg = [t for t in recs
                   if not t["rollouts"].get("zero_variance")]
        zv_take = min(len(fam_zv), zv_budget, slots)
        tasks += fam_zv[:zv_take] + fam_reg[:slots - zv_take]
        zv_budget -= zv_take
    return tasks[:limit], dropped


# ------------------------------------------------------------ stub grader

def stub_verify(task: dict, response: str) -> float:
    """Deterministic stand-in for the test_execution graders -- a hash of
    task+response spread over [0, 1]. Shape check only: the real run wires
    the FineEnvs test-execution harness through the same ``verify`` slot."""
    h = hashlib.sha256(
        (task["task_id"] + "|" + response).encode()).digest()
    return int.from_bytes(h[:4], "big") / 0xFFFFFFFF


def make_latent_group(task: dict, gen: torch.Generator,
                      *, bitwise: bool = True,
                      student: torch.nn.Module | None = None
                      ) -> list[LatentRollout]:
    """Synthetic N x M group: invariant audit sees rollout logits ==
    train_logits exactly (bitwise), logp pairs non-degenerate. When
    ``student`` (the LT2 hybrid) is given, rollout logits are its real
    forward pass over the sampled labels instead of noise -- the looped
    core executes inside the live rl_step + invariant-audit path."""
    latents = []
    for _ in range(N_LAT):
        texts = []
        for _ in range(M_TXT):
            labels = torch.randint(0, V_VOC, (T_SEQ,), generator=gen)
            if student is not None:
                with torch.no_grad():
                    logits = student(labels.unsqueeze(0)).squeeze(0)
            else:
                logits = torch.randn(T_SEQ, V_VOC, generator=gen)
            texts.append(TextRollout(
                response="ans",
                logp_new=torch.randn(L_TOK, generator=gen),
                logp_old=torch.randn(L_TOK, generator=gen),
                logits=logits,
                labels=labels,
                train_logits=logits.clone() if bitwise else
                logits + 1e-6))
        latents.append(LatentRollout(
            logp_new=torch.randn(K_POS, generator=gen),
            logp_old=torch.randn(K_POS, generator=gen),
            texts=texts))
    return latents


# ---------------------------------------------------------- parity engine

def toy_engine(vocab: int = V_VOC) -> ip.StepEngine:
    """Deterministic CPU StepEngine: position i's logits are a pure
    function of the consumed prefix ids[:i+1], so a prefill pass and a
    prefill+decode walk produce bit-identical rows -- any drift is a real
    parity defect, exactly the contract the B200 kernels must meet."""
    def score(ids: list[int]):
        rows = []
        for i in range(len(ids)):
            torch.manual_seed(hash(tuple(ids[:i + 1])) % (2**31))
            rows.append(torch.randn(vocab))
        return torch.stack(rows), list(ids)
    def dec(tok: int, state):
        torch.manual_seed(hash(tuple(state) + (tok,)) % (2**31))
        return torch.randn(vocab), state + [tok]
    return ip.StepEngine(lambda ids: score(ids), dec,
                         prefill_batch=lambda seqs:
                         [score(s)[0] for s in seqs])


# -------------------------------------------------------------------- main

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--prompts", type=Path, required=True,
                    help="staged rl_prompts.jsonl from gen6_dataset.py")
    ap.add_argument("--limit", type=int,
                    help="cap on prompts stepped through rl_step")
    ap.add_argument("--corpus-report", type=Path,
                    help="gen6_dataset report.json -- its guard verdict "
                         "becomes the Stage-1 corpus receipt")
    ap.add_argument("--ttsp-gate", type=Path,
                    help="ttsp-gate/1 receipt from lab-w7Z's Stage-0 run")
    ap.add_argument("--grader", choices=["stub", "harbor"], default="stub",
                    help="harbor: real test-execution grades via "
                         "harbor_exec (needs --harbor-root)")
    ap.add_argument("--harbor-root", type=Path,
                    help="task-bundle snapshot root for --grader harbor")
    ap.add_argument("--harbor-timeout", type=int,
                    help="per-task verifier seconds for --grader harbor")
    ap.add_argument("--harbor-docker", action="store_true",
                    help="grade inside docker instead of the userns sandbox")
    # ICLR-2027 module legs wired into the live Stage-2 path. nfcot knobs
    # land on Gen6Config and execute inside rl_step; --lt2 swaps rollout
    # logits for real LoopedTransformerHybrid forward passes; --maple runs
    # the reveal-order + Uni-LaDiR ELBO per group; --crossdlm runs
    # gen6_recipe.drafter_step on on-policy denoising states (LT2 is the
    # student_fn when enabled).
    ap.add_argument("--ladi-alpha", type=float,
                    help="nfcot.ladi_joint_loss text-leg weight")
    ap.add_argument("--ladi-eps-z", type=float,
                    help="nfcot latent-leg PPO clip")
    ap.add_argument("--ladi-eps-x-low", type=float,
                    help="nfcot text-leg clip floor")
    ap.add_argument("--ladi-eps-x-high", type=float,
                    help="nfcot text-leg clip ceiling")
    ap.add_argument("--gamma-max", type=float,
                    help="repulsive-KDE rollout guidance cap")
    ap.add_argument("--lt2", action="store_true",
                    help="LT2 looped transformer produces rollout logits")
    ap.add_argument("--lt2-loops", type=int,
                    help="loop count; needs --unlock-loop-topology unless it "
                    "equals the locked value (loop_topology.py)")
    ap.add_argument("--unlock-loop-topology", action="store_true",
                    help="leave the locked (k,k,k) x 2 ablation topology; "
                    "the receipt records it")
    ap.add_argument("--lt2-d-model", type=int, default=32)
    ap.add_argument("--maple", action="store_true",
                    help="MAPLE+Uni-LaDiR reveal-order/ELBO leg per group")
    crossdlm.add_crossdlm_args(ap)
    ap.add_argument("--report", type=Path,
                    help="write the JSON report to this path as well")
    a = ap.parse_args(argv)
    if a.unlock_loop_topology:
        topology = {"n_loops": a.lt2_loops or 4, "prelude_layers": 0,
                    "core_layers": 1, "coda_layers": 0}
    else:
        topology = loop_topology.layers()
        if a.lt2_loops not in (None, topology["n_loops"]):
            ap.error(f"--lt2-loops is locked to {topology['n_loops']} for ablations; "
                     "pass --unlock-loop-topology to change it")

    fails = []
    tasks, dropped = load_prompts(a.prompts, a.limit)
    fams = Counter(t["family"] for t in tasks)
    def vshape(v):
        return json.dumps({k: v[k] for k in ("kind", "reward_mode",
                                             "reward_kinds") if k in v},
                          sort_keys=True)
    vkinds = Counter(vshape(t["verifier"]) for t in tasks)
    zv = sum(1 for t in tasks if t["rollouts"].get("zero_variance"))
    print(f"[dryrun] {len(tasks)} staged prompts loaded "
          f"({dict(fams)}), dropped {dropped}")
    print(f"[dryrun] verifier shapes: {[dict(json.loads(k)) for k in vkinds]}")
    if not tasks:
        print("[dryrun] FAIL: no usable prompts", file=sys.stderr)
        return 1

    # Stage-1 gate receipts: the real corpus verdict when supplied, else a
    # synthetic PASS so the wiring is exercised standalone.
    cfg = Gen6Config()
    for k in ("ladi_alpha", "ladi_eps_z", "ladi_eps_x_low",
              "ladi_eps_x_high", "gamma_max"):
        v = getattr(a, k, None)
        if v is not None:
            setattr(cfg, k, v)
    cfg.crossdlm_cfg = crossdlm.config_from_args(a)
    if a.corpus_report:
        rep = json.loads(a.corpus_report.read_text())
        cfg.corpus_receipt = rep.get("guard") or {
            "ok": rep.get("ok"), "source": str(a.corpus_report)}
        if not cfg.corpus_receipt.get("ok"):
            print("[dryrun] FAIL: corpus report is not a PASS receipt",
                  file=sys.stderr)
            return 1
        print(f"[dryrun] corpus receipt: ok, replay_frac "
              f"{cfg.corpus_receipt.get('replay_frac')}")
    else:
        cfg.corpus_receipt = {"ok": True, "synthetic": True}
    cfg.canary_receipt = {"ok": True, "kind": "tsuki-50-canary",
                          "synthetic": not a.ttsp_gate}
    if a.ttsp_gate:
        cfg.ttsp_gate = json.loads(a.ttsp_gate.read_text())
        cfg.require_ttsp_gate = True

    # Grader: deterministic stub by default; --grader harbor wires the real
    # test-execution plug-in. Ungradable tasks (missing bundle / no sandbox)
    # are counted AND fail the smoke -- a real-grader run must prove every
    # grade was real.
    he, grades, verify_fn = None, [], stub_verify
    if a.grader == "harbor":
        if not a.harbor_root:
            ap.error("--grader harbor requires --harbor-root")
        import harbor_exec as he
        verify_fn = he.make_verify(a.harbor_root, timeout=a.harbor_timeout,
                                   docker=a.harbor_docker, record=grades)
        print(f"[dryrun] grader: harbor_exec test-execution "
              f"(root={a.harbor_root}, docker={a.harbor_docker})")

    gen = torch.Generator().manual_seed(Gen6Config().seed)

    # LT2 student: one shared looped hybrid. --lt2 routes its forward pass
    # into every rollout group (rl_step + the bitwise audit see its real
    # logits); --crossdlm uses it as the on-policy denoising student.
    lt2_student = None
    if a.lt2 or a.crossdlm:
        torch.manual_seed(Gen6Config().seed + 1)
        lt2_student = lt2.LoopedTransformerHybrid(
            vocab_size=V_VOC, d_model=a.lt2_d_model, n_heads=4,
            max_len=T_SEQ, **topology).eval()
        print(f"[dryrun] LT2 student: d={a.lt2_d_model} "
              f"topology={loop_topology.signature(**topology)} "
              f"({'rollout logits' if a.lt2 else 'drafter only'})")

    # CrossDLM teacher: frozen toy causal teacher (same shape the
    # crossdlm demo uses); the leg is a config+execution smoke of
    # gen6_recipe.drafter_step, not a quality grade.
    cdlm_teacher = (crossdlm._ToyTeacher(V_VOC, a.lt2_d_model, seed=2).eval()
                    if a.crossdlm else None)

    # MAPLE leg model: Uni-LaDiR denoiser over K_POS-length latent chains
    # (dim 16 keeps the 4-head attention shape the module defaults to).
    maple_dim = 16
    maple_model = None
    if a.maple:
        torch.manual_seed(Gen6Config().seed + 2)
        maple_model = ml.MapleLaDiR({"latent": maple_dim}, dim=maple_dim,
                                    ctx_dim=K_POS).eval()

    def _student_logits(state: crossdlm.BlockState) -> torch.Tensor:
        """LT2's logits over the state: prefix + block tokens -> last L
        rows. Runs inside collect_denoising_states, so the LT2 core
        drives the on-policy reveal path the drafter distils."""
        ids = torch.cat([state.prefix_ids, state.visible_tokens])
        with torch.no_grad():
            out = lt2_student(ids.unsqueeze(0)).squeeze(0)
        return out[state.prefix_ids.numel():]

    stepped, refused, ungradable = 0, 0, 0
    per_family = Counter()
    mod = {"lt2_rollouts": 0, "maple": [], "crossdlm": []}
    for task in tasks:
        try:
            group = make_latent_group(
                task, gen, student=lt2_student if a.lt2 else None)
            rec = rl_step(task, group, cfg, verify=verify_fn)
        except Exception as e:
            if he is not None and isinstance(e, he.UngradableTask):
                ungradable += 1
                fails.append(f"{task['task_id']}: ungradable: {e}")
                continue
            raise
        if not rec["ok"]:
            refused += 1
            fails.append(f"rl_step refused {task['task_id']}: "
                         f"{rec.get('error')}")
            continue
        if not rec["invariant_kernel"]["bitwise"]:
            fails.append(f"{task['task_id']}: invariant audit not bitwise")
        if a.lt2:
            mod["lt2_rollouts"] += N_LAT * M_TXT
        if maple_model is not None:
            try:
                scores = torch.rand(N_LAT, K_POS, K_POS, generator=gen)
                dag = ml.extract_dag(scores)
                order = ml.sample_reveal_order(dag, generator=gen)
                x0 = torch.stack([rollout.logp_new for rollout in group]
                                 ).unsqueeze(-1).expand(-1, -1, maple_dim)
                ctx = torch.ones(N_LAT, K_POS)
                loss = ml.maple_ladir_elbo(
                    maple_model, dag, order, x0, ctx)
                viol = int(ml.dag_violations(dag, order).sum())
                if not torch.isfinite(loss).all():
                    fails.append(f"{task['task_id']}: maple elbo "
                                 f"non-finite")
                mod["maple"].append(
                    {"task": task["task_id"], "elbo": loss.tolist(),
                     "violations": viol})
            except Exception as e:
                fails.append(f"{task['task_id']}: maple leg: {e}")
        if cdlm_teacher is not None:
            try:
                prefix = torch.randint(0, V_VOC, (3,), generator=gen)
                states = crossdlm.collect_denoising_states(
                    _student_logits, prefix, cfg.crossdlm_cfg.block_size,
                    cfg.crossdlm_cfg.reveal_threshold)
                s_logits = [_student_logits(s) for s in states]
                d = drafter_step(states, s_logits, cdlm_teacher, cfg, gen)
                if not d["ok"] or not (
                        d["losses"]["total"] ==
                        d["losses"]["total"]):
                    fails.append(f"{task['task_id']}: crossdlm "
                                 f"drafter not ok")
                mod["crossdlm"].append(
                    {"task": task["task_id"],
                     "states": d["n_states"],
                     "loss": d["losses"]["total"],
                     "ess": d["stats"].get("mean_ess")})
            except Exception as e:
                fails.append(f"{task['task_id']}: crossdlm leg: {e}")
        stepped += 1
        per_family[task["family"]] += 1
    print(f"[dryrun] rl_step: {stepped} steps ok / {refused} refused "
          f"/ {ungradable} ungradable across {dict(per_family)}")
    if a.lt2:
        print(f"[dryrun] LT2: {mod['lt2_rollouts']} student forward "
              f"rollouts inside rl_step")
    if mod["maple"]:
        el = [m["elbo"][0] for m in mod["maple"]]
        print(f"[dryrun] MAPLE+Uni-LaDiR: {len(el)} groups, mean elbo "
              f"{sum(el)/len(el):.4f}, violations "
              f"{sum(m['violations'] for m in mod['maple'])}")
    if mod["crossdlm"]:
        ls = [m["loss"] for m in mod["crossdlm"]]
        print(f"[dryrun] CrossDLM: {len(ls)} drafter steps, "
              f"{sum(m['states'] for m in mod['crossdlm'])} states, "
              f"mean loss {sum(ls)/len(ls):.4f}")
    if he is not None and grades:
        graded = [g["reward"] for g in grades]
        print(f"[dryrun] harbor grades: n={len(grades)} "
              f"mean_reward={sum(graded)/len(graded):.3f} "
              f"passed={sum(1 for r in graded if r >= 1.0)}")

    # Held-out refusal on a real record shape.
    held = dict(tasks[0], split="heldout",
                task_id=tasks[0]["task_id"] + "/heldout")
    try:
        rl_step(held, make_latent_group(held, gen), cfg, verify=stub_verify)
        fails.append("held-out task was NOT refused")
    except ValueError:
        print("[dryrun] held-out task refused by rl_step")

    # Invariant-kernel parity: toy deterministic engine, real compare.
    eng = toy_engine()
    prompt_ids, gen_ids = [1, 2, 3, 4], [5, 6, 7, 8, 9]
    pd = ip.verify_prefill_decode(eng, prompt_ids, gen_ids)
    bi = ip.verify_batch_invariance(
        eng, [(prompt_ids, gen_ids), ([7, 8], [9, 10, 11])])
    audit = ip.audit_rollouts(eng, [(prompt_ids, gen_ids)])
    for name, rec in (("prefill_vs_decode", pd), ("batch_invariance", bi),
                      ("audit_rollouts", audit)):
        if not rec.get("bitwise"):
            fails.append(f"parity {name} not bitwise: {rec}")
    print(f"[dryrun] invariant parity: prefill==decode bitwise={pd['bitwise']}"
          f" batch={bi['bitwise']} audit={audit['bitwise']}")

    # ArtRL leg: prompts the corpus flags zero-variance are the flat groups
    # Stage-2 routes to rewriting. Feed them through the real router with a
    # stub verifier; every routed task must get an audit, held-out excluded.
    zv_tasks = [t for t in tasks if t["rollouts"].get("zero_variance")]
    if zv_tasks:
        # Model each flagged prompt as an all-pass group with a speedup
        # spread (the common zv case: easy prompt, every rollout correct).
        # A single-trace or all-fail group legitimately returns no revision
        # on the first epoch -- ArtRL cannot audit a task with no valid
        # solution on record.
        speeds = [3.0, 2.5, 2.0, 1.5]
        src_of = {s: f"candidate-{s}" for s in speeds}

        def zv_verify(view, source):
            by_src = {v: s for s, v in src_of.items()}
            if source in by_src:
                return Grade(True, speedup=by_src[source])
            return Grade(False, "empty/unknown source")

        opt = [artrl.OptTask(task_id=t["task_id"], family=t["family"])
               for t in zv_tasks[:8]]
        rbt = {t.task_id: [artrl.Rollout(src_of[s],
                                         Grade(True, speedup=s))
                           for s in speeds] for t in opt}
        rew = torch.ones(len(opt), len(speeds))  # flat -> routed
        mem = artrl.TaskMemory()
        adv, flat, outcomes = artrl.route_zero_variance_groups(
            opt, rbt, rew, mem, zv_verify)
        routed = int(flat.sum().item())
        audits = sum(1 for _, _, au in outcomes if au is not None)
        ok_audits = sum(1 for _, _, au in outcomes
                        if au is not None and au.ok)
        print(f"[dryrun] ArtRL: {routed}/{len(opt)} zero-variance groups "
              f"routed, {audits} audits ({ok_audits} ok)")
        if routed != len(opt) or ok_audits != routed:
            fails.append("zero-variance groups not fully routed+audited")
    else:
        print("[dryrun] ArtRL: no zero-variance prompts in slice")

    # Launch guard (same contract as Gen-5).
    try:
        g5dr.gpu_launch_command(["llama-server", "-ngl", "0", "-m", "m.gguf"])
        fails.append("-ngl 0 launch not refused")
    except SystemExit as e:
        assert e.code == REFUSE
        print("[dryrun] launch guard: -ngl 0 refused with exit 44")

    report = {"schema": SCHEMA, "prompts": str(a.prompts),
              "loaded": len(tasks), "dropped": dropped,
              "families": dict(fams), "zero_variance_prompts": zv,
              "verifier_kinds": [json.loads(k) for k in vkinds],
              "rl_steps_ok": stepped, "rl_steps_refused": refused,
              "grader": a.grader,
              "harbor_graded": len(grades), "ungradable": ungradable,
              "modules": {
                  "nfcot": {"ladi_alpha": cfg.ladi_alpha,
                            "ladi_eps_z": cfg.ladi_eps_z,
                            "gamma_max": cfg.gamma_max},
                  "lt2": {"enabled": a.lt2,
                          "rollouts": mod["lt2_rollouts"],
                          "n_loops": topology["n_loops"],
                          "topology": loop_topology.signature(**topology),
                          "topology_locked": not a.unlock_loop_topology},
                  "maple": {"enabled": a.maple,
                            "groups": len(mod["maple"])},
                  "crossdlm": {"enabled": a.crossdlm,
                               "drafter_steps": len(mod["crossdlm"])}},
              "fails": fails, "ok": not fails}
    print("[dryrun] " + ("PASS: Gen-6 Stage-2 RL smoke clean"
                         if not fails else
                         f"FAIL: {len(fails)} check(s)"))
    if fails:
        for f in fails[:10]:
            print(f"  - {f}", file=sys.stderr)
    out = json.dumps(report, indent=2, sort_keys=True)
    print(out)
    if a.report:
        a.report.write_text(out + "\n")
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())
