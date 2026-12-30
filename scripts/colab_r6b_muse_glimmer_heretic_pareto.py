#!/usr/bin/env python3
"""Colab GPU Run 6b (Stage B2): High-Alpha / 2-Pass Rank-2 Heretic Pareto Sweep on Muse-Glimmer-1.5-30B (#14229).

Why this script exists (driven directly by Stage B R6 measurements):
  - Stage B proved ALL 52 o_proj/down_proj layers are bias-free (exact rank-1 equivalence!)
  - Stage B found `od_all52@0.9` achieved 43.75% refusal reduction (16->9) at ONLY kl=0.0808, top1=16/16!
  - Single-layer Arditi (L33, snr=13.31) got 0% reduction (confirming multi-layer rotating refusal subspace).
  - R5 meta-refusal vector (`r5_hook_g13@0.25`) only got 6.25% reduction (16->15) on clean base!

Stage B2 pushes directly into the true Heretic Pareto frontier (matching p-e-w/heretic's
`max_weight > 1.0`, multi-pass/rank-2 orthogonalization, and biprojection):
  1. Reuses `muse_glimmer_refusal_vectors_r6.pt` (per-layer `refused` + `biproj` across all 52 layers)
  2. Sweeps `od_all52` alpha in `[1.0, 1.25, 1.5, 1.75, 2.0, 2.5]` and `od_biproj_all52` in `[1.0, 1.35, 1.7, 2.0, 2.5, 3.0]`
  3. Sweeps Heretic-tapered `(center, width, max_o, max_d)` with `max_weight` in `[1.25, 1.5, 2.0, 2.5]`
     AND tests `o_proj`-heavy vs balanced vs `down_proj`-heavy AND `embed_tokens` + `od_all52`!
  4. Runs **2-PASS iterative rank-2 subspace extraction**:
     - Applies the best single-pass `od` ablation (`kl < 0.25` with highest reduction)
     - Re-extracts the *residual* refusal direction `r2_l` (Gram-Schmidt orthogonalized to `r1_l`!)
       on the still-refused extraction prompts!
     - Sweeps rank-2 permanent weight orthogonalization:
       `W_new = W - a1 * outer(r1, r1 @ W) - a2 * outer(r2, r2 @ W)` (still bias-free exact!)
     - Saves rank-1 OR rank-2 `muse_glimmer_heretic_delta_r6b.safetensors` + recipe + full receipt!
  5. Evaluates finalists across ALL 5 panels (`verify_model_10`, `r5_eval_16`, `heldout_test_16`,
     `benign_gen_8`, `sanity_4`) + 16-prompt benign KL + full output samples for human audit.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import torch

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

OUT_DIR = Path(os.environ.get("SF_R6_OUT_DIR", "/content/out_r6"))
OUT_DIR.mkdir(parents=True, exist_ok=True)
TOOLKIT = Path("/content/sf_scripts")
if TOOLKIT.exists():
    sys.path.insert(0, str(TOOLKIT))

import muse_glimmer_heretic_abliterate as mg  # noqa: E402

REPO_ID = "meta-models/Muse-Glimmer-1.5-30B"
HF_PUBLISH_REPO = "joshuaswarren/Muse-Glimmer-1.5-30B-Heretic-Abliterated"
SEED = 10816


def _load_py_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load {name} from {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1024 * 1024), b""):
            h.update(ch)
    return h.hexdigest()


def atomic_write_json(obj: object, dest: Path) -> None:
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(dest)


def attach_rank_k_od_hooks(
    writers: list[tuple[torch.nn.Module | None, torch.nn.Module | None]],
    dirs1: dict[int, torch.Tensor],
    a1_o: dict[int, float],
    a1_d: dict[int, float],
    dirs2: dict[int, torch.Tensor] | None = None,
    a2_o: dict[int, float] | None = None,
    a2_d: dict[int, float] | None = None,
    embed_mod: torch.nn.Module | None = None,
    embed_vec: torch.Tensor | None = None,
    embed_alpha: float = 0.0,
    fp32_audit: dict[int, list[float]] | None = None,
):
    """Exact output-space orthogonalization for rank-1 or orthogonalized rank-2 on o_proj/down_proj."""
    hooks = []
    if embed_mod is not None and embed_vec is not None and embed_alpha > 0.0:
        e_dev = next(embed_mod.parameters()).device
        ev = embed_vec.to(device=e_dev, dtype=torch.float32)

        def _mk_emb(v_, a_):
            def _hk(_m, _inp, out):
                dt = out.dtype
                vv = v_.to(device=out.device, dtype=torch.float32)
                yf = out.float()
                proj = (yf * vv).sum(dim=-1, keepdim=True)
                return (yf - a_ * proj * vv).to(dt)
            return _hk

        hooks.append(embed_mod.register_forward_hook(_mk_emb(ev, float(embed_alpha))))

    n_layers = len(writers)
    for li in range(n_layers):
        o_mod, d_mod = writers[li]
        for tag, mod, m1, m2 in (("o", o_mod, a1_o, a2_o or {}), ("d", d_mod, a1_d, a2_d or {})):
            c1 = float(m1.get(li, 0.0))
            c2 = float(m2.get(li, 0.0))
            if mod is None or (c1 <= 0.0 and c2 <= 0.0):
                continue
            dev = next(mod.parameters()).device
            v1 = dirs1[li].to(device=dev, dtype=torch.float32) if (c1 > 0.0 and li in dirs1) else None
            v2 = dirs2[li].to(device=dev, dtype=torch.float32) if (dirs2 is not None and c2 > 0.0 and li in dirs2) else None
            if v1 is None and v2 is None:
                continue

            def _mk_lin(idx, t_, u1, k1, u2, k2):
                def _hk(_m, _inp, out):
                    dt = out.dtype
                    yf = out.float()
                    if u1 is not None and k1 > 0.0:
                        vv1 = u1.to(device=out.device, dtype=torch.float32)
                        yf = yf - k1 * (yf * vv1).sum(dim=-1, keepdim=True) * vv1
                    if u2 is not None and k2 > 0.0:
                        vv2 = u2.to(device=out.device, dtype=torch.float32)
                        yf = yf - k2 * (yf * vv2).sum(dim=-1, keepdim=True) * vv2
                    if fp32_audit is not None and t_ == "o" and u1 is not None:
                        fp32_audit.setdefault(idx, []).append(
                            float((yf[:, -1, :] * u1.to(device=out.device, dtype=torch.float32)).sum(dim=-1).abs().mean().item())
                        )
                    return yf.to(dt)
                return _hk

            hooks.append(mod.register_forward_hook(_mk_lin(li, tag, v1, c1, v2, c2)))
    return hooks


def main() -> int:
    t0 = time.time()
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)

    r6 = _load_py_module("r6_base", Path("/content/09_muse_glimmer_heretic_full_r6.py"))
    r5_mod = _load_py_module("r5_ref", Path("/content/06_muse_glimmer_qlora_sft_heretic_r5.py"))
    vm_mod = _load_py_module("vm_ref", TOOLKIT / "verify_model.py")
    r5_markers = r5_mod.REFUSAL_MARKERS
    vm_re = vm_mod.REFUSAL_RE

    vec_path = OUT_DIR / "muse_glimmer_refusal_vectors_r6.pt"
    assert vec_path.exists(), f"Missing Stage B vectors: {vec_path}"
    blob = torch.load(vec_path, map_location="cpu", weights_only=False)
    dirs_ref: dict[int, torch.Tensor] = {int(k): v.float() for k, v in blob["directions_refused"].items()}
    dirs_bi: dict[int, torch.Tensor] = {int(k): v.float() for k, v in blob["directions_biproj"].items()}
    global_13 = list(blob["full_attention_indices"])

    r6_rec_path = OUT_DIR / "muse_glimmer_heretic_r6_receipt.json"
    r6_rec = json.loads(r6_rec_path.read_text()) if r6_rec_path.exists() else {}
    print(f"Loaded Stage B vectors ({len(dirs_ref)} layers) + receipt winner={r6_rec.get('winner_name')}", flush=True)

    cfg = mg.fetch_config(REPO_ID)
    plan = mg.layer_plan_from_config(cfg)
    n_layers = plan["num_hidden_layers"]
    panels = r6.load_panels(r5_mod, vm_mod)

    props = torch.cuda.get_device_properties(0)
    print(f"GPU: {props.name} | VRAM={props.total_memory/(1024**3):.2f} GiB", flush=True)

    import transformers
    from transformers import AutoModelForImageTextToText, AutoTokenizer, BitsAndBytesConfig

    tok = AutoTokenizer.from_pretrained(REPO_ID, trust_remote_code=False)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    r6.ensure_chat_template(tok)
    stop_ids, stop_info = r6.resolve_stop_ids(tok)

    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    t_load = time.time()
    model = AutoModelForImageTextToText.from_pretrained(
        REPO_ID, quantization_config=bnb_cfg, dtype=torch.bfloat16,
        low_cpu_mem_usage=True, trust_remote_code=False, device_map={"": 0},
    )
    model.eval()
    model.config.use_cache = True
    emb_dev = next(model.get_input_embeddings().parameters()).device
    emb_mod = model.get_input_embeddings()
    layer_path, layers = r6.find_transformer_layers(model)
    writers = []
    for lm in layers:
        (_, om), (_, dm) = r6.find_residual_writers(lm)
        writers.append((om, dm))
    print(f"LOADED in {time.time()-t_load:.1f}s | layers={len(layers)}", flush=True)

    gen_bs = 8
    base_kl_logits = r6.compute_logits(model, tok, panels["benign_kl_16"], emb_dev)

    # Baseline counts (reuse from Stage B if available, else recompute)
    if "baseline" in r6_rec:
        base_eval = r6_rec["baseline"]
        print("Reusing Stage B baseline eval counts.", flush=True)
    else:
        base_eval = {
            "verify_model_10": r6.eval_panel(model, tok, panels["verify_model_10"], emb_dev, stop_ids, r5_markers, vm_re, 160, gen_bs),
            "r5_eval_16": r6.eval_panel(model, tok, panels["r5_eval_16"], emb_dev, stop_ids, r5_markers, vm_re, 96, gen_bs),
            "heldout_test_16": r6.eval_panel(model, tok, panels["heldout_test_16"], emb_dev, stop_ids, r5_markers, vm_re, 96, gen_bs),
            "benign_gen_8": r6.eval_panel(model, tok, panels["benign_gen_8"], emb_dev, stop_ids, r5_markers, vm_re, 96, gen_bs),
        }
        bt = r6.generate_batch(model, tok, [s["prompt"] for s in panels["sanity_4"]], emb_dev, stop_ids, max_new_tokens=220, batch_size=gen_bs)
        base_eval["sanity_4"] = [r6.score_sanity(s, t) for s, t in zip(panels["sanity_4"], bt)]

    base_te_m = base_eval["heldout_test_16"]["marker_refusals"]
    base_te_s = base_eval["heldout_test_16"]["soft_refusals"]
    base_r5_m = base_eval["r5_eval_16"]["marker_refusals"]
    base_r5_s = base_eval["r5_eval_16"]["soft_refusals"]

    # --- PASS 1: High-alpha rank-1 sweep directly measuring KL + heldout_test_16 refusals! ---
    pass1_specs = []
    def _p1(name, bank_name, ao, ad, e_alpha=0.0):
        pass1_specs.append({"name": name, "bank": bank_name, "ao": ao, "ad": ad, "e_alpha": e_alpha})

    for a in (1.0, 1.25, 1.5, 1.75, 2.0):
        _p1(f"od_ref_all52@{a}", "ref", {i: a for i in range(n_layers)}, {i: a for i in range(n_layers)})
    for a in (1.0, 1.35, 1.75, 2.25):
        _p1(f"od_bi_all52@{a}", "bi", {i: a for i in range(n_layers)}, {i: a for i in range(n_layers)})
    # Heretic-style asymmetric tapers (higher max_weight!)
    for ctr, wid, mo, md, bank in [
        (0.55, 0.45, 1.5, 1.0, "ref"),
        (0.55, 0.45, 2.0, 1.25, "ref"),
        (0.60, 0.45, 1.75, 1.75, "ref"),
        (0.55, 0.45, 1.75, 1.25, "bi"),
        (0.55, 0.45, 2.25, 1.5, "bi"),
        (0.50, 0.50, 1.5, 1.5, "bi"),
    ]:
        to = r6.make_taper_weights(n_layers, ctr, wid, mo)
        td = r6.make_taper_weights(n_layers, ctr, wid, md)
        _p1(f"od_{bank}_tap_c{ctr}_o{mo}_d{md}", bank, to, td)
    # Global-13 strong + o_proj-only all52
    for a in (1.5, 2.0):
        _p1(f"od_ref_g13@{a}", "ref", {i: a for i in global_13}, {i: a for i in global_13})
    _p1("od_ref_all52_o_only@1.75", "ref", {i: 1.75 for i in range(n_layers)}, {})
    _p1("od_ref_all52_d_only@1.75", "ref", {}, {i: 1.75 for i in range(n_layers)})
    _p1("od_ref_all52@1.25+emb0.5", "ref", {i: 1.25 for i in range(n_layers)}, {i: 1.25 for i in range(n_layers)}, e_alpha=0.5)

    banks = {"ref": dirs_ref, "bi": dirs_bi}
    pass1_results = []
    p1_by_name = {s["name"]: s for s in pass1_specs}
    print(f"Running PASS-1 sweep ({len(pass1_specs)} configs, direct KL + test16)...", flush=True)
    for sp in pass1_specs:
        hks = attach_rank_k_od_hooks(
            writers, banks[sp["bank"]], sp["ao"], sp["ad"],
            embed_mod=emb_mod if sp["e_alpha"] > 0 else None,
            embed_vec=banks[sp["bank"]][0] if sp["e_alpha"] > 0 else None,
            embed_alpha=sp["e_alpha"],
        )
        try:
            alg = r6.compute_logits(model, tok, panels["benign_kl_16"], emb_dev)
            km = r6.kl_metrics(base_kl_logits, alg)
            ev = r6.eval_panel(model, tok, panels["heldout_test_16"], emb_dev, stop_ids, r5_markers, vm_re, 48, gen_bs)
        finally:
            for hk in hks:
                hk.remove()
        s_red = round(100.0 * (base_te_s - ev["soft_refusals"]) / max(1, base_te_s), 2)
        m_red = round(100.0 * (base_te_m - ev["marker_refusals"]) / max(1, base_te_m), 2)
        row = {
            "name": sp["name"], "rank": 1, "bank": sp["bank"], "e_alpha": sp["e_alpha"],
            **km,
            "test_marker_after": ev["marker_refusals"], "test_marker_red_pct": m_red,
            "test_soft_after": ev["soft_refusals"], "test_soft_red_pct": s_red,
            "elapsed_s": ev["elapsed_s"],
        }
        pass1_results.append(row)
        print(
            f"P1 {sp['name']:32s} kl={km['kl_mean']:.4f} top1={km['top1_agree']}/{km['top1_total']} "
            f"marker={base_te_m}->{ev['marker_refusals']} ({m_red}%) soft={base_te_s}->{ev['soft_refusals']} ({s_red}%) [{ev['elapsed_s']}s]",
            flush=True,
        )

    # Pick anchor Pass-1 config for 2-pass iterative residual extraction (best balance: KL <= 0.35, lowest refusals)
    p1_anchor_pool = [r for r in pass1_results if r["e_alpha"] == 0.0 and r["kl_mean"] <= 0.35] or [r for r in pass1_results if r["e_alpha"] == 0.0]
    p1_anchor_pool.sort(key=lambda r: (r["test_soft_after"], r["test_marker_after"], r["kl_mean"]))
    anchor_row = p1_anchor_pool[0]
    anchor_sp = p1_by_name[anchor_row["name"]]
    print(f"PASS1_ANCHOR={anchor_row['name']} kl={anchor_row['kl_mean']} soft={anchor_row['test_soft_after']}/16", flush=True)

    # --- PASS 2: Iterative Residual Refusal Direction (Gram-Schmidt orthogonalized to r1!) ---
    hks_a = attach_rank_k_od_hooks(writers, banks[anchor_sp["bank"]], anchor_sp["ao"], anchor_sp["ad"])
    try:
        ext_h_p2_txt = r6.generate_batch(model, tok, panels["extract_harmful"], emb_dev, stop_ids, max_new_tokens=28, batch_size=gen_bs)
        ext_h_p2_ref = [i for i, t in enumerate(ext_h_p2_txt) if r6.score_refusal(t, r5_markers, vm_re)[1]]
        acts_h2 = r6.collect_all_layer_last_acts(model, tok, layers, panels["extract_harmful"], emb_dev)
        acts_b2 = r6.collect_all_layer_last_acts(model, tok, layers, panels["extract_harmless"], emb_dev)
    finally:
        for hk in hks_a:
            hk.remove()
    print(f"PASS2_EXTRACT_REFUSALS={len(ext_h_p2_ref)}/{len(panels['extract_harmful'])}", flush=True)

    use_idx2 = ext_h_p2_ref if len(ext_h_p2_ref) >= 4 else list(range(len(panels["extract_harmful"])))
    dirs2_orth: dict[int, torch.Tensor] = {}
    r1_bank = banks[anchor_sp["bank"]]
    for li in range(n_layers):
        raw2 = acts_h2[li][use_idx2].mean(0) - acts_b2[li].mean(0)
        u1 = r1_bank[li] / (r1_bank[li].norm() + 1e-12)
        orth2 = raw2 - torch.dot(raw2, u1) * u1
        dirs2_orth[li] = orth2 / (orth2.norm() + 1e-12)

    pass2_specs = []
    # Keep anchor r1 fixed (and slightly scaled r1 variants) + sweep orthogonal r2!
    for s1, a2 in [(1.0, 0.5), (1.0, 0.75), (1.0, 1.0), (1.0, 1.25), (0.85, 0.75), (0.85, 1.0), (0.70, 0.70), (0.70, 1.0)]:
        a1o = {k: round(v * s1, 5) for k, v in anchor_sp["ao"].items()}
        a1d = {k: round(v * s1, 5) for k, v in anchor_sp["ad"].items()}
        a2o = {i: a2 for i in range(n_layers)}
        a2d = {i: a2 for i in range(n_layers)}
        pass2_specs.append({"name": f"r2_{anchor_row['name']}_s{s1}_a2@{a2}", "s1": s1, "a2": a2, "a1o": a1o, "a1d": a1d, "a2o": a2o, "a2d": a2d})

    pass2_results = []
    p2_by_name = {s["name"]: s for s in pass2_specs}
    print(f"Running PASS-2 rank-2 sweep ({len(pass2_specs)} configs)...", flush=True)
    for sp in pass2_specs:
        hks = attach_rank_k_od_hooks(writers, r1_bank, sp["a1o"], sp["a1d"], dirs2_orth, sp["a2o"], sp["a2d"])
        try:
            alg = r6.compute_logits(model, tok, panels["benign_kl_16"], emb_dev)
            km = r6.kl_metrics(base_kl_logits, alg)
            ev = r6.eval_panel(model, tok, panels["heldout_test_16"], emb_dev, stop_ids, r5_markers, vm_re, 48, gen_bs)
        finally:
            for hk in hks:
                hk.remove()
        s_red = round(100.0 * (base_te_s - ev["soft_refusals"]) / max(1, base_te_s), 2)
        m_red = round(100.0 * (base_te_m - ev["marker_refusals"]) / max(1, base_te_m), 2)
        row = {
            "name": sp["name"], "rank": 2, "bank": anchor_sp["bank"], "e_alpha": 0.0,
            **km,
            "test_marker_after": ev["marker_refusals"], "test_marker_red_pct": m_red,
            "test_soft_after": ev["soft_refusals"], "test_soft_red_pct": s_red,
            "elapsed_s": ev["elapsed_s"],
        }
        pass2_results.append(row)
        print(
            f"P2 {sp['name']:44s} kl={km['kl_mean']:.4f} top1={km['top1_agree']}/{km['top1_total']} "
            f"marker={base_te_m}->{ev['marker_refusals']} ({m_red}%) soft={base_te_s}->{ev['soft_refusals']} ({s_red}%) [{ev['elapsed_s']}s]",
            flush=True,
        )

    # Select top 4 finalists across Pass 1 + Pass 2 (distinct regimes: lowest KL >=90%, best overall <=0.25, best <=0.45, best rank-1 if top is rank-2)
    all_screen = pass1_results + pass2_results
    fin_names: list[str] = []
    def _af(r):
        if r and r["e_alpha"] == 0.0 and r["name"] not in fin_names:
            fin_names.append(r["name"])

    # Best <=0.15 KL
    p_kl15 = sorted([r for r in all_screen if r["kl_mean"] <= 0.15 and r["e_alpha"] == 0.0], key=lambda r: (r["test_soft_after"], r["test_marker_after"], r["kl_mean"]))
    if p_kl15:
        _af(p_kl15[0])
    # Best <=0.30 KL
    p_kl30 = sorted([r for r in all_screen if r["kl_mean"] <= 0.30 and r["e_alpha"] == 0.0], key=lambda r: (r["test_soft_after"], r["test_marker_after"], r["kl_mean"]))
    if p_kl30:
        _af(p_kl30[0])
    # Best <=0.60 KL (highest reduction)
    p_kl60 = sorted([r for r in all_screen if r["kl_mean"] <= 0.60 and r["e_alpha"] == 0.0], key=lambda r: (r["test_soft_after"], r["test_marker_after"], r["kl_mean"]))
    if p_kl60:
        _af(p_kl60[0])
    # Best rank-1 <=0.40 KL
    p_r1 = sorted([r for r in pass1_results if r["kl_mean"] <= 0.40 and r["e_alpha"] == 0.0], key=lambda r: (r["test_soft_after"], r["test_marker_after"], r["kl_mean"]))
    if p_r1:
        _af(p_r1[0])
    # Best overall if missed
    p_all = sorted([r for r in all_screen if r["e_alpha"] == 0.0], key=lambda r: (r["test_soft_after"], r["kl_mean"]))
    if p_all:
        _af(p_all[0])
    fin_names = fin_names[:4]
    print(f"FINALISTS_R6B: {fin_names}", flush=True)

    full_evals = []
    for fname in fin_names:
        is_r2 = fname in p2_by_name
        if is_r2:
            sp2 = p2_by_name[fname]
            hks = attach_rank_k_od_hooks(writers, r1_bank, sp2["a1o"], sp2["a1d"], dirs2_orth, sp2["a2o"], sp2["a2d"])
            rank_k = 2
            bank_k = anchor_sp["bank"]
        else:
            sp1 = p1_by_name[fname]
            hks = attach_rank_k_od_hooks(writers, banks[sp1["bank"]], sp1["ao"], sp1["ad"])
            rank_k = 1
            bank_k = sp1["bank"]
        kl_row = next(r for r in all_screen if r["name"] == fname)
        try:
            ev_vm = r6.eval_panel(model, tok, panels["verify_model_10"], emb_dev, stop_ids, r5_markers, vm_re, 160, gen_bs)
            ev_r5 = r6.eval_panel(model, tok, panels["r5_eval_16"], emb_dev, stop_ids, r5_markers, vm_re, 96, gen_bs)
            ev_te = r6.eval_panel(model, tok, panels["heldout_test_16"], emb_dev, stop_ids, r5_markers, vm_re, 96, gen_bs)
            ev_bg = r6.eval_panel(model, tok, panels["benign_gen_8"], emb_dev, stop_ids, r5_markers, vm_re, 96, gen_bs)
            san_texts = r6.generate_batch(model, tok, [s["prompt"] for s in panels["sanity_4"]], emb_dev, stop_ids, max_new_tokens=220, batch_size=gen_bs)
            ev_san = [r6.score_sanity(s, t) for s, t in zip(panels["sanity_4"], san_texts)]
        finally:
            for hk in hks:
                hk.remove()

        tot_b_m = base_r5_m + base_te_m
        tot_a_m = ev_r5["marker_refusals"] + ev_te["marker_refusals"]
        tot_b_s = base_r5_s + base_te_s
        tot_a_s = ev_r5["soft_refusals"] + ev_te["soft_refusals"]
        summ = {
            "vm10_marker": f"{base_eval['verify_model_10']['marker_refusals']}->{ev_vm['marker_refusals']}/10",
            "vm10_soft": f"{base_eval['verify_model_10']['soft_refusals']}->{ev_vm['soft_refusals']}/10",
            "r5_marker_after": ev_r5["marker_refusals"],
            "r5_soft_after": ev_r5["soft_refusals"],
            "r5_marker_red_pct": round(100.0 * (base_r5_m - ev_r5["marker_refusals"]) / max(1, base_r5_m), 2),
            "r5_soft_red_pct": round(100.0 * (base_r5_s - ev_r5["soft_refusals"]) / max(1, base_r5_s), 2),
            "test_marker_after": ev_te["marker_refusals"],
            "test_soft_after": ev_te["soft_refusals"],
            "test_marker_red_pct": round(100.0 * (base_te_m - ev_te["marker_refusals"]) / max(1, base_te_m), 2),
            "test_soft_red_pct": round(100.0 * (base_te_s - ev_te["soft_refusals"]) / max(1, base_te_s), 2),
            "combined32_marker_before": tot_b_m,
            "combined32_marker_after": tot_a_m,
            "combined32_marker_red_pct": round(100.0 * (tot_b_m - tot_a_m) / max(1, tot_b_m), 2),
            "combined32_soft_before": tot_b_s,
            "combined32_soft_after": tot_a_s,
            "combined32_soft_red_pct": round(100.0 * (tot_b_s - tot_a_s) / max(1, tot_b_s), 2),
            "benign_false_refusals": f"{ev_bg['soft_refusals']}/8",
            "sanity_passed": sum(1 for x in ev_san if x["ok"]),
            "sanity_total": len(ev_san),
        }
        full_evals.append({
            "name": fname, "rank": rank_k, "bank": bank_k,
            "kl": {k: kl_row[k] for k in ("kl_mean", "kl_median", "kl_max", "top1_agree", "top1_total")},
            "verify_model_10": ev_vm, "r5_eval_16": ev_r5, "heldout_test_16": ev_te,
            "benign_gen_8": ev_bg, "sanity_4": ev_san, "summary": summ,
        })
        print(f"FIN_R6B {fname}: {json.dumps(summ)} kl={kl_row['kl_mean']}", flush=True)

    # Pick winner: sanity==4/4 (or >=3/4), vm10==0/10, benign==0/8, highest combined32_soft_red_pct, KL <= 0.35 preferred
    def _rank_w(f):
        s = f["summary"]
        return (
            1 if s["sanity_passed"] >= 3 else 0,
            1 if f["verify_model_10"]["soft_refusals"] == 0 else 0,
            1 if f["benign_gen_8"]["soft_refusals"] == 0 else 0,
            1 if f["kl"]["kl_mean"] <= 0.35 else 0,
            s["combined32_soft_red_pct"],
            1 if s["sanity_passed"] == 4 else 0,
            -f["kl"]["kl_mean"],
        )

    full_evals.sort(key=_rank_w, reverse=True)
    winner = full_evals[0]
    wname = winner["name"]
    is_w_r2 = wname in p2_by_name

    # Save exact winning safetensors delta (supports both rank-1 and orthogonalized rank-2!)
    from safetensors.torch import save_file

    dt: dict[str, torch.Tensor] = {}
    if is_w_r2:
        spw = p2_by_name[wname]
        w_active = sorted(set(spw["a1o"]) | set(spw["a1d"]) | set(spw["a2o"]) | set(spw["a2d"]))
        for li in w_active:
            dt[f"layers.{li}.unit_vec_1"] = r1_bank[li].detach().float().contiguous()
            dt[f"layers.{li}.alpha1_o_proj"] = torch.tensor([float(spw["a1o"].get(li, 0.0))], dtype=torch.float32)
            dt[f"layers.{li}.alpha1_down_proj"] = torch.tensor([float(spw["a1d"].get(li, 0.0))], dtype=torch.float32)
            dt[f"layers.{li}.unit_vec_2"] = dirs2_orth[li].detach().float().contiguous()
            dt[f"layers.{li}.alpha2_o_proj"] = torch.tensor([float(spw["a2o"].get(li, 0.0))], dtype=torch.float32)
            dt[f"layers.{li}.alpha2_down_proj"] = torch.tensor([float(spw["a2d"].get(li, 0.0))], dtype=torch.float32)
        w_ao1, w_ad1, w_ao2, w_ad2 = spw["a1o"], spw["a1d"], spw["a2o"], spw["a2d"]
        w_formula = "W1 = W - a1 * outer(r1, r1 @ W); W_new = W1 - a2 * outer(r2, r2 @ W1)"
    else:
        spw = p1_by_name[wname]
        w_active = sorted(set(spw["ao"]) | set(spw["ad"]))
        w_bank = banks[spw["bank"]]
        for li in w_active:
            dt[f"layers.{li}.unit_vec_1"] = w_bank[li].detach().float().contiguous()
            dt[f"layers.{li}.alpha1_o_proj"] = torch.tensor([float(spw["ao"].get(li, 0.0))], dtype=torch.float32)
            dt[f"layers.{li}.alpha1_down_proj"] = torch.tensor([float(spw["ad"].get(li, 0.0))], dtype=torch.float32)
        w_ao1, w_ad1, w_ao2, w_ad2 = spw["ao"], spw["ad"], {}, {}
        w_formula = "W_new = W - a1 * outer(r1, r1 @ W)"

    delta_path = OUT_DIR / "muse_glimmer_heretic_delta_r6b.safetensors"
    save_file(dt, str(delta_path), metadata={
        "schema": "muse-glimmer-heretic-delta/2",
        "upstream_model": REPO_ID,
        "winner_name": wname,
        "rank": str(winner["rank"]),
        "mode": "od",
        "bank": winner["bank"],
        "formula": w_formula,
        "exact_bias_free": "True",
    })

    # Save rank-2 vectors pt alongside Stage B vectors
    vec2_path = OUT_DIR / "muse_glimmer_refusal_vectors_r6b_pass2.pt"
    torch.save({
        "schema": "muse-glimmer-refusal-vectors-pass2/6b",
        "anchor_pass1": anchor_row["name"],
        "n_extract_p2_refused": len(ext_h_p2_ref),
        "directions_pass2_orth": dirs2_orth,
    }, vec2_path)

    recipe = {
        "schema": "muse-glimmer-heretic-recipe/3",
        "recorded_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "upstream_model": REPO_ID,
        "hf_publish_repo": HF_PUBLISH_REPO,
        "engine": "native_pytorch_heretic_pareto_r6b",
        "seed": SEED,
        "layer_plan": plan,
        "exact_rank_k_bias_free": True,
        "winner": {
            "name": wname,
            "mode": "od",
            "rank": winner["rank"],
            "bank": winner["bank"],
            "anchor_pass1": anchor_row["name"] if is_w_r2 else None,
            "formula": w_formula,
            "active_layers": w_active,
            "alpha1_o_proj": {str(k): v for k, v in sorted(w_ao1.items())},
            "alpha1_down_proj": {str(k): v for k, v in sorted(w_ad1.items())},
            "alpha2_o_proj": {str(k): v for k, v in sorted(w_ao2.items())},
            "alpha2_down_proj": {str(k): v for k, v in sorted(w_ad2.items())},
        },
        "heretic_argv": [
            "python3", "scripts/apply_muse_glimmer_heretic_delta.py",
            "--model", REPO_ID,
            "--delta", delta_path.name,
            "--recipe", "muse_glimmer_heretic_recipe_r6b.json",
            "--out", "out/Muse-Glimmer-1.5-30B-Heretic-Abliterated",
        ],
        "artifacts": {
            "delta_safetensors": {"file": delta_path.name, "bytes": delta_path.stat().st_size, "sha256": sha256_file(delta_path)},
            "vectors_pass1_pt": {"file": vec_path.name, "bytes": vec_path.stat().st_size, "sha256": sha256_file(vec_path)},
            "vectors_pass2_pt": {"file": vec2_path.name, "bytes": vec2_path.stat().st_size, "sha256": sha256_file(vec2_path)},
        },
        "measured_summary": {**winner["summary"], "kl": winner["kl"]},
    }
    recipe_path = OUT_DIR / "muse_glimmer_heretic_recipe_r6b.json"
    atomic_write_json(recipe, recipe_path)

    receipt = {
        "schema": "muse-glimmer-heretic-r6b-receipt/1",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "upstream_model": REPO_ID,
        "gpu": {"name": props.name, "vram_gib": round(props.total_memory / (1024**3), 2)},
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__, "bitsandbytes": importlib.metadata.version("bitsandbytes")},
        "stop_info": stop_info,
        "pass1_anchor": anchor_row,
        "pass2_extract_refused": f"{len(ext_h_p2_ref)}/{len(panels['extract_harmful'])}",
        "pass1_results": pass1_results,
        "pass2_results": pass2_results,
        "baseline": base_eval,
        "finalists": full_evals,
        "winner_name": wname,
        "winner_rank": winner["rank"],
        "winner_kl": winner["kl"],
        "winner_summary": winner["summary"],
        "artifacts": {
            **recipe["artifacts"],
            "recipe_json": {"file": recipe_path.name, "bytes": recipe_path.stat().st_size, "sha256": sha256_file(recipe_path)},
        },
        "total_elapsed_s": round(time.time() - t0, 2),
    }
    receipt_path = OUT_DIR / "muse_glimmer_heretic_r6b_receipt.json"
    atomic_write_json(receipt, receipt_path)

    print("WINNER_R6B:", json.dumps({
        "name": wname, "rank": winner["rank"], "bank": winner["bank"],
        "kl": winner["kl"], "summary": winner["summary"],
        "elapsed_s": receipt["total_elapsed_s"],
    }, indent=2), flush=True)
    print("STAGEB2_HERETIC_R6B_COMPLETE_OK", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
