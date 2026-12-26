#!/usr/bin/env python3
"""Ling-3.3-flash and its native DSpARK bundle (Workbook #387).

No downloads or model imports on the plan/eval path. Point the planner to the
publisher's local config JSONs, optionally with their safetensors indexes.
The launch argv is a recipe, not an executed subprocess. Run the BF16-base
LoRA-NPO trainer separately with scripts/ling33_flash_train.py. Offline paired
receipts keep DSpARK and RePAC as independent experiments; no undocumented
RePAC switch is emitted by this planner.

  python scripts/ling33_flash_recipe.py plan target/config.json \
    --draft-config draft/config.json --target-path /models/ling33 \
    --draft-path /models/ling33-dspark --engine sglang --tp 4 --gb300
  python scripts/ling33_flash_recipe.py compare dspark base.json candidate.json

Comparison input: both run JSONs contain an identical nonempty `provenance`
object (checkpoint, engine/version, hardware and load), identical `sampling`,
`dspark` and `repac` booleans, and `rows`. Each row contains a unique `id`,
`input_digest` over prompt and media, `modality`, `passed` (held-out grader),
`ttft_ms`, `tpot_ms`, and `output_digest` (token IDs on greedy DSpARK runs).
DSpARK candidate provenance adds `draft_checkpoint` at the run level, and
candidate rows carry `verify_rounds` and `verified_output_tokens` (emitted
tokens attributable to those rounds, including the bonus token).
RePAC rows carry actual runtime `visual_tokens`; candidate provenance adds
`repac_implementation` at the run level, outside the shared provenance object.
"""
from __future__ import annotations

import argparse
import copy
import json
import re
import statistics
from pathlib import Path

SCHEMA = "selfforge-ling33-flash/1"
PRESET = Path(__file__).resolve().parents[1] / "configs" / "ling-3.3-flash.json"
ARCH = "BailingMoeV3VLForConditionalGeneration"
PROFILE = (1,) * 7 + (0,)
CSA = tuple(range(7, 72, 8))
KDA = tuple(i for i in range(72) if i not in CSA)
KDA_LORA = ("q_proj", "k_proj", "v_proj", "o_proj")
CSA_LORA = ("q_a_proj", "q_b_proj", "kv_a_proj_with_mqa", "dense")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def expect(where, actual, expected):
    if actual != expected:
        raise ValueError(f"{where}: expected {expected!r}, got {actual!r}")


def target_text(config):
    expect("target model_type", config.get("model_type"), "bailing_moe_v3_vl")
    expect("target class", config.get("architectures"), [ARCH])
    text = config["text_config"]
    for key, value in {
        "model_type": "bailing_hybrid", "num_hidden_layers": 72, "hidden_size": 4096,
        "num_attention_heads": 64, "num_key_value_heads": 64, "head_dim": 128,
        "first_k_dense_replace": 4, "num_experts": 512, "num_experts_per_tok": 8,
        "num_shared_experts": 1, "moe_intermediate_size": 1280, "max_position_embeddings": 1048576,
        "q_lora_rank": 1536, "kv_lora_rank": 512, "qk_nope_head_dim": 128, "qk_rope_head_dim": 64,
        "v_head_dim": 128, "vocab_size": 157184, "no_kda_lora": True, "kda_safe_gate": True,
        "kda_lower_bound": -5.0, "short_conv_kernel_size": 4, "num_nextn_predict_layers": 0,
        "index_compress_ratio": 4, "index_n_heads": 32, "index_topk": 2048,
    }.items():
        expect(f"target text_config.{key}", text.get(key), value)
    expect("7 KDA then 1 CSA (zero-based CSA at 7, 15, …, 71)", tuple(text["layer_group_size"]), PROFILE * 9)
    expect("vision depth", config["vision_config"].get("depth"), 27)
    return text


def attention_targets(config):
    target_text(config)
    return tuple(f"model.layers.{i}.attention.{projection}" for i in range(72)
                 for projection in (CSA_LORA if i in CSA else KDA_LORA))


def precision_plan(config, weight_map=None):
    """Preserve publisher mixed precision; don't feed a block-FP8 model to generic NF4."""
    paths = attention_targets(config)
    quant = config["quantization_config"]
    for key, expected in {"quant_method": "fp8", "fmt": "e4m3", "activation_scheme": "dynamic",
                          "weight_block_size": [128, 128]}.items():
        expect(f"target quantization.{key}", quant.get(key), expected)
    exceptions = set(quant["modules_to_not_convert"])
    required = {"model.visual", "linear_proj", "lm_head", "model.word_embeddings"}
    required.update(f"model.layers.{i}.attention.b_proj" for i in KDA)
    required.update(f"model.layers.{i}.attention.{part}" for i in CSA for part in ("indexer", "g_proj", "kv_b_proj"))
    required.update(f"model.layers.{i}.mlp.gate" for i in range(4, 72))
    if not required <= exceptions:
        raise ValueError(f"release precision exclusions missing: {sorted(required - exceptions)}")
    routed_container = r"^model\.layers\.[0-9]+\.mlp\.experts$"
    expect("packing-aware routed-expert container exclusion", routed_container in exceptions, True)
    if weight_map is not None:
        fp8 = {f"{p}.{suffix}" for p in paths for suffix in ("weight", "weight_scale_inv")}
        sensitive = {f"{p}.weight" for p in required if p.endswith((".b_proj", ".g_proj", ".gate"))}
        sensitive.update(f"model.layers.{i}.attention.indexer.wk.weight" for i in CSA)
        sensitive.update(f"model.layers.{i}.attention.{part}" for i in CSA for part in ("w_kc", "w_vc"))
        routed = {f"model.layers.{i}.mlp.experts.{j}.{p}.{suffix}" for i in range(4, 72)
                  for j in (0, 511) for p in ("gate_proj", "up_proj", "down_proj")
                  for suffix in ("weight", "weight_scale_inv")}
        missing = (fp8 | sensitive | routed) - weight_map.keys()
        sensitive_modules = {key.removesuffix(".weight") for key in sensitive} | required

        def protected_scale(key):
            module, delimiter, _suffix = key.rpartition(".weight_scale_inv")
            if not delimiter or _suffix:
                return False
            parts = module.split(".")
            return any(".".join(parts[:i]) in sensitive_modules for i in range(1, len(parts) + 1))

        scales = [key for key in weight_map if protected_scale(key)]
        if missing or scales:
            raise ValueError(f"FP8 index disagrees with recipe; missing {sorted(missing)[:4]}, "
                             f"sensitive FP8 scales {sorted(scales)[:4]}")
    return {"target": copy.deepcopy(quant), "csa_cache_dtype": "bfloat16", "csa_page_tokens": 64,
            "draft": {"weights_dtype": "bfloat16", "quantization_config": None},
            "training_base": "offline materialized BF16; no FP8 merge or generic NF4"}


def draft_plan(config, target, weight_map=None):
    target_text(target)
    text = target_text(config)  # outer cfg is copied from the target; it is not the draft architecture
    for key in ("vocab_size", "hidden_size", "layer_group_size", "max_position_embeddings"):
        expect(f"shared draft/target {key}", text[key], target["text_config"][key])
    expect("draft bundle format", config.get("dspark_bundle_format"), "namespaced_safetensors")
    expect("draft bundle version", config.get("dspark_bundle_version"), 1)
    spec = config["dspark_config"]
    for key, value in {
        "architectures": ["LingV3ForCausalLMDSparkMLA"], "attention_type": "mla", "num_hidden_layers": 3,
        "num_target_layers": 72, "target_layer_ids": list(CSA[-3:]), "swa_window_size": 2048,
        "num_experts": 128, "num_experts_per_tok": 4, "block_size": 5, "mask_token_id": 156894,
        "markov_rank": 256, "markov_head_type": "vanilla", "confidence_head_with_markov": True,
        "confidence_head_pre_norm": True, "quantization_config": None, "first_k_dense_replace": 0,
        "layer_group_size": 1, "num_nextn_predict_layers": 0,
        "num_attention_heads": 64, "num_key_value_heads": 64, "q_lora_rank": 1536,
        "kv_lora_rank": 512, "qk_nope_head_dim": 128, "qk_rope_head_dim": 64, "v_head_dim": 128,
    }.items():
        expect(f"dspark_config.{key}", spec[key], value)
    if weight_map is not None:
        required = {"dspark.target_proj.weight", "dspark.target_norm.weight", "dspark.final_layernorm.weight",
                    "dspark.markov_head.markov_w1.weight", "dspark.markov_head.markov_w2.weight",
                    "dspark.confidence_head.proj.weight"}
        required.update(f"dspark.layers.{i}.attention.{p}.weight" for i in range(3)
                        for p in ("q_a_proj", "q_b_proj", "kv_a_proj_with_mqa", "kv_b_proj", "dense"))
        if (not required <= weight_map.keys() or any(not k.startswith("dspark.") or k.endswith(".weight_scale_inv")
                                                    for k in weight_map)):
            raise ValueError("draft index is not the native BF16 DSpARK tensor namespace")
    return {"architecture": spec["architectures"][0], "layers": 3, "attention": "sliding-window MLA",
            "target_layer_ids": list(CSA[-3:]), "hf_hidden_state_indices": [i + 1 for i in CSA[-3:]],
            "window_tokens": spec["swa_window_size"], "routed_experts": 128, "active_experts": 4,
            "markov_rank": spec["markov_rank"], "confidence_head": True,
            "checkpoint_block_size": spec["block_size"], "shares_target_embeddings_and_lm_head": True,
            "training": {"objective": "CE + T=1 prefix acceptance + confidence BCE",
                         "target_frozen": True, "teacher": "target CSA hidden states and logits",
                         "matrices": "native draft runtime; do not instantiate generic DFlash"}}


def lora_plan(config, hyperparams):
    targets = attention_targets(config)
    return {"peft": {"r": hyperparams["rank"], "lora_alpha": hyperparams["alpha"], "lora_dropout": 0.0,
                     "target_modules": "|".join(map(re.escape, targets)), "bias": "none", "task_type": "CAUSAL_LM"},
            "target_paths": list(targets), "reference": "same frozen trunk, adapter disabled",
            "objective": "npo+retain-sft", "beta": hyperparams["beta"],
            "retain_weight": hyperparams["retain_weight"]}


def launch(engine, target_path, draft_path=None, *, tp=8, gb300=False):
    if tp not in (4, 8):
        raise ValueError("published serving layouts are TP4 or TP8")
    if engine == "sglang":
        args = ["python3", "-m", "sglang.launch_server", "--model-path", target_path, "--tp-size", str(tp),
                "--trust-remote-code", "--reasoning-parser", "ling3", "--tool-call-parser", "ling3"]
        if gb300:
            args += ["--bf16-gemm-backend", "torch"]
        if draft_path:
            # Cookbook's measured serving preset: 4 proposals plus the target token.
            args += ["--speculative-algorithm", "DSPARK", "--speculative-draft-model-path", draft_path,
                     "--speculative-draft-attention-backend", "flashinfer", "--speculative-dspark-block-size", "4",
                     "--speculative-num-draft-tokens", "5"]
        return args
    if engine != "vllm":
        raise ValueError(f"unknown serving backend {engine!r}")
    args = ["vllm", "serve", target_path, "--tensor-parallel-size", str(tp), "--trust-remote-code",
            "--dtype", "bfloat16", "--enable-expert-parallel", "--enable-chunked-prefill",
            "--enable-prefix-caching", "--reasoning-parser", "ling3", "--tool-call-parser", "ling3",
            "--enable-auto-tool-choice"]
    if draft_path:
        args += ["--speculative-config", json.dumps(dict(method="dspark", model=draft_path,
                 num_speculative_tokens=5, attention_backend="TRITON_MLA", moe_backend="triton"))]
    return args


def make_plan(target, *, draft=None, target_index=None, draft_index=None, preset=None,
              target_path, draft_path=None, engine="sglang", tp=8, gb300=False):
    preset = read_json(PRESET) if preset is None else preset
    expect("draft config and checkpoint path must describe the same arm", draft is not None, draft_path is not None)
    text = target_text(target)
    return {"schema": SCHEMA, "source_pins": {"target": preset["target"], "draft": preset["draft"] if draft else None},
            "target": {"model_type": target["model_type"], "kda_layers": list(KDA), "csa_layers": list(CSA),
                       "kda_safe_gate": text["kda_safe_gate"], "kda_lower_bound": text["kda_lower_bound"],
                       "csa_index_topk": text["index_topk"], "csa_compress_ratio": text["index_compress_ratio"],
                       "context_tokens": text["max_position_embeddings"]},
            "precision": precision_plan(target, target_index), "lora_npo": lora_plan(target, preset["lora_npo"]),
            "draft": draft_plan(draft, target, draft_index) if draft else None,
            "baseline_argv": launch(engine, target_path, tp=tp, gb300=gb300),
            "dspark_argv": launch(engine, target_path, draft_path, tp=tp, gb300=gb300) if draft else None,
            "evaluation": {"sampling": preset["sampling"], "slices": ["text", "image", "video", "long-context"],
                           "repac": {"visual_only": True, "dspark": False, "reference_images": 32,
                                     "requires_upstream_enabled_runtime": True}},
            "references": preset["references"]}


def _paired_rows(base, candidate):
    def index(run):
        rows = run["rows"]
        keyed = {r["id"]: r for r in rows}
        if not keyed or len(keyed) != len(rows):
            raise ValueError("evaluation needs nonempty, uniquely keyed rows")
        return keyed

    a, b = index(base), index(candidate)
    expect("paired request identity", sorted(b), sorted(a))
    for key in sorted(a):
        x, y = a[key], b[key]
        for field in ("input_digest", "modality"):
            if not x[field]:
                raise ValueError(f"{key}: input digest and modality are required")
            expect(f"{key} matched input {field}", y[field], x[field])
        if type(x["passed"]) is not bool or type(y["passed"]) is not bool:
            raise ValueError("evaluation requires an independent pass/fail grade for both arms")
        yield x, y


def compare(profile, base, candidate):
    """Summarize matched measurements, not theoretical throughput or vendor headlines."""
    if profile not in ("dspark", "repac"):
        raise ValueError("select one of dspark or repac")
    if (not {"target", "engine", "hardware", "concurrency"} <= base["provenance"].keys()
            or "temperature" not in base["sampling"]):
        raise ValueError("paired eval needs checkpoint, engine, hardware, load and explicit sampling")
    expect("same checkpoint/engine/hardware and workload settings", candidate["provenance"], base["provenance"])
    expect("identical sampling", candidate["sampling"], base["sampling"])
    for name in ("dspark", "repac"):
        if base[name] is not False or candidate[name] is not (name == profile):
            raise ValueError("compare against baseline with both features off; change only the named feature")
    pairs = list(_paired_rows(base, candidate))
    greedy = base["sampling"]["temperature"] == 0
    if profile == "repac":
        if not candidate.get("repac_implementation"):
            raise ValueError("record the upstream RePAC implementation used; no public launch flag is assumed")
        if any(x["modality"] not in ("image", "video") or not 0 < y["visual_tokens"] <= x["visual_tokens"]
               for x, y in pairs):
            raise ValueError("RePAC requires visual requests and matched runtime token counts")
        before = sum(x["visual_tokens"] for x, _ in pairs)
        after = sum(y["visual_tokens"] for _, y in pairs)
        if before == after:
            raise ValueError("no visual-token compression was measured")
        extra = {"visual_tokens_before": before, "visual_tokens_after": after,
                 "visual_tokens_saved_pct": 100 * (before - after) / before,
                 "repac_implementation": candidate["repac_implementation"]}
    else:
        if not candidate.get("draft_checkpoint"):
            raise ValueError("record the draft checkpoint used for DSpARK")
        rounds = sum(y["verify_rounds"] for _, y in pairs)
        if rounds <= 0 or any(y["verify_rounds"] <= 0 or y["verified_output_tokens"] < y["verify_rounds"]
                              for _, y in pairs):
            raise ValueError("DSpARK requires measured verification rounds and emitted tokens including bonus")
        emitted = sum(y["verified_output_tokens"] for _, y in pairs)
        if greedy and any(not x.get("output_digest") or not y.get("output_digest") for x, y in pairs):
            raise ValueError("greedy speculative comparison needs both output token digests")
        mismatch = [x["id"] for x, y in pairs if greedy and x["output_digest"] != y["output_digest"]]
        extra = {"draft_checkpoint": candidate["draft_checkpoint"], "verify_rounds": rounds,
                 "verified_output_tokens": emitted,
                 "acceptance_length_micro": emitted / rounds, "greedy_mismatch_ids": mismatch if greedy else None}

    def summarize(rows):
        base_pass = sum(x["passed"] for x, _ in rows)
        candidate_pass = sum(y["passed"] for _, y in rows)
        stats = {"requests": len(rows), "base_pass": base_pass, "candidate_pass": candidate_pass,
                 "quality_delta_pp": 100 * (candidate_pass - base_pass) / len(rows),
                 "regression_ids": [x["id"] for x, y in rows if x["passed"] and not y["passed"]]}
        for metric in ("ttft_ms", "tpot_ms"):
            if any(not 0 < row[metric] < float("inf") for pair in rows for row in pair):
                raise ValueError(f"{metric} must be measured for both arms")
            a = statistics.fmean(x[metric] for x, _ in rows)
            b = statistics.fmean(y[metric] for _, y in rows)
            stats[metric] = {"baseline_mean": a, "candidate_mean": b, "reduction_pct": 100 * (a - b) / a}
        return stats

    by_modality = {mode: summarize([(x, y) for x, y in pairs if x["modality"] == mode])
                   for mode in sorted({x["modality"] for x, _ in pairs})}
    summary = summarize(pairs)
    return {"schema": SCHEMA, "profile": profile, "provenance": base["provenance"], "sampling": base["sampling"],
            "summary": summary, "by_modality": by_modality,
            "quality_nonregression_by_modality": all(m["quality_delta_pp"] >= 0 for m in by_modality.values()),
            **extra}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    plan = sub.add_parser("plan", help="render a recipe from local checkpoint metadata")
    plan.add_argument("target_config", type=Path)
    plan.add_argument("--draft-config", type=Path)
    plan.add_argument("--target-index", type=Path)
    plan.add_argument("--draft-index", type=Path)
    plan.add_argument("--target-path", required=True)
    plan.add_argument("--draft-path")
    plan.add_argument("--engine", choices=("sglang", "vllm"), default="sglang")
    plan.add_argument("--tp", type=int, choices=(4, 8), default=8)
    plan.add_argument("--gb300", action="store_true")
    report = sub.add_parser("compare", help="reduce independently collected paired runtime receipts")
    report.add_argument("profile", choices=("dspark", "repac"))
    report.add_argument("baseline", type=Path)
    report.add_argument("candidate", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command == "plan":
            result = make_plan(read_json(args.target_config),
                               draft=read_json(args.draft_config) if args.draft_config else None,
                               target_index=read_json(args.target_index)["weight_map"] if args.target_index else None,
                               draft_index=read_json(args.draft_index)["weight_map"] if args.draft_index else None,
                               target_path=args.target_path, draft_path=args.draft_path, engine=args.engine,
                               tp=args.tp, gb300=args.gb300)
        else:
            result = compare(args.profile, read_json(args.baseline), read_json(args.candidate))
    except (ValueError, KeyError, OSError) as exc:
        parser.exit(2, f"{exc}\n")
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
