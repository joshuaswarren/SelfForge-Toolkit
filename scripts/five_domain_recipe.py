"""Fixed NF4 launch profiles for the three production text stacks."""

from __future__ import annotations

import json
import math
from pathlib import Path

import five_domain_corpus as corpus
from gen81_recipe_gate import MIN_STEPS_DONE
from lora_target_scope import projection_paths

CONFIG = json.loads((Path(__file__).resolve().parents[1] / "configs/five-domain.json").read_text())
MODELS = CONFIG["models"]
PROFILES = CONFIG["profiles"]


def check_options(args):
    if any((args.merge, args.lora_mode == "all", args.online_rlvr, args.opd, args.delight_gate)):
        raise ValueError("five-domain training is unmerged, full-attention-only SFT")
    if (args.no_overfit_guard or not 0 < args.token_acc_cap <= CONFIG["max_token_acc_cap"]
            or not 1 <= args.acc_cap_window <= CONFIG["max_acc_cap_window"]):
        raise ValueError("five-domain training requires the overfit guard")
    if args.probe_rows < 1 or not 0 < args.replay_drift <= 1:
        raise ValueError("five-domain training requires the replay probe")


def evaluation_plan(args, receipt):
    champion = args.champion_adapter or receipt.get("champion_adapter")
    enabled = args.post_merge
    if enabled is None:
        enabled = bool(args.champion_adapter) or receipt.get("post_merge", bool(champion))
    if enabled and not champion:
        raise ValueError("--post-merge requires --champion-adapter")
    return {"post_merge": enabled, "champion_adapter": champion}


def configure(args):
    family, gpu = args.model, args.five_domain
    if family not in MODELS or gpu not in PROFILES:
        raise ValueError(f"choose one of {list(MODELS)} and {list(PROFILES)}")
    check_options(args)
    evaluation = evaluation_plan(args, {})
    if evaluation["post_merge"] and gpu != "cloudrift-96gb":
        raise ValueError("post-merge evaluation requires the CloudRift three-class worker")
    model = MODELS[family]
    settings = dict(
        model=model["model"],
        lr=model["lr"],
        seed=args.seed,
        lora_dropout=model["lora_dropout"],
        token_acc_cap=args.token_acc_cap,
        acc_cap_window=args.acc_cap_window,
        seq_len=PROFILES[gpu]["seq_len"],
        epochs=2,
        lora_mode="attention",
        answer_only=True,
        lora_r=32,
        lora_alpha=64,
    )
    rows, report = corpus.preflight(Path(args.corpus))
    vars(args).update(settings)
    return rows, {**report, **settings, **evaluation, "family": family, "gpu": gpu, "publish_repo": f"joshuaswarren/{family}"}


def check_device(device, gpu):
    if gpu == "colab-a100" and "A100" not in device.name:
        raise ValueError("Colab profile requires an A100")
    if device.total_memory < PROFILES[gpu]["min_gib"] * 2**30:
        raise ValueError(f"insufficient device memory for {gpu}")


def targets(model, family):
    config = model.config
    if config.model_type != MODELS[family]["model_type"]:
        raise ValueError(f"wrong checkpoint for {family}")
    text = getattr(config, "text_config", config)
    kinds = getattr(text, "layer_types", None)
    if not kinds or len(kinds) != getattr(text, "num_hidden_layers", None):
        raise ValueError("missing or incomplete full-attention schedule")
    full = {"full_attention", "indexed_attention"} if config.model_type == "qwen4_moe" else {"full_attention"}
    layers = {i for i, kind in enumerate(kinds) if kind in full}
    return projection_paths(model, layers)


def load_for_inference(family, *, revision):
    """Load the pinned base for replay or adapter evaluation."""
    from train_qlora import load_nf4

    model = load_nf4(MODELS[family]["model"], revision=revision).eval()
    targets(model, family)
    model.config.use_cache = True
    return model


def verify_trainables(policy, paths):
    expected = {f"base_model.model.{path}.lora_{side}.default.weight" for path in paths for side in "AB"}
    actual = {name for name, p in policy.named_parameters() if p.requires_grad}
    if not expected or actual != expected:
        raise ValueError(
            f"wrong trainable parameters: {len(actual - expected)} extra, {len(expected - actual)} missing"
        )


def verify_run(trainer, loss):
    return verify_progress(trainer.state.global_step, trainer.state.max_steps, loss)


def verify_progress(completed, target, loss):
    if not math.isfinite(loss) or target < 1 or not MIN_STEPS_DONE <= completed / target <= 1:
        raise ValueError(f"failed run: loss {loss}, {completed}/{target} steps")
    return {"steps_completed": completed, "steps_target": target, "loss": loss}
