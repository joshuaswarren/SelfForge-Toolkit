"""Exercise the production launch surface and audit PEFT's actual trainables."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import five_domain_corpus as corpus
import five_domain_recipe as recipe
import train_qlora


FAMILIES = {
    "SelfForge-35B": ("qwen4_moe", ["linear_attention", "indexed_attention"]),
    "SelfForge-30B-Dense": ("muse_glimmer", ["sliding_attention", "full_attention"]),
    "SelfForge-12B": ("gemma4_unified", ["sliding_attention", "full_attention"]),
}


def cli(family, gpu):
    return [
        "train_qlora.py",
        "--model",
        family,
        "--five-domain",
        gpu,
        "--dry-run",
        "--corpus",
        "train.jsonl",
        "--out",
        "unused",
    ]


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("gpu,seq", [("colab-a100", 2048), ("cloudrift-96gb", 4096)])
def test_six_gated_launches(monkeypatch, capsys, family, gpu, seq):
    monkeypatch.setattr(corpus, "preflight", lambda path: ([], {"domains": dict.fromkeys(corpus.DOMAINS, 180)}))
    monkeypatch.setattr(sys, "argv", cli(family, gpu))
    assert train_qlora.main() == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["family"] == family and plan["gpu"] == gpu
    assert plan["publish_repo"] == f"joshuaswarren/{family}"
    assert plan["lora_mode"] == "attention" and plan["answer_only"]
    expected_lr = {"SelfForge-35B": 2e-5, "SelfForge-30B-Dense": 8e-6, "SelfForge-12B": 1.5e-5}
    assert plan["lr"] == expected_lr[family] and plan["seq_len"] == seq
    assert plan["epochs"] == 2 and plan["seed"] == 10815
    assert (plan["lora_r"], plan["lora_alpha"]) == (32, 64)
    assert plan["lora_dropout"] == (0.0 if family == "SelfForge-30B-Dense" else 0.05)
    assert plan["token_acc_cap"] == 0.95 and plan["acc_cap_window"] == 3
    assert set(plan["domains"]) == set(corpus.DOMAINS)


def test_no_legacy_target_or_scope_override(monkeypatch):
    assert set(recipe.MODELS) == set(FAMILIES)
    for extra in (["--lora-mode", "all"], ["--merge"], ["--no-overfit-guard"], ["--online-rlvr"]):
        monkeypatch.setattr(sys, "argv", cli("SelfForge-35B", "colab-a100") + extra)
        assert train_qlora.main() == 44
    monkeypatch.setattr(sys, "argv", cli("SelfForge-9B", "colab-a100"))
    assert train_qlora.main() == 44


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("cap,window,status", [(0, 3, 44), (0.95, 0, 44), (0.99, 3, 44), (0.95, 10, 44), (0.9, 1, 0)])
def test_only_allows_stricter_guard_overrides(monkeypatch, family, cap, window, status):
    monkeypatch.setattr(corpus, "preflight", lambda path: ([], {}))
    argv = cli(family, "cloudrift-96gb")
    monkeypatch.setattr(sys, "argv", argv + ["--token-acc-cap", str(cap), "--acc-cap-window", str(window)])
    assert train_qlora.main() == status


def fake_model(family):
    arch, kinds = FAMILIES[family]
    config = SimpleNamespace(model_type=arch, text_config=SimpleNamespace(layer_types=kinds, num_hidden_layers=2))
    names = [
        f"model.language_model.layers.{layer}.{projection}"
        for layer in range(2)
        for projection in (
            "self_attn.q_proj",
            "self_attn.o_proj",
            "mlp.up_proj",
            "mlp.experts.0.down_proj",
            "linear_attn.out_proj",
            "mlp.gate",
            "self_attn.indexer.k_proj",
        )
    ]
    names.append("model.visual.layers.1.self_attn.q_proj")
    module = SimpleNamespace(weight=SimpleNamespace(ndim=2))
    return SimpleNamespace(config=config, named_modules=lambda: [(name, module) for name in names])


@pytest.mark.parametrize("family", FAMILIES)
def test_only_declared_full_text_layers_are_trainable(family):
    raw = fake_model(family)
    paths = recipe.targets(raw, family)
    assert set(paths) == {f"model.language_model.layers.1.self_attn.{p}_proj" for p in "qo"}
    params = {
        f"base_model.model.{p}.lora_{side}.default.weight": SimpleNamespace(requires_grad=True)
        for p in paths
        for side in "AB"
    }
    policy = SimpleNamespace(named_parameters=lambda: params.items())
    recipe.verify_trainables(policy, paths)
    with pytest.raises(ValueError, match="trainable"):
        recipe.verify_trainables(SimpleNamespace(named_parameters=lambda: []), [])
    params["base_model.model.model.language_model.layers.1.mlp.gate.weight"] = SimpleNamespace(requires_grad=True)
    with pytest.raises(ValueError, match="trainable"):
        recipe.verify_trainables(policy, paths)
    raw.config.text_config.layer_types = None
    with pytest.raises(ValueError):
        recipe.targets(raw, family)
    with pytest.raises(ValueError):
        recipe.targets(fake_model(family), next(name for name in FAMILIES if name != family))


def test_device_and_completion_gates():
    a100 = SimpleNamespace(name="NVIDIA A100", total_memory=40 * 2**30)
    recipe.check_device(a100, "colab-a100")
    with pytest.raises(ValueError, match="memory"):
        recipe.check_device(a100, "cloudrift-96gb")
    cloud = SimpleNamespace(name="RTX PRO 6000", total_memory=96 * 2**30)
    recipe.check_device(cloud, "cloudrift-96gb")
    with pytest.raises(ValueError, match="A100"):
        recipe.check_device(cloud, "colab-a100")
    trainer = SimpleNamespace(state=SimpleNamespace(max_steps=100, global_step=70))
    assert recipe.verify_run(trainer, 1.0)["steps_completed"] == 70
    for steps, loss in [(69, 1.0), (101, 1.0), (80, float("nan"))]:
        trainer.state.global_step = steps
        with pytest.raises(ValueError, match="failed run"):
            recipe.verify_run(trainer, loss)


@pytest.mark.parametrize("step", [100, 209, 210, 220, 300])
def test_cloudrift_export_floor(step):
    trainer = SimpleNamespace(state=SimpleNamespace(max_steps=300, global_step=step))
    if step < 210:
        with pytest.raises(ValueError, match=f"{step}/300 steps"):
            recipe.verify_run(trainer, 0.7412)
    else:
        assert recipe.verify_run(trainer, 0.7412)["steps_completed"] == step


@pytest.fixture
def launch(monkeypatch, tmp_path):
    import torch

    model = fake_model("SelfForge-12B")
    monkeypatch.setattr(corpus, "preflight", lambda path: ([], {}))
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda i: SimpleNamespace(name="A100", total_memory=40 * 2**30)
    )
    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(
            AutoModelForImageTextToText=SimpleNamespace(from_pretrained=lambda *a, **kw: model),
            AutoTokenizer=SimpleNamespace(from_pretrained=lambda *a: SimpleNamespace(pad_token="pad")),
            BitsAndBytesConfig=dict,
            TrainerCallback=object,
        ),
    )

    argv = cli("SelfForge-12B", "colab-a100")
    argv.remove("--dry-run")
    argv[-1] = str(tmp_path / "run")
    monkeypatch.setattr(sys, "argv", argv)
    return model


@pytest.mark.parametrize("placement", ["cpu", "meta", "missing"])
def test_35b_keeps_only_frozen_ngram_table_off_gpu(launch, placement, monkeypatch):
    import torch
    import transformers

    base = recipe.MODELS["SelfForge-35B"]["model"]
    table = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight"
    expert = "model.language_model.layers.1.mlp.experts.gate_up_proj"
    offsets = "model.language_model.layers.1.ple.ple_embedding.ngram_heads_offsets"
    keys = [expert, offsets] if placement == "missing" else [expert, offsets, table]
    config = SimpleNamespace(model_type="qwen4_moe")
    transformers.AutoConfig = SimpleNamespace(from_pretrained=Mock(return_value=config))
    loader = transformers.AutoModelForImageTextToText
    loader.from_config = Mock(return_value=SimpleNamespace(state_dict=lambda: dict.fromkeys(keys)))
    weight = torch.nn.Parameter(torch.empty(4, 2, device="meta" if placement == "meta" else "cpu"))
    launch.get_parameter = Mock(return_value=weight)
    loader.from_pretrained = Mock(return_value=launch)
    launch.config = fake_model("SelfForge-35B").config
    launch.eval = Mock(return_value=launch)
    shared = Mock(wraps=train_qlora.load_nf4)
    monkeypatch.setattr(train_qlora, "load_nf4", shared)

    if placement != "cpu":
        with pytest.raises(ValueError, match="ngram"):
            recipe.load_for_inference("SelfForge-35B", revision="pinned")
        launch.eval.assert_not_called()
        if placement == "missing":
            loader.from_pretrained.assert_not_called()
        return

    model = recipe.load_for_inference("SelfForge-35B", revision="pinned")
    shared.assert_called_once_with(base, revision="pinned")
    launch.eval.assert_called_once_with()
    assert model.config.use_cache is True
    transformers.AutoConfig.from_pretrained.assert_called_once_with(base, revision="pinned")
    kwargs = loader.from_pretrained.call_args.kwargs
    assert kwargs["revision"] == "pinned"
    assert kwargs["device_map"] == model.hf_device_map == {expert: 0, offsets: 0}
    assert kwargs["quantization_config"] == dict(
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True,
    )
    model.get_parameter.assert_called_once_with(table)
    assert not weight.requires_grad


def test_inference_rejects_wrong_checkpoint(monkeypatch):
    model = Mock()
    model.eval.return_value = fake_model("SelfForge-12B")
    monkeypatch.setattr(train_qlora, "load_nf4", Mock(return_value=model))
    with pytest.raises(ValueError, match="wrong checkpoint"):
        recipe.load_for_inference("SelfForge-35B", revision="pinned")


def test_dense_uses_seeded_gen7_lora_geometry(monkeypatch, launch):
    import torch
    import transformers

    family = "SelfForge-30B-Dense"
    sys.argv[2] = family
    sys.argv.extend(["--seed", "42"])
    launch.config = fake_model(family).config
    loader = transformers.AutoModelForImageTextToText
    loader.from_pretrained = Mock(return_value=launch)
    seed = Mock()
    monkeypatch.setattr(torch, "manual_seed", seed)

    def attach(base, config):
        seed.assert_called_once_with(42)
        assert loader.from_pretrained.call_args.kwargs["device_map"] == {"": 0}
        assert (config["r"], config["lora_alpha"], config["lora_dropout"]) == (32, 64, 0.0)
        return SimpleNamespace(named_parameters=lambda: [])

    monkeypatch.setitem(sys.modules, "peft", SimpleNamespace(LoraConfig=dict, get_peft_model=attach))
    with pytest.raises(ValueError, match="trainable"):
        train_qlora.main()


def test_real_launch_path_refuses_mlp_before_optimizer(monkeypatch, tmp_path, launch):
    def faulty_adapter(base, config):
        import re

        names = [name for name, _ in base.named_modules() if re.fullmatch(config["target_modules"], name)]
        assert set(names) == set(recipe.targets(base, "SelfForge-12B"))
        return SimpleNamespace(
            named_parameters=lambda: [("mlp.up_proj.weight", SimpleNamespace(requires_grad=True))]
        )

    monkeypatch.setitem(sys.modules, "peft", SimpleNamespace(LoraConfig=dict, get_peft_model=faulty_adapter))
    with pytest.raises(ValueError, match="trainable"):
        train_qlora.main()
    assert not (tmp_path / "run/train_receipt.json").exists()


@pytest.mark.parametrize("loss", [float("nan"), float("inf")])
def test_nonfinite_step_blocks_export(monkeypatch, tmp_path, launch, loss):
    policy = Mock()
    policy.save_pretrained.side_effect = AssertionError("non-finite loss reached adapter export")
    policy.named_parameters.return_value = [
        (f"base_model.model.{path}.lora_{side}.default.weight", SimpleNamespace(requires_grad=True))
        for path in recipe.targets(launch, "SelfForge-12B")
        for side in "AB"
    ]
    monkeypatch.setitem(sys.modules, "peft", SimpleNamespace(LoraConfig=dict, get_peft_model=lambda *_: policy))
    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(Dataset=SimpleNamespace(from_list=list)))
    monkeypatch.setattr(train_qlora, "answer_only", lambda *_: [{}])

    def trainer(args, **kwargs):
        assert args["learning_rate"] == 1.5e-5
        assert args["num_train_epochs"] == 2 and args["gradient_accumulation_steps"] == 8
        assert args["gradient_checkpointing"] and args["lr_scheduler_type"] == "cosine"
        # Transformers defaults to replacing a non-finite step with the running mean.
        mean = 1.0 if args.get("logging_nan_inf_filter", True) else (1.0 + loss) / 2
        return SimpleNamespace(
            state=SimpleNamespace(global_step=2, max_steps=2),
            train=lambda: SimpleNamespace(training_loss=mean),
        )

    monkeypatch.setitem(sys.modules, "trl", SimpleNamespace(SFTConfig=dict, SFTTrainer=trainer))
    with pytest.raises(ValueError, match=f"failed run: loss {loss}"):
        train_qlora.main()
    assert not (tmp_path / "run/train_receipt.json").exists()
