"""Exercise the production launch surface and audit PEFT's actual trainables."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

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
    assert plan["lr"] <= 3e-5 and plan["seq_len"] == seq
    assert set(plan["domains"]) == set(corpus.DOMAINS)


def test_no_legacy_target_or_scope_override(monkeypatch):
    assert set(recipe.MODELS) == set(FAMILIES)
    for extra in (["--lora-mode", "all"], ["--merge"], ["--no-overfit-guard"], ["--online-rlvr"]):
        monkeypatch.setattr(sys, "argv", cli("SelfForge-35B", "colab-a100") + extra)
        assert train_qlora.main() == 44
    monkeypatch.setattr(sys, "argv", cli("SelfForge-9B", "colab-a100"))
    assert train_qlora.main() == 44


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


def test_real_launch_path_refuses_mlp_before_optimizer(monkeypatch, tmp_path):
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
        ),
    )

    def faulty_adapter(base, config):
        import re

        names = [name for name, _ in base.named_modules() if re.fullmatch(config["target_modules"], name)]
        assert set(names) == set(recipe.targets(base, "SelfForge-12B"))
        return SimpleNamespace(
            named_parameters=lambda: [("mlp.up_proj.weight", SimpleNamespace(requires_grad=True))]
        )

    monkeypatch.setitem(sys.modules, "peft", SimpleNamespace(LoraConfig=dict, get_peft_model=faulty_adapter))
    argv = cli("SelfForge-12B", "colab-a100")
    argv.remove("--dry-run")
    argv[-1] = str(tmp_path / "run")
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(ValueError, match="trainable"):
        train_qlora.main()
    assert not (tmp_path / "run/train_receipt.json").exists()
