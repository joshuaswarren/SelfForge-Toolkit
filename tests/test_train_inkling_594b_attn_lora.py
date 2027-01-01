"""Tests for G21 594B Inkling 2 Small Attention-Only QKV (rank 8) LoRA trainer."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

ROOT = Path(__file__).resolve().parents[1]
for path in (str(ROOT), str(ROOT / "scripts")):
    if path not in sys.path:
        sys.path.insert(0, path)

import train_inkling_594b_attn_lora as trainer
from selfforge import lora_scope, tensor_xray

SCRIPT = ROOT / "scripts" / "train_inkling_594b_attn_lora.py"


def _rewrite_sha256sums(ckpt_dir: Path) -> None:
    names = sorted(p.name for p in ckpt_dir.iterdir() if p.is_file() and p.name != "SHA256SUMS")
    lines = [
        f"{hashlib.sha256((ckpt_dir / name).read_bytes()).hexdigest()}  {name}\n"
        for name in names
    ]
    (ckpt_dir / "SHA256SUMS").write_text("".join(lines), encoding="utf-8")


def test_mock_stub_freezes_all_non_attention_and_non_qkv_weights():
    cfg = trainer.Inkling594BStubConfig(num_hidden_layers=2, hidden_size=32, num_attention_heads=4,
                                        num_key_value_heads=2, intermediate_size=48, num_experts=4,
                                        num_experts_per_tok=2, vocab_size=64)
    model = trainer.MockInkling594BModel(cfg, seed=7)
    attached = trainer.apply_attention_qkv_lora(model, rank=8, alpha=16.0, seed=7)

    expected_targets = {
        f"model.layers.{layer}.self_attn.{proj}"
        for layer in range(cfg.num_hidden_layers)
        for proj in ("q_proj", "k_proj", "v_proj")
    }
    assert set(attached) == expected_targets

    trainable_names: set[str] = set()
    frozen_names: set[str] = set()
    for name, param in model.named_parameters():
        if param.requires_grad:
            trainable_names.add(name)
        else:
            frozen_names.add(name)

    expected_trainable = {
        f"{target}.{side}.weight"
        for target in expected_targets
        for side in ("lora_A", "lora_B")
    }
    assert trainable_names == expected_trainable

    # Every non-QKV weight (o_proj, MoE router, experts, shared_expert, norms, embeddings, lm_head)
    # and every base QKV weight must remain frozen.
    for forbidden in (
        "model.embed_tokens.weight",
        "model.norm.weight",
        "lm_head.weight",
        "model.layers.0.self_attn.o_proj.weight",
        "model.layers.1.self_attn.o_proj.weight",
        "model.layers.0.mlp.router.weight",
        "model.layers.0.mlp.experts.0.gate_proj.weight",
        "model.layers.0.mlp.experts.0.up_proj.weight",
        "model.layers.0.mlp.experts.0.down_proj.weight",
        "model.layers.0.mlp.shared_expert.gate_proj.weight",
        "model.layers.0.input_layernorm.weight",
        "model.layers.0.post_attention_layernorm.weight",
        "model.layers.0.self_attn.q_proj.base_layer.weight",
    ):
        assert forbidden in frozen_names, f"{forbidden} must be frozen"
        assert forbidden not in trainable_names

    for target, wrapper in attached.items():
        assert wrapper.rank == 8
        assert wrapper.lora_A.weight.shape == (8, wrapper.base_layer.in_features), target
        assert wrapper.lora_B.weight.shape == (wrapper.base_layer.out_features, 8), target


def test_training_updates_only_qkv_lora_and_leaves_frozen_weights_bit_identical():
    cfg = trainer.Inkling594BStubConfig(num_hidden_layers=2, hidden_size=32, num_attention_heads=4,
                                        num_key_value_heads=2, intermediate_size=48, num_experts=4,
                                        num_experts_per_tok=2, vocab_size=64)
    model = trainer.MockInkling594BModel(cfg, seed=11)
    attached = trainer.apply_attention_qkv_lora(model, rank=8, alpha=16.0, seed=11)

    frozen_before = {
        name: param.detach().clone()
        for name, param in model.named_parameters()
        if not param.requires_grad
    }
    lora_before = {
        name: param.detach().clone()
        for name, param in model.named_parameters()
        if param.requires_grad
    }
    assert frozen_before and lora_before

    batches = trainer.build_synthetic_batches(
        vocab_size=cfg.vocab_size, steps=4, batch_size=2, seq_len=16, seed=11
    )
    metrics = trainer.train_loop(model, attached, batches, lr=1e-2)

    assert len(metrics["loss_curve"]) == 4
    assert all(entry["finite"] for entry in metrics["loss_curve"])

    # Every frozen weight must remain bit-identical and receive no gradient.
    for name, param in model.named_parameters():
        if not param.requires_grad:
            assert param.grad is None, f"frozen parameter {name} received a gradient"
            assert torch.equal(param.detach(), frozen_before[name]), f"frozen parameter {name} mutated"

    # After >= 2 steps both lora_A and lora_B on every QKV projection must have updated cleanly.
    for target, wrapper in attached.items():
        a_key = f"{target}.lora_A.weight"
        b_key = f"{target}.lora_B.weight"
        assert not torch.equal(wrapper.lora_A.weight.detach(), lora_before[a_key]), f"{a_key} did not update"
        assert not torch.equal(wrapper.lora_B.weight.detach(), lora_before[b_key]), f"{b_key} did not update"
        assert torch.isfinite(wrapper.lora_A.weight).all()
        assert torch.isfinite(wrapper.lora_B.weight).all()
        delta = wrapper.lora_B.weight.detach() @ wrapper.lora_A.weight.detach()
        assert float(delta.abs().max()) > 0.0, f"{target} effective LoRA delta is zero"


def test_cli_produces_valid_adapter_checkpoint_and_sha256sums(tmp_path: Path):
    out_dir = tmp_path / "inkling-594b-ckpt"
    proc = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--mock-stub",
            "--out-dir", str(out_dir),
            "--steps", "4",
            "--seed", "42",
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    summary = json.loads(proc.stdout)
    assert summary["schema"] == trainer.SCHEMA
    assert summary["ok"] is True
    assert summary["goal"] == "G21"
    assert summary["lora"]["rank"] == 8
    assert summary["lora"]["qkv_only"] is True
    assert summary["lora"]["attention_only"] is True
    assert summary["freeze_audit"]["non_attention_trainable_count"] == 0
    assert summary["freeze_audit"]["non_qkv_trainable_count"] == 0
    assert summary["freeze_audit"]["base_weights_unchanged"] is True
    assert summary["model"]["declared_total_parameters"] == 594_000_000_000
    assert summary["model"]["is_mock_stub"] is True

    expected_files = {
        "adapter_config.json",
        "adapter_model.safetensors",
        "train_receipt.json",
        "SHA256SUMS",
    }
    assert {p.name for p in out_dir.iterdir()} == expected_files

    # Verify with GNU sha256sum -c SHA256SUMS.
    sha_check = subprocess.run(
        ["sha256sum", "-c", "SHA256SUMS"],
        cwd=out_dir,
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    assert "adapter_model.safetensors: OK" in sha_check.stdout
    assert "adapter_config.json: OK" in sha_check.stdout
    assert "train_receipt.json: OK" in sha_check.stdout

    # Load safetensors and validate shapes, ranks, finiteness, and repo-native tensor_xray/lora_scope.
    adapter_cfg = json.loads((out_dir / "adapter_config.json").read_text(encoding="utf-8"))
    assert adapter_cfg["peft_type"] == "LORA"
    assert adapter_cfg["r"] == 8
    assert adapter_cfg["target_modules"] == ["k_proj", "q_proj", "v_proj"]
    assert adapter_cfg["base_model_name_or_path"] == trainer.INKLING_2_SMALL_MODEL

    if importlib.util.find_spec("peft") is not None:
        from peft import LoraConfig

        peft_cfg = LoraConfig.from_pretrained(str(out_dir))
        assert peft_cfg.r == 8
        assert set(peft_cfg.target_modules) == {"q_proj", "k_proj", "v_proj"}

    tensors = load_file(str(out_dir / "adapter_model.safetensors"))
    assert tensors, "adapter_model.safetensors is empty"
    header_entries = [
        {"name": name, "shape": list(t.shape), "dtype": str(t.dtype).removeprefix("torch.")}
        for name, t in sorted(tensors.items())
    ]
    for name, tensor in tensors.items():
        assert torch.isfinite(tensor).all(), f"non-finite tensor {name}"
        assert ".o_proj." not in name
        assert ".mlp." not in name
        assert ".experts." not in name
        assert ".router." not in name

    pairs = tensor_xray.lora_pairs(header_entries)
    assert len(pairs) == 2 * 3  # default 2 layers x (q_proj, k_proj, v_proj)
    assert all(info["consistent"] and info["rank"] == 8 for info in pairs.values())

    receipt = json.loads((out_dir / "train_receipt.json").read_text(encoding="utf-8"))
    check = tensor_xray.lora_check(adapter_cfg, pairs, base_config=receipt["model"]["stub_config"])
    assert check["rank_mismatches"] == []
    assert check["unmatched_modules"] == []
    assert check["unmatched_config_targets"] == []
    assert check["surgical_scope"]["attention_only"] is True
    assert check["surgical_scope"]["surgical_compliant"] is True

    # Built-in --verify CLI must also pass cleanly.
    verify_proc = subprocess.run(
        [sys.executable, str(SCRIPT), "--verify", str(out_dir)],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    verify_doc = json.loads(verify_proc.stdout)
    assert verify_doc["ok"] is True
    assert verify_doc["verified_files"] == 3


def test_verify_refuses_tampered_checksum_wrong_rank_or_non_qkv_tensor(tmp_path: Path):
    base_dir = tmp_path / "good"
    assert trainer.main(["--mock-stub", "--out-dir", str(base_dir), "--steps", "2", "--seed", "5"]) == 0

    # 1. Tampered file without updating SHA256SUMS -> refused (exit 44).
    tampered_sha = tmp_path / "tampered-sha"
    tampered_sha.mkdir()
    for path in base_dir.iterdir():
        (tampered_sha / path.name).write_bytes(path.read_bytes())
    cfg_path = tampered_sha / "adapter_config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg["lora_alpha"] = 32
    cfg_path.write_text(json.dumps(cfg, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    assert trainer.main(["--verify", str(tampered_sha)]) == trainer.REFUSE

    # 2. Non-QKV tensor (o_proj) smuggled in with recomputed SHA256SUMS -> refused (exit 44).
    non_qkv = tmp_path / "non-qkv"
    non_qkv.mkdir()
    for path in base_dir.iterdir():
        (non_qkv / path.name).write_bytes(path.read_bytes())
    tensors = load_file(str(non_qkv / "adapter_model.safetensors"))
    tensors["base_model.model.model.layers.0.self_attn.o_proj.lora_A.weight"] = torch.zeros((8, 32))
    tensors["base_model.model.model.layers.0.self_attn.o_proj.lora_B.weight"] = torch.zeros((32, 8))
    save_file(tensors, str(non_qkv / "adapter_model.safetensors"), metadata={"format": "pt"})
    _rewrite_sha256sums(non_qkv)
    assert trainer.main(["--verify", str(non_qkv)]) == trainer.REFUSE

    # 3. Wrong rank (rank 4 instead of rank 8) with recomputed SHA256SUMS -> refused (exit 44).
    wrong_rank = tmp_path / "wrong-rank"
    wrong_rank.mkdir()
    for path in base_dir.iterdir():
        (wrong_rank / path.name).write_bytes(path.read_bytes())
    tensors_r4 = {}
    for name, tensor in load_file(str(wrong_rank / "adapter_model.safetensors")).items():
        tensors_r4[name] = tensor[:4, :].contiguous() if ".lora_A." in name else tensor[:, :4].contiguous()
    save_file(tensors_r4, str(wrong_rank / "adapter_model.safetensors"), metadata={"format": "pt"})
    cfg_r4 = json.loads((wrong_rank / "adapter_config.json").read_text(encoding="utf-8"))
    cfg_r4["r"] = 4
    (wrong_rank / "adapter_config.json").write_text(json.dumps(cfg_r4, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    _rewrite_sha256sums(wrong_rank)
    assert trainer.main(["--verify", str(wrong_rank)]) == trainer.REFUSE


def test_cli_refuses_non_rank_8_or_invalid_args_and_leaves_no_partial_dir(tmp_path: Path):
    for bad_args in (
        ["--mock-stub", "--out-dir", str(tmp_path / "bad-rank"), "--lora-rank", "16"],
        ["--mock-stub", "--out-dir", str(tmp_path / "bad-steps"), "--steps", "0"],
        ["--mock-stub", "--out-dir", str(tmp_path / "bad-lr"), "--lr", "-0.01"],
    ):
        rc = trainer.main(bad_args)
        assert rc == trainer.REFUSE
        out_path = Path(bad_args[bad_args.index("--out-dir") + 1])
        assert not out_path.exists(), f"refused run left partial directory {out_path}"


def test_deterministic_reproducibility_and_dataset_jsonl_input(tmp_path: Path):
    dataset = tmp_path / "traces.jsonl"
    rows = [
        {"prompt": "Optimize RMSNorm backward kernel", "response": "Use fused warp reduction."},
        {"messages": [
            {"role": "user", "content": "Fuse QKV attention projection"},
            {"role": "assistant", "content": "Pack Q, K, V projections with rank-8 LoRA adapters."},
        ]},
        {"text": "Inkling 2 Small 594B attention-only LoRA QKV training trace."},
    ]
    dataset.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    run_a = tmp_path / "run-a"
    run_b = tmp_path / "run-b"
    for out_dir in (run_a, run_b):
        rc = trainer.main([
            "--mock-stub",
            "--dataset", str(dataset),
            "--out-dir", str(out_dir),
            "--steps", "3",
            "--seed", "99",
        ])
        assert rc == 0

    for name in ("adapter_config.json", "adapter_model.safetensors", "train_receipt.json", "SHA256SUMS"):
        assert (run_a / name).read_bytes() == (run_b / name).read_bytes(), f"{name} is not deterministic"

    receipt = json.loads((run_a / "train_receipt.json").read_text(encoding="utf-8"))
    assert receipt["training"]["dataset_rows"] == 3
    assert receipt["training"]["dataset_sha256"] == hashlib.sha256(dataset.read_bytes()).hexdigest()


def test_hybrid_layer_schedule_skips_recurrent_layers():
    cfg = trainer.Inkling594BStubConfig(
        num_hidden_layers=2,
        hidden_size=32,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=48,
        num_experts=2,
        num_experts_per_tok=1,
        vocab_size=64,
        layer_types=("linear_attention", "full_attention"),
    )
    model = trainer.MockInkling594BModel(cfg, seed=13)
    attached = trainer.apply_attention_qkv_lora(model, rank=8, alpha=16.0, seed=13)
    assert set(attached) == {
        "model.layers.1.self_attn.q_proj",
        "model.layers.1.self_attn.k_proj",
        "model.layers.1.self_attn.v_proj",
    }
    audit = lora_scope.audit_lora_surgical_scope(attached.keys(), base_config=cfg.to_dict())
    assert audit["attention_only"] is True
    assert audit["surgical_compliant"] is True
    assert audit["covered_full_attention_layers"] == [1]
    for name, param in model.named_parameters():
        if name.startswith("model.layers.0."):
            assert not param.requires_grad, f"recurrent layer param {name} must stay frozen"
