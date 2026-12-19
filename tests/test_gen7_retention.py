"""Matched OFTv2 and LoRA experiments on CPU."""
import json
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import bench_gen7_retention as bench


@pytest.fixture(scope="module", autouse=True)
def small_cpu_jobs():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


def test_identity_and_input_block_rotation():
    base = torch.nn.Linear(10, 10, dtype=torch.float64)
    x = torch.randn(2, 3, 10, dtype=torch.float64)
    oft = bench.OFTv2Linear(base, 5)
    lora = bench.LoRALinear(base, 1, seed=7)
    for layer in (oft, lora):
        torch.testing.assert_close(layer(x), base(x))
        layer(x).square().sum().backward()
        assert any(p.grad.abs().sum() > 0 for p in layer.parameters())
    assert base.weight.grad is None and base.bias.grad is None
    with torch.no_grad():
        oft.skew_params.normal_()
        r = oft.rotation()
        torch.testing.assert_close(r.mT @ r, torch.eye(5, dtype=r.dtype).expand_as(r))
        torch.testing.assert_close(oft(x), base(x @ torch.block_diag(*r)))
        assert not torch.allclose(oft(x), base(x))


def test_both_learn_on_identical_heldout_tasks(capsys):
    args = ["--seed", "7", "--steps", "40"]
    bench.main(args)
    result = json.loads(capsys.readouterr().out)
    bench.main(args)
    assert result == json.loads(capsys.readouterr().out)
    assert result["data"] == "synthetic"
    assert result["base"]["general_accuracy"] > result["base"]["target_accuracy"]
    assert set(result["methods"]) == {"oftv2", "lora"}
    for arm in result["methods"].values():
        assert arm["trainable_params"] == 144
        assert arm["target_loss"] < result["base"]["target_loss"]
        assert arm["plasticity"] == pytest.approx(arm["target_accuracy"] - result["base"]["target_accuracy"])
        assert arm["forgetting"] == pytest.approx(result["base"]["general_accuracy"] - arm["general_accuracy"])
        assert 0 <= arm["retention"] <= 1
    assert result["methods"]["oftv2"]["orthogonality_error"] < 1e-5


def test_caller_data_does_not_mutate_pretrained_layer_or_use_eval_for_training():
    gen = torch.Generator().manual_seed(19)
    layer = torch.nn.Linear(10, 10, bias=False)
    with torch.no_grad():
        layer.weight.copy_(torch.eye(10))
    x = torch.randn(80, 10, generator=gen)
    y = x.argmax(-1)
    train = (x[:40], y[:40].roll(1))
    general = (x[40:60], y[40:60])
    target = (x[60:], y[60:])
    a = bench.run_benchmark(layer, train, general, target, block_size=5, steps=3)
    b = bench.run_benchmark(layer, train, general, (x[60:], (y[60:] + 1) % 10), block_size=5, steps=3)
    assert a["base"]["target_accuracy"] == 1 and b["base"]["target_accuracy"] == 0
    for method in a["methods"]:
        assert a["methods"][method]["general_loss"] == b["methods"][method]["general_loss"]
    assert torch.equal(layer.weight, torch.eye(10)) and layer.weight.requires_grad
    with pytest.raises(ValueError, match="budget"):
        bench.run_benchmark(layer, train, general, target, block_size=2)
    with pytest.raises(ValueError, match="divide"):
        bench.run_benchmark(layer, train, general, target, block_size=4)
