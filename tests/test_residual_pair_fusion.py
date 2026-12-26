"""scripts/residual_pair_fusion.py: an RL LoRA goes into the fp16 pair beside a frozen 2/3-bit base.

The tests pack and unpack the base's codes themselves, so the forward checks do not lean on the
code under test. CPU only, tiny tensors.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.numpy import load_file as load_np
from safetensors.numpy import save_file as save_np
from safetensors.torch import load_file, save_file

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import residual_pair_fusion as rpf  # noqa: E402

Q_PROJ = "model.layers.0.self_attn.q_proj"  # 64 x 64, has a residual pair
DOWN = "model.layers.0.mlp.down_proj"       # 32 x 64, has none
SHAPES = {Q_PROJ: (64, 64), DOWN: (32, 64)}
GROUP = 32


# ---------------------------------------------------------------- fixtures

def _pack(codes, bits):
    """MLX's packing: code j of a row is at bit j * bits, lowest bit first."""
    planes = (codes[..., None] >> np.arange(bits)) & 1
    rows = planes.reshape(codes.shape[0], -1).astype(np.uint8)
    return np.packbits(rows, axis=-1, bitorder="little").view("<u4")


def _codes(weight, bits):
    rows = np.unpackbits(weight.view(np.uint8), axis=-1, bitorder="little")
    return rows.reshape(weight.shape[0], -1, bits) @ (1 << np.arange(bits))


def _dequantize(tensors, module, bits):
    codes = _codes(tensors[f"{module}.weight"], bits).astype(np.float64)
    scales, biases = (np.repeat(tensors[f"{module}.{part}"].astype(np.float64), GROUP, axis=1)
                      for part in ("scales", "biases"))
    return torch.from_numpy(codes * scales + biases)


def _write_base(path, bits=3, edit=None):
    rng = np.random.default_rng(bits)
    tensors = {"model.norm.weight": np.ones(64, dtype=np.float16)}
    for module, (height, width) in SHAPES.items():
        tensors[f"{module}.weight"] = _pack(rng.integers(0, 1 << bits, (height, width)), bits)
        scales = rng.uniform(0.08, 0.12, (height, width // GROUP)).astype(np.float16)
        tensors[f"{module}.scales"] = scales
        tensors[f"{module}.biases"] = (-scales * ((1 << bits) - 1) / 2).astype(np.float16)
    config = {"model_type": "toy", "quantization": {"group_size": GROUP, "bits": bits, "mode": "affine"}}
    if edit:
        edit(tensors, config)
    path.mkdir(parents=True)
    save_np(tensors, str(path / "model.safetensors"))
    (path / "config.json").write_text(json.dumps(config))
    return path


def _pair(shape, rank, size, seed, dtype=torch.float32):
    """Random factors whose product has Frobenius norm ``size``."""
    g = torch.Generator().manual_seed(seed)
    up = torch.randn(shape[0], rank, generator=g, dtype=torch.float64)
    down = torch.randn(rank, shape[1], generator=g, dtype=torch.float64)
    root = (size / torch.linalg.matrix_norm(up @ down)).sqrt()
    return rpf.Pair((up * root).to(dtype), (down * root).to(dtype))


def _write_adapter(path, pairs, edit=None, **config):
    tensors = {}
    for module, pair in pairs.items():
        tensors[f"base_model.model.{module}.lora_A.weight"] = pair.down.contiguous()
        tensors[f"base_model.model.{module}.lora_B.weight"] = pair.up.contiguous()
    rank = next(iter(pairs.values())).rank
    config = {"peft_type": "LORA", "r": rank, "lora_alpha": rank, "bias": "none",
              "target_modules": ["q_proj", "down_proj"],
              "base_model_name_or_path": "org/full-precision", **config}
    if edit:
        edit(tensors, config)
    path.mkdir(parents=True)
    save_file(tensors, str(path / "adapter_model.safetensors"))
    (path / "adapter_config.json").write_text(json.dumps(config))
    return path


def _norm(x):
    return float(torch.linalg.matrix_norm(x.double()))


def _dense(pair, scale=1.0):
    return pair.up.double() @ pair.down.double() * scale


@pytest.fixture
def model(tmp_path):
    """A 3-bit base (weights of norm about 15), a pair of norm 4, and an RL adapter of norm 0.02:
    the adapter changes the weights by about 0.15 %."""
    residual = {Q_PROJ: _pair((64, 64), 8, 4.0, 1, torch.float16)}
    lora = {module: _pair(shape, 4, 0.01, 2 + i) for i, (module, shape) in enumerate(SHAPES.items())}
    return {
        "base": _write_base(tmp_path / "base"), "out": tmp_path / "out",
        "residual": _write_adapter(tmp_path / "residual", residual),
        "adapter": _write_adapter(tmp_path / "adapter", lora, lora_alpha=8),  # scale 2
        "pairs": residual, "lora": lora,
    }


def _fuse(model, **kw):
    return rpf.fuse_checkpoint(model["base"], model["adapter"], model["out"], residual=model["residual"], **kw)


# ---------------------------------------------------------------- one layer

def test_exact_fusion_keeps_the_old_pair_bit_for_bit_and_adds_the_adapter():
    residual, lora = _pair((64, 48), 8, 4.0, 1, torch.float16), _pair((64, 48), 4, 0.01, 2)
    fused, row = rpf.fuse_pair(lora, 2.0, residual)
    assert fused.rank == 12 and fused.up.dtype == fused.down.dtype == torch.float16
    assert torch.equal(fused.up[:, :8], residual.up) and torch.equal(fused.down[:8], residual.down)
    change = _dense(fused) - _dense(residual)
    assert _norm(change - _dense(lora, 2.0)) < 2e-3 * _norm(_dense(lora, 2.0))
    assert row["error"] < 2e-3 and row["retention"] == pytest.approx(1, abs=2e-3)


def test_fusion_without_a_residual_pair_is_the_adapter_alone():
    lora = _pair((32, 64), 4, 0.01, 3)
    fused, row = rpf.fuse_pair(lora, 0.5)
    assert fused.rank == 4 and row["adapter_size"] == pytest.approx(0.005, rel=1e-5)
    assert _norm(_dense(fused) - _dense(lora, 0.5)) < 2e-3 * 0.005


def test_small_factors_are_not_lost_to_the_fp16_range():
    """lora_B near 1e-7 rounds to a few bits, or to 0, when it is cast as it is."""
    g = torch.Generator().manual_seed(0)
    lora = rpf.Pair(up=torch.randint(-1023, 1024, (64, 4), generator=g).float() * 2.0**-33,
                    down=torch.randint(-1023, 1024, (4, 64), generator=g).float() * 2.0**-7)
    cast = _dense(rpf.Pair(lora.up.half(), lora.down.half()))
    assert _norm(cast - _dense(lora)) > 0.1 * _norm(_dense(lora))
    fused, row = rpf.fuse_pair(lora, 1.0)
    # These values have 10 significant bits, and the balancing moves them by powers of two only.
    assert torch.equal(_dense(fused), _dense(lora)) and row["error"] < 1e-12


def test_a_rank_budget_gives_the_best_pair_of_that_rank():
    residual, lora = _pair((64, 48), 5, 1.0, 4, torch.float16), _pair((64, 48), 5, 1.0, 5)
    fused, row = rpf.fuse_pair(lora, 1.0, residual, rank=8, max_error=0.99)
    total = _dense(residual) + _dense(lora)
    tail = torch.linalg.svdvals(total)[8:].norm().item()
    assert fused.rank == 8
    assert _norm(_dense(fused) - total) == pytest.approx(tail, rel=1e-3)
    assert row["error"] == pytest.approx(tail / _norm(_dense(lora)), rel=1e-3)


def test_a_budget_the_sum_fits_in_loses_nothing():
    """The adapter writes into directions the pair already has, so the sum still has rank 8."""
    residual = _pair((64, 48), 8, 4.0, 6, torch.float16)
    mix = torch.randn(8, 4, generator=torch.Generator().manual_seed(7))
    lora = rpf.Pair(up=residual.up.float() @ mix, down=_pair((64, 48), 4, 1.0, 8).down)
    in_span = rpf.Pair(up=lora.up, down=lora.down @ torch.linalg.pinv(residual.down.float()) @ residual.down.float())
    fused, row = rpf.fuse_pair(in_span, 1.0, residual, rank=8, max_error=0.02)
    assert fused.rank == 8 and row["retention"] == pytest.approx(1, abs=0.02)


def test_a_budget_that_drops_the_adapter_is_refused():
    """The pair is 400 times larger than the adapter, so the best rank-8 sum is mostly the old pair."""
    residual, lora = _pair((64, 64), 8, 4.0, 1, torch.float16), _pair((64, 64), 4, 0.01, 2)
    with pytest.raises(ValueError, match=r"rank-8 pair keeps .* of the adapter .* rank 12 loses nothing"):
        rpf.fuse_pair(lora, 1.0, residual, rank=8)


@pytest.mark.parametrize("rank", [None, 8])
def test_error_and_retention_match_the_dense_matrices(rank):
    residual, lora = _pair((64, 48), 6, 1.0, 9, torch.float16), _pair((64, 48), 4, 0.8, 10)
    fused, row = rpf.fuse_pair(lora, 1.5, residual, rank=rank, max_error=0.99)
    delta = _dense(lora, 1.5)
    change = _dense(fused) - _dense(residual)
    assert row["error"] == pytest.approx(_norm(change - delta) / _norm(delta), rel=1e-6)
    assert row["retention"] == pytest.approx(float((change * delta).sum()) / _norm(delta) ** 2, rel=1e-9)
    assert row["retention"] >= 1 - row["error"]


def test_values_past_the_fp16_range_are_refused():
    big = rpf.Pair(torch.full((8, 1), 1e6), torch.full((1, 8), 1e6))
    with pytest.raises(ValueError, match="does not fit in fp16"):
        rpf.fuse_pair(big, 1.0)


@pytest.mark.parametrize("kw", [{"rank": 0}, {"rank": -1}, {"rank": True}, {"rank": 2.0}, {"max_error": 0},
                                {"max_error": 1}, {"max_error": float("nan")}, {"max_error": True}])
def test_bad_limits_are_refused(kw):
    with pytest.raises(ValueError, match="rank must|max_error must"):
        rpf.fuse_pair(_pair((8, 8), 2, 1.0, 0), 1.0, **kw)


def test_an_adapter_that_changes_nothing_is_refused():
    with pytest.raises(ValueError, match="size 0"):
        rpf.fuse_pair(rpf.Pair(torch.zeros(8, 2), torch.ones(2, 8)), 1.0)


# ---------------------------------------------------------------- the whole model

@pytest.mark.parametrize("bits", [2, 3])
def test_the_fused_model_computes_base_plus_pair_plus_adapter(tmp_path, bits):
    base = _write_base(tmp_path / "base", bits)
    residual, lora = _pair((64, 64), 8, 4.0, 1, torch.float16), _pair((64, 64), 4, 0.5, 2)
    receipt = rpf.fuse_checkpoint(
        base, _write_adapter(tmp_path / "rl", {Q_PROJ: lora}, lora_alpha=8), tmp_path / "out",
        residual=_write_adapter(tmp_path / "residual", {Q_PROJ: residual}))
    assert receipt["layers"][Q_PROJ]["bits"] == bits
    weight = _dequantize(load_np(str(base / "model.safetensors")), Q_PROJ, bits)
    out = load_file(str(tmp_path / "out" / "adapter_model.safetensors"))
    down, up = (out[f"base_model.model.{Q_PROJ}.lora_{side}.weight"].double() for side in "AB")
    x = torch.randn(64, 16, generator=torch.Generator().manual_seed(3), dtype=torch.float64)
    want = weight @ x + _dense(residual) @ x + _dense(lora, 2.0) @ x
    torch.testing.assert_close(weight @ x + up @ (down @ x), want, rtol=0, atol=1e-3)
    assert (want - weight @ x - _dense(residual) @ x).abs().max() > 0.1  # the adapter is far above that


def test_requantizing_loses_the_adapter_and_the_fused_pair_keeps_it(model):
    """Why the pair exists: the change is far below half a quantization step, so every code stays."""
    tensors = load_np(str(model["base"] / "model.safetensors"))
    weight = _dequantize(tensors, Q_PROJ, 3)
    scales, biases = (np.repeat(tensors[f"{Q_PROJ}.{part}"].astype(np.float64), GROUP, axis=1)
                      for part in ("scales", "biases"))
    merged = weight + _dense(model["lora"][Q_PROJ], 2.0)
    again = np.rint((merged.numpy() - biases) / scales).clip(0, 7).astype(int)
    assert np.array_equal(again, _codes(tensors[f"{Q_PROJ}.weight"], 3))
    assert _norm(merged - weight) < 0.002 * _norm(weight)
    row = _fuse(model)["layers"][Q_PROJ]
    assert row["retention"] == pytest.approx(1, abs=2e-3) and row["error"] < 2e-3


def test_the_base_is_untouched_and_the_receipt_pins_it(model):
    before = {p.name: p.read_bytes() for p in model["base"].iterdir()}
    receipt = _fuse(model)
    assert {p.name: p.read_bytes() for p in model["base"].iterdir()} == before
    assert set(receipt["base"]) == {"config.json", "model.safetensors"}
    assert receipt["layers"][Q_PROJ]["residual_rank"] == 8 and receipt["layers"][Q_PROJ]["rank"] == 12
    assert receipt["layers"][DOWN]["residual_rank"] == 0 and receipt["layers"][DOWN]["rank"] == 4
    assert receipt["pair_bytes"] == 2 * (12 * 128 + 4 * 96)
    assert rpf.verify_fusion(model["out"], model["base"]) == receipt


def test_parallel_fuse_matches_serial_byte_for_byte(model):
    serial = rpf.fuse_checkpoint(model["base"], model["adapter"], model["out"],
                               residual=model["residual"], workers=1)
    parallel = rpf.fuse_checkpoint(model["base"], model["adapter"], model["out"] / "par",
                                 residual=model["residual"], workers=4)
    assert serial == parallel
    out_serial = load_np(str(model["out"] / "adapter_model.safetensors"))
    out_parallel = load_np(str(model["out"] / "par" / "adapter_model.safetensors"))
    assert out_serial.keys() == out_parallel.keys()
    for key in out_serial:
        np.testing.assert_array_equal(out_serial[key], out_parallel[key])


def test_parallel_fuse_flags_the_same_failure(tmp_path, model):
    bad = _write_adapter(tmp_path / "bad", {Q_PROJ: model["lora"][Q_PROJ]},
                         _conf(r=8))
    for workers in (1, 4):
        with pytest.raises(ValueError, match="the config says rank 8"):
            rpf.fuse_checkpoint(model["base"], bad, tmp_path / f"out{workers}",
                                residual=model["residual"], workers=workers)


def test_parallel_base_digests_match_serial(tmp_path):
    root = tmp_path / "files"
    root.mkdir()
    for i in range(6):
        (root / f"f{i}.bin").write_bytes(bytes([i]) * (i + 1) * 4096)
    names = sorted(p.name for p in root.iterdir())
    assert rpf._digests(root, names, workers=1) == rpf._digests(root, names, workers=4)

def test_verify_refuses_a_base_that_gained_an_index_while_the_old_file_remains(model):
    """wR: verify hashed the receipt's old file list under the directory, so a
    base that gained an index and shards while keeping its old single weights
    file verified the OLD weights and certified the pair against a checkpoint
    the receipt never named. The receipt must match the inventory the
    directory selects now - and an honest directory still verifies."""
    receipt = _fuse(model)
    base = Path(model["base"])
    # The shard is a readable safetensors file that the index describes exactly, so the only
    # thing wrong with the directory is that its inventory is no longer the receipt's.
    shard = base / "model-00001-of-00001.safetensors"
    save_np({"layer.0.scales": np.ones(4, dtype=np.float16)}, str(shard))
    index = {"metadata": {},
             "weight_map": {"layer.0.scales": "model-00001-of-00001.safetensors"}}
    (base / "model.safetensors.index.json").write_text(json.dumps(index))
    with pytest.raises(ValueError, match="no longer holds the receipt's inventory"):
        rpf.verify_fusion(model["out"], base)
    (base / "model.safetensors.index.json").unlink()
    shard.unlink()
    assert rpf.verify_fusion(model["out"], base) == receipt


@pytest.mark.parametrize("where, name", [("base", "model.safetensors"), ("base", "config.json"),
                                         ("out", "adapter_model.safetensors"), ("out", "adapter_config.json")])
def test_verify_refuses_a_changed_file(model, where, name):
    _fuse(model)
    path = model[where] / name
    data = bytearray(path.read_bytes())
    data[-1] ^= 1
    path.write_bytes(data)
    with pytest.raises(ValueError, match=f"files differ from the receipt.*{name}"):
        rpf.verify_fusion(model["out"], model["base"])


def test_peft_loads_the_fused_pair_and_applies_it_with_scale_1(tmp_path):
    peft = pytest.importorskip("peft")
    base = _write_base(tmp_path / "base")
    residual = {Q_PROJ: _pair((64, 64), 8, 4.0, 1, torch.float16)}
    lora = {module: _pair(shape, 4, 0.5, 2 + i) for i, (module, shape) in enumerate(SHAPES.items())}
    rpf.fuse_checkpoint(base, _write_adapter(tmp_path / "rl", lora, lora_alpha=8), tmp_path / "out",
                        residual=_write_adapter(tmp_path / "residual", residual))
    tensors = load_np(str(base / "model.safetensors"))
    weights = {module: _dequantize(tensors, module, 3) for module in SHAPES}

    class Toy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            layer = torch.nn.Module()
            layer.self_attn, layer.mlp = torch.nn.Module(), torch.nn.Module()
            layer.self_attn.q_proj = torch.nn.Linear(64, 64, bias=False)
            layer.mlp.down_proj = torch.nn.Linear(64, 32, bias=False)
            self.model = torch.nn.Module()
            self.model.layers = torch.nn.ModuleList([layer])
            for module, weight in weights.items():
                self.get_submodule(module).weight.data = weight.float()

        def forward(self, x):
            layer = self.model.layers[0]
            return layer.mlp.down_proj(layer.self_attn.q_proj(x))

    x = torch.randn(5, 64, generator=torch.Generator().manual_seed(3))
    loaded = peft.PeftModel.from_pretrained(Toy(), str(tmp_path / "out")).eval()
    with torch.no_grad():
        got = loaded(x).double()
    full = {Q_PROJ: weights[Q_PROJ] + _dense(residual[Q_PROJ]) + _dense(lora[Q_PROJ], 2.0),
            DOWN: weights[DOWN] + _dense(lora[DOWN], 2.0)}
    want = x.double() @ full[Q_PROJ].T @ full[DOWN].T
    torch.testing.assert_close(got, want, rtol=0, atol=2e-3)
    assert (want - x.double() @ weights[Q_PROJ].T @ weights[DOWN].T).abs().max() > 0.1


def test_the_config_names_the_quantized_base_not_the_model_the_adapter_was_trained_on(model):
    _fuse(model)
    config = json.loads((model["out"] / "adapter_config.json").read_text())
    assert config["base_model_name_or_path"] == "base"
    assert config["target_modules"] == sorted(SHAPES)


def test_a_layer_the_adapter_leaves_alone_keeps_its_pair(tmp_path, model):
    lora = _write_adapter(tmp_path / "down-only", {DOWN: model["lora"][DOWN]})
    receipt = rpf.fuse_checkpoint(model["base"], lora, model["out"], residual=model["residual"])
    assert receipt["copied_layers"] == [Q_PROJ] and set(receipt["layers"]) == {DOWN}
    out = load_file(str(model["out"] / "adapter_model.safetensors"))
    assert torch.equal(out[f"base_model.model.{Q_PROJ}.lora_B.weight"], model["pairs"][Q_PROJ].up)


def test_names_match_with_and_without_the_language_model_part(tmp_path, model):
    lora = {f"model.language_model.{Q_PROJ.removeprefix('model.')}": model["lora"][Q_PROJ]}
    receipt = rpf.fuse_checkpoint(model["base"], _write_adapter(tmp_path / "composite", lora), model["out"])
    assert set(receipt["layers"]) == {Q_PROJ}


@pytest.mark.parametrize("config, scale", [
    ({"lora_alpha": 8}, 2.0), ({"lora_alpha": 8, "use_rslora": True}, 4.0),
    ({"lora_alpha": 8, "alpha_pattern": {"q_proj": 2}}, 0.5),
    ({"r": 64, "rank_pattern": {"self_attn.q_proj": 4}}, 1.0),
])
def test_the_scale_follows_the_peft_config(tmp_path, model, config, scale):
    lora = _write_adapter(tmp_path / "scaled", {Q_PROJ: model["lora"][Q_PROJ]}, **config)
    row = rpf.fuse_checkpoint(model["base"], lora, model["out"])["layers"][Q_PROJ]
    assert row["adapter_size"] == pytest.approx(0.01 * scale, rel=1e-5)


# ---------------------------------------------------------------- refusals

def _set(key, value):
    return lambda tensors, _config: tensors.__setitem__(key, value(tensors[key]))


def _quant(**kw):
    return lambda _tensors, config: config["quantization"].update(kw)


BAD_BASES = {
    "4-bit layer": (_quant(bits=4), "expected 2- or 3-bit"),
    "4-bit override": (_quant(**{Q_PROJ: {"bits": 4, "group_size": GROUP}}), "expected 2- or 3-bit"),
    "bits is a bool": (_quant(bits=True), "expected 2- or 3-bit"),
    "another mode": (_quant(mode="nvfp4"), "expected 2- or 3-bit affine"),
    "wrong bits for the codes": (_quant(bits=2), "scales are|do not hold"),
    "group size 0": (_quant(group_size=0), "group_size must be"),
    "no quantization section": (lambda _t, config: config.pop("quantization"), "no quantization section"),
    "codes cut short": (_set(f"{Q_PROJ}.weight", lambda w: w[:, :-1].copy()), "do not hold|scales are"),
    "codes in another type": (_set(f"{Q_PROJ}.weight", lambda w: w.astype(np.int32)), "uint32 matrix"),
    "scales for another group": (_set(f"{Q_PROJ}.scales", lambda s: s[:, :1].copy()), "scales are"),
    "biases missing": (lambda tensors, _c: tensors.pop(f"{Q_PROJ}.biases"), "the base has no .*biases"),
    "a nan scale": (_set(f"{Q_PROJ}.scales", lambda s: np.full_like(s, np.nan)), "scales must be finite"),
    "integer biases": (_set(f"{Q_PROJ}.biases", lambda b: b.astype(np.int32)), "biases must be finite floating"),
    "not a quantized layer": (lambda tensors, _c: [tensors.pop(f"{Q_PROJ}.{p}") for p in ("scales", "biases")],
                              "not a quantized layer"),
    "wrong shape": (lambda tensors, _c: [tensors.update({f"{Q_PROJ}.{p}": tensors[f"{Q_PROJ}.{p}"][:32].copy()})
                                         for p in ("weight", "scales", "biases")], "the base has 32 x 64"),
}


@pytest.mark.parametrize("edit, message", BAD_BASES.values(), ids=BAD_BASES)
def test_a_base_that_does_not_add_up_is_refused(tmp_path, model, edit, message):
    base = _write_base(tmp_path / "bad", 3, edit)
    with pytest.raises(ValueError, match=message):
        rpf.fuse_checkpoint(base, model["adapter"], model["out"], residual=model["residual"])
    assert not model["out"].exists()


A_KEY, B_KEY = (f"base_model.model.{Q_PROJ}.lora_{side}.weight" for side in "AB")


def _conf(**kw):
    return lambda _tensors, config: config.update(kw)


BAD_ADAPTERS = {
    "DoRA": (_conf(use_dora=True), "not a plain LoRA"),
    "transposed layers": (_conf(fan_in_fan_out=True), "not a plain LoRA"),
    "trained biases": (_conf(bias="all"), "not a plain LoRA"),
    "another method": (_conf(peft_type="LOHA"), "not LORA"),
    "rank differs from the tensors": (_conf(r=8), "the config says rank 8"),
    "zero alpha": (_conf(lora_alpha=0), "lora_alpha must be"),
    "alpha past the float range": (_conf(lora_alpha=10**400), "lora_alpha must be"),
    "alpha is a bool": (_conf(lora_alpha=True), "lora_alpha must be"),
    "a nan factor": (_set(A_KEY, lambda a: torch.full_like(a, torch.nan)), "non-finite"),
    "integer factors": (_set(A_KEY, lambda a: a.to(torch.int32)), "expected float16, bfloat16 or float32"),
    "factors that do not multiply": (_set(B_KEY, lambda b: b[:, :2].contiguous()), "do not multiply"),
    "half a pair": (lambda tensors, _c: tensors.pop(B_KEY), "Missing matching lora_B"),
    "another tensor": (lambda tensors, _c: tensors.update({"base_model.model.lm_head.weight": torch.ones(2)}),
                       "non-LoRA tensors"),
    "a layer the base lacks": (lambda tensors, _c: tensors.update({
        A_KEY.replace("layers.0", "layers.7"): tensors[A_KEY].clone(),
        B_KEY.replace("layers.0", "layers.7"): tensors[B_KEY].clone()}), "not a quantized layer"),
    "no change at all": (_set(B_KEY, torch.zeros_like), "changes no layer"),
}


@pytest.mark.parametrize("edit, message", BAD_ADAPTERS.values(), ids=BAD_ADAPTERS)
def test_an_adapter_that_does_not_add_up_is_refused(tmp_path, model, edit, message):
    bad = _write_adapter(tmp_path / "bad", {Q_PROJ: model["lora"][Q_PROJ]}, edit)
    with pytest.raises(ValueError, match=message):
        rpf.fuse_checkpoint(model["base"], bad, model["out"], residual=model["residual"])
    assert not model["out"].exists()


@pytest.mark.parametrize("dtype, alpha, message", [
    (torch.float32, 8, "expected float16"), (torch.bfloat16, 8, "expected float16"),
    (torch.float16, 16, "must have scale 1")])
def test_the_residual_pair_must_be_fp16_with_scale_1(tmp_path, model, dtype, alpha, message):
    bad = _write_adapter(tmp_path / "bad", {Q_PROJ: _pair((64, 64), 8, 4.0, 1, dtype)}, lora_alpha=alpha)
    with pytest.raises(ValueError, match=message):
        rpf.fuse_checkpoint(model["base"], model["adapter"], model["out"], residual=bad)


def test_a_base_that_changes_during_the_run_is_refused(model, monkeypatch):
    fuse, weights = rpf.fuse_pair, model["base"] / "model.safetensors"

    def fuse_while_someone_writes(*args, **kw):
        data = bytearray(weights.read_bytes())
        data[-1] ^= 1
        weights.write_bytes(data)
        return fuse(*args, **kw)

    monkeypatch.setattr(rpf, "fuse_pair", fuse_while_someone_writes)
    with pytest.raises(ValueError, match="the base changed"):
        rpf.fuse_checkpoint(model["base"], _single(model), model["out"])
    assert not model["out"].exists()


def _single(model):
    """An adapter for one layer, so that the writer above flips its bit once."""
    return _write_adapter(model["out"].parent / "single", {Q_PROJ: model["lora"][Q_PROJ]})


def test_the_output_goes_to_a_new_place_outside_the_base(model):
    with pytest.raises(ValueError, match="inside the base"):
        rpf.fuse_checkpoint(model["base"], model["adapter"], model["base"] / "fused")
    assert not (model["base"] / "fused").exists()
    model["out"].mkdir()
    (model["out"] / "keep").write_text("mine")
    with pytest.raises(ValueError, match="new or empty"):
        _fuse(model)
    assert [p.name for p in model["out"].iterdir()] == ["keep"]


def test_cli_fuses_verifies_and_refuses(model, capsys):
    paths = ["--base", str(model["base"]), "--out", str(model["out"])]
    fuse = [*paths, "--adapter", str(model["adapter"]), "--residual", str(model["residual"])]
    with pytest.raises(SystemExit) as exit_info:
        rpf.main([*fuse, "--rank", "8"])
    assert exit_info.value.code == 2 and "of the adapter" in capsys.readouterr().err
    assert rpf.main(fuse) == 0 and rpf.main([*paths, "--verify"]) == 0
    first, second = capsys.readouterr().out.splitlines()
    assert first == second and json.loads(first)["layers"] == 2
