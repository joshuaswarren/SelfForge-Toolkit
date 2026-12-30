"""GLM-5.4 support checked against what z.ai published (Workbook #329).

tests/fixtures/glm_5_4.json holds the model's config, its real tensor names and the
modules it ships unquantized. The attention and gate tests compare with a plain loop
written from huggingface/transformers#52355. NEURALSPLICE is what the model profile of
joshuaswarren/neuralsplice#330 returns for the same config: both repos must agree.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import dflash2_speculator_recipe as d2
import fusespec_components as fs
import helixloop_ltb as hx
import loop_quant as lq
import loop_routing as lr

GLM = json.loads((Path(__file__).parent / "fixtures" / "glm_5_4.json").read_text())
TEXT = GLM["config"]["text_config"]
LAYOUT = lq.LoopLayout.from_config(GLM["config"])
NEURALSPLICE = {
    "n_layers": 106, "physical_layers": 78, "loop_start": 26, "loop_end": 54, "loop_count": 2,
    "loop_span": (26, 82), "loop_window": 128, "latent_kv": 576, "indexer_kv": 2688, "nextn_layers": 1,
}


def _expand(patterns: dict) -> list[str]:
    return [name.format(i) for name, ranges in patterns.items()
            for lo, hi in (ranges or [[0, 0]]) for i in range(lo, hi + 1)]


TENSORS = _expand(GLM["tensors"])


def _recipe(**kw):
    return d2.DFlash2TrainRecipe(
        verifier_num_hidden_layers=TEXT["num_hidden_layers"],
        tap_layer_ids=GLM["drafter"]["aux_hidden_state_layer_ids"],
        **{k: TEXT[k] for k in ("loop_prelude_layers", "loop_layers", "loop_cycles", "loop_coda_layers")},
        **kw)


# --- geometry ----------------------------------------------------------------


def test_both_repos_read_the_same_geometry():
    ns, recipe = NEURALSPLICE, _recipe()
    recipe.validate()
    assert (LAYOUT.recurrent.start, LAYOUT.recurrent.stop) == (ns["loop_start"], ns["loop_end"])
    assert (LAYOUT.loops, LAYOUT.mtp_layers) == (ns["loop_count"], ns["nextn_layers"])
    assert LAYOUT.recurrent.stop + LAYOUT.output_layers == ns["physical_layers"]
    executed = LAYOUT.input_layers + LAYOUT.loops * LAYOUT.recurrent_layers + LAYOUT.output_layers
    assert executed == ns["n_layers"]
    assert (LAYOUT.input_layers, recipe.effective_layers) == ns["loop_span"]
    # the cache fields neuralsplice sizes from the same config
    assert TEXT["loop_swa_window"] == ns["loop_window"]
    assert TEXT["kv_lora_rank"] + TEXT["qk_rope_head_dim"] == ns["latent_kv"]
    assert TEXT["indexer_types"].count("full") * TEXT["index_head_dim"] == ns["indexer_kv"]


def test_drafter_taps_run_from_the_loop_exit_to_the_last_executed_layer():
    taps = GLM["drafter"]["aux_hidden_state_layer_ids"]
    recipe = _recipe()
    assert d2.glm_loop_taps(recipe.effective_layers, recipe.loop_coda_layers) == taps
    assert recipe.resolved_tap_layers() == taps
    assert (taps[0], taps[-1]) == (NEURALSPLICE["loop_span"][1], NEURALSPLICE["n_layers"])


def test_fusespec_trains_the_published_drafter_shape():
    recipe, drafter = _recipe(fusespec=fs.FuseSpecOptions()), GLM["drafter"]
    recipe.validate()
    layout = recipe.block_layout()
    assert layout["positions_per_block"] == drafter["block_size"]
    assert layout["positions_per_block"] - layout["anchor_slots"] == drafter["speculative_tokens"]
    card = recipe.to_speculators_yaml_dict()
    assert card["draft"]["target_layer_ids"] == [str(t) for t in drafter["aux_hidden_state_layer_ids"]]
    assert card["loss"] == {"loss_fn": "fusespec"}


@pytest.mark.parametrize("config", [
    TEXT,  # the text config alone
    {**TEXT, "model_type": "glm_loop"},  # flattened, as neuralsplice accepts it
])
def test_every_published_form_of_the_config_gives_one_layout(config):
    assert lq.LoopLayout.from_config(config) == LAYOUT


@pytest.mark.parametrize("mtp", [-1, "1", True])
def test_a_malformed_mtp_count_is_refused(mtp):
    with pytest.raises(ValueError, match="num_nextn_predict_layers"):
        lq.LoopLayout.from_config({**TEXT, "num_nextn_predict_layers": mtp})


# --- quantization on the published tensor names ------------------------------

# Unquantized in every format, so the planner never sees a choice for them.
ALWAYS_FLOAT = re.compile(r"norm$|embed_tokens$|lm_head$|\.eh_proj$")


def test_protection_covers_exactly_the_loop_steering_and_queries():
    roles = {name: lq.protection(name, LAYOUT) for name in TENSORS}
    assert len(roles) == len(TENSORS) > 2000
    layers = "model.language_model.layers"
    assert {n for n, role in roles.items() if role == "recurrent"} == {
        f"{layers}.{i}.self_attn.{proj}.weight"
        for i in range(26, 54) for proj in ("q_a_proj", "q_b_proj", "o_proj")}

    # upstream renames the two gates of the checkpoint on load
    published = {re.sub(r"^model\.language_model\.loop_damp_gates\.", "loop_region_gate_1_", m)
                 for m in _expand(GLM["modules_to_not_convert"])}
    steering = {m for m in published if not ALWAYS_FLOAT.search(m)}
    steering |= {f"{layers}.{i}.self_attn.indexer.k_norm" for i, kind in enumerate(TEXT["indexer_types"])
                 if kind == "full"} | {f"{layers}.78.self_attn.indexer.k_norm"}
    assert {n for n, role in roles.items() if role == "control"} == {
        n for n in TENSORS if n in steering or n.rpartition(".")[0] in steering}


@pytest.mark.parametrize(("name", "role"), [
    ("blk.30.attn_q_a.weight", "recurrent"), ("blk.30.attn_q_b.weight", "recurrent"),
    ("blk.30.attn_output.weight", "recurrent"), ("blk.30.attn_q.weight", "recurrent"),
    ("blk.25.attn_q_a.weight", None), ("blk.54.attn_q_b.weight", None),
    ("blk.78.attn_q_a.weight", None),  # the MTP layer
    ("blk.30.attn_q_a_norm.weight", None), ("blk.30.attn_kv_a_mqa.weight", None),
    ("blk.30.indexer.attn_q_b.weight", None),  # the indexer's query, not the layer's
    ("blk.30.indexer.proj.weight", "control"), ("blk.30.indexer.k_norm.bias", "control"),
    ("loop_gate_0.weight", "control"), ("loop_gate_1.bias", "control"),
])
def test_llama_cpp_names_get_the_same_roles(name, role):
    assert lq.protection(name, LAYOUT) == role


def test_a_layer_after_the_mtp_layer_is_still_refused():
    assert LAYOUT.block("blk.77.attn_output.weight") == "output"
    assert LAYOUT.block("blk.78.attn_output.weight") is None
    with pytest.raises(ValueError, match="outside this layout"):
        LAYOUT.block("blk.79.attn_output.weight")


def _imatrix(passes: float) -> dict[str, float]:
    """Counts a calibration at this depth leaves on GLM-5.4's linear layers."""
    counts = {}
    for name in TENSORS:
        if not re.search(r"(?:_proj|_proj_with_mqa|indexer\.w[kq](?:_b)?)\.weight$", name):
            continue
        layer = LAYOUT.layer(name)
        if layer == 78:
            counts[name] = 7.0  # an MTP pass that ran on a few tokens only
        elif ".indexer." in name:
            counts[name] = 1000.0  # first cycle only
        else:
            counts[name] = 1000.0 * (passes if layer in range(26, 54) else 1.0)
    return counts


def test_a_correct_two_pass_imatrix_is_accepted():
    counts = _imatrix(2.0)
    assert sum(".indexer." in name for name in counts) == 3 * 22
    assert lq.imatrix_problems(counts, LAYOUT) == []


def test_an_imatrix_that_never_saw_the_second_pass_is_rejected():
    (problem,) = lq.imatrix_problems(_imatrix(1.0), LAYOUT)
    assert "wrong depth" in problem and "expected 2.00" in problem


# --- the second pass: gates and two-bank attention ---------------------------


class Attention(torch.nn.Module):
    """One causal head that follows HelixLoopedLayer's window contract."""

    def __init__(self, width: int):
        super().__init__()
        self.in_features = width
        self.q, self.k, self.v = (torch.nn.Linear(width, width, bias=False) for _ in range(3))

    def forward(self, x, global_kv=None, window=None):
        q, k, v = (proj(x)[:, None] for proj in (self.q, self.k, self.v))
        blocked = torch.finfo(x.dtype).min
        mask = torch.full((1, 1, x.shape[1], x.shape[1]), blocked).triu(1)
        keys, values = k, v
        if global_kv is not None:
            keys, values, mask = hx.two_bank_view(global_kv, k, v, mask, window)
        out = ((q @ keys.transpose(-1, -2) + mask).softmax(-1) @ values)[:, 0]
        return out, (k, v)


def _layer(loops: int, window: int, width: int = 8) -> hx.HelixLoopedLayer:
    torch.manual_seed(329)
    layer = hx.HelixLoopedLayer(Attention(width), n_loops=loops, residual=False, damp=True, window=window)
    with torch.no_grad():
        for gate in layer.loop_damp_gates:
            gate.proj.weight.normal_()
            gate.proj.bias.normal_()
    return layer


def _upstream(layer, x, loops, window):
    """transformers#52355, one token at a time: first cycle's rows, then the window."""
    first = None
    for cycle in range(loops):
        k, v, q = layer.block.k(x[0]), layer.block.v(x[0]), layer.block.q(x[0])
        rows = []
        for i in range(x.shape[1]):
            if cycle == 0:
                bank = [(k[j], v[j]) for j in range(i + 1)]
            else:
                bank = [(first[0][j], first[1][j]) for j in range(i + 1)]
                bank += [(k[j], v[j]) for j in range(max(0, i + 1 - window), i + 1)]
            share = torch.stack([q[i] @ key for key, _ in bank]).softmax(0)
            rows.append(sum(s * value for s, (_, value) in zip(share, bank)))
        if cycle == 0:
            first = (k, v)
        gate = layer.loop_damp_gates[cycle].proj
        norm = x[0] / x[0].pow(2).mean(-1, keepdim=True).sqrt()
        beta = torch.sigmoid(norm @ gate.weight[0] + gate.bias)[:, None]
        x = (x[0] + beta * (torch.stack(rows) - x[0]))[None]
    return x


@pytest.mark.parametrize(("loops", "window"), [(2, 1), (2, 3), (3, 2), (2, 50)])
def test_the_looped_layer_matches_upstream(loops, window):
    layer, x = _layer(loops, window), torch.randn(1, 7, 8)
    assert torch.allclose(layer(x), _upstream(layer, x, loops, window), atol=1e-5)


def test_later_tokens_never_change_earlier_outputs():
    layer, x = _layer(3, 2), torch.randn(1, 7, 8)
    before = layer(x)
    x[:, 4:] += 5.0
    after = layer(x)
    assert torch.equal(after[:, :4], before[:, :4])
    assert not torch.allclose(after[:, 4:], before[:, 4:])


def test_a_call_leaves_nothing_behind_for_the_next_one():
    a, b = torch.randn(1, 5, 8), torch.randn(1, 3, 8)
    used = _layer(2, 2)
    used(a).sum().backward()
    assert torch.equal(used(b), _layer(2, 2)(b))
    used(b).sum().backward()  # a kept bank would hold the freed graph of the first call


def test_the_checkpoint_has_one_gate_per_cycle():
    gates = [n for n in TENSORS if n.startswith("loop_region_gate_")]
    width, cycles = TEXT["hidden_size"], TEXT["loop_cycles"]
    layer = hx.HelixLoopedLayer(torch.nn.Linear(width, 1), n_loops=cycles, damp=True)
    state = {n: tuple(p.shape) for n, p in layer.named_parameters() if "gate" in n}
    assert len(state) == len(gates) == 2 * cycles
    assert sorted(state.values()) == [(1,)] * cycles + [(1, width)] * cycles
    for gate in layer.loop_damp_gates:
        assert torch.sigmoid(gate.proj.bias).item() == pytest.approx(1 / cycles)


def test_the_gate_mix_follows_the_number_of_loops():
    layer = hx.HelixLoopedLayer(torch.nn.Linear(4, 4), n_loops=4, damp=True)
    assert [round(torch.sigmoid(g.proj.bias).item(), 6) for g in layer.loop_damp_gates] == [0.25] * 4


def test_the_window_counts_the_current_token():
    tokens, window = 200, TEXT["loop_swa_window"]
    kv = (torch.zeros(1, 1, tokens, 1), torch.zeros(1, 1, tokens, 1))
    mask = torch.zeros(1, 1, 1, tokens)  # decoding: one query, the last token
    keys, values, both = hx.two_bank_view(kv, *kv, mask, window)
    assert keys.shape[-2] == values.shape[-2] == both.shape[-1] == 2 * tokens
    seen = (both[0, 0, 0] == 0).nonzero().flatten().tolist()
    assert seen == [*range(tokens), *range(2 * tokens - window, 2 * tokens)]
    assert not mask.any()


def test_decoding_one_token_matches_the_full_pass():
    generator = torch.Generator().manual_seed(1)
    first, own = ((torch.randn(1, 2, 9, 4, generator=generator), torch.randn(1, 2, 9, 4, generator=generator))
                  for _ in range(2))
    causal = torch.full((1, 1, 9, 9), torch.finfo(torch.float32).min).triu(1)
    _, _, full = hx.two_bank_view(first, *own, causal, 3)
    for queries in (1, 4):
        keys, values, last = hx.two_bank_view(first, *own, causal[..., -queries:, :], 3)
        assert torch.equal(last, full[..., -queries:, :])
        assert torch.equal(keys, torch.cat((first[0], own[0]), 2))
        assert torch.equal(values, torch.cat((first[1], own[1]), 2))


@pytest.mark.parametrize("short", ["first", "own"])
def test_banks_over_different_tokens_are_refused(short):
    kv = {name: (torch.zeros(1, 1, 5 - (name == short), 2),) * 2 for name in ("first", "own")}
    with pytest.raises(ValueError, match="5 tokens"):
        hx.two_bank_view(kv["first"], *kv["own"], torch.zeros(1, 1, 1, 5), 2)


def test_an_empty_window_is_refused():
    with pytest.raises(ValueError, match="window"):
        hx.HelixLoopedLayer(Attention(8), n_loops=2, window=0)


# --- expert reuse across the two passes --------------------------------------


def _visits(count: int, experts: int, stride: int) -> torch.Tensor:
    """``count`` visits of one token; stride 0 repeats the experts, a large one never does."""
    return torch.stack([torch.arange(experts)[None] + stride * i for i in range(count)])


def test_routing_monitor_covers_glm_from_full_repeat_to_no_repeat():
    cycles, experts = TEXT["loop_cycles"], TEXT["num_experts_per_tok"]
    monitor = lr.LoopRoutingMonitor(collapse_at=cycles * experts)  # the highest value two passes reach
    for stride in (0, 3, 100):
        monitor.update("layer.26", _visits(cycles, experts, stride))
    report = monitor.report()["layer.26"]
    assert report["histogram"] == {8: 1, 11: 1, 16: 1}
    assert report["collapsed_fraction"] == 1.0
    with pytest.raises(ValueError, match="R >= 2"):
        lr.unique_experts_uR(_visits(1, experts, 0))


def test_routing_monitor_counts_from_the_layers_own_budget():
    monitor = lr.LoopRoutingMonitor(collapse_at=10)
    monitor.update("wide", _visits(3, 10, 0))
    monitor.update("wide", _visits(3, 10, 100))
    report = monitor.report()["wide"]
    assert report["histogram"] == {10: 1, 30: 1}
    assert (report["mean_uR"], report["collapsed_fraction"]) == (20.0, 0.5)


# --- KV bridge ---------------------------------------------------------------


def test_a_kv_bridge_reads_stored_layers_not_execution_slots():
    with pytest.raises(ValueError, match="kv_bridge_tap_layer_ids"):
        _recipe(kv_bridge=True).validate()
    recipe = _recipe(kv_bridge=True, kv_bridge_tap_layer_ids=[60, 77])
    recipe.validate()
    assert recipe.resolved_kv_bridge_tap_layers() == [60, 77]
    assert recipe.resolved_tap_layers() == GLM["drafter"]["aux_hidden_state_layer_ids"]
