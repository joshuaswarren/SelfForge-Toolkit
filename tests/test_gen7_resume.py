"""Stop a Gen-7 run, read everything back from disk and go on (workbook #330, #331, #333, #335).

The policy is what a run can have at once: the Qwen4 LoRA, an ESC and a nested expert budget. The run that stopped has to
end on the same bits as the one that did not, and a file that is not this run's checkpoint has to be refused.
"""
import json
import sys
from pathlib import Path

import pytest
import yaml

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
pytest.importorskip("peft")
from safetensors.torch import load_file, save_file  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import esc_skip as es  # noqa: E402
import gated_erl  # noqa: E402
import gen7_qwen4 as qwen  # noqa: E402
import gen7_recipe  # noqa: E402
import nested_moe as nm  # noqa: E402
import sid1_rlvr_guards as sid1  # noqa: E402
from gen7_dryrun import load_config  # noqa: E402
from test_nested_moe import E, batch, tiny  # noqa: E402

CFG = load_config(ROOT / "configs/gen7-selfforge-35b.yaml")["qwen4_lora"]


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    """The base checkpoint and the expert order, as files."""
    out = tmp_path_factory.mktemp("run")
    model = tiny("qwen4_moe")
    model.save_pretrained(out / "base")
    (out / "order.json").write_text(nm.order_model(model, [batch(), batch(3)], (E, 4)).to_json())
    return out


def _base(run, dtype=torch.float32):
    # PyTorch's grouped_mm has no bfloat16 path for rows this short on the CPU.
    return transformers.AutoModelForCausalLM.from_pretrained(run / "base", dtype=dtype, experts_implementation="eager").eval()


def _train(run, steps, optimizer, dtype, *, resume=None, save=None):
    base = _base(run, dtype)
    order = nm.NestedOrder.from_json((run / "order.json").read_text(), layers=len(nm.moe_blocks(base)), experts=E)
    torch.manual_seed(0)
    esc = es.load(base, resume / "esc") if resume else es.attach(base)
    policy = (qwen.load(base, CFG, resume / "lora") if resume else qwen.attach(base, CFG)).eval()
    params = [*(p for p in policy.parameters() if p.requires_grad), *esc.parameters()]
    opt = (torch.optim.AdamW(params, lr=1e-2) if optimizer == "adamw" else
           gated_erl.build_optimizer(params, gated_erl.Gen8TrainerConfig(learning_rate=1e-2)))
    if resume:
        opt.load_state_dict(torch.load(resume / "optimizer.pt", weights_only=True))
    for step in steps:
        rng = torch.Generator().manual_seed(step)
        ids = torch.randint(5, 30, (24, 7), generator=rng)
        passed = torch.rand(3, 8, generator=rng) > 0.4
        with nm.restrict_routing(policy, order.pools(order.budgets[step % 2])):
            logits = policy(input_ids=ids).logits[:, :-1].float()
            logp = logits.log_softmax(-1).gather(-1, ids[:, 1:, None]).view(3, 8, -1)
            opt.zero_grad()
            qwen.grpo_loss(CFG, "compression", logp, logp.detach(), torch.ones_like(logp, dtype=torch.bool), passed,
                           torch.zeros(3, 8, dtype=torch.long)).backward()
        opt.step()
    if save:
        policy.save_pretrained(save / "lora")
        esc.save(save / "esc")
        torch.save(opt.state_dict(), save / "optimizer.pt")
    return [p.detach().clone() for p in params]


@pytest.mark.parametrize("optimizer, dtype", [("adamw", torch.float32), ("gen8", torch.float32), ("gen8", torch.bfloat16)])
def test_a_run_that_stopped_ends_on_the_same_bits(run, tmp_path, optimizer, dtype):
    start = _train(run, [], optimizer, dtype)
    whole = _train(run, range(4), optimizer, dtype)
    _train(run, range(2), optimizer, dtype, save=tmp_path)
    resumed = _train(run, range(2, 4), optimizer, dtype, resume=tmp_path)
    assert len(whole) == 8 + 3  # the LoRA pairs of one attention layer, and alpha, gain and scale of the ESC
    assert all(torch.equal(a, b) for a, b in zip(whole, resumed, strict=True))
    assert not any(torch.equal(a, b) for a, b in zip(whole, start, strict=True))


# ---- an adapter that is not this run's ------------------------------------------------------

@pytest.fixture(scope="module")
def adapter(run):
    policy = qwen.attach(_base(run), CFG)
    with torch.no_grad():
        for p in policy.parameters():
            if p.requires_grad:
                p.normal_()
    policy.save_pretrained(run / "lora")
    return run / "lora"


def _tensors(edit):
    def change(out):
        file = str(out / "adapter_model.safetensors")
        state = load_file(file)
        save_file(edit(state), file, metadata={"format": "pt"})
    return change


def _config(**values):
    def change(out):
        file = out / "adapter_config.json"
        file.write_text(json.dumps(json.loads(file.read_text()) | values))
    return change


def _first(state, value):
    name = next(iter(state))
    return state | {name: value(state[name])}


WRONG = {
    # PEFT warns about these two and trains a fresh adapter in place of the saved one.
    "a-tensor-is-missing": (_tensors(lambda s: dict(list(s.items())[1:])), "missing .*lora_A"),
    "names-of-another-layout": (_tensors(lambda s: {k.replace("model.layers", "model.language_model.layers"): t
                                                    for k, t in s.items()}), "language_model"),
    # It takes the rest without a word.
    "one-nan": (_tensors(lambda s: _first(s, lambda t: t.index_fill(1, torch.tensor([0]), float("nan")))), "not finite"),
    "past-float32": (_tensors(lambda s: _first(s, lambda t: torch.full_like(t, 1e300, dtype=torch.float64))), "not finite"),
    "whole-numbers": (_tensors(lambda s: _first(s, lambda t: t.to(torch.int32))), "torch.int32"),
    "another-alpha": (_config(lora_alpha=32), "lora_alpha"),
    "rslora": (_config(use_rslora=True), "use_rslora"),
    "dropout": (_config(lora_dropout=0.5), "lora_dropout"),
    "a-scale-per-layer": (_config(alpha_pattern={"q_proj": 8}), "alpha_pattern"),
    "a-field-of-a-newer-peft": (_config(rescale_everything=2), "rescale_everything"),
    "another-rank": (_tensors(lambda s: _first(s, lambda t: t[:8])), r"\(8, 16\)"),
    "no-config": (lambda out: (out / "adapter_config.json").unlink(), "adapter_config.json"),
    "config-is-a-list": (lambda out: (out / "adapter_config.json").write_text("[]"), "adapter_config.json"),
    "cut-short": (lambda out: (out / "adapter_model.safetensors").write_bytes(
        (out / "adapter_model.safetensors").read_bytes()[:-40]), "cannot read"),
    "no-tensors": (lambda out: (out / "adapter_model.safetensors").unlink(), "cannot read"),
}


@pytest.mark.parametrize("case", WRONG)
def test_an_adapter_that_is_not_this_runs_is_refused_and_the_model_is_untouched(run, adapter, tmp_path, case):
    change, reason = WRONG[case]
    out = tmp_path / "lora"
    out.mkdir()
    for file in ("adapter_config.json", "adapter_model.safetensors"):
        (out / file).write_bytes((adapter / file).read_bytes())
    change(out)
    model = _base(run)
    before = list(model.state_dict())
    with pytest.raises(ValueError, match=reason):
        qwen.load(model, CFG, out)
    assert list(model.state_dict()) == before and all(p.requires_grad for p in model.parameters())


def test_a_loaded_adapter_trains_what_a_fresh_one_trains(run, adapter):
    fresh, loaded = qwen.attach(_base(run), CFG), qwen.load(_base(run), CFG, str(adapter))
    names = [{n for n, p in m.named_parameters() if p.requires_grad} for m in (fresh, loaded)]
    assert names[0] == names[1]
    saved = load_file(str(adapter / "adapter_model.safetensors"))
    assert all(torch.equal(p, saved[n.replace(".default", "")]) for n, p in loaded.named_parameters() if p.requires_grad)


def test_the_adapter_the_recipe_writes_loads(run, tmp_path, capsys):
    tasks = tmp_path / "tasks.jsonl"
    tasks.write_text('{"task_id": "a"}\n')
    assert gen7_recipe.main(["--qwen4", "compression", "--model", str(run / "base"), "--tasks", str(tasks),
                             "--out", str(tmp_path / "initial")]) == 0
    written = Path(json.loads(capsys.readouterr().out)["initial_adapter"])
    policy = qwen.load(_base(run), CFG, written)
    assert all(not p.any() for n, p in policy.named_parameters() if "lora_B" in n)


# ---- the other files a run goes on from -----------------------------------------------------

def test_a_task_file_cut_short_is_refused_by_its_line(run, tmp_path, capsys):
    tasks = tmp_path / "tasks.jsonl"
    tasks.write_text('{"task_id": "a"}\n\n{"task_id": "b"}\n{"task_')
    with pytest.raises(SystemExit) as stop:
        gen7_recipe.main(["--qwen4", "compression", "--model", str(run / "base"), "--tasks", str(tasks)])
    assert stop.value.code == 2 and f"{tasks}: line 4 is not JSON" in capsys.readouterr().err


def test_the_window_in_a_receipt_is_a_config_again():
    raw = yaml.safe_load((ROOT / "configs/hybrid-swa-3l2g.example.yaml").read_text())["hybrid_swa"]
    plan = sid1.hybrid_swa_from_dict(raw)
    written = json.loads(json.dumps(vars(plan)))
    assert sid1.hybrid_swa_from_dict(written) == plan
    assert sid1.attention_modes_for_stack(40, sid1.hybrid_swa_from_dict(written)) == sid1.attention_modes_for_stack(40, plan)
