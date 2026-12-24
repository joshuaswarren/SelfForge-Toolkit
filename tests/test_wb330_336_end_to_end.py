"""One checkpoint on disk, the shipped YAML files and every command of workbook #330 to #336, in the order a run uses them.

The modules have their own tests. This file checks what lies between them: that a file one command writes is a file the
next one reads, and that the documented commands exist as written.
"""
import json
import re
import shlex
import sys
from pathlib import Path

import pytest
import yaml

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import esc_skip as es  # noqa: E402
import gen7_checkpoint_select as select  # noqa: E402
import gen7_dryrun  # noqa: E402
import gen7_qwen4 as qwen  # noqa: E402
import gen7_recipe  # noqa: E402
import nested_moe as nm  # noqa: E402
import preexec_safety as safety  # noqa: E402
import preexec_safety_eval  # noqa: E402
import sid1_rlvr_guards as sid1  # noqa: E402
import steel_attention_nax_harness as nax  # noqa: E402
from test_nested_moe import E, batch, tiny  # noqa: E402

CONFIG = ROOT / "configs/gen7-selfforge-35b.yaml"


def _printed(capsys):
    return json.loads(capsys.readouterr().out)


def _logp(model, ids):
    logits = model(input_ids=ids).logits[:, :-1].float()
    return logits.log_softmax(-1).gather(-1, ids[:, 1:, None]).squeeze(-1).view(3, 8, -1)


def test_one_checkpoint_and_one_preset_go_through_every_command(tmp_path, capsys):
    assert gen7_dryrun.main(["--config", str(CONFIG)]) == 0
    capsys.readouterr()
    config = gen7_dryrun.load_config(CONFIG)
    preset = config["qwen4_lora"]
    checkpoint = tmp_path / "qwen4"
    tiny("qwen4_moe").save_pretrained(checkpoint)

    # ESC and the LoRA recipe read the same config.json and see the same layers.
    assert es.main(["plan", "--config", str(checkpoint / "config.json")]) == 0
    plan = _printed(capsys)
    layout = json.loads((checkpoint / "config.json").read_text())
    assert (plan["modules"], plan["hidden"]) == (layout["num_hidden_layers"], layout["hidden_size"])
    tasks = tmp_path / "tasks.jsonl"
    tasks.write_text(json.dumps({"task_id": "a", "base_passes": dict.fromkeys(qwen.EFFORTS, 1)}) + "\n")
    assert gen7_recipe.main(["--qwen4", "compression", "--model", str(checkpoint), "--tasks", str(tasks)]) == 0
    recipe = _printed(capsys)
    assert [int(re.search(r"layers\.(\d+)\.", t)[1]) for t in recipe["targets"][::4]] == [1]  # its one full-attention layer
    assert [pool["budgets"] for pool in recipe["rollouts"]] == list(preset["compression"]["budgets"].values())

    # The nested order is worked out on one copy of the checkpoint and used on another one.
    order_file = tmp_path / "order.json"
    order_file.write_text(nm.order_model(tiny("qwen4_moe"), [batch(), batch(3)], (E, 4)).to_json())
    model = transformers.AutoModelForCausalLM.from_pretrained(checkpoint, dtype=torch.float32).eval().requires_grad_(False)
    order = nm.NestedOrder.from_json(order_file.read_text(), layers=len(nm.moe_blocks(model)), experts=E)

    # One multi-effort step trains the ESC of a model that routes within the small budget.
    ids = torch.randint(5, 30, (24, 7), generator=torch.Generator().manual_seed(0))
    esc = es.attach(model)
    assert esc.plan.summary() == plan
    mask = torch.ones(3, 8, 6, dtype=torch.bool)
    passed, tools = torch.arange(24).view(3, 8) % 3 > 0, torch.zeros(3, 8, dtype=torch.long)
    with nm.restrict_routing(model, order.pools(4)):
        with esc.disabled(), torch.no_grad():
            old = _logp(model, ids)
        logp = _logp(model, ids)
        assert torch.equal(logp, old)  # zero-init, so the policy is the model that rolled out
        qwen.grpo_loss(preset, "compression", logp, old, mask, passed, tools, step_tokens=[48, 48, 48]).backward()
        assert esc.alpha.grad.abs().sum() > 0 and all(p.grad is None for p in model.parameters())
        with torch.no_grad():
            esc.alpha.sub_(esc.alpha.grad)
            trained = _logp(model, ids)
    assert not torch.equal(trained, old)

    # Saved and attached again, the ESC gives the same policy.
    esc.save(tmp_path / "esc")
    esc.remove()
    loaded = es.load(model, tmp_path / "esc")
    with nm.restrict_routing(model, order.pools(4)), torch.no_grad():
        assert torch.equal(_logp(model, ids), trained)
    loaded.remove()

    # The selector reads the solve CDF at the token budgets the preset trained with.
    budgets = [pool["budgets"][0] for pool in recipe["rollouts"]]
    attempts = tmp_path / "evals.jsonl"
    attempts.write_text("\n".join(json.dumps({
        "policy": policy, "benchmark": "tb", "effort": pool["chat_template_kwargs"]["reasoning_effort"],
        "task_id": f"t{t}", "attempt": a, "solved": True, "output_tokens": int(share * pool["budgets"][0]), "tool_calls": calls})
        for policy, share, calls in (("base", 1, 9), ("step-10", 0.5, 5)) for pool in recipe["rollouts"]
        for t in range(4) for a in range(3)))
    assert select.main(["--mode", recipe["mode"], "--attempts", str(attempts), "--budgets", *map(str, budgets)]) == 0
    report = _printed(capsys)
    assert report["chosen"] == "step-10"
    curves = report["candidates"]["step-10"]["budget_curves"]["tb"]
    for effort, budget in zip(qwen.EFFORTS, budgets):
        assert curves[effort]["base"]["solved_within"][str(budget)] == 1.0  # a budget includes its last token


def test_the_example_window_plan_fits_the_kernels_the_harness_checks():
    """The YAML names the window, the guard maps it to layers, and MLX's kernels must take that window."""
    raw = yaml.safe_load((ROOT / "configs/hybrid-swa-3l2g.example.yaml").read_text())["hybrid_swa"]
    plan = sid1.hybrid_swa_from_dict(raw)
    layers = gen7_dryrun.dflash._recipe_for_target("selfforge-35b").verifier_num_hidden_layers
    modes = sid1.attention_modes_for_stack(layers, plan)
    assert len(modes) == layers and modes[-1] == "global" and modes.count("swa") == 3 * layers // 5
    cases = [nax.Case(length, length, *nax.BLOCK_SIZES["nax"], causal, plan.swa_window, "per_flag")
             for length in (plan.swa_window, plan.swa_window + 1) for causal in (False, True)]
    report = nax.sweep(cases)
    assert report.ok and report.cases == 4


# ---- the documented commands ----------------------------------------------------------------

MAINS = {"esc_skip": es.main, "gen7_recipe": gen7_recipe.main, "gen7_checkpoint_select": select.main,
         "gen7_dryrun": gen7_dryrun.main, "preexec_safety": safety.main, "preexec_safety_eval": preexec_safety_eval.main,
         "steel_attention_nax_harness": nax.main}
DOCS = ("esc-embedding-skip", "gated-erl-gen7", "nested-moe-ordering", "wb335-swa-nax-audit", "wb336-preexec-safety")


def _documented():
    for doc in DOCS:
        text = (ROOT / f"docs/{doc}.md").read_text().replace("\\\n", " ")
        for script, rest in re.findall(r"python3? scripts/(\w+)\.py([^`|#>\n]*)", text):
            if script in MAINS:
                yield script, rest.strip()


def test_every_documented_flag_exists_and_no_documented_command_trips_a_safety_rule(capsys):
    commands = sorted(set(_documented()))
    assert {script for script, _ in commands} >= {"esc_skip", "gen7_recipe", "gen7_checkpoint_select", "preexec_safety"}
    for script, rest in commands:
        words = shlex.split(rest)
        sub = [w for w in words[:1] if script == "esc_skip"]
        with pytest.raises(SystemExit) as stop:
            MAINS[script]([*sub, "--help"])
        known = set(re.findall(r"--[a-z][a-z0-9-]*", capsys.readouterr().out))
        assert stop.value.code == 0
        assert {w for w in words if w.startswith("--")} <= known, f"{script} {rest}"
        assert safety.rule_hits(f"python3 scripts/{script}.py {rest}", safety.RepoFacts()) == []
