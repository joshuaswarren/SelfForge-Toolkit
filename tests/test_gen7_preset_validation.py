"""The Qwen4 training preset is refused before a run if a number in it cannot be meant."""
import copy
import json
import math
import sys
from pathlib import Path

import pytest
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import gen7_qwen4 as qwen  # noqa: E402
import gen7_recipe as recipe  # noqa: E402
from gen7_dryrun import load_config, validate_config  # noqa: E402

CONFIG = ROOT / "configs/gen7-selfforge-35b.yaml"


def edited(edit):
    config = load_config(CONFIG)
    edit(config["qwen4_lora"])
    return config


def budgets(mode, **changes):
    return lambda preset: preset[mode]["budgets"].update(changes)


BAD = {
    # YAML reads 2e-5 as text: a float needs the dot.
    "lr-as-text": (lambda p: p.update(yaml.safe_load("lr: 2e-5")), "lr"),
    "lr-zero": (lambda p: p.update(lr=0.0), "lr"),
    "lr-negative": (lambda p: p.update(lr=-2e-5), "lr"),
    "lr-nan": (lambda p: p.update(lr=math.nan), "lr"),
    "lr-inf": (lambda p: p.update(lr=math.inf), "lr"),
    "lr-true": (lambda p: p.update(lr=True), "lr"),
    "lr-missing": (lambda p: p.pop("lr"), "lr"),
    "steps-zero": (lambda p: p["compression"].update(steps=0), "compression needs steps"),
    "steps-as-text": (lambda p: p["capability"].update(steps="150"), "capability needs steps"),
    "steps-true": (lambda p: p["capability"].update(steps=True), "capability needs steps"),
    "steps-missing": (lambda p: p["compression"].pop("steps"), "compression needs steps"),
    "efforts-reversed": (budgets("compression", low=[32768, 30], xhigh=[8192, 30]), "compression budgets"),
    "xhigh-tokens-below-high": (budgets("capability", xhigh=[12287, 21]), "capability budgets"),
    "fewer-tools-at-xhigh": (budgets("capability", xhigh=[24576, 14]), "capability budgets"),
    "tokens-and-tools-swapped": (
        budgets("compression", low=[30, 8192], high=[30, 16384], xhigh=[30, 32768]), "compression budgets"),
    # The wrong shape, not the wrong number: these were an AttributeError, a TypeError or a bare KeyError,
    # which the dry run does not report and the recipe shows as a traceback or as "'rank'".
    "mode-left-empty": (lambda p: p.update(yaml.safe_load("capability:")), "capability needs positive token"),
    "mode-as-text": (lambda p: p.update(compression="baseline"), "compression needs positive token"),
    "budgets-as-a-list-of-efforts": (
        lambda p: p["compression"].update(budgets=list(qwen.EFFORTS)), "compression needs positive token"),
    "budgets-left-empty": (lambda p: p["capability"].update(budgets=None), "capability needs positive token"),
    "budgets-missing": (lambda p: p["compression"].pop("budgets"), "compression needs positive token"),
    "pair-as-a-number": (budgets("capability", low=8192), "capability needs positive token"),
    "pair-as-text": (budgets("compression", high="16384, 30"), "compression needs positive token"),
    "rank-missing": (lambda p: p.pop("rank"), "rank 32, alpha 64"),
    "group-size-missing": (lambda p: p.pop("group_size"), "rank 32, alpha 64"),
    "cap-missing": (lambda p: p.pop("effort_weight_cap"), "effort_weight_cap"),
    # 32.0 == 32, so these passed: the LoRA layer then fails on a float size, and the plan asked for 8.0 samples.
    "rank-as-a-float": (lambda p: p.update(rank=32.0), "rank 32, alpha 64"),
    "alpha-as-a-float": (lambda p: p.update(alpha=64.0), "rank 32, alpha 64"),
    "group-size-as-a-float": (lambda p: p.update(group_size=8.0), "rank 32, alpha 64"),
    # The first raised OverflowError, which the dry run does not catch. The second passed and failed in the loss.
    "cap-past-any-float": (lambda p: p.update(effort_weight_cap=10 ** 400), "effort_weight_cap"),
    "cap-past-float32": (lambda p: p.update(effort_weight_cap=1e300), "effort_weight_cap"),
    # Passed, and the first loss of the run could not put it in a tensor.
    "tokens-past-int64": (budgets("compression", xhigh=[2 ** 63, 30]), "compression needs positive token"),
}


@pytest.mark.parametrize("case", BAD)
def test_a_bad_preset_fails_the_dry_run_and_the_plan(case, tmp_path, capsys):
    edit, reason = BAD[case]
    config = edited(edit)
    with pytest.raises(ValueError, match=reason):
        qwen.validate(config["qwen4_lora"])
    failures = []
    validate_config(copy.deepcopy(config), failures)
    assert len(failures) == 1 and failures[0].startswith("qwen4_lora") and reason in failures[0]

    # The command that starts a run refuses it too, before it reads a model.
    bad, tasks = tmp_path / "gen7.yaml", tmp_path / "tasks.jsonl"
    bad.write_text(yaml.safe_dump(config))
    tasks.write_text(json.dumps({"task_id": "a", "base_passes": dict.fromkeys(qwen.EFFORTS, 1)}) + "\n")
    capsys.readouterr()
    with pytest.raises(SystemExit) as stop:
        recipe.main(["--qwen4", "compression", "--config", str(bad), "--model", str(tmp_path), "--tasks", str(tasks)])
    assert stop.value.code == 2 and reason in capsys.readouterr().err


@pytest.mark.parametrize("preset", [None, [], "rank: 32", 32])
def test_a_preset_that_is_not_a_mapping_is_refused_by_name(preset):
    with pytest.raises(ValueError, match="must be a mapping"):
        qwen.validate(preset)
    config = load_config(CONFIG) | {"qwen4_lora": preset}
    failures = []
    validate_config(config, failures)
    assert len(failures) == 1 and "must be a mapping" in failures[0]


@pytest.mark.parametrize("rows, reason", [
    ([{"task_id": "a", "base_passes": None}], "a: expected base_passes.low"),
    ([{"task_id": "a", "base_passes": [1, 1, 1]}], "a: expected base_passes.low"),
    ([{"task_id": "a", "base_passes": {"low": 1, "high": True, "xhigh": 1}}], "a: expected base_passes.high"),
    ([{"task_id": "a"}], "a: expected base_passes.low"),
    (["a"], "unique string task_id"),
    ([None], "unique string task_id"),
    ([{"task_id": ["a"]}], "unique string task_id"),
    ([{"task_id": 7}], "unique string task_id"),
    ([{"task_id": ""}], "unique string task_id"),
    ([{"task_id": "a", "base_passes": dict.fromkeys(qwen.EFFORTS, 1)}] * 2, "unique string task_id"),
], ids=lambda value: None if isinstance(value, str) else json.dumps(value)[:40])
def test_a_task_row_of_the_wrong_shape_is_refused_by_name(rows, reason, tmp_path, capsys):
    """`base_passes: null` was an AttributeError and a list id a TypeError: tracebacks from the command."""
    preset = load_config(CONFIG)["qwen4_lora"]
    with pytest.raises(ValueError, match=reason):
        qwen.rollout_plan(preset, "capability", rows, 1)
    tasks = tmp_path / "tasks.jsonl"
    tasks.write_text("".join(json.dumps(row) + "\n" for row in rows))
    capsys.readouterr()
    with pytest.raises(SystemExit) as stop:
        recipe.main(["--qwen4", "capability", "--model", str(tmp_path), "--tasks", str(tasks)])
    assert stop.value.code == 2 and reason in capsys.readouterr().err


def test_compression_plans_every_task_without_prior_results():
    preset = load_config(CONFIG)["qwen4_lora"]
    plan = qwen.rollout_plan(preset, "compression", [{"task_id": "b"}, {"task_id": "a", "base_passes": None}], 1)
    assert [step["task_ids"] for step in plan] == [["a", "b"]] * len(qwen.EFFORTS)


@pytest.mark.parametrize("text", [None, [], "qwen4_moe_text", 4])
def test_a_text_config_that_is_not_a_mapping_is_refused_by_name(text):
    config = {"model_type": "qwen4_moe", "text_config": text}
    for read in (qwen.targets, qwen.qsa_geometry):
        with pytest.raises(ValueError, match="text_config must be a mapping"):
            read(config)


def test_the_loss_names_an_unknown_mode_and_a_preset_without_a_cap():
    """Both were a bare KeyError. A preset written before #331 has no `effort_weight_cap`."""
    preset = load_config(CONFIG)["qwen4_lora"]
    group, length = preset["group_size"], 4
    logp = torch.full((len(qwen.EFFORTS), group, length), -1.0)
    mask = torch.ones_like(logp, dtype=torch.bool)
    passed = torch.arange(group).expand(len(qwen.EFFORTS), -1) % 2 == 0
    tools = torch.ones(len(qwen.EFFORTS), group)
    assert torch.isfinite(qwen.grpo_loss(preset, "capability", logp, logp, mask, passed, tools))
    for mode in ("capabilty", "budgets", None):
        with pytest.raises(ValueError, match="unknown Qwen4 mode"):
            qwen.grpo_loss(preset, mode, logp, logp, mask, passed, tools)
        with pytest.raises(ValueError, match="unknown Qwen4 mode"):
            qwen.rewards(preset, mode, passed, mask.sum(-1), tools)
    old = {key: value for key, value in preset.items() if key != "effort_weight_cap"}
    with pytest.raises(ValueError, match="effort_weight_cap must be a number"):
        qwen.grpo_loss(old, "capability", logp, logp, mask, passed, tools)


def test_the_shipped_preset_and_harmless_variants_pass():
    for edit in (lambda p: None, lambda p: p.update(lr=1e-4), lambda p: p["compression"].update(steps=1),
                 # The same budget at two efforts is the released tool budget, and allowed for tokens.
                 budgets("compression", high=[8192, 30])):
        failures = []
        validate_config(edited(edit), failures)
        assert failures == []


@pytest.mark.parametrize("mode", qwen.MODES)
def test_the_weight_cap_only_acts_on_an_effort_that_lost_rollouts(mode):
    preset = load_config(CONFIG)["qwen4_lora"]
    cap = preset["effort_weight_cap"]
    full = torch.tensor([preset[mode]["budgets"][e][0] for e in qwen.EFFORTS]) * preset["group_size"]
    # With rollouts as long as their budgets, every effort gets its full third of the loss.
    share = qwen.effort_weights(full, cap) * full / full.sum()
    torch.testing.assert_close(share, torch.full((3,), 1 / 3))
    # The cap starts below a share of 1 / (3 * cap) of the step's tokens: one ninth.
    for low, capped in ((full[1:].sum() / 7.9, False), (full[1:].sum() / 8.1, True)):
        tokens = torch.stack([low, *full[1:].float()])
        weight = qwen.effort_weights(tokens, cap)[0]
        assert (weight == cap) == capped and weight <= cap
