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
