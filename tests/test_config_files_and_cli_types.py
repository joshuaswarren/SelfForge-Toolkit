"""Every config file parses, and the trainer's argument types refuse what they must (WB #330/#331/#333/#338).

No torch here: the trainer imports torch lazily, so its argument validators and the
configs/ directory can be checked on any host in seconds.
"""
import argparse
import json
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import train_gguf_unsloth as t  # noqa: E402

CONFIGS = sorted(p for p in (ROOT / "configs").iterdir() if p.suffix in (".json", ".yaml", ".yml"))


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.name)
def test_every_config_file_parses_to_a_mapping(path):
    """A config that its consumer cannot read must fail here, not in the middle of a run."""
    text = path.read_text()
    data = json.loads(text) if path.suffix == ".json" else yaml.safe_load(text)
    assert isinstance(data, dict) and data, f"{path.name}: not a mapping with keys"


def test_count_refuses_zero_and_negative():
    for text in ("0", "-1", "-12"):
        with pytest.raises(argparse.ArgumentTypeError, match="not at least 1"):
            t._count(text)
    assert t._count("16") == 16


def test_steps_keeps_minus_one_as_no_limit_and_refuses_the_rest():
    assert t._steps("-1") == -1
    for text in ("0", "-2"):
        with pytest.raises(argparse.ArgumentTypeError, match="not at least 1"):
            t._steps(text)
    assert t._steps("150") == 150


def test_positive_refuses_zero_nan_and_both_infinities():
    for text in ("0", "0.0", "-2e-4", "nan", "inf", "-inf", "1e309"):
        with pytest.raises(argparse.ArgumentTypeError, match="not a positive number"):
            t._positive(text)
    assert t._positive("2e-4") == 2e-4


def test_lora_targets_for_the_three_modes_and_no_fourth():
    assert "q_proj" in t.lora_target_modules("attention")
    assert "in_proj_qkv" in t.lora_target_modules("all")
    with pytest.raises(ValueError, match="unknown --lora-mode"):
        t.lora_target_modules("mlp")


def test_resolve_lora_refuses_attention_rank_drift_directly():
    with pytest.raises(ValueError, match="rank-32 recipe"):
        t.resolve_lora("attention", 16, 64)
    targets, r, alpha = t.resolve_lora("attention", None, None)
    assert (r, alpha) == t.ATTENTION_LORA
