"""Tests for the locked HelixLoop / CrossDLM ablation topology."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
torch = pytest.importorskip("torch")

import gen6_rl_dryrun as dr
import loop_topology as lt
import lt2


def test_locked_topology_is_k_k_k_with_the_core_looped_twice():
    assert lt.layers(3) == {"n_loops": 2, "prelude_layers": 3, "core_layers": 3, "coda_layers": 3}
    assert lt.unrolled_layers(1) == 4 and lt.unrolled_layers(3) == 12
    assert lt.signature(**lt.layers(1)) == lt.signature(**lt.layers(5)) == {
        "n_loops": 2, "ratio": [1, 1, 1]}
    with pytest.raises(ValueError):
        lt.layers(0)


def test_every_layer_runs_the_locked_number_of_times():
    plain, gated = lt.ablation_pair(vocab_size=30, d_model=16, n_heads=2, k=2, max_len=16)
    for model in (plain, gated):
        calls = {}
        named = {"prelude": model.prelude.blocks, "core": model.looped.block.blocks,
                 "coda": model.coda.blocks}
        for part, blocks in named.items():
            assert len(blocks) == 2
            for i, block in enumerate(blocks):
                block.register_forward_hook(
                    lambda *_a, key=(part, i): calls.update({key: calls.get(key, 0) + 1}))
        model(torch.randint(0, 30, (1, 8)))
        assert {part: n for (part, _), n in calls.items()} == {"prelude": 1, "core": 2, "coda": 1}


def test_the_gate_is_the_only_difference_in_the_pair():
    plain, gated = lt.ablation_pair(vocab_size=30, d_model=16, n_heads=2, max_len=16)
    extra = set(gated.state_dict()) - set(plain.state_dict())
    assert extra == {"looped.gate.proj.weight", "looped.gate.proj.bias"}
    assert set(plain.state_dict()) <= set(gated.state_dict())


def test_default_hybrid_is_unchanged_without_prelude_or_coda():
    model = lt2.LoopedTransformerHybrid(vocab_size=30, d_model=16, n_heads=2)
    assert not any(k.startswith(("prelude.", "coda.")) for k in model.state_dict())
    assert "looped.block.ln1.weight" in model.state_dict()


def _dryrun(tmp_path, *extra):
    rec = {"schema": "gen5-task/1", "task_id": "t/1", "family": "multiharness",
           "split": "train", "validated": True, "source": "fixture",
           "prompt": [{"role": "user", "content": "solve"}],
           "verifier": {"kind": "harbor", "reward_kinds": ["test_execution"]},
           "rollouts": {"n": 4, "zero_variance": False}}
    prompts, report = tmp_path / "p.jsonl", tmp_path / "r.json"
    prompts.write_text(json.dumps(rec) + "\n")
    rc = dr.main(["--prompts", str(prompts), "--report", str(report), "--crossdlm", *extra])
    return rc, json.loads(report.read_text())["modules"]["lt2"]


def test_crossdlm_leg_uses_and_records_the_locked_topology(tmp_path):
    rc, rep = _dryrun(tmp_path)
    assert rc == 0
    assert rep["topology"] == {"n_loops": 2, "ratio": [1, 1, 1]} and rep["topology_locked"]


def test_changing_the_loop_count_needs_the_explicit_unlock(tmp_path):
    with pytest.raises(SystemExit):
        dr.main(["--prompts", str(tmp_path / "p.jsonl"), "--crossdlm", "--lt2-loops", "4"])
    rc, rep = _dryrun(tmp_path, "--lt2-loops", "4", "--unlock-loop-topology")
    assert rc == 0
    assert rep["topology"] == {"n_loops": 4, "ratio": [0, 1, 0]} and not rep["topology_locked"]
