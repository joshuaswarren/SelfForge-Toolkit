"""Offline CLI checks with tiny local PEFT directories."""
import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))


def adapter(path, *, rank=1, alpha=1, **changes):
    path.mkdir(parents=True)
    config = dict(peft_type="LORA", base_model_name_or_path="tiny", r=rank, lora_alpha=alpha)
    config.update(changes)
    (path / "adapter_config.json").write_text(json.dumps(config))
    save_file({"q.lora_A.weight": torch.ones(rank, 2), "q.lora_B.weight": torch.ones(2, rank)},
              path / "adapter_model.safetensors")
    return path


@pytest.fixture
def parents(tmp_path):
    return (adapter(tmp_path / "sft", alpha=2), adapter(tmp_path / "rl" / "checkpoint-10", rank=2, alpha=4),
            adapter(tmp_path / "rl" / "checkpoint-2", alpha=3))


def test_discover_plan_and_build_same_recipes(parents, tmp_path):
    sft, last, first = parents
    (first.parent / "logs").mkdir()
    args = ["--sft", str(sft), "--rl-root", str(first.parent), "--seed", "19"]
    run = subprocess.run([sys.executable, str(SCRIPTS / "lora_merge_plan.py"), *args],
                         cwd=tmp_path, capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    plan = json.loads(run.stdout)
    assert [p["path"] for p in plan["parents"]] == list(map(str, (sft, first, last)))
    assert [(p["r"], p["lora_alpha"]) for p in plan["parents"]] == [(1, 2), (1, 3), (2, 4)]
    ties, dare = plan["candidates"]
    assert ties["method"] == "ties" and ties["params"] == {"w_sft": 0.8, "density": 0.35}
    assert dare["method"] == "dare_ties" and dare["params"] == {
        "w_sft": 0.8, "density": 0.4, "drop_rate": 0.5, "seed": 19}
    for recipe in (ties, dare):
        assert recipe["weights"] == pytest.approx([0.8, 0.1, 0.1])
    assert set(tmp_path.iterdir()) == {sft, first.parent}

    import lora_merge_plan as cli
    import soup_grid_eval

    grid = tmp_path / "grid"
    assert cli.main([*args, "--build-dir", str(grid)]) == 0
    assert json.loads((grid / "merge_plan.json").read_text()) == plan
    assert [a["name"] for a in soup_grid_eval.discover_adapters(grid)] == [ties["name"], dare["name"]]
    state = load_file(grid / ties["name"] / "adapter_model.safetensors")
    delta = 2 * state["q.lora_B.weight"] @ state["q.lora_A.weight"]
    torch.testing.assert_close(delta, torch.full((2, 2), 2.3))


def test_explicit_order_grid_clamps_floor_without_duplicate_candidates(parents, capsys):
    import lora_merge_plan as cli

    sft, last, first = parents
    args = ["--sft", str(sft), "--rl", str(last), "--rl", str(first),
            "--density", "0.1", "--density", "0.3", "--density", "0.301",
            "--w-sft", "0.75", "--w-sft", "0.9", "--drop-rate", "0.2", "--drop-rate", "0.7"]
    assert cli.main(args) == 0
    plan = json.loads(capsys.readouterr().out)
    assert [p["path"] for p in plan["parents"]] == list(map(str, parents))
    assert plan["requested_densities"] == [0.1, 0.3, 0.301]
    rows = plan["candidates"]
    assert len({r["name"] for r in rows}) == len(rows) == 12
    assert {r["params"]["density"] for r in rows} == {0.3, 0.301}
    assert {r["params"].get("drop_rate") for r in rows} == {None, 0.2, 0.7}
    for row in rows:
        w = row["params"]["w_sft"]
        assert row["weights"] == pytest.approx([w, (1 - w) / 2, (1 - w) / 2])


@pytest.mark.parametrize("option,value", [
    ("--w-sft", "0"), ("--w-sft", "1"), ("--w-sft", "nan"), ("--density", "0"),
    ("--density", "1.1"), ("--drop-rate", "1"), ("--drop-rate", "-0.1"),
    ("--drop-rate", "inf"), ("--seed", "-1"), ("--seed", str(2**64)),
])
def test_invalid_grid_is_not_built(option, value, parents, tmp_path, capsys):
    import lora_merge_plan as cli

    sft, rl, _ = parents
    out = tmp_path / "out"
    with pytest.raises(SystemExit) as exc:
        cli.main(["--sft", str(sft), "--rl", str(rl), option, value, "--build-dir", str(out)])
    assert exc.value.code == 2 and option in capsys.readouterr().err
    assert not out.exists()


@pytest.mark.parametrize("change,reason", [
    ({"r": True}, "rank"), ({"r": 0}, "rank"), ({"lora_alpha": False}, "alpha"),
    ({"lora_alpha": -1}, "alpha"), ({"lora_alpha": float("nan")}, "finite"),
    ({"use_dora": True}, "use_dora"), ({"rank_pattern": {"q": 3}}, "rank_pattern"),
    ({"base_model_name_or_path": "other"}, "base"), ({"fan_in_fan_out": True}, "fan_in_fan_out"),
    ({"revision": "another-commit"}, "revision"), ({"revision": 1}, "revision"),
    ({"modules_to_save": ["lm_head"]}, "modules_to_save"),
])
def test_invalid_parent_config(change, reason, tmp_path, capsys):
    import lora_merge_plan as cli

    sft, rl = adapter(tmp_path / "a"), adapter(tmp_path / "b", **change)
    with pytest.raises(SystemExit) as exc:
        cli.main(["--sft", str(sft), "--rl", str(rl)])
    assert exc.value.code == 2 and reason in capsys.readouterr().err


def test_reject_empty_incomplete_or_repeated_checkpoints(tmp_path, parents, capsys):
    import lora_merge_plan as cli

    sft, rl, _ = parents
    alias = tmp_path / "alias"
    alias.symlink_to(rl, target_is_directory=True)
    empty = adapter(tmp_path / "empty")
    (empty / "adapter_model.safetensors").write_bytes(b"")
    (tmp_path / "checkpoint-3").mkdir()
    for extra, reason in [(["--rl-root", str(sft)], "checkpoint-"),
                          (["--rl-root", str(tmp_path)], "checkpoint-3"),
                          (["--rl", str(empty)], "missing or empty"),
                          (["--rl", str(rl), "--rl", str(alias)], "same file"),
                          (["--rl", str(sft)], "same file")]:
        with pytest.raises(SystemExit) as exc:
            cli.main(["--sft", str(sft), *extra])
        assert exc.value.code == 2 and reason in capsys.readouterr().err
