"""Exercise the offline commands with synthetic rows and the toolkit's sample exports."""
import json
from pathlib import Path
import runpy
import sys

import pytest

ROOT = Path(__file__).absolute().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import autoscientist_recipe as cli

SFT = {"prompt": "Optimize the loop", "completion": "Vectorize it"}
DPO = {"prompt": "Optimize the loop", "chosen": "Vectorize it", "rejected": "Remove it"}
DATASET = ["--dataset-id", "dataset_example"]


def rows(tmp_path, *records):
    path = tmp_path / "private-input.jsonl"
    path.write_text("\n".join(map(json.dumps, records)) + "\n", encoding="utf-8")
    return path


def invoke(capsys, path, *options, method="sft", corpus="optbench-v4", command="recipe", error=None):
    status = cli.main([command, str(path), "--corpus", corpus, "--method", method, *options])
    out, err = capsys.readouterr()
    assert path.name not in out + err and "PRIVATE" not in out + err
    if error:
        assert status == 2 and not out
        assert error in err
        return {}
    assert status == 0, err
    return json.loads(out)


@pytest.mark.parametrize("args,missing", [
    ([], "command"),
    (["validate", "x", "--method", "sft"], "--corpus"),
    (["validate", "x", "--corpus", "agentic-rsi"], "--method"),
    (["recipe", "x", "--corpus", "agentic-rsi", "--method", "sft"], "--dataset-id"),
])
def test_cli_requires_explicit_inputs(args, missing, capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main(args)
    assert exc.value.code == 2
    assert missing in capsys.readouterr().err


def test_script_entry_point_uses_adapted_sft_mapping(tmp_path, monkeypatch, capsys):
    path = rows(tmp_path, {"question": "PRIVATE", "solution": "PRIVATE"})
    script = str(ROOT / "scripts" / "autoscientist_recipe.py")
    monkeypatch.setattr(sys, "argv", [script, "recipe", str(path), *DATASET, "--method", "sft",
                                      "--corpus", "optbench-v4", "--columns", "question", "solution"])
    with pytest.raises(SystemExit) as exc:
        runpy.run_path(script, run_name="__main__")
    assert exc.value.code == 0
    out, err = capsys.readouterr()
    assert json.loads(out)["column_mapping"] == {"prompt": "question", "completion": "solution"}
    assert "1000" in err and "PRIVATE" not in out + err


def test_exact_effective_row_floor_needs_no_warning(tmp_path, capsys):
    path = rows(tmp_path, *(SFT | {"prompt": f"Task {i}"} for i in range(1000)))
    assert cli.main(["recipe", str(path), *DATASET, "--method", "sft", "--corpus", "optbench-v4"]) == 0
    assert not capsys.readouterr().err


@pytest.mark.parametrize("corpus,answer", [("optbench-v4", "source"), ("optbench-v5h", "source"),
                                           ("agentic-rsi", "response")])
def test_sft_profiles_emit_only_create_kwargs(tmp_path, capsys, monkeypatch, corpus, answer):
    monkeypatch.setenv("ADAPTION_API_KEY", "PRIVATE")
    row = {"prompt": "PRIVATE input", answer: "PRIVATE output", "split": "train", "verdict": "pass"}
    path = rows(tmp_path, row, row | {"meta": {"note": "PRIVATE"}})
    assert invoke(capsys, path, *DATASET, "--model", "org/base-1.5", corpus=corpus) == {
        "dataset_id": "dataset_example", "model": "org/base-1.5", "max_iterations": 1,
        "training_method": "instruction", "column_mapping": {"prompt": "prompt", "completion": answer},
    }


@pytest.mark.parametrize("corpus", ["optbench-v4", "optbench-v5h", "agentic-rsi"])
def test_dpo_is_alignment_not_instruction(tmp_path, capsys, corpus):
    result = invoke(capsys, rows(tmp_path, DPO), *DATASET, method="dpo", corpus=corpus)
    assert result == {"dataset_id": "dataset_example", "max_iterations": 1,
                      "training_method": "alignment", "alignment_dpo_fraction": 1,
                      "column_mapping": {key: key for key in DPO}}


@pytest.mark.parametrize("sample,answer", [("distill_export_sample/distill-sft-35b.jsonl", "completion"),
                                           ("rsi_trace_harvest_sample/traces.jsonl", "response")])
def test_validate_repo_exports(capsys, sample, answer):
    path = ROOT / "data" / sample
    result = invoke(capsys, path, command="validate", corpus="agentic-rsi")
    assert result == {"rows": len(path.read_bytes().splitlines()), "corpus": "agentic-rsi",
                      "minimum_effective_rows": 1000, "training_method": "instruction",
                      "column_mapping": {"prompt": "prompt", "completion": answer}}


def test_adapted_columns_and_blank_lines(tmp_path, capsys):
    path = rows(tmp_path, {"enhanced_prompt": "PRIVATE", "best": "fast", "other": "slow"})
    path.write_bytes(b"\n " + path.read_bytes() + b"  \n")
    columns = ["--columns", "enhanced_prompt", "best", "other"]
    report = invoke(capsys, path, *columns, method="dpo", command="validate")
    assert report["rows"] == 1 and report["minimum_effective_rows"] == 12000
    recipe = invoke(capsys, path, *DATASET, *columns, method="dpo")
    assert recipe["column_mapping"] == report["column_mapping"] == {
        "prompt": "enhanced_prompt", "chosen": "best", "rejected": "other"}


@pytest.mark.parametrize("method,second,reason", [
    ("sft", {"completion": "PRIVATE"}, "prompt"),
    ("sft", {"prompt": "PRIVATE", "source": "wrong schema"}, "completion"),
    ("sft", SFT | {"prompt": " \n"}, "prompt"),
    ("sft", SFT | {"completion": None}, "completion"),
    ("sft", SFT | {"completion": ["PRIVATE"]}, "completion"),
    ("dpo", SFT, "chosen"),
    ("dpo", DPO | {"rejected": 0}, "rejected"),
    ("dpo", DPO | {"chosen": " Remove it\t"}, "identical"),
])
def test_every_row_uses_one_fixed_mapping(tmp_path, capsys, method, second, reason):
    path = rows(tmp_path, DPO if method == "dpo" else SFT, second)
    invoke(capsys, path, *DATASET, method=method, error=f"line 2: {reason}")


@pytest.mark.parametrize("raw,reason", [
    (b"\n \n", "empty"), (b"[]", "line 1: expected"), (b"\n{PRIVATE", "line 2: invalid"),
    (b"\xff", "line 1: invalid"), (b'{"prompt":"PRIVATE","prompt":"q","completion":"a"}', "duplicate"),
    (b'{"prompt":"q","completion":"a","extra":NaN}', "invalid"),
    (b'{"prompt":"q","completion":"\\ud800"}', "invalid"),
])
def test_refuse_malformed_jsonl_without_echoing_input(tmp_path, capsys, raw, reason):
    path = tmp_path / "private-input.jsonl"
    path.write_bytes(raw)
    invoke(capsys, path, command="validate", error=reason)


def test_unreadable_file(tmp_path, capsys):
    invoke(capsys, tmp_path / "PRIVATE", *DATASET, error="cannot read")


@pytest.mark.parametrize("options,reason", [
    (["--dataset-id", " "], "dataset"), (["--dataset-id", "../PRIVATE"], "dataset"),
    ([*DATASET, "--model", "https://PRIVATE"], "model"),
    ([*DATASET, "--columns", "prompt"], "2 distinct"),
    ([*DATASET, "--columns", "prompt", "prompt"], "2 distinct"),
    ([*DATASET, "--columns", "prompt", "completion", "prompt"], "2 distinct"),
    ([*DATASET, "--columns", "prompt", " "], "column"),
    ([*DATASET, "--columns", "prompt", "CANARY-" + "PRIVATE"], "column"),
])
def test_bad_recipe_inputs(tmp_path, capsys, options, reason):
    invoke(capsys, rows(tmp_path, SFT), *options, error=reason)


@pytest.mark.parametrize("extra", [{"split": "validation"}, {"verified": False}, {"verdict": "fail"},
                                   {"outcome": "no_forward"}, {"solved": False}])
def test_failed_or_non_training_rollouts_cannot_generate_recipes(tmp_path, capsys, extra):
    invoke(capsys, rows(tmp_path, SFT | extra), *DATASET, error="line 1:")


def test_heldout_columns_are_auditable_but_not_trainable_even_if_relabelled(tmp_path, capsys):
    path = rows(tmp_path, DPO | {"meta": {"task_id": "v5-hld-001"}})
    assert invoke(capsys, path, command="validate", method="dpo", corpus="optbench-v5h")["rows"] == 1
    invoke(capsys, path, *DATASET, method="dpo", corpus="agentic-rsi", error="held-out")


def test_screen_nested_content_without_treating_metadata_as_chat(tmp_path, capsys):
    path = rows(tmp_path, SFT | {"messages": ["v5-hld-042"]})
    invoke(capsys, path, *DATASET, error="held-out")


def test_private_data_in_unmapped_metadata_is_refused(tmp_path, capsys):
    path = rows(tmp_path, SFT, SFT | {"meta": {"note": "CANARY-" + "PRIVATE"}})
    invoke(capsys, path, *DATASET, error="line 2: private")
