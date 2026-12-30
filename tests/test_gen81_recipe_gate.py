"""Gen-8.1 recipe gate: corpus assembly, preflight, training-run check and the gated catalyst merge."""
from __future__ import annotations

import hashlib
import json
import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import gen81_recipe_gate as g  # noqa: E402
import sft_overfit_guard  # noqa: E402

RECIPE = {"model_family": "gen81_dense", "lr": 3e-5, "steps_target": 300, "accum": 8,
          "token_acc_cap": 0.95, "acc_cap_window": 3}
# The two Gen-8 runs of 2026-12-22, from their training receipts.
GEN8_DENSE = {"model_family": "gen8_dense", "base_model": "org/Muse-Glimmer-1.5-30B", "lr": 1e-4, "steps_target": 140,
              "steps_completed": 80, "early_stop_reason": "token_acc_cap ([0.974, 0.952, 0.964])"}
GEN8_MOE = {"model_family": "gen8_moe", "base_model": "org/Qwen4-35B-A3B", "lr": 5e-5, "steps_target": 140,
            "steps_completed": 140, "early_stop_reason": None}


def words(rng, n=40):
    return " ".join("".join(rng.choices("abcdefghijklmnopqrstuvwxyz", k=7)) for _ in range(n))


def chat(rng, answer):
    return [{"role": "user", "content": words(rng)}, {"role": "assistant", "content": answer}]


def replay_row(rng):
    return {"messages": chat(rng, words(rng)), "replay": True, "replay_source": "base-self-generated",
            "replay_kind": "general"}


def cuda_row(rng):
    return {"messages": chat(rng, words(rng)), "backend": "cuda", "grade": "win"}


def twin_answer(rng, twin="def forward(x):\n    return x"):
    return "```json\n" + json.dumps({"source": f"// {words(rng)}\nvoid main() {{}}", "python_twin": twin}) + "\n```"


def apple_row(rng):
    return {"messages": chat(rng, twin_answer(rng)), "backend": "vulkan", "grade": "win"}


MAKE = {"replay": replay_row, "cuda": cuda_row, "apple": apple_row}


def rows_of(counts, seed=0):
    rng = random.Random(seed)
    return {group: [MAKE[group](rng) for _ in range(n)] for group, n in counts.items()}


def write(tmp_path, rows):
    files = {}
    for group, items in rows.items():
        path = tmp_path / f"{group}.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in items))
        files[group] = [path]
    return files


FULL = {"replay": 600, "cuda": 350, "apple": 250}


@pytest.fixture(scope="module")
def corpus(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("gen81")
    g.assemble(write(tmp, rows_of(FULL)), tmp / "corpus")
    return tmp / "corpus"


def refusal(call, *args, **kw):
    with pytest.raises(g.Refused) as caught:
        call(*args, **kw)
    return str(caught.value)


def test_assembles_a_full_corpus(corpus):
    report = json.loads((corpus / "report.json").read_text())
    data = (corpus / "train.jsonl").read_bytes()
    assert report["rows"] == 1200 == len(data.splitlines())
    assert {k: v["rows"] for k, v in report["groups"].items()} == FULL
    assert report["corpus_sha256"] == hashlib.sha256(data).hexdigest()
    assert report["replay_frac"] == 0.5
    # The guard inside the trainers reads this directory too.
    assert sft_overfit_guard.check_corpus(corpus, 0.30, 0.05, True)["rows"] == 1200


def test_refuses_the_gen8_size_and_writes_nothing(tmp_path):
    files = write(tmp_path, rows_of({"replay": 156, "cuda": 32, "apple": 92}))
    assert "280 rows" in refusal(g.assemble, files, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_one_row_under_the_floor_is_refused(tmp_path):
    files = write(tmp_path, rows_of({**FULL, "replay": 599}))
    assert "1199 rows, need 1200" in refusal(g.assemble, files, tmp_path / "out")


def test_kernels_that_call_a_banned_op_are_limited(tmp_path):
    rows = rows_of({"replay": 5, "cuda": 5, "apple": 5})
    rows["cuda"][0]["messages"][-1]["content"] = "```python\nimport torch\ndef f(a, b):\n    return torch.matmul(a, b)\n```"
    assert "1 rows delegate to banned ops" in refusal(g.assemble, write(tmp_path, rows), tmp_path / "out")


def test_repeated_rows_do_not_count(tmp_path):
    rows = rows_of({"replay": 10, "cuda": 5, "apple": 5})
    assert "20 rows" in refusal(g.assemble, write(tmp_path, {k: v * 2 for k, v in rows.items()}), tmp_path / "out")


@pytest.mark.parametrize("missing", ["replay", "cuda", "apple"])
def test_every_group_is_required(tmp_path, missing):
    counts = {**{k: 5 for k in FULL}, missing: 0}
    assert f"no usable {missing} rows" in refusal(g.assemble, write(tmp_path, rows_of(counts)), tmp_path / "out")


def test_replay_floor(tmp_path):
    files = write(tmp_path, rows_of({"replay": 5, "cuda": 10, "apple": 10}))
    assert "replay frac" in refusal(g.assemble, files, tmp_path / "out")


def edited(group, **changes):
    row = MAKE[group](random.Random(1))
    answer = changes.pop("answer", None)
    if answer is not None:
        row["messages"][-1]["content"] = answer
    return {**row, **changes}


@pytest.mark.parametrize(("group", "row", "why"), [
    ("replay", edited("replay", replay_source="unknown"), "provenance"),
    ("cuda", edited("cuda", grade="loss"), "verified win"),
    ("cuda", edited("cuda", backend="vulkan"), "backend"),
    ("cuda", edited("cuda", replay=True), "replay row"),
    ("apple", edited("apple", backend="cuda"), "backend"),
    ("apple", edited("apple", answer="#version 460\nvoid main() {}"), "twin"),  # how every Gen-8 Apple row looked
    ("apple", edited("apple", answer="```glsl\nvoid main() {}\n```"), "twin"),
    ("apple", edited("apple", answer=twin_answer(random.Random(2), twin="def helper(x): return x")), "twin"),
    ("apple", edited("apple", answer=twin_answer(random.Random(2), twin="def forward(x) return x")), "twin"),
    ("cuda", edited("cuda", messages=[{"role": "user", "content": "q"}]), "assistant"),
    ("cuda", edited("cuda", answer="  "), "assistant"),
    ("cuda", edited("cuda", messages="text"), "chat"),
])
def test_bad_rows_are_named(group, row, why):
    assert why in g.row_problem(row, group)


def test_a_shader_with_a_python_block_after_it_is_a_twin_too():
    answer = "```glsl\nvoid main() {}\n```\n```python\ndef forward(x):\n    return x\n```"
    assert g.row_problem(edited("apple", answer=answer), "apple") is None


def test_held_out_benchmark_text_is_dropped(tmp_path):
    import optbench_apple_heldout as apple
    rows = rows_of({"replay": 5, "cuda": 5, "apple": 5})
    rows["apple"][0]["messages"][0]["content"] = apple.task_prompt(apple.load_tasks_apple()[0])
    message = refusal(g.assemble, write(tmp_path, rows), tmp_path / "out")
    assert "14 rows" in message and "apple: contamination" in message


def test_preflight_passes_the_recipe_and_reports_epochs(corpus):
    report = g.preflight(corpus, RECIPE)
    assert (report["epochs"], report["warnings"]) == (2.0, [])


@pytest.mark.parametrize(("change", "why"), [
    ({"lr": 1e-4}, "lr 0.0001 is above"), ({"lr": 3.01e-5}, "is above"), ({"lr": float("nan")}, "lr"), ({"lr": None}, "lr"),
    ({"model_family": "gen81_dens"}, "model_family"), ({"model_family": None}, "model_family"),
    ({"token_acc_cap": None}, "token_acc_cap"), ({"token_acc_cap": 0}, "token_acc_cap"),
    ({"token_acc_cap": 1.5}, "token_acc_cap"), ({"acc_cap_window": 0}, "acc_cap_window"), ({"steps_target": 0}, "steps_target"),
    ({"acc_cap_window": float("inf")}, "acc_cap_window"), ({"steps_target": 100.5}, "steps_target"), ({"accum": 1.5}, "accum"),
])
def test_preflight_refuses_a_bad_recipe(corpus, change, why):
    assert why in refusal(g.preflight, corpus, {**RECIPE, **change})


def test_moe_has_no_ceiling_yet_and_says_so(corpus):
    assert "no LR ceiling" in g.preflight(corpus, {**RECIPE, "model_family": "gen81_moe", "lr": 5e-5})["warnings"][0]


def test_preflight_refuses_a_corpus_changed_after_assembly(corpus, tmp_path):
    copy = tmp_path / "copy"
    copy.mkdir()
    (copy / "report.json").write_bytes((corpus / "report.json").read_bytes())
    lines = (corpus / "train.jsonl").read_text().splitlines(keepends=True)
    (copy / "train.jsonl").write_text("".join(lines[:280]))
    assert "changed after assembly" in refusal(g.preflight, copy, RECIPE)
    (copy / "report.json").write_text("{}")
    assert "not written by assemble" in refusal(g.preflight, copy, RECIPE)


def run_receipt(corpus, **changes):
    sha = json.loads((corpus / "report.json").read_text())["corpus_sha256"]
    return {"model_family": "gen81_dense", "base_model": "/content/sim", "lr": 3e-5, "steps_target": 100,
            "steps_completed": 100, "early_stop_reason": None, "corpus_sha256": sha, **changes}


@pytest.mark.parametrize(("done", "blocked", "warned"), [(69, True, None), (70, False, True), (100, False, False)])
def test_the_accuracy_cap_blocks_before_70_percent_and_warns_after(corpus, done, blocked, warned):
    receipt = run_receipt(corpus, steps_completed=done, early_stop_reason=None if done == 100 else "token_acc_cap ([1])")
    if blocked:
        message = refusal(g.check_run, corpus, receipt)
        assert "69 of 100" in message and "token_acc_cap" in message
    else:
        assert bool(g.check_run(corpus, receipt)["warnings"]) is warned


def test_the_real_gen8_runs_are_refused(corpus):
    dense = refusal(g.check_run, corpus, GEN8_DENSE)
    assert "80 of 140" in dense and "0.0001 is above" in dense and "another corpus" in dense
    moe = refusal(g.check_run, corpus, GEN8_MOE)
    assert "another corpus" in moe and "of 140" not in moe


@pytest.mark.parametrize("change", [
    {"steps_completed": None}, {"steps_completed": 101}, {"steps_target": 0}, {"lr": "3e-5"},
    {"steps_completed": 70.5}, {"steps_target": float("inf"), "steps_completed": float("inf")},
])
def test_a_receipt_with_unusable_numbers_is_refused(corpus, change):
    refusal(g.check_run, corpus, run_receipt(corpus, **change))


@pytest.fixture
def models(tmp_path):
    torch = pytest.importorskip("torch")
    save = pytest.importorskip("safetensors.torch").save_file
    base = torch.arange(1, 17, dtype=torch.float32).reshape(4, 4)
    for name, weight in (("post", base), ("sim", base + 1), ("sim_ft", base + 3)):
        (tmp_path / name).mkdir()
        save({"layer.weight": weight.to(torch.bfloat16)}, str(tmp_path / name / "model.safetensors"))
        (tmp_path / name / "config.json").write_text("{}")
    save({"layer.weight": base.clone()}, str(tmp_path / "fisher.safetensors"))
    return tmp_path


def merge_args(models, corpus, receipt):
    path = models / "receipt.json"
    path.write_text(json.dumps(receipt))
    return ["merge", "--corpus", str(corpus), "--train-receipt", str(path), "--post", str(models / "post"),
            "--sim", str(models / "sim"), "--sim-ft", str(models / "sim_ft"), "--fisher", str(models / "fisher.safetensors"),
            "--rho", "0.25", "--lambdas", "0.5", "--out", str(models / "merged")]


def test_merge_writes_only_the_lowest_retained_fisher_entries(models, corpus, capsys):
    from safetensors.torch import load_file
    assert g.main(merge_args(models, corpus, run_receipt(corpus))) == 0
    assert json.loads(capsys.readouterr().out)["merge"]["lambda-0.5"]["fisher_on"] == "retained"
    before = load_file(str(models / "post" / "model.safetensors"))["layer.weight"].float()
    after = load_file(str(models / "merged" / "lambda-0.5" / "model.safetensors"))["layer.weight"].float()
    # Fisher equals the weights here, so the first 4 of 16 entries move, by 0.5 * (sim_ft - sim) = 1.
    assert (after - before).flatten().tolist() == [1.0] * 4 + [0.0] * 12


@pytest.mark.parametrize(("change", "why"), [
    ({"steps_completed": 57}, "57 of 100"), ({"lr": 1e-4}, "is above"), ({"base_model": "org/post"}, "trained on post"),
])
def test_merge_never_runs_after_a_refused_training_run(models, corpus, capsys, change, why):
    assert g.main(merge_args(models, corpus, run_receipt(corpus, **change))) == g.REFUSE
    assert why in json.loads(capsys.readouterr().out)["refused"]
    assert not (models / "merged").exists()


def test_cli_assemble_then_preflight(tmp_path, capsys):
    files = write(tmp_path, rows_of(FULL))
    out = tmp_path / "corpus"
    args = ["assemble", "--out", str(out)] + [a for k, v in files.items() for a in (f"--{k}", str(v[0]))]
    assert g.main(args) == 0
    capsys.readouterr()
    assert g.main(args) == g.REFUSE
    assert "exists already" in json.loads(capsys.readouterr().out)["refused"]
    recipe = tmp_path / "recipe.json"
    recipe.write_text(json.dumps({**RECIPE, "lr": 1e-4}))
    assert g.main(["preflight", "--corpus", str(out), "--recipe", str(recipe)]) == g.REFUSE
    assert "is above" in json.loads(capsys.readouterr().out)["refused"]
    recipe.write_text("[]")
    assert g.main(["preflight", "--corpus", str(out), "--recipe", str(recipe)]) == g.REFUSE
    capsys.readouterr()
    files["cuda"][0].write_text("{broken\n")
    assert g.main([*args[:2], str(tmp_path / "other"), *args[3:]]) == g.REFUSE
    assert "cuda.jsonl:1" in json.loads(capsys.readouterr().out)["refused"]
