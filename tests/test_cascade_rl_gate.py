"""Tests for scripts/cascade_rl_gate.py (Workbook #314 / #315)."""
import json
import os
import random
import sys
from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
import cascade_rl_gate as gate

LONG = "write a triton kernel that computes a masked softmax over the last axis of a tensor"
OTHER = "prove that every finite integral domain is a field and state each lemma you rely on"
THIRD = "refactor the billing service so that invoices are generated once per calendar month"
ANTI_LOOP = {"ngram": 3, "max_repeat_fraction": 0.2, "penalty": 2.0}


def kinds(findings):
    return [f["kind"] for f in findings]


# ------------------------------------------------------------ prompt overlap

def test_disjoint_prompts_pass():
    assert gate.prompt_overlaps({"sft": [{"prompt": LONG}], "rl": [{"prompt": OTHER}]}) == []


@pytest.mark.parametrize("rl_row", [
    {"prompt": LONG.upper() + "  "},
    {"problem": LONG},
    {"prompt": [{"role": "system", "content": "x"}, {"role": "user", "content": LONG}]},
    {"messages": [{"role": "user", "content": [{"type": "text", "text": LONG}]},
                  {"role": "assistant", "content": "a different answer"}]},
])
def test_same_prompt_is_caught_across_row_shapes(rl_row):
    sft = {"messages": [{"role": "system", "content": "be helpful"},
                        {"role": "user", "content": LONG},
                        {"role": "assistant", "content": "ok"}]}
    found = gate.prompt_overlaps({"sft": [{"prompt": OTHER}, sft], "rl": [rl_row]})
    assert kinds(found) == ["exact"]
    assert found[0]["rows"] == [1, 0]


def test_reworded_or_embedded_prompt_is_near():
    found = gate.prompt_overlaps(
        {"sft": [{"prompt": LONG}], "rl": [{"prompt": f"Hard mode. {LONG} and keep it fast."}]})
    assert kinds(found) == ["near"]


def test_same_answer_with_different_prompts_is_not_overlap():
    rows = [[{"messages": [{"role": "user", "content": p}, {"role": "assistant", "content": LONG}]}]
            for p in (OTHER, THIRD)]
    assert gate.prompt_overlaps({"sft": rows[0], "rl": rows[1]}) == []


def test_task_id_collision_but_not_row_number():
    a = {"prompt": LONG, "id": 0, "task_id": "HE/12"}
    assert kinds(gate.prompt_overlaps(
        {"sft": [a], "rl": [{"prompt": OTHER, "id": 0, "task_id": "he/12"}]})) == ["task_id"]
    assert gate.prompt_overlaps({"sft": [a], "rl": [{"prompt": OTHER, "id": 0}]}) == []


def test_rl_stages_are_compared_with_each_other():
    found = gate.prompt_overlaps(
        {"sft": [{"prompt": OTHER}], "math": [{"prompt": LONG}], "code": [{"prompt": LONG}]})
    assert [f["corpora"] for f in found] == [["math", "code"]]


def test_template_blocks_until_named_and_then_still_catches_leaks():
    template = "you are given the following task and must return only one fenced code block with no prose"
    corpora = {"sft": [{"prompt": f"{template} sort a list"}],
               "rl": [{"prompt": f"{template} invert a matrix"}]}
    assert kinds(gate.prompt_overlaps(corpora)) == ["near"]
    assert gate.prompt_overlaps(corpora, boilerplate=[template]) == []
    corpora["rl"].append({"prompt": f"{template} sort a list"})
    assert kinds(gate.prompt_overlaps(corpora, boilerplate=[template])) == ["exact"]


def test_overlap_refuses_what_it_cannot_judge():
    with pytest.raises(gate.GateError, match="no prompt"):
        gate.prompt_overlaps({"sft": [{"response": "x"}], "rl": [{"prompt": LONG}]})
    with pytest.raises(gate.GateError, match="empty"):
        gate.prompt_overlaps({"sft": [], "rl": [{"prompt": LONG}]})


# --------------------------------------------------------- anti-loop, rewards

def test_anti_loop_penalty_only_hits_loops():
    assert gate.anti_loop_penalty(LONG, ANTI_LOOP) == 0.0
    looped = gate.anti_loop_penalty("wait let me check " * 200, ANTI_LOOP)
    assert -2.0 <= looped < -1.9
    half = gate.anti_loop_penalty(LONG + " " + "again and again " * 6, ANTI_LOOP)
    assert looped < half < 0


@pytest.mark.parametrize("bad", [
    None, {}, {**ANTI_LOOP, "penalty": 0}, {**ANTI_LOOP, "penalty": float("nan")},
    {**ANTI_LOOP, "ngram": 1}, {**ANTI_LOOP, "max_repeat_fraction": 1},
    {**ANTI_LOOP, "typo": 1},
])
def test_opening_stage_needs_a_working_hook(bad):
    assert kinds(gate.cascade_order_findings(
        [{"name": "a", "kind": "rlhf", "anti_loop": bad}])) == ["bad_hook"]


def test_cascade_must_open_with_rlhf():
    good = {"name": "a", "kind": "rlhf", "anti_loop": ANTI_LOOP}
    math_stage = {"name": "b", "kind": "rlvr"}
    assert gate.cascade_order_findings([good, math_stage]) == []
    assert kinds(gate.cascade_order_findings([math_stage, good])) == ["missing_opening_stage"]


def test_declared_reward_conflict_sees_through_synonyms():
    stages = [{"name": "rlhf", "rewards": {"preference": 1, "verbosity": -0.2}},
              {"name": "math", "rewards": {"verifier_pass": 1, "length": 0.1}}]
    found = gate.reward_conflicts(stages)
    assert [f["axis"] for f in found] == ["length"]
    stages[1]["rewards"] = {"verifier_pass": 1, "brevity": 0.1}
    assert gate.reward_conflicts(stages) == []
    with pytest.raises(gate.GateError, match="no rewards"):
        gate.reward_conflicts([{"name": "x"}])


def test_measured_reward_conflict():
    rng = random.Random(0)
    base = [rng.random() for _ in range(50)]
    noise = [rng.random() for _ in range(50)]
    assert gate.measured_reward_conflicts({"a": base, "b": [v ** 3 for v in base]}) == []
    assert gate.measured_reward_conflicts({"a": base, "b": noise}) == []
    assert kinds(gate.measured_reward_conflicts(
        {"a": base, "b": [-v for v in base]})) == ["measured"]
    with pytest.raises(gate.GateError, match="scored the same"):
        gate.measured_reward_conflicts({"a": base, "b": [1.0] * 50})
    with pytest.raises(gate.GateError, match="same completions"):
        gate.measured_reward_conflicts({"a": base, "b": base[:30]})


# --------------------------------------------------------------- row manifest

ROWS = [{"prompt": LONG}, {"prompt": OTHER}, {"prompt": OTHER}, {"prompt": THIRD}]


def test_manifest_accepts_shuffled_rows():
    manifest = gate.build_manifest(ROWS)
    assert gate.diff_manifest(manifest, ROWS[::-1], manifest["manifest_sha256"]) == []


@pytest.mark.parametrize("loaded, expected", [
    (ROWS[:3], {"rows_dropped": 1}),
    ([ROWS[0], ROWS[1], ROWS[3]], {"rows_dropped": 1}),  # one of two identical rows
    (ROWS + [{"prompt": "extra"}], {"rows_added": 1}),
    (ROWS[:3] + [{"prompt": THIRD + "."}], {"rows_dropped": 1, "rows_added": 1}),
    ([], {"rows_dropped": 4}),
])
def test_manifest_diff_names_every_change(loaded, expected):
    manifest = gate.build_manifest(ROWS)
    found = gate.diff_manifest(manifest, loaded, manifest["manifest_sha256"])
    assert {f["kind"]: f["count"] for f in found} == expected


def test_rebuilt_manifest_does_not_hide_a_drop():
    pinned = gate.build_manifest(ROWS)["manifest_sha256"]
    forged = gate.build_manifest(ROWS[:2])
    assert kinds(gate.diff_manifest(forged, ROWS[:2], pinned)) == ["manifest_tampered"]


# ------------------------------------------------------------------- verifier

@pytest.fixture
def verifier(tmp_path):
    root = tmp_path / "verifier"
    (root / "pkg").mkdir(parents=True)
    (root / "grade.py").write_text("def grade(x): return x == 1\n")
    (root / "pkg" / "util.py").write_text("LIMIT = 3\n")
    train = tmp_path / "train"
    train.mkdir()

    def chmod(file_mode, dir_mode):
        for path in [root, *root.rglob("*")]:
            if not path.is_symlink():
                path.chmod(dir_mode if path.is_dir() else file_mode)

    chmod(0o444, 0o555)
    yield root, train, chmod
    chmod(0o644, 0o755)


def test_frozen_out_of_tree_verifier_passes(verifier):
    root, train, _ = verifier
    assert gate.verifier_findings(root, train, gate.verifier_digest(root)) == []


def test_verifier_digest_parallel_matches_serial(verifier, tmp_path):
    root, _, chmod = verifier
    chmod(0o644, 0o755)
    for i in range(6):  # enough files for the pool to actually fan out
        (root / "pkg" / f"mod{i}.py").write_bytes(f"K{i} = {i}\n".encode() * 128)
    assert gate.verifier_digest(root, workers=1) == gate.verifier_digest(root, workers=4)


def test_edited_or_extended_verifier_is_caught(verifier):
    root, train, chmod = verifier
    pinned = gate.verifier_digest(root)
    chmod(0o644, 0o755)
    (root / "pkg" / "__pycache__").mkdir()
    (root / "pkg" / "__pycache__" / "util.cpython-312.pyc").write_bytes(b"planted")
    chmod(0o444, 0o555)
    assert kinds(gate.verifier_findings(root, train, pinned)) == ["digest_mismatch"]


def test_writable_verifier_is_caught_even_for_root(verifier):
    root, train, chmod = verifier
    pinned = gate.verifier_digest(root)
    chmod(0o644, 0o555)
    assert kinds(gate.verifier_findings(root, train, pinned)) == ["writable"]


def test_verifier_inside_training_tree_is_caught_through_a_symlink(verifier):
    root, train, _ = verifier
    pinned = gate.verifier_digest(root)
    assert kinds(gate.verifier_findings(root, root.parent, pinned)) == ["in_training_tree"]
    link = train.parent / "looks-separate"
    os.symlink(root, link)
    assert "in_training_tree" in kinds(gate.verifier_findings(link, root.parent, pinned))


def test_missing_verifier_cannot_be_judged(tmp_path):
    with pytest.raises(gate.GateError, match="not found"):
        gate.verifier_findings(tmp_path / "nope", tmp_path, "0" * 64)


# ----------------------------------------------------------- reasoning leakage

@pytest.mark.parametrize("graded", [
    "<think>hidden</think> answer", "answer </THINK>", "< think >x", "<thinking>x",
    "&lt;think&gt;x", "<|channel|>analysis text",
    {"messages": [{"role": "assistant", "content": "ok", "reasoning_content": "secret"}]},
    {"turns": [{"parts": ["fine", "<reasoning>x"]}]},
])
def test_reasoning_leaks_are_found(graded):
    assert len(gate.reasoning_leaks(["clean", graded])) == 1


@pytest.mark.parametrize("graded", [
    "I think a < b and c > d", "use std::vector<thinker>", {"reasoning_content": "", "text": "ok"},
])
def test_ordinary_text_is_not_a_leak(graded):
    assert gate.reasoning_leaks([graded]) == []


def test_final_answer_drops_reasoning_and_refuses_truncated_rollouts():
    assert gate.final_answer("<think>a</think> b") == "b"
    assert gate.final_answer("no tags") == "no tags"
    with pytest.raises(gate.GateError, match="reasoning tag"):
        gate.final_answer("<think>never closed")


# ------------------------------------------------------------------- preflight

@pytest.fixture
def run(tmp_path, verifier):
    root, train, _ = verifier
    config = {
        "schema": gate.CONFIG_SCHEMA,
        "sft": {}, "stages": [
            {"name": "rlhf", "kind": "rlhf", "anti_loop": ANTI_LOOP,
             "rewards": {"preference": 1.0, "repetition": -1.0}},
            {"name": "math", "kind": "rlvr", "rewards": {"verifier_pass": 1.0}}],
        "verifier": {"path": str(root), "training_root": str(train),
                     "sha256": gate.verifier_digest(root)},
    }
    for name, section, text in (("sft", config["sft"], LONG), ("rlhf", config["stages"][0], OTHER),
                                ("math", config["stages"][1], THIRD)):
        data = tmp_path / f"{name}.jsonl"
        data.write_text(json.dumps({"prompt": text}) + "\n")
        manifest = gate.build_manifest(gate.read_jsonl(data))
        (tmp_path / f"{name}.manifest.json").write_text(json.dumps(manifest))
        section.update(data=data.name, manifest=f"{name}.manifest.json",
                       manifest_sha256=manifest["manifest_sha256"])

    def go():
        (tmp_path / "cascade.yaml").write_text(yaml.safe_dump(config))
        code = gate.main(["preflight", "--config", str(tmp_path / "cascade.yaml"),
                          "--receipt", str(tmp_path / "gate.json")])
        return code, json.loads((tmp_path / "gate.json").read_text()) if code < 2 else None

    return config, tmp_path, go


def test_clean_run_passes_and_says_what_it_skipped(run):
    _, _, go = run
    code, receipt = go()
    assert code == 0 and receipt["ok"]
    assert receipt["not_checked"] == ["rubric_inputs", "reward_scores"]


def test_bad_run_reports_every_problem_at_once(run):
    config, tmp_path, go = run
    (tmp_path / "math.jsonl").write_text(json.dumps({"prompt": LONG}) + "\n")
    config["stages"][1]["rewards"]["repetition"] = 0.5
    config["verifier"]["sha256"] = "0" * 64
    (tmp_path / "rubric.jsonl").write_text(json.dumps({"text": "<think>x"}) + "\n")
    config["rubric_inputs"] = "rubric.jsonl"
    code, receipt = go()
    assert code == 1 and not receipt["ok"]
    assert set(receipt["finding_counts"]) == {
        "manifest/rows_dropped", "manifest/rows_added", "prompt_overlap/exact",
        "reward_conflict/declared", "verifier/digest_mismatch",
        "reasoning_leak/reasoning_in_graded_output"}


@pytest.mark.parametrize("drop", ["verifier", "sft", "stages"])
def test_missing_section_is_never_a_pass(run, drop):
    config, _, go = run
    del config[drop]
    assert go()[0] == 2


def test_missing_manifest_pin_is_never_a_pass(run):
    config, _, go = run
    del config["stages"][1]["manifest_sha256"]
    assert go()[0] == 2


def test_cli_manifest_prints_the_digest_to_pin(run, capsys):
    config, tmp_path, _ = run
    out = tmp_path / "again.json"
    assert gate.main(["manifest", "--data", str(tmp_path / "sft.jsonl"), "--out", str(out)]) == 0
    assert capsys.readouterr().out.strip() == config["sft"]["manifest_sha256"]


def test_a_json_integer_past_the_float_range_is_not_a_number():
    # math.isfinite() raises OverflowError for a 400-digit int, and _number is
    # the gate's only numeric guard. An escaping OverflowError is not a
    # GateError, so main() cannot turn it into "cannot judge": it ends the run
    # with a traceback and exit 1, which is the code a real finding returns.
    assert gate._number(10**400) is False
    assert gate._number(-(10**400)) is False
    # what it already refused stays refused, and real numbers stay numbers
    assert gate._number(True) is False
    assert gate._number("1.0") is False
    assert gate._number(float("nan")) is False
    assert gate._number(float("inf")) is False
    assert gate._number(2) is True
    assert gate._number(0.5) is True
    assert gate._number(10**300) is True  # representable, so still a number


@pytest.mark.parametrize("key", ["max_repeat_fraction", "penalty"])
def test_anti_loop_refuses_a_huge_integer_by_name(key):
    with pytest.raises(gate.GateError):
        gate._check_anti_loop({**ANTI_LOOP, key: 10**400})


def test_a_huge_reward_weight_is_refused_by_name():
    with pytest.raises(gate.GateError):
        gate.reward_conflicts([{"name": "a", "kind": "rlhf",
                                "rewards": {"brevity": 10**400}}])


def test_a_huge_score_is_refused_by_name():
    # stage "a" must not be a constant list, or the run would stop at
    # "every completion scored the same" before it ever reached the score.
    with pytest.raises(gate.GateError, match="finite scores"):
        gate.measured_reward_conflicts({"a": [float(i) for i in range(20)],
                                        "b": [10**400] * 20})


def test_a_huge_integer_in_the_anti_loop_hook_is_a_named_finding_not_a_traceback(run):
    # cascade_order_findings turns a GateError from _check_anti_loop into a
    # bad_hook finding, so the run is blocked with a receipt that names the
    # field. Before the fix the OverflowError escaped that handler too, and the
    # run ended in a traceback with no receipt written at all.
    config, _, go = run
    config["stages"][0]["anti_loop"] = {**ANTI_LOOP, "max_repeat_fraction": 10**400}
    code, receipt = go()
    assert code == 1 and not receipt["ok"]
    hook = [f for f in receipt["findings"] if f["kind"] == "bad_hook"]
    assert len(hook) == 1 and "max_repeat_fraction" in hook[0]["detail"]


def test_a_huge_reward_weight_in_the_config_is_cannot_judge_not_blocked(run):
    config, _, go = run
    config["stages"][1]["rewards"] = {"verifier_pass": 10**400}
    assert go()[0] == 2


def test_a_huge_integer_in_the_reward_scores_is_cannot_judge_not_blocked(run):
    config, tmp_path, go = run
    # both stages vary, so neither stops at "every completion scored the same"
    scores = {"rlhf": [float(i) for i in range(20)],
              "math": [float(i) for i in range(20)]}
    scores["math"][3] = 10**400
    (tmp_path / "scores.json").write_text(json.dumps(scores))
    config["reward_scores"] = "scores.json"
    assert go()[0] == 2
