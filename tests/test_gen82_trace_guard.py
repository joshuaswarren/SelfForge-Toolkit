"""Gen-8.2: screen the actual training surfaces, including nested eval replies."""
import ast
import json
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import gen8_dataset_hygiene as hy
import gen8_shard_packager as pkg
import optbench_apple_heldout as apple
import optbench_v5h as v5h
import sample_efficiency_ablation as ablation
from test_gen8_shard_packager import _jsonl, _row


def _renamed(source):
    tree = ast.parse(source)
    names = {n.arg for n in ast.walk(tree) if isinstance(n, ast.arg)}
    names.update(n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store))
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            node.name = "alternative"
        if isinstance(node, ast.arg):
            node.arg = "local_" + node.arg
        if isinstance(node, ast.Name) and node.id in names:
            node.id = "local_" + node.id
    return "# independently formatted\n" + ast.unparse(tree)


def _run(tmp_path, rows, **kwargs):
    traces = _jsonl(tmp_path / "traces.jsonl", rows)
    return hy.run_hygiene([traces], {"v5h": hy.bench_v5h(), "apple": hy.bench_apple_heldout()}, **kwargs)


def test_first_trace_wins_across_files_without_merging_other_prompts_or_constants(tmp_path):
    source = "def apply(value):\n    twice = value * 2\n    return twice + 9"
    first = {"id": "a", "prompt": "compute A", "completion": source}
    clone = {"id": "b", "prompt": "compute A", "completion": _renamed(source)}
    other = {**clone, "prompt": "compute B"}
    changed = {**clone, "completion": _renamed(source).replace("+ 9", "+ 7")}
    a = _jsonl(tmp_path / "a.jsonl", [first])
    b = _jsonl(tmp_path / "b.jsonl", [first, clone, other, changed])
    report = hy.run_hygiene([a, b], {})
    assert report["clean"] == [first, other, changed]
    assert [(q["index"], q["reason"]) for q in report["quarantine"]] == [(1, "exact-duplicate"), (2, "ast-duplicate")]


def test_all_renamed_python_references_in_nested_replies_are_blocked(tmp_path):
    refs = {t.ref_impl for t in v5h.load_tasks_v5h()} | {t.bench_impl for t in v5h.load_tasks_v5h()}
    refs.update(t.ref_python for t in apple.load_tasks_apple())
    refs.update(t.ref_impl for t in apple.load_tasks_apple() if t.backend in {"mlx", "ane_mil"})
    rows = [{"prompt": f"solve {i}", "trace": {"turns_detail": [{"response": f"Here:\n```py\n{_renamed(s)}\n```"}]}}
            for i, s in enumerate(sorted(refs))]
    report = _run(tmp_path, rows, near_dedup=False)
    assert report["counts"]["contaminated"] == len(rows)
    assert all(any(h.get("code_match") for h in c["hits"]) for c in report["contamination"])


def test_edited_ast_and_json_encoded_twin_and_tool_call(tmp_path):
    task = next(t for t in v5h.load_tasks_v5h() if t.family == "int8_per_channel_gemv")
    edited = _renamed(task.bench_impl).replace("128.0", "127.0")
    assert edited != _renamed(task.bench_impl)
    twin = _renamed(apple.load_tasks_apple()[4].ref_python)
    rows = [{"completion": edited},
            {"messages": [{"role": "assistant", "content": '```json\n' + json.dumps({"python_twin": twin}) + '\n```'}]},
            {"messages": [{"role": "assistant", "tool_calls": [{"function": {
                "name": "write", "arguments": json.dumps({"code": _renamed(task.ref_impl)})}}]}]},
            {"chosen": {"content": "ordinary"}, "rejected": {"content": twin}, "prompt": "other"}]
    report = _run(tmp_path, rows, near_dedup=False)
    assert report["clean"] == []
    hit = report["contamination"][0]["hits"][0]
    assert hit["matched_grams"] == 0 and 0.85 <= hit["code_match"]["similarity"] < 1


def test_prose_and_knowledge_answer_keys_cannot_hide_holdouts(tmp_path):
    source = _renamed(v5h.load_tasks_v5h()[0].ref_impl)
    rows = [{"prompt": "First try:\n" + source + "\nThat is the solution."},
            {"prompt": "Draft ```python\n" + source},
            {"prompt": "```python\ndef broken(:\n```\n" + source},
            {"prompt": "answers", "knowledge": {"apl-knw-001": "A"}},
            {"prompt": "future", "task_id": "v5-hld-104"}]
    assert _run(tmp_path, rows)["clean"] == []


def test_shaders_survive_comment_and_layout_changes(tmp_path):
    def reformat(code):
        code = re.sub(r"//[^\n]*", "", code)
        return re.sub(r"([;,{}()])", r" \1 /* changed */ ", code)

    rows = [{"prompt": t.task_id[-3:], "baseline_source": reformat(t.ref_impl)}
            for t in apple.load_tasks_apple() if t.backend in {"vulkan", "metal"}]
    report = _run(tmp_path, rows, near_dedup=False)
    assert len(report["contamination"]) == len(rows) == 10
    assert all(c["hits"][0]["code_match"] for c in report["contamination"])


def test_cli_protects_both_splits_and_nested_fields_by_default(tmp_path):
    rows = [{"prompt": "a", "meta": {"task_id": "V5-HLD-003"}},
            {"prompt": "b", "messages": [{"role": "user", "content": "answer apl-knw-001."}]},
            {"prompt": "c", "trace": {"task": {"spec": apple.load_tasks_apple()[0].spec}}},
            {"prompt": "d", "split": "apple_held_out"},
            {"prompt": "e", "split": "held_out_expansion"},
            {"prompt": "f", "task_id": "oa-pub-001", "completion": "def broken(:"}]
    path = _jsonl(tmp_path / "mix.jsonl", rows)
    out = tmp_path / "out"
    assert hy.main(["--traces", str(path), "--out-dir", str(out), "--no-near-dedup"]) == 1
    assert [json.loads(line) for line in (out / "clean.jsonl").read_text().splitlines()] == rows[-1:]
    assert len((out / "quarantine.jsonl").read_text().splitlines()) == 5


def test_a_single_registry_flag_does_not_disable_the_other_guard(tmp_path):
    path = _jsonl(tmp_path / "mix.jsonl", [{"task_id": "v5-hld-001"}, {"id": "apl-hld-020"}])
    for flag in ("--bench-v5h", "--bench-apple-heldout"):
        out = tmp_path / flag
        assert hy.main(["--traces", str(path), "--out-dir", str(out), flag]) == 1
        assert not (out / "clean.jsonl").read_text()


def test_ablation_pool_refuses_a_renamed_reference_under_a_public_id(tmp_path):
    row = {"task_id": "oa-pub-001", "trace": {"solved": True, "prompt_messages": [{"content": "solve"}],
           "turns_detail": [{"verdict": "pass", "response": _renamed(v5h.load_tasks_v5h()[0].ref_impl)}]}}
    with pytest.raises(ValueError, match="held-out"):
        ablation.load_pool(_jsonl(tmp_path / "pool.jsonl", [row]))


def test_renamed_class_and_import_alias_dedup_without_merging_different_stubs(tmp_path):
    first = {"code": "import numpy as np\nclass A:\n    def run(self, x): return np.sin(x)"}
    other = {"code": "import numpy as lib\nclass B:\n    def apply(self, y): return lib.sin(y)"}
    stubs = [{"code": f'def foo(x): \"return {op} of x\"'} for op in ("log", "sin")]
    assert _run(tmp_path, [first, other, *stubs])["clean"] == [first, *stubs]


def test_shard_gate_excludes_holdouts_from_wins_and_negatives(tmp_path):
    rows = [_row("a", task_id="v5-hld-001"), _row("b", baseline=_renamed(apple.load_tasks_apple()[4].ref_python)),
            _row("c", parity_pass=False, meta={"task_id": "apl-knw-002"}), _row("clean")]
    out = tmp_path / "shards"
    report = pkg.package([_jsonl(tmp_path / "wins.jsonl", rows)], out)
    assert report["counts"]["skipped"] == 3
    for shard in report["files"]:
        assert [json.loads(line)["trace_id"] for line in (out / shard).read_text().splitlines()] == ["clean"]


def test_serial_and_pool_reports_match_for_renames_and_repeats(tmp_path):
    source = v5h.load_tasks_v5h()[0].ref_impl
    rows = [{"prompt": f"row {i}", "completion": _renamed(source)} for i in range(65)]
    rows += [{"prompt": "extra", "completion": "def a(x): return x + 7"},
             {"prompt": "extra", "completion": "def b(y): return y+7"}]
    serial = _run(tmp_path, rows, near_dedup_workers=1)
    assert serial["clean"] == [rows[-2]]
    assert serial == _run(tmp_path, rows, near_dedup_workers=2)
