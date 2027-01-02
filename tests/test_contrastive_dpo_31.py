"""Goal G44: 31-pair contrastive DPO schema and OptBench rollout harvester tests."""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import harvest_contrastive_dpo_31 as g44  # noqa: E402
import optbench_apple as oa  # noqa: E402
import optbench_v5 as v5  # noqa: E402
import preference_train as pref  # noqa: E402
import prepare_corpus as pc  # noqa: E402


SCHEMA_PATH = ROOT / "specs" / "contrastive_dpo_31.schema.json"


def _apple_tasks_one_per_family() -> list[oa.TaskApple]:
    seen: set[str] = set()
    picked: list[oa.TaskApple] = []
    for task in oa.load_tasks_apple():
        if task.family not in seen:
            seen.add(task.family)
            picked.append(task)
    assert len(picked) == 31
    return picked


def _trace_retry_row(task: oa.TaskApple, *, speedup: float = 2.5, reason: str = "shape [4, 8] != [4, 16]") -> dict:
    prompt = oa.task_prompt_apple(task)
    bad_code = f"def forward(x):\n    # bad {task.task_id}\n    return x * 0"
    good_code = f"def forward(x):\n    # good {task.task_id}\n    return x + 1"
    return {
        "dataset": "joshuaswarren/OptBench-Apple",
        "license": "Apache-2.0",
        "task_id": task.task_id,
        "tier": task.tier,
        "family": task.family,
        "variant": task.variant,
        "regime": task.regime,
        "verdict": "pass",
        "solved": True,
        "reason": None,
        "speedup": speedup,
        "turns": 2,
        "trace": {
            "task_id": task.task_id,
            "verdict": "pass",
            "reason": None,
            "solved": True,
            "prompt_messages": [
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": f"```python\n{bad_code}\n```"},
                {
                    "role": "user",
                    "content": (
                        "The submitted kernel did not pass verification. "
                        f"verdict=fail reason={reason}\n"
                        "Submit a corrected implementation defining forward(...) only."
                    ),
                },
            ],
            "turns_detail": [
                {"turn": 1, "response": f"```python\n{bad_code}\n```", "verdict": "fail", "reason": reason},
                {"turn": 2, "response": f"```python\n{good_code}\n```", "verdict": "pass", "reason": None},
            ],
        },
    }


def _trace_single_turn_row(
    task: oa.TaskApple, *, solved: bool, speedup: float | None = 3.1, reason: str | None = None
) -> dict:
    prompt = oa.task_prompt_apple(task)
    tag = "win" if solved else "lose"
    code = f"def forward(x):\n    # {tag} {task.task_id}\n    return x + {2 if solved else 9}"
    verdict = "pass" if solved else "fail"
    return {
        "dataset": "joshuaswarren/OptBench-Apple",
        "license": "Apache-2.0",
        "task_id": task.task_id,
        "tier": task.tier,
        "family": task.family,
        "variant": task.variant,
        "regime": task.regime,
        "verdict": verdict,
        "solved": solved,
        "reason": reason,
        "speedup": speedup if solved else None,
        "turns": 1,
        "trace": {
            "task_id": task.task_id,
            "verdict": verdict,
            "reason": reason,
            "solved": solved,
            "prompt_messages": [{"role": "user", "content": prompt}],
            "turns_detail": [
                {"turn": 1, "response": f"```python\n{code}\n```", "verdict": verdict, "reason": reason},
            ],
        },
    }


def _write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def _harvest_apple_31(tmp_path: Path):
    """Build 31 OptBench-Apple family rollouts mixing retry_self_repair and cross_run_contrast."""
    tasks = _apple_tasks_one_per_family()
    run_a_rows = []
    run_b_rows = []
    # First 16 families: within-run turn-1 fail -> turn-2 pass (retry_self_repair)
    for i, task in enumerate(tasks[:16]):
        reason = "compile error: syntax" if i % 2 == 0 else "shape [8, 8] != [8, 16]"
        run_a_rows.append(_trace_retry_row(task, speedup=2.0 + i * 0.1, reason=reason))
    # Remaining 15 families: cross-run winner in run_a vs turn-1 loser in run_b
    for i, task in enumerate(tasks[16:]):
        run_a_rows.append(_trace_single_turn_row(task, solved=True, speedup=3.0 + i * 0.1))
        run_b_rows.append(_trace_single_turn_row(task, solved=False, reason="max_abs_err=0.5 > tol"))
    # Include a plain receipt row without trace payload to verify skip accounting.
    run_b_rows.append({"task_id": "oa-pub-001", "solved": True})

    p_a = _write_jsonl(tmp_path / "run_a.jsonl", run_a_rows)
    p_b = _write_jsonl(tmp_path / "run_b.jsonl", run_b_rows)
    out_jsonl = tmp_path / "dpo31.jsonl"
    out_dataset = tmp_path / "dpo31.dataset.json"
    rc = g44.main([
        "harvest",
        "--rollouts", str(p_a), str(p_b),
        "--names", "gen8-35b", "gen8-12b",
        "--out", str(out_jsonl),
        "--dataset-out", str(out_dataset),
        "--created-at", "2027-01-01T07:00:00Z",
    ])
    assert rc == 0
    return out_jsonl, out_dataset, tasks


def test_schema_file_is_valid_draft_2020_12():
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    assert schema["$schema"] == "https://json-schema.org/draft/2020-12/schema"
    assert schema["$defs"]["dataset"]["properties"]["target_pair_count"]["const"] == 31
    assert schema["$defs"]["dataset"]["properties"]["pairs"]["minItems"] == 31
    assert schema["$defs"]["dataset"]["properties"]["pairs"]["maxItems"] == 31
    jsonschema = pytest.importorskip("jsonschema")
    jsonschema.Draft202012Validator.check_schema(schema)


def test_harvest_31_apple_families_and_downstream_compatibility(tmp_path):
    out_jsonl, out_dataset, tasks = _harvest_apple_31(tmp_path)

    dataset = json.loads(out_dataset.read_text(encoding="utf-8"))
    jsonl_rows = [json.loads(line) for line in out_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]

    assert len(jsonl_rows) == 31
    assert dataset["pair_count"] == 31
    assert dataset["target_pair_count"] == 31
    assert dataset["pairs"] == jsonl_rows
    assert [p["pair_index"] for p in jsonl_rows] == list(range(31))
    assert {p["family"] for p in jsonl_rows} == {t.family for t in tasks}
    assert dataset["coverage"]["unique_families"] == 31
    assert dataset["coverage"]["unique_tasks"] == 31
    assert dataset["coverage"]["by_contrast_source"] == {
        "retry_self_repair": 16,
        "cross_run_contrast": 15,
    }
    assert dataset["coverage"]["pass_at_1_gap_pairs"] == 31
    assert dataset["benchmarks"] == ["optbench_apple"]

    # Every prompt has ONLY the initial turn-1 user message (zero retry feedback).
    for row in jsonl_rows:
        assert len(row["messages"]) == 1
        assert row["messages"][0]["role"] == "user"
        assert "did not pass verification" not in row["messages"][0]["content"]
        assert row["chosen"][0]["content"] != row["rejected"][0]["content"]

    # Both stdlib validator and jsonschema Draft 2020-12 accept dataset and rows.
    g44.validate_dataset(dataset)
    for row in jsonl_rows:
        g44.validate_pair(row)
    jsonschema = pytest.importorskip("jsonschema")
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    validator = jsonschema.Draft202012Validator(schema)
    validator.validate(dataset)
    for row in jsonl_rows:
        validator.validate(row)

    # Validate CLI accepts JSON dataset, YAML dataset, and JSONL pairs.
    out_yaml = tmp_path / "dpo31.dataset.yaml"
    out_yaml.write_text(yaml.safe_dump(dataset, sort_keys=False), encoding="utf-8")
    assert g44.main(["validate", "--in", str(out_dataset)]) == 0
    assert g44.main(["validate", "--in", str(out_yaml)]) == 0
    assert g44.main(["validate", "--in", str(out_jsonl)]) == 0

    # Downstream training scripts consume the 31-pair JSONL with zero skips.
    pref_pairs, skipped = pref.load_pairs(out_jsonl)
    assert len(pref_pairs) == 31 and skipped == 0
    assert all(p["prompt_is_messages"] for p in pref_pairs)
    for row in jsonl_rows:
        msgs = pc.row_to_messages(row)
        assert msgs is not None and len(msgs) == 2
        assert msgs[0]["role"] == "user" and msgs[1]["role"] == "assistant"


def test_harvest_is_byte_deterministic(tmp_path):
    tasks = _apple_tasks_one_per_family()
    p = _write_jsonl(tmp_path / "rollouts.jsonl", [_trace_retry_row(t) for t in tasks])
    j1, d1 = tmp_path / "one.jsonl", tmp_path / "one.json"
    j2, d2 = tmp_path / "two.jsonl", tmp_path / "two.json"
    for j, d in ((j1, d1), (j2, d2)):
        assert g44.main([
            "harvest", "--rollouts", str(p), "--out", str(j), "--dataset-out", str(d),
            "--created-at", "2027-01-01T07:00:00Z",
        ]) == 0
    assert j1.read_bytes() == j2.read_bytes()
    assert d1.read_bytes() == d2.read_bytes()


def test_harvest_flat_optbench_v5_and_v4_rollouts_with_stratification(tmp_path):
    """Flat OptBench-v5 rows (auto-prompted from canonical manifest) + OptBench-v4 rows."""
    v5_tasks = v5.load_tasks_v5()[:30]  # 5 families x 6 variants = 30 tasks
    v5_win = [
        {
            "task_id": t.task_id,
            "family": t.family,
            "verdict": "pass",
            "solved": True,
            "speedup": 2.4,
            "turn": 1,
            "source": f"def forward(x):\n    # v5 win {t.task_id}\n    return x + 1",
        }
        for t in v5_tasks
    ]
    v5_lose = [
        {
            "task_id": t.task_id,
            "family": t.family,
            "verdict": "fail",
            "solved": False,
            "reason": "runtime error: RuntimeError: illegal memory access",
            "turn": 1,
            "source": f"def forward(x):\n    # v5 lose {t.task_id}\n    return x - 1",
        }
        for t in v5_tasks
    ]
    # Add one OptBench-v4 task (with explicit prompt) to reach 31 distinct tasks.
    v4_rows = [
        {
            "task_id": "opt-001",
            "family": "causal_attn",
            "prompt": "Optimize causal_attn forward(q, k, v) on CUDA.",
            "outcome": "pass",
            "speedup": 4.2,
            "turn": 2,
            "source": "def forward(q, k, v):\n    return q @ k.transpose(-2, -1)",
        },
        {
            "task_id": "opt-001",
            "family": "causal_attn",
            "prompt": "Optimize causal_attn forward(q, k, v) on CUDA.",
            "outcome": "fail",
            "reason": "shape [32, 32] != [1, 32, 32]",
            "turn": 1,
            "source": "def forward(q, k, v):\n    return q * 0",
        },
    ]
    p1 = _write_jsonl(tmp_path / "v5_win.jsonl", v5_win)
    p2 = _write_jsonl(tmp_path / "v5_lose.jsonl", v5_lose)
    p3 = _write_jsonl(tmp_path / "v4.jsonl", v4_rows)
    out_jsonl = tmp_path / "mixed.jsonl"
    out_ds = tmp_path / "mixed.yaml"

    rc = g44.main([
        "harvest",
        "--rollouts", str(p1), str(p2), str(p3),
        "--out", str(out_jsonl),
        "--dataset-out", str(out_ds),
    ])
    assert rc == 0
    ds = yaml.safe_load(out_ds.read_text(encoding="utf-8"))
    g44.validate_dataset(ds)
    assert ds["pair_count"] == 31
    assert set(ds["benchmarks"]) == {"optbench_v5", "optbench_v4"}
    assert ds["coverage"]["unique_tasks"] == 31
    assert ds["coverage"]["by_benchmark"] == {"optbench_v5": 30, "optbench_v4": 1}


def test_underfilled_harvest_refuses_with_exit_44_and_writes_nothing(tmp_path):
    tasks = _apple_tasks_one_per_family()[:10]
    p = _write_jsonl(tmp_path / "only10.jsonl", [_trace_retry_row(t) for t in tasks])
    out_jsonl = tmp_path / "out.jsonl"
    out_ds = tmp_path / "out.json"
    rc = g44.main(["harvest", "--rollouts", str(p), "--out", str(out_jsonl), "--dataset-out", str(out_ds)])
    assert rc == g44.REFUSE
    assert not out_jsonl.exists()
    assert not out_ds.exists()


@pytest.mark.parametrize(
    "bad_id,bad_split",
    [
        ("v5-hld-001", "heldout"),
        ("v5-cfm-001", "private_confirm"),
        ("apl-hld-001", "heldout"),
        ("apl-knw-001", "heldout"),
        ("canary-01", "public_benchmark"),
        ("oa-pub-001", "heldout"),
    ],
)
def test_heldout_and_private_rollouts_are_refused(tmp_path, bad_id, bad_split):
    tasks = _apple_tasks_one_per_family()
    rows = [_trace_retry_row(t) for t in tasks]
    leak = copy.deepcopy(rows[0])
    leak["task_id"] = bad_id
    leak["trace"]["task_id"] = bad_id
    leak["split"] = bad_split
    rows.append(leak)
    p = _write_jsonl(tmp_path / "leaked.jsonl", rows)
    out_jsonl = tmp_path / "out.jsonl"
    rc = g44.main(["harvest", "--rollouts", str(p), "--out", str(out_jsonl)])
    assert rc == g44.REFUSE
    assert not out_jsonl.exists()


def test_identical_chosen_and_rejected_ignored_and_rejected_by_validator(tmp_path):
    tasks = _apple_tasks_one_per_family()
    rows = [_trace_retry_row(t) for t in tasks]
    # Make task 0 have identical chosen & rejected -> only 30 real pairs remain -> refuse 44.
    same = "```python\ndef forward(x):\n    return x\n```"
    rows[0]["trace"]["turns_detail"][0]["response"] = same
    rows[0]["trace"]["turns_detail"][1]["response"] = same
    p = _write_jsonl(tmp_path / "identical.jsonl", rows)
    assert g44.main(["harvest", "--rollouts", str(p), "--out", str(tmp_path / "o.jsonl")]) == g44.REFUSE


def test_validator_rejects_corrupted_dataset_variants(tmp_path):
    _, out_dataset, _ = _harvest_apple_31(tmp_path)
    base = json.loads(out_dataset.read_text(encoding="utf-8"))

    # 1. Wrong pair count (30)
    bad_count = copy.deepcopy(base)
    bad_count["pairs"].pop()
    with pytest.raises(ValueError, match="31"):
        g44.validate_dataset(bad_count)

    # 2. Tampered dataset_sha256
    bad_hash = copy.deepcopy(base)
    bad_hash["dataset_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="dataset_sha256"):
        g44.validate_dataset(bad_hash)

    # 3. Held-out task_id injected into pair
    bad_id = copy.deepcopy(base["pairs"][0])
    bad_id["task_id"] = "v5-hld-001"
    with pytest.raises(ValueError, match="task_id"):
        g44.validate_pair(bad_id)

    # 4. Retry feedback leaked into prompt messages
    bad_prompt = copy.deepcopy(base["pairs"][0])
    bad_prompt["messages"][0]["content"] += "\nThe submitted kernel did not pass verification."
    with pytest.raises(ValueError, match="retry"):
        g44.validate_pair(bad_prompt)

    # 5. Identical chosen and rejected
    bad_same = copy.deepcopy(base["pairs"][0])
    bad_same["rejected"][0]["content"] = bad_same["chosen"][0]["content"]
    bad_same["meta"]["rejected_sha256"] = bad_same["meta"]["chosen_sha256"]
    with pytest.raises(ValueError, match="differ"):
        g44.validate_pair(bad_same)

    # 6. Benchmark disagrees with task_id prefix
    bad_bench = copy.deepcopy(base["pairs"][0])
    bad_bench["benchmark"] = "optbench_v5"
    with pytest.raises(ValueError, match="benchmark"):
        g44.validate_pair(bad_bench)

    # 7. CLI validate returns REFUSE (44) on invalid dataset file
    bad_file = tmp_path / "bad.json"
    bad_file.write_text(json.dumps(bad_hash), encoding="utf-8")
    assert g44.main(["validate", "--in", str(bad_file)]) == g44.REFUSE


def test_malformed_rollout_input_exits_2(tmp_path):
    bad = tmp_path / "truncated.jsonl"
    bad.write_text('{"task_id": "oa-pub-001"\n', encoding="utf-8")
    assert g44.main(["harvest", "--rollouts", str(bad), "--out", str(tmp_path / "o.jsonl")]) == 2

    non_obj = tmp_path / "list.jsonl"
    non_obj.write_text("[1, 2, 3]\n", encoding="utf-8")
    assert g44.main(["harvest", "--rollouts", str(non_obj), "--out", str(tmp_path / "o.jsonl")]) == 2

    # Output aliasing input path is refused with exit 2.
    alias = tmp_path / "alias.jsonl"
    alias.write_text("", encoding="utf-8")
    assert g44.main(["harvest", "--rollouts", str(alias), "--out", str(alias)]) == 2


def test_harvested_31_pairs_pass_gen8_holdout_hygiene(tmp_path):
    """Harvested public OptBench-Apple pairs carry zero held-out v5h / Apple leaks."""
    import gen8_dataset_hygiene as hygiene

    out_jsonl, _, _ = _harvest_apple_31(tmp_path)
    out_dir = tmp_path / "hygiene"
    rc = hygiene.main([
        "--traces", str(out_jsonl),
        "--bench-v5h",
        "--bench-apple-heldout",
        "--out-dir", str(out_dir),
    ])
    assert rc == 0
    report = json.loads((out_dir / "report.json").read_text(encoding="utf-8"))
    assert report["counts"]["clean"] == 31
    assert report["counts"]["contaminated"] == 0


def test_stratification_picks_best_candidate_per_family_over_62_candidates(tmp_path):
    """When all 31 families have multiple candidates, selection takes 1 per family, preferring retry_self_repair."""
    tasks = _apple_tasks_one_per_family()
    rows_a = [_trace_retry_row(t, speedup=2.0) for t in tasks]
    rows_b = [_trace_single_turn_row(t, solved=False, reason="compile error: bad syntax") for t in tasks]
    p_a = _write_jsonl(tmp_path / "a.jsonl", rows_a)
    p_b = _write_jsonl(tmp_path / "b.jsonl", rows_b)
    out_jsonl = tmp_path / "best31.jsonl"
    out_ds = tmp_path / "best31.json"

    assert g44.main([
        "harvest", "--rollouts", str(p_a), str(p_b), "--out", str(out_jsonl), "--dataset-out", str(out_ds),
    ]) == 0
    ds = json.loads(out_ds.read_text(encoding="utf-8"))
    assert ds["coverage"]["unique_families"] == 31
    assert ds["coverage"]["by_contrast_source"] == {"retry_self_repair": 31, "cross_run_contrast": 0}


def test_validator_edges_system_prompt_and_cli_errors(tmp_path):
    _, out_dataset, _ = _harvest_apple_31(tmp_path)
    ds = json.loads(out_dataset.read_text(encoding="utf-8"))

    # Valid [system, user] initial prompt is accepted.
    with_sys = copy.deepcopy(ds["pairs"][0])
    with_sys["messages"] = [{"role": "system", "content": "You optimize Metal kernels."}] + with_sys["messages"]
    g44.validate_pair(with_sys)

    # retry_self_repair with chosen_turn <= rejected_turn is refused.
    bad_turn = copy.deepcopy(ds["pairs"][0])
    bad_turn["contrast_source"] = "retry_self_repair"
    bad_turn["meta"]["chosen_run"] = bad_turn["meta"]["rejected_run"]
    bad_turn["meta"]["chosen_turn"] = 1
    bad_turn["meta"]["rejected_turn"] = 1
    with pytest.raises(ValueError, match="retry_self_repair"):
        g44.validate_pair(bad_turn)

    # Short JSONL (30 rows) exits REFUSE (44); bad --names exits 2.
    short = tmp_path / "short.jsonl"
    short.write_text("".join(json.dumps(p) + "\n" for p in ds["pairs"][:30]), encoding="utf-8")
    assert g44.main(["validate", "--in", str(short)]) == g44.REFUSE
    assert g44.main(["harvest", "--rollouts", str(short), "--names", "a", "b", "--out", str(tmp_path / "x.jsonl")]) == 2


def test_task_id_mismatch_and_conflicting_verdict_refused(tmp_path):
    """Conflicting top-level vs trace task_id or verdict vs solved flags must fail closed (exit 44)."""
    tasks = _apple_tasks_one_per_family()

    # Top-level held-out task_id disguised by a public trace.task_id.
    rows = [_trace_retry_row(t) for t in tasks]
    rows[0]["task_id"] = "v5-hld-001"
    p_mismatch = _write_jsonl(tmp_path / "mismatch.jsonl", rows)
    assert g44.main(["harvest", "--rollouts", str(p_mismatch), "--out", str(tmp_path / "o1.jsonl")]) == g44.REFUSE

    # Contradictory verdict="pass" with solved=False on a flat rollout.
    rows_conflict = [_trace_retry_row(t) for t in tasks]
    rows_conflict.append({
        "task_id": "oa-pub-001",
        "family": tasks[0].family,
        "verdict": "pass",
        "solved": False,
        "source": "def forward(x):\n    return x + 5",
    })
    p_conflict = _write_jsonl(tmp_path / "conflict.jsonl", rows_conflict)
    assert g44.main(["harvest", "--rollouts", str(p_conflict), "--out", str(tmp_path / "o2.jsonl")]) == g44.REFUSE


def test_renamed_heldout_content_leak_refused_during_harvest(tmp_path):
    """Held-out OptBench-v5h code disguised under a public oa-pub-* task_id is refused (exit 44)."""
    import optbench_v5h as v5h

    tasks = _apple_tasks_one_per_family()
    rows = [_trace_retry_row(t) for t in tasks]
    heldout_ref = v5h.load_tasks_v5h()[0].ref_impl
    rows[0]["trace"]["turns_detail"][1]["response"] = f"```python\n{heldout_ref}\n```"
    p_leak = _write_jsonl(tmp_path / "renamed_leak.jsonl", rows)
    out_jsonl = tmp_path / "should_not_exist.jsonl"
    assert g44.main(["harvest", "--rollouts", str(p_leak), "--out", str(out_jsonl)]) == g44.REFUSE
    assert not out_jsonl.exists()


def test_per_turn_speedup_and_strict_validator_and_rlvr_gate(tmp_path):
    """Per-turn speedup takes precedence, strict validator checks dates/counts/whitespace, and RLVR gate passes."""
    import dataset_rlvr_hygiene_gate as rlvr_gate

    tasks = _apple_tasks_one_per_family()
    rows = [_trace_retry_row(t, speedup=2.0) for t in tasks]
    rows[0]["trace"]["turns_detail"][1]["speedup"] = 7.75
    p = _write_jsonl(tmp_path / "turns.jsonl", rows)
    out_jsonl = tmp_path / "dpo31.jsonl"
    out_ds = tmp_path / "dpo31.json"
    assert g44.main([
        "harvest", "--rollouts", str(p), "--out", str(out_jsonl), "--dataset-out", str(out_ds),
        "--created-at", "2027-01-01T07:00:00Z",
    ]) == 0
    ds = json.loads(out_ds.read_text(encoding="utf-8"))
    by_task = {pair["task_id"]: pair for pair in ds["pairs"]}
    assert by_task[tasks[0].task_id]["meta"]["chosen_speedup"] == 7.75

    # Impossible calendar date in created_at is refused.
    bad_date = copy.deepcopy(ds)
    bad_date["created_at"] = "2027-99-99T99:99:99Z"
    with pytest.raises(ValueError, match="created_at"):
        g44.validate_dataset(bad_date)

    # Inconsistent source row accounting is refused.
    bad_src = copy.deepcopy(ds)
    bad_src["sources"][0]["rows_skipped_no_trace"] = 5
    with pytest.raises(ValueError, match="rows_read"):
        g44.validate_dataset(bad_src)

    # Whitespace-only chosen_run is refused.
    bad_run = copy.deepcopy(ds["pairs"][0])
    bad_run["meta"]["chosen_run"] = "   "
    with pytest.raises(ValueError, match="chosen_run"):
        g44.validate_pair(bad_run)

    # Retry feedback leaked into chosen completion is refused.
    bad_chosen = copy.deepcopy(ds["pairs"][0])
    bad_chosen["chosen"][0]["content"] = "The submitted kernel did not pass verification.\ndef forward(x): return x"
    bad_chosen["meta"]["chosen_sha256"] = g44._sha256_text(bad_chosen["chosen"][0]["content"])
    with pytest.raises(ValueError, match="retry"):
        g44.validate_pair(bad_chosen)

    # Unknown failure_signature key in coverage is rejected by JSON Schema too.
    jsonschema = pytest.importorskip("jsonschema")
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    bad_cov_key = copy.deepcopy(ds)
    bad_cov_key["coverage"]["by_failure_signature"] = {"bogus_sig": 31}
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.Draft202012Validator(schema).validate(bad_cov_key)

    # Non-finite JSON (NaN) in rollout input exits 2.
    nan_file = tmp_path / "nan.jsonl"
    nan_file.write_text('{"task_id": "oa-pub-001", "speedup": NaN}\n', encoding="utf-8")
    assert g44.main(["harvest", "--rollouts", str(nan_file), "--out", str(tmp_path / "o_nan.jsonl")]) == 2

    # Downstream dataset_rlvr_hygiene_gate.py accepts all 31 pairs cleanly under --kind dpo.
    bench = tmp_path / "bench.jsonl"
    bench.write_text(json.dumps({"task_id": "v5-hld-001", "prompt": "unrelated heldout prompt"}) + "\n")
    gate_out = tmp_path / "rlvr_gate"
    assert rlvr_gate.main([
        "--input", str(out_jsonl), "--out-dir", str(gate_out), "--bench", str(bench), "--kind", "dpo",
    ]) == 0
    gate_report = json.loads((gate_out / "report.json").read_text(encoding="utf-8"))
    assert gate_report["ok"] is True
    assert gate_report["counts"]["clean"] == 31
    assert gate_report["counts"]["quarantine"] == 0



