"""Oracles, tied rollouts, scope and CPU receipts for the algorithmic benchmark."""
from dataclasses import replace
from itertools import accumulate, product
import json
import math

import numpy as np
import pytest

from scripts import bench_looped_wsp_algorithmic as bench
from scripts import looped_wsp as wsp
from scripts.looped_wsp_workloads import TASKS, flood_distances, life_step


SMOKE = bench.Config(train_boards=2, eval_boards=3, id_size=4, ood_size=6,
                     id_steps=2, ood_steps=5, updates=4, batch_size=16)


def test_flood_distances_walls_and_unreachable_region():
    walls = np.array([[0, 1, 0, 0], [0, 1, 0, 1], [0, 0, 0, 1], [1, 1, 1, 0]], dtype=bool)
    sources = np.zeros_like(walls)
    sources[0, 0] = True
    np.testing.assert_array_equal(flood_distances(walls, sources),
                                  [[0, -1, 6, 7], [1, -1, 5, -1], [2, 3, 4, -1], [-1, -1, -1, -1]])


@pytest.mark.parametrize("dtype", [bool, np.uint8])
def test_flood_distances_multiple_sources_in_strided_rectangles(dtype):
    walls = np.array([[0, 1, 0, 0, 0], [0, 1, 0, 1, 0]], dtype=dtype)
    sources = np.array([[1, 1, 0, 0, 0], [0, 0, 0, 0, 1]], dtype=dtype)
    expected = np.array([[0, -1, 3, 2, 1], [1, -1, 4, -1, 0]])
    np.testing.assert_array_equal(flood_distances(walls.T, sources.T), expected.T)
    np.testing.assert_array_equal(flood_distances(walls, np.zeros_like(sources)), np.full_like(expected, -1))


def test_life_blinker_and_dead_boundary():
    vertical = np.zeros((5, 5), dtype=bool)
    vertical[1:4, 2] = True
    horizontal = vertical.T
    np.testing.assert_array_equal(life_step(vertical), horizontal)
    np.testing.assert_array_equal(life_step(horizontal), vertical)
    edge = np.zeros((5, 5), dtype=bool)
    edge[0, 1:4] = True
    expected = np.zeros_like(edge)
    expected[:2, 2] = True
    np.testing.assert_array_equal(life_step(edge), expected)


def test_life_on_every_strided_two_by_three_board():
    for bits in product((False, True), repeat=6):
        alive = np.array(bits).reshape(3, 2).T
        expected = np.empty_like(alive)
        for r, c in np.ndindex(alive.shape):
            total = np.count_nonzero(alive[max(0, r - 1):r + 2, max(0, c - 1):c + 2])
            expected[r, c] = total == 3 or (total == 4 and alive[r, c])
        np.testing.assert_array_equal(life_step(alive), expected)
        np.testing.assert_array_equal(alive.T.ravel(), bits)


@pytest.mark.parametrize("name", tuple(TASKS))
def test_compiler_matches_oracle_on_unseen_rectangles(name):
    task = TASKS[name]
    block = task.compile()
    rng = np.random.default_rng(19)
    for _ in range(4):
        board = task.sample(rng, 6)[:, :5].copy()
        original = board.copy()
        for loops, target in enumerate(task.trace(board, 8)):
            sparse = wsp.run(block, board, loops)[..., -1]
            dense = wsp.run(block, board, loops, backend="dense")[..., -1]
            np.testing.assert_array_equal(sparse, target)
            np.testing.assert_array_equal(dense, target)
        np.testing.assert_array_equal(board, original)


def test_supervised_mlp_learns_a_tied_update_and_scales_steps():
    task = TASKS["flood_fill"]
    # Supervise local pockets by BFS labels, then roll out on a larger board
    # with a target that cannot be reached under the training horizon.
    features, labels = [], []
    plan = bench._plan((3, 3), task)
    for bits in product((False, True), repeat=len(task.fields) + len(task.offsets)):
        wall, center, *neighbors = bits
        if wall and center:
            continue
        board = np.zeros((3, 3, 2), dtype=bool)
        board[1, 1] = wall, center
        for (dr, dc), source in zip(task.offsets, neighbors):
            board[1 + dr, 1 + dc, -1] = source
        features.append(bench._features(board, plan)[4])
        trace = list(task.trace(board, 1))
        labels.append(trace[-1][1, 1])
    cfg = replace(SMOKE, updates=250, batch_size=48)
    model = bench._fit(np.array(features), np.array(labels), 31, 1, cfg, np.random.default_rng(1))
    np.testing.assert_array_equal(model.forward(np.array(features))[1] >= 0, labels)

    board = np.zeros((6, 6, 2), dtype=bool)
    board[0, 0, -1] = True
    original = board.copy()
    target = np.ones((6, 6), dtype=bool)
    block = task.compile()
    for run in (lambda steps: model.run(board, steps, task), lambda steps: wsp.run(block, board, steps)[..., -1]):
        capped = run(cfg.id_steps)
        assert capped[0, 2] and not capped[0, 3] and not capped[5, 5]
        np.testing.assert_array_equal(run(10), target)
    np.testing.assert_array_equal(board, original)


def test_applicability_skips_dense_moe_and_unregistered_without_execution(monkeypatch):
    def unexpected(*args):
        pytest.fail("attempted to compile or train a rejected workload")

    monkeypatch.setattr(bench, "_compare", unexpected)
    names = ("dense_lm", "moe_lm", "arbitrary_circuit")
    results = bench.benchmark(SMOKE, names)["workloads"]
    for entry, name, reason in zip(results, names, ("content-dependent", "expert routing", "No registered")):
        assert entry == {"workload": name, "status": "skipped", "reason": entry["reason"]}
        assert reason in entry["reason"]
    assert all(bench.applicability(name)[0] for name in TASKS)


def test_abba_pairs_identical_boards_and_counts_exact_once(monkeypatch):
    calls = []

    def record(name, correct_boards):
        def predict(board, loops):
            calls.append((name, board, loops))
            return board in correct_boards
        return predict

    a, b = bench.COMPILED, bench.TRAINED
    predict = {a: record(a, {0, 1, 2}), b: record(b, {1})}
    # Per-board B/A ratios: 4, 2, 1; dividing global medians would give 4/3.
    durations = (1, 4, 4, 1, 3, 6, 6, 3, 4, 4, 4, 4)
    starts, stops = accumulate((0, *durations)), accumulate(durations)
    clock = (tick for pair in zip(starts, stops) for tick in pair)
    monkeypatch.setattr(bench, "perf_counter", lambda: next(clock))
    evaluation = bench._evaluate(predict, [0, 1, 2], [True] * 3, 5)
    assert calls == [(a, 0, 5), (b, 0, 5)] + [
        (name, board, 5) for board in range(3) for name in (a, b, b, a)
    ]
    assert evaluation["abba_mlp_over_wsp"] == 2
    assert evaluation["results"] == {
        a: {"exact": 3, "accuracy": 1, "median_ms": 3000, "p95_ms": 4000},
        b: {"exact": 1, "accuracy": 1 / 3, "median_ms": 4000, "p95_ms": 6000},
    }


def test_abba_rejects_drift_between_identical_rollouts():
    changing = iter((True, True, False))
    predict = {bench.COMPILED: lambda *_: next(changing), bench.TRAINED: lambda *_: True}
    with pytest.raises(AssertionError, match="changed within an ABBA block"):
        bench._evaluate(predict, [0], [True], 5)


def test_cli_json_markdown_schema_and_seed_replay(tmp_path):
    json_path, md_path = tmp_path / "receipt.json", tmp_path / "receipt.md"
    flags = [arg for k, v in vars(SMOKE).items() for arg in ("--" + k.replace("_", "-"), str(v))]
    assert bench.main([*flags, "--json", str(json_path), "--markdown", str(md_path)]) == 0
    receipt = json.loads(json_path.read_text(encoding="utf-8"))
    assert set(receipt) == {"schema_version", "config", "hardware", "method", "workloads"}
    assert receipt["schema_version"] == 2
    assert receipt["config"] == vars(SMOKE)
    hw = receipt["hardware"]
    assert hw["device"] == "cpu" and hw["cpu"] and hw["numpy"] == np.__version__
    replay = bench.benchmark(SMOKE)
    for task, rerun in zip(receipt["workloads"], replay["workloads"], strict=True):
        if task["status"] == "skipped":
            assert task == rerun
            continue
        compiled, mlp = (task["models"][name] for name in (bench.COMPILED, bench.TRAINED))
        assert abs(compiled["parameters"] - mlp["parameters"]) / compiled["parameters"] < .02
        for model in (compiled, mlp):
            assert model["weight_bytes"] == 8 * model["parameters"]
        assert compiled["compile_ms"] >= 0 and mlp["fit_ms"] >= 0 and mlp["training_data_ms"] >= 0
        assert mlp["training_cells"] == SMOKE.train_boards * SMOKE.id_size ** 2 * SMOKE.id_steps
        assert [(row["split"], row["mode"], row["grid_size"], row["target_steps"], row["executed_steps"])
                for row in task["splits"]] == [
            ("id", "full", 4, 2, 2), ("step_ood", "full", 4, 5, 5), ("step_ood", "depth_cap", 4, 5, 2),
            ("size_ood", "full", 6, 2, 2), ("joint_ood", "full", 6, 5, 5), ("joint_ood", "depth_cap", 6, 5, 2),
        ]
        for row, other in zip(task["splits"], rerun["splits"], strict=True):
            assert row["samples"] == SMOKE.eval_boards
            assert math.isfinite(row["abba_mlp_over_wsp"]) and row["abba_mlp_over_wsp"] > 0
            for name, metric in row["results"].items():
                assert set(metric) == {"exact", "accuracy", "median_ms", "p95_ms"}
                assert 0 <= metric["exact"] <= row["samples"]
                assert metric["accuracy"] == metric["exact"] / row["samples"]
                assert 0 <= metric["median_ms"] <= metric["p95_ms"] and math.isfinite(metric["p95_ms"])
                assert metric["exact"] == other["results"][name]["exact"]
            if row["mode"] == "full":
                assert row["results"][bench.COMPILED]["accuracy"] == 1.0
    report = md_path.read_text(encoding="utf-8")
    assert report == bench.markdown(receipt)
    assert "seed=18156" in report and "joint_ood (depth cap)" in report
    assert "ABBA MLP / WSP" in report
    assert "## dense_lm\n\nSkipped:" in report and "## moe_lm\n\nSkipped:" in report


@pytest.mark.parametrize("changes", ({"ood_steps": 2}, {"ood_size": 4}, {"updates": 0}, {"learning_rate": math.nan}))
def test_invalid_budgets(changes):
    with pytest.raises(ValueError):
        replace(SMOKE, **changes)
