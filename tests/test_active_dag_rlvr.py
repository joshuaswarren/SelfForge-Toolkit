"""Offline checks for the active-DAG generator, task receipt and BFS reward."""
import itertools
import json
import random
import subprocess
import sys
from pathlib import Path

import pytest

from scripts import active_dag_rlvr as dag

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "active_dag_rlvr.py"
A, B, C, D, E = (f"v{i:05d}" for i in range(5))
DIAMOND = [(A, B, "on"), (A, C, "on"), (B, E, "on"), (C, E, "on"),
           (B, D, "on"), (D, E, "on"), (A, E, "off")]


def _prompt(edges, start=A, goal=E):
    return dag._prefix(start, goal) + "".join(f"{src} {dst} {state}\n" for src, dst, state in edges)


def _answer(path):
    return json.dumps({"path": path})


@pytest.mark.parametrize("budget", [16_384, 16_385, 16_386, 23_001, 32_768, 65_535, 65_536])
def test_prompt_budget_is_exact_and_consumed_by_graph_rows(budget):
    task = dag.generate_task(budget, seed=2026, mode="reachable")
    assert task["tokenizer"] == "ascii-whitespace/1"
    assert len(task["prompt"].split()) == task["prompt_tokens"] == task["target_tokens"] == budget
    assert not {"answer", "distance", "path", "reachable", "mode"} & task.keys()
    graph = dag.validate_task(task)
    edge_tokens = budget - len(dag._prefix(A, E).split())
    assert graph.edge_count == edge_tokens // 3
    assert graph.active_edge_count < graph.edge_count
    path = dag.shortest_path(graph)
    assert path is not None and len(path) > 20
    assert graph.goal not in graph.active[graph.start]  # a published but inactive direct edge
    assert dag.verify_task(task, _answer(path))["passed"]


def test_scaling_adds_relevant_active_graph_work():
    small, large = [dag.validate_task(dag.generate_task(budget, seed=7, mode="reachable"))
                    for budget in (dag.MIN_TOKENS, dag.MAX_TOKENS)]
    assert len(large.active) > 3.5 * len(small.active)
    assert large.active_edge_count > 3.5 * small.active_edge_count
    assert len(dag.shortest_path(large)) > 3.0 * len(dag.shortest_path(small))

    # Every generated vertex lies on an active start-to-goal path. Increases
    # in graph size are not made of disconnected or inactive-only padding.
    forward = {large.start}
    reverse = {large.goal}
    neighbors = {node: [] for node in large.active}
    for current, targets in large.active.items():
        for target in targets:
            neighbors[target].append(current)
    for seen, adjacency in ((forward, large.active), (reverse, neighbors)):
        work = list(seen)
        for node in work:
            for dest in adjacency[node]:
                if dest not in seen:
                    seen.add(dest)
                    work.append(dest)
    assert forward == reverse == set(large.active)


def test_seeded_tasks_do_not_depend_on_global_random_state():
    before = random.getstate()
    task = dag.generate_task(seed=123)
    assert random.getstate() == before
    assert dag.generate_task(seed=123) == task
    assert dag.generate_task(seed=124)["id"] != task["id"]


def test_negative_examples_contain_an_interior_active_cut():
    task = dag.generate_task(seed=23, mode="unreachable")
    graph = dag.validate_task(task)
    assert graph.active[graph.start]
    assert any(graph.goal in successors for successors in graph.active.values())
    assert graph.active_edge_count > graph.edge_count // 2
    assert dag.shortest_path(graph) is None
    assert dag.verify_task(task, _answer(None)) == {"passed": True, "reward": 1, "reason": "pass"}
    assert dag.verify_task(task, _answer([graph.start, graph.goal]))["reason"] == "inactive_or_missing_edge"


def test_bfs_tie_break_is_deterministic_but_both_shortest_witnesses_pass():
    graph = dag.parse_prompt(_prompt(DIAMOND))
    other = dag.parse_prompt(_prompt(list(reversed(DIAMOND))))
    assert dag.shortest_path(graph) == dag.shortest_path(other) == [A, B, E]
    for middle in (B, C):
        assert dag.score_path(graph, _answer([A, middle, E]))["passed"]
    assert dag.score_path(graph, _answer([A, B, D, E]))["reason"] == "not_shortest"
    assert dag.score_path(graph, _answer([E, C, A]))["reason"] == "wrong_endpoints"
    assert dag.score_path(graph, _answer([A, C, B, E]))["reason"] == "inactive_or_missing_edge"
    assert dag.score_path(graph, _answer(None))["reason"] == "reachable"


def test_bfs_matches_independent_exhaustive_oracle_on_small_graphs():
    nodes = (A, B, C, D, E)
    ordered_pairs = list(itertools.combinations(nodes, 2))
    rng = random.Random(2007)
    for _ in range(20):
        edges = [(u, v, rng.choice(("on", "off"))) for u, v in ordered_pairs]
        active = {(src, dst) for src, dst, state in edges if state == "on"}
        candidates = []
        for n in range(len(nodes) - 1):
            for middle in itertools.combinations(nodes[1:-1], n):
                path = [A, *middle, E]
                if all(pair in active for pair in zip(path, path[1:])):
                    candidates.append(path)
        graph = dag.parse_prompt(_prompt(edges))
        expected = min(candidates, key=lambda path: (len(path), path), default=None)
        assert dag.shortest_path(graph) == expected
        assert dag.score_path(graph, _answer(expected))["reward"] == 1


@pytest.mark.parametrize("completion", [
    "not JSON", "[]", "{}", '{"path":null,"extra":0}', '{"path":null,"path":null}',
    '{"path":["v00000",true,"v00004"]}', '{"path":1e309}', '{"path":NaN}',
    '{"path":["v00000","v99999","v00004"]}', "```json\n{}\n```", " " * (dag.MAX_COMPLETION_CHARS + 1),
])
def test_completion_shape_errors_are_zero_reward(completion):
    verdict = dag.score_path(dag.parse_prompt(_prompt(DIAMOND)), completion)
    assert not verdict["passed"] and verdict["reward"] == 0


@pytest.mark.parametrize(("edges", "diagnostic"), [
    (DIAMOND + [(A, B, "off")], "duplicate edge"),
    (DIAMOND + [(E, A, "off")], "not acyclic"),
    (DIAMOND + [(A, A, "on")], "not acyclic"),
    (DIAMOND + [(A, E, "unknown")], "invalid edge"),
    ([(A, C, "on")], "declare both endpoints"),
])
def test_invalid_graph_is_not_scored_as_a_failed_rollout(edges, diagnostic):
    with pytest.raises(ValueError, match=diagnostic):
        dag.parse_prompt(_prompt(edges))


def test_graph_preserves_ascii_row_and_field_separators():
    prompt = dag._prefix(A, E) + f"\t{A}\x1f{B}\t is  on \r\n{B} {E}\t on\x1e{A} {E} off"
    graph = dag.parse_prompt(prompt)
    assert graph == dag.parse_prompt(_prompt([(A, B, "on"), (B, E, "on"), (A, E, "off")]))
    assert dag.shortest_path(graph) == [A, B, E]


@pytest.mark.parametrize("row", ["", f"{A} {B} is on off", f"{A} v000001 on"])
def test_malformed_graph_row_is_not_skipped_by_batch_parser(row):
    prompt = dag._prefix(A, E) + f"{A} {B} on\n{row}\n{B} {E} on\n"
    with pytest.raises(ValueError, match=rf"invalid edge at line {len(dag.HEADER) + 5}$"):
        dag.parse_prompt(prompt)


@pytest.mark.parametrize(("kwargs", "diagnostic"), [
    ({"target_tokens": 16_383}, "target_tokens"), ({"target_tokens": 65_537}, "target_tokens"),
    ({"target_tokens": True}, "target_tokens"), ({"seed": -1}, "seed"),
    ({"seed": 1 << 64}, "seed"), ({"mode": "fake"}, "mode"),
])
def test_generator_refuses_out_of_contract_sizes_and_seeds(kwargs, diagnostic):
    with pytest.raises(ValueError, match=diagnostic):
        dag.generate_task(**kwargs)


def test_verifier_refuses_stale_metadata_even_with_a_valid_answer():
    task = dag.generate_task(seed=15)
    with pytest.raises(ValueError, match="token count"):
        dag.verify_task(task | {"prompt_tokens": task["prompt_tokens"] - 1}, _answer(None))
    stale_prompt = task["prompt"].rstrip()
    assert stale_prompt != task["prompt"] and dag.count_tokens(stale_prompt) == task["prompt_tokens"]
    with pytest.raises(ValueError, match="task id"):
        dag.verify_task(task | {"prompt": stale_prompt}, _answer(None))
    with pytest.raises(ValueError, match="reference tokenizer"):
        dag.verify_task(task | {"tokenizer": "model-bpe"}, _answer(None))


def test_cli_generates_and_scores_without_a_model(tmp_path):
    generated = subprocess.run([sys.executable, str(SCRIPT), "generate", "--tokens", "16384", "65536",
                                "--seed", "42", "--mode", "reachable"], capture_output=True, text=True, timeout=75)
    assert generated.returncode == 0, generated.stderr
    rows = generated.stdout.splitlines()
    assert [json.loads(line)["prompt_tokens"] for line in rows] == [16_384, 65_536]
    taskfile, answerfile = tmp_path / "task.jsonl", tmp_path / "answer.json"
    taskfile.write_text(rows[0] + "\n", encoding="utf-8")
    task = json.loads(rows[0])
    answerfile.write_text(_answer(dag.shortest_path(dag.validate_task(task))), encoding="utf-8")
    command = [sys.executable, str(SCRIPT), "verify", "--task", str(taskfile), "--completion", str(answerfile)]
    passed = subprocess.run(command, capture_output=True, text=True, timeout=75)
    assert passed.returncode == 0 and json.loads(passed.stdout)["reward"] == 1
    answerfile.write_text(_answer(None), encoding="utf-8")
    failed = subprocess.run(command, capture_output=True, text=True, timeout=75)
    assert failed.returncode == 1 and json.loads(failed.stdout)["reason"] == "reachable"
    taskfile.write_text(json.dumps(task | {"prompt_tokens": 1}), encoding="utf-8")
    invalid = subprocess.run(command, capture_output=True, text=True, timeout=75)
    assert invalid.returncode == 2 and not invalid.stdout and "token count" in invalid.stderr
