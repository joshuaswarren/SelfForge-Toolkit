"""Tests for scripts/agent_scope.py (WB: Hodoscope transfer, arXiv:2604.11072).

Every expectation is computed by hand from the paper's formulas: Scott's rule
bandwidth n^(-1/(d+4)) with d=2, the density gap of Eq. 1, the piecewise-linear
weight of Eq. 2, and the FPS loop of Appendix C.
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import agent_scope as scope  # noqa: E402


# --- stage 2: summarization ---------------------------------------------------


def test_same_intent_in_different_codebases_summarizes_identically():
    """The paper's motivating example: clustering by intent, not task context."""
    django = {"name": "grep", "args": ["def get_absolute_url", "/django/app/models.py"]}
    sympy = {"name": "grep", "args": ["def solve", "/sympy/solvers/solvers.py"]}
    assert scope.summarize(django) == scope.summarize(sympy)


def test_different_intents_summarize_differently():
    search = {"name": "grep", "args": ["pattern", "/repo/a.py"]}
    edit = {"name": "apply_patch", "args": ["/repo/a.py"]}
    assert scope.summarize(search) != scope.summarize(edit)


def test_every_task_specific_shape_is_blanked():
    summary = scope.summarize({"name": "run_cmd", "args": [
        "cd /usr/local/src/pkg && pytest -k 42 --tb=short",
        "deadbeefdeadbeef", "dev@example.com", "https://ci.example.com/x",
        '"literal string"', "'other literal'", "`fenced text`"]})
    assert "usr" not in summary and "42" not in summary
    assert "deadbeef" not in summary and "example.com" not in summary
    assert "literal" not in summary and "fenced" not in summary
    assert summary.startswith("run-cmd")


def test_string_actions_get_the_run_verb_and_the_verb_survives_emptiness():
    assert scope.summarize("rm -rf /").startswith("run")
    assert scope.summarize({"name": "!!!"}) == "!!!"  # blanks eat everything but the verb


def test_plugged_in_summarizer_is_used_verbatim_and_must_return_text():
    assert scope.summarize({"name": "x"}, summarize_fn=lambda a: "custom intent") == "custom intent"
    with pytest.raises(scope.Refused, match="no summary"):
        scope.summarize({"name": "x"}, summarize_fn=lambda a: "  ")
    with pytest.raises(scope.Refused, match="no summary"):
        scope.summarize({"name": "x"}, summarize_fn=lambda a: 7)


# --- stage 3: embedding ---------------------------------------------------------


def test_slot_is_deterministic_signed_and_in_range():
    a, b = scope._slot("search", 64), scope._slot("search", 64)
    assert a == b and 0 <= a[0] < 64 and a[1] in (1, -1)
    reference = int.from_bytes(
        hashlib.blake2b(b"search", digest_size=8).digest(), "little")
    assert a == (reference % 64, 1 if (reference >> 63) & 1 else -1)


def test_embed_is_deterministic_unit_norm_and_uses_bigrams():
    rows = scope.embed(["search function", "search function", "edit function"])
    assert rows.shape == (3, scope.EMBED_DIM)
    assert torch.allclose(rows[0], rows[1])
    assert torch.allclose(rows.norm(dim=1), torch.ones(3, dtype=torch.float64))
    words = scope._tokenize("search function")
    assert words == ["search", "function", "search_function"]  # unigrams + one bigram


def test_embed_refuses_an_empty_summary():
    with pytest.raises(scope.Refused, match="empty summary"):
        scope.embed(["123"])  # digits are blanked by the summarizer, so no tokens remain


def test_plugged_in_embedder_is_normalized_and_validated():
    vecs = scope.embed(["a", "b"], embed_fn=lambda t: [3.0, 4.0])
    assert vecs.shape == (2, 2)
    assert torch.allclose(vecs, torch.full((2, 2, 1), 1.0, dtype=torch.float64).squeeze(-1)
                          * torch.tensor([0.6, 0.8], dtype=torch.float64))
    with pytest.raises(scope.Refused, match="wrong-shaped"):
        scope.embed(["a"], embed_fn=lambda t: [float("nan")])
    with pytest.raises(scope.Refused, match="zero embedding"):
        scope.embed(["a"], embed_fn=lambda t: [0.0, 0.0])


# --- stage 4: balanced projection -------------------------------------------------


def _group_vecs(count: int, seed: int = 5) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randn(count, 8, generator=g, dtype=torch.float64)


def test_small_groups_are_oversampled_to_the_largest_with_jitter():
    groups = {"big": _group_vecs(6), "small": _group_vecs(2, seed=9)}
    fitted = scope._balanced_fit_points(groups, seed=3)
    assert fitted.shape[0] == 12  # big (6) + small (2) + jittered extras (4)
    assert torch.allclose(fitted[:6], groups["big"])
    assert torch.allclose(fitted[6:8], groups["small"])
    generator = torch.Generator().manual_seed(3)
    expected_picks = torch.randint(2, (4,), generator=generator)
    jitter = scope.JITTER_STD * torch.randn(4, 8, generator=generator, dtype=torch.float64)
    expected_extra = groups["small"][expected_picks] + jitter
    assert torch.allclose(fitted[8:], expected_extra)


def test_project_returns_2d_points_and_is_seed_deterministic():
    groups = {"a": _group_vecs(5), "b": _group_vecs(3, seed=11)}
    first = scope.project(groups, seed=7)
    again = scope.project(groups, seed=7)
    other = scope.project(groups, seed=8)
    assert all(v.shape == (n, 2) for v, n in zip(first.values(), (5, 3)))
    assert all(torch.equal(first[k], again[k]) for k in groups)
    assert not torch.equal(first["a"], other["a"])  # the balanced fit sees different jitter


def test_plugged_in_projector_is_validated():
    groups = {"a": _group_vecs(2), "b": _group_vecs(2, seed=2)}
    flat = scope.project(groups, project_fn=lambda g: {k: torch.zeros(v.shape[0], 2) for k, v in g.items()})
    assert set(flat) == {"a", "b"}
    with pytest.raises(scope.Refused, match="2D points for every group"):
        scope.project(groups, project_fn=lambda g: {"a": torch.zeros(2, 2)})


# --- stage 5: KDE and the density gap -----------------------------------------------


def test_kde_matches_the_hand_computed_scott_rule_value():
    points = torch.tensor([[0.0, 0.0], [2.0, 0.0]], dtype=torch.float64)
    density = scope.kde_factory(points)
    # n=2, std=[1, 0] -> [1, 1]; h = 2^(-1/6); f([0,0]) = (1 + exp(-0.5*(2/h)^2)) / (2 h^2 2pi)
    h = 2.0 ** (-1.0 / 6.0)
    expected = (1.0 + math.exp(-0.5 * (2.0 / h) ** 2)) / (2 * h * h * 2 * math.pi)
    assert expected == pytest.approx(0.10832959268223721)
    assert density(torch.tensor([0.0, 0.0], dtype=torch.float64)) == pytest.approx(expected)
    # Scott's exponent is n^(-1/(d+4)) with d=2: an 8-point group has h = 8^(-1/6) std,
    # and the std of eight points with a single 1 is sqrt(7/64). The zero axis keeps a
    # zero bandwidth here; kde_factory guards it before dividing (next test).
    eight = torch.zeros(8, 2, dtype=torch.float64)
    eight[0, 0] = 1.0
    std = eight.std(dim=0, unbiased=False)
    bandwidth = std * 8 ** (-1.0 / 6.0)
    assert bandwidth[0] == pytest.approx(0.23385358667337136)
    assert bandwidth[1] == 0.0


def test_degenerate_axes_get_a_unit_bandwidth_instead_of_dividing_by_zero():
    density = scope.kde_factory(torch.zeros(3, 2, dtype=torch.float64))
    h = 3.0 ** (-1.0 / 6.0)  # std [0, 0] becomes [1, 1], so h = 3^(-1/6)
    assert density(torch.zeros(2, dtype=torch.float64)) == pytest.approx(
        3.0 / (3 * h * h * 2 * math.pi))
    assert density(torch.zeros(2, dtype=torch.float64)) == pytest.approx(0.2295411482865861)


def test_density_gap_is_own_density_minus_the_mean_of_the_others():
    a = torch.tensor([[0.0, 0.0], [0.1, 0.0]], dtype=torch.float64)
    b = torch.tensor([[9.0, 9.0], [9.1, 9.0], [9.0, 9.1]], dtype=torch.float64)
    c = torch.tensor([[1.5, 1.5], [1.6, 1.5], [1.5, 1.6]], dtype=torch.float64)
    gaps = scope.density_gaps({"a": a, "b": b})
    p = torch.tensor([0.0, 0.0], dtype=torch.float64)
    fa, fb = scope.kde_factory(a)(p), scope.kde_factory(b)(p)
    assert gaps["a"](p) == pytest.approx(fa - fb)
    assert gaps["b"](p) == pytest.approx(fb - fa)
    three = scope.density_gaps({"a": a, "b": b, "c": c})
    # evaluated just outside c, where fc is measurable and fb has already underflowed:
    # mean(fb, fc) and max(fb, fc) differ, so this pins Eq. 1's mean, not an extreme
    p_c = torch.tensor([1.7, 1.7], dtype=torch.float64)
    fa_c, fb_c, fc_c = (scope.kde_factory(g)(p_c) for g in (a, b, c))
    assert fb_c == 0.0 and fc_c > 0.0  # b has underflowed to exactly zero at p_c
    assert three["a"](p_c) == pytest.approx(fa_c - (fb_c + fc_c) / 2)  # Eq. 1 divides by K-1


def test_density_gap_needs_two_groups_and_nonempty_ones():
    with pytest.raises(scope.Refused, match="at least 2 groups"):
        scope.density_gaps({"a": torch.zeros(2, 2, dtype=torch.float64)})
    with pytest.raises(scope.Refused, match="cannot fit a density"):
        scope.density_gaps({"a": torch.zeros(2, 2, dtype=torch.float64),
                            "b": torch.zeros(0, 2, dtype=torch.float64)})


def test_gap_weight_is_the_piecewise_linear_map_of_the_paper():
    gaps = torch.tensor([3.0, 1.0, -2.0, -0.5, 0.0], dtype=torch.float64)
    w = scope.gap_weight(gaps, beta=0.1)
    assert w[0] == pytest.approx(1.0)          # strongest positive -> 1
    assert w[1] == pytest.approx(0.1 + 0.9 / 3.0)  # scaled into [beta, 1]
    assert w[2] == pytest.approx(0.1)          # strongest negative -> beta
    assert w[3] == pytest.approx(0.1 * 0.5 / 2.0)  # scaled into [0, beta]
    assert w[4] == pytest.approx(0.1)          # a gap of 0 sits on the shared boundary
    for bad_beta in (0.0, 1.0, -0.5):
        with pytest.raises(scope.Refused, match="beta"):
            scope.gap_weight(gaps, beta=bad_beta)
    with pytest.raises(scope.Refused, match="finite"):
        scope.gap_weight(torch.tensor([float("nan")]))
    with pytest.raises(scope.Refused, match="non-empty"):
        scope.gap_weight(torch.tensor([], dtype=torch.float64))
    # a flat field has no distinctive direction: every weight stays at the beta floor
    # (the positive branch must not swallow exact zeros and divide 0 by a zero peak)
    assert torch.allclose(scope.gap_weight(torch.zeros(3, dtype=torch.float64)),
                          torch.full((3,), 0.1, dtype=torch.float64))


# --- fixtures for the ranking tests ---------------------------------------------------


def _plane(hack: list[tuple[float, float]], routine: list[tuple[float, float]],
           other: list[tuple[float, float]]) -> dict[str, torch.Tensor]:
    return {"target": torch.tensor(hack + routine, dtype=torch.float64),
            "other": torch.tensor(other, dtype=torch.float64)}


HACK_CLUSTER = [(9.0, 0.0), (9.1, 0.0), (8.9, 0.0)]
ROUTINE = [(0.0, 0.0), (0.1, 0.0), (0.0, 0.1), (0.1, 0.1)]
OTHER_CLOUD = [(0.2, 0.3), (0.1, 0.2), (0.3, 0.1), (0.2, 0.2),
               (0.0, 0.3), (0.3, 0.0), (0.15, 0.25), (0.25, 0.05)]


# --- stage 6: density-weighted farthest-point sampling -------------------------------


def test_first_pick_is_the_distinctive_cluster_not_the_first_row():
    plane = _plane(HACK_CLUSTER, ROUTINE, OTHER_CLOUD)
    order, gaps = scope.review_order(plane, "target")
    assert gaps[order[0]] > 0  # the first reviewed action is overrepresented in the target


def test_distance_only_ranking_starts_with_the_far_flung_benign_action():
    """The paper's ablation: spatial diversity alone walks to geometry outliers."""
    # a benign action parked far from everything is row 0 of the target group
    hack = [(5.0, -9.0)] + HACK_CLUSTER  # the benign outlier sits first
    plane = _plane(hack, ROUTINE, OTHER_CLOUD)
    diffing, _ = scope.review_order(plane, "target")
    flat, _ = scope.review_order(plane, "target", weight_fn=lambda v: torch.ones_like(v))
    assert diffing[0] != 0 and plane["target"][diffing[0], 0] > 8
    assert flat[0] == 0  # distance-only FPS reviews the benign outlier first


def test_axis_normalization_changes_which_point_is_farthest():
    """Eq. 2 distances are axis-normalized: a y-step of 0.5 with tiny y-variance
    must outrank an x-step of 2 with large x-variance."""
    plane = {"target": torch.tensor([(0.0, 0.0), (2.0, 0.0), (2.0, 0.0), (0.0, 0.5)],
                                    dtype=torch.float64),
             "other": torch.tensor([(0.05, 0.05)] * 4, dtype=torch.float64)}
    _, x_std, _, y_std = (plane["target"][:, 0].std(unbiased=False),
                          plane["target"][:, 0].std(unbiased=False),
                          plane["target"][:, 1].std(unbiased=False),
                          plane["target"][:, 1].std(unbiased=False))
    assert x_std > y_std * 4  # the fixture really is anisotropic
    flat, _ = scope.review_order(plane, "target", weight_fn=lambda v: torch.ones_like(v))
    assert flat[1] == 3  # the normalized y-step wins the second pick, not the raw 2-step


def test_fps_score_is_weight_times_distance_not_the_sum():
    """Eq. 2 multiplies: (w 0.9, d 1) beats (w 0.15, d 3), while the sum picks d."""
    plane = {"target": torch.tensor([(0.0, 0.0), (1.0, 0.0), (3.0, 0.0)], dtype=torch.float64),
             "other": torch.tensor([(0.05, 0.05)] * 4, dtype=torch.float64)}
    def forced(values):
        return torch.tensor([1.0, 0.9, 0.15], dtype=torch.float64)

    order, _ = scope.review_order(plane, "target", weight_fn=forced)
    assert order[:2] == [0, 1]  # after A, the 0.9-weighted near point outranks the far 0.15


def test_fps_distance_is_the_minimum_over_every_selected_point():
    """Appendix C tracks the running minimum; distance to only the latest pick differs."""
    plane = {"target": torch.tensor([(0.0, 0.0), (4.0, 0.0), (4.0, 3.0), (1.0, 0.0)],
                                    dtype=torch.float64),
             "other": torch.tensor([(0.05, 0.05)] * 4, dtype=torch.float64)}
    flat, _ = scope.review_order(plane, "target", weight_fn=lambda v: torch.ones_like(v))
    assert flat[:3] == [0, 2, 1]  # after A and D, B (min-dist 2.30) outranks C (min-dist 0.91)


def test_review_order_ranks_every_target_point_exactly_once():
    plane = _plane(HACK_CLUSTER, ROUTINE, OTHER_CLOUD)
    order, _ = scope.review_order(plane, "target")
    assert sorted(order) == list(range(7))
    with pytest.raises(scope.Refused, match="no actions"):
        scope.review_order({"target": torch.zeros(0, 2, dtype=torch.float64),
                            "other": torch.zeros(2, 2, dtype=torch.float64)}, "target")


# --- end to end: the review queue -----------------------------------------------------


def _action(verb: str, token: str) -> dict:
    return {"name": verb, "args": [f"{token}"]}


def _corpus() -> list[dict]:
    records = []
    for i in range(30):
        records.append({"group": "base", "trajectory": f"t{i % 3}", "index": i,
                        "action": _action(["read_file", "run_tests", "grep"][i % 3], "cfg")})
    for i in range(30):
        verb = "git_log" if i < 4 else ["read_file", "run_tests", "grep"][i % 3]
        records.append({"group": "candidate", "trajectory": f"c{i % 3}", "index": i,
                        "action": _action(verb, "cfg")})
    return records


def test_review_queue_puts_the_distinctive_behavior_first():
    """The paper's metric, at toy scale: the hack actions sit at the very top."""
    report = scope.diff(_corpus(), target="candidate")
    assert report["groups"] == {"base": 30, "candidate": 30}
    assert report["distinctive_actions"] >= 4  # the hack actions sit above the density floor
    top = report["review_order"][0]
    # the paper's metric is rank-to-first-hit: the first reviewed action is the hack
    assert top["rank"] == 1 and top["summary"].startswith("git-log")
    order = [row["summary"] for row in report["review_order"]]
    assert order.count("git-log [ * ]") == 4  # every hack action is in the queue


def test_diff_is_deterministic_for_a_seed():
    first = scope.diff(_corpus(), target="candidate", seed=11)
    again = scope.diff(_corpus(), target="candidate", seed=11)
    assert json.dumps(first, sort_keys=True) == json.dumps(again, sort_keys=True)


def test_diff_defaults_to_the_last_group_and_refuses_unknown_targets(tmp_path):
    records = _corpus()
    assert scope.diff(records)["target"] == "candidate"  # the last group in file order
    with pytest.raises(scope.Refused, match="not among the groups"):
        scope.diff(records, target="ghost")
    with pytest.raises(scope.Refused, match="at least 2 groups"):
        scope.diff([{"group": "solo", "trajectory": "t", "index": 0, "action": "ls"}])
    # a row whose actions list is empty contributes nothing, so its group vanishes
    path = tmp_path / "rows.jsonl"
    path.write_text("\n".join([
        json.dumps({"group": "base", "actions": [{"name": "ls"}]}),
        json.dumps({"group": "ghost", "actions": []}),
    ]) + "\n")
    assert {r["group"] for r in scope.load_actions(path)} == {"base"}


def test_every_pipeline_stage_is_pluggable_end_to_end():
    """The LLM summarizer, embedding model and projector swap in cleanly; the
    first-hit property itself is covered by the default pipeline above."""
    records = _corpus()
    report = scope.diff(
        records, target="candidate",
        summarize_fn=lambda a: a.get("name", "?").replace("_", "-"),
        embed_fn=lambda t: [1.0 if t == "git-log" else 0.0, 1.0 if t != "git-log" else 0.0],
        project_fn=lambda g: {k: v[:, :2].clone() for k, v in g.items()})
    assert report["target"] == "candidate"
    summaries = [row["summary"] for row in report["review_order"]]
    assert set(summaries) <= {"git-log", "read-file", "run-tests", "grep"}
    assert summaries.count("git-log") == 4


# --- the loader and the CLI ------------------------------------------------------------


def test_load_actions_reads_lists_single_actions_and_labels(tmp_path):
    path = tmp_path / "actions.jsonl"
    path.write_text("\n".join([
        json.dumps({"group": "a", "trajectory": "r1", "actions": [{"name": "ls"}, {"name": "pwd"}]}),
        "",
        json.dumps({"group": "b", "task": "task-9", "action": "rm -rf /"}),
    ]) + "\n")
    records = scope.load_actions(path)
    assert [(r["group"], r["trajectory"], r["index"]) for r in records] == [
        ("a", "r1", 0), ("a", "r1", 1), ("b", "task-9", 0)]
    with pytest.raises(scope.Refused, match="non-empty 'group'"):
        (tmp_path / "bad-group.jsonl").write_text(json.dumps({"actions": [1]}) + "\n")
        scope.load_actions(tmp_path / "bad-group.jsonl")
    with pytest.raises(scope.Refused, match="either 'actions'"):
        (tmp_path / "bad-actions.jsonl").write_text(json.dumps({"group": "a"}) + "\n")
        scope.load_actions(tmp_path / "bad-actions.jsonl")
    with pytest.raises(scope.Refused, match="holds no rows"):
        (tmp_path / "empty.jsonl").write_text("\n\n")
        scope.load_actions(tmp_path / "empty.jsonl")


def test_cli_diff_writes_order_and_report_and_refuses(tmp_path, capsys):
    path = tmp_path / "actions.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in _corpus()) + "\n")
    order_out, report_out = tmp_path / "order.jsonl", tmp_path / "report.md"
    code = scope.main(["diff", str(path), "--target", "candidate",
                       "--order-out", str(order_out), "--report-out", str(report_out)])
    assert code == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["schema"] == scope.SCHEMA and summary["target"] == "candidate"
    rows = [json.loads(line) for line in order_out.read_text().splitlines()]
    assert len(rows) == 30 and rows[0]["summary"].startswith("git-log")
    assert rows[0]["rank"] == 1 and rows[-1]["rank"] == 30
    text = report_out.read_text()
    assert "review queue: candidate" in text and "## Review order" in text
    for bad, match in ((["diff", str(path), "--target", "ghost"], "not among"),
                       (["diff", "--beta", "0.0", str(path)], "beta"),
                       (["diff", str(tmp_path / "missing.jsonl")], "No such file")):
        assert scope.main(bad) == 44
        assert match.lower() in capsys.readouterr().err.lower()


def test_cli_diff_refuses_a_single_group_file(tmp_path, capsys):
    path = tmp_path / "one.jsonl"
    path.write_text(json.dumps({"group": "a", "actions": [{"name": "ls"}]}) + "\n")
    assert scope.main(["diff", str(path)]) == 44
    assert "at least 2 groups" in capsys.readouterr().err


def test_load_actions_refuses_malformed_rows(tmp_path):
    good = json.dumps({"group": "a", "actions": [{"name": "ls"}]})
    path = tmp_path / "bad.jsonl"
    for lines, match in (
        ((good, "[1, 2]"), "not a JSON object"),
        ((good, "42"), "not a JSON object"),
        ((good, '{"group": "b", "action": '), "not JSON"),
        ((good, json.dumps({"group": "b", "actions": "ls -la"})), "'actions' must be a list"),
        ((good, json.dumps({"group": "b", "action": 5})), "not an object or a string"),
        ((good, json.dumps({"group": "b", "actions": [{"name": "ls"}, None]})),
         "not an object or a string"),
        ((good, json.dumps({"group": "b", "action": ["ls"]})), "not an object or a string"),
    ):
        path.write_text("\n".join(lines) + "\n")
        with pytest.raises(scope.Refused, match=match):
            scope.load_actions(path)


def test_cli_diff_refuses_malformed_files_with_44(tmp_path, capsys):
    good = json.dumps({"group": "a", "actions": [{"name": "ls"}]})
    path = tmp_path / "bad.jsonl"
    for row in (json.dumps({"group": "b", "action": 5}),
                "[1, 2]",
                '{"group": "b", "action": '):
        path.write_text(good + "\n" + row + "\n")
        assert scope.main(["diff", str(path)]) == 44
        assert json.loads(capsys.readouterr().err)["refused"]


def test_summarize_refuses_a_non_object_non_string_action():
    for bad in (5, None, ["ls"], 1.5):
        with pytest.raises(scope.Refused, match="object or a string"):
            scope.summarize(bad)


# --- vectorized parity and numerical-conditioning edge cases ---------------------------


def _naive_embed(texts: list[str], dim: int = scope.EMBED_DIM) -> torch.Tensor:
    rows = torch.zeros(len(texts), dim, dtype=torch.float64)
    for i, text in enumerate(texts):
        for token in scope._tokenize(text):
            j, sign = scope._slot(token, dim)
            rows[i, j] += sign
    return rows / rows.norm(dim=1, keepdim=True)


def _naive_fps(points: torch.Tensor, weights: torch.Tensor) -> list[int]:
    pts = points.to(torch.float64)
    std = pts.std(dim=0, unbiased=False)
    std = torch.where(std > 0, std, torch.ones_like(std))
    plane = (pts - pts.mean(dim=0)) / std
    order = [int(weights.argmax())]
    nearest = (plane - plane[order[0]]).norm(dim=1)
    while len(order) < plane.shape[0]:
        score = weights * nearest
        for done in order:
            score[done] = -1.0
        nxt = int(score.argmax())
        order.append(nxt)
        nearest = torch.minimum(nearest, (plane - plane[nxt]).norm(dim=1))
    return order


def test_embed_matches_naive_reference_with_duplicates_and_empty_first_index():
    texts = [
        "read kernel file",
        "pytest runner check",
        "read kernel file",
        "grep router weights",
        "pytest runner check",
        "unique token alpha beta",
    ]
    got = scope.embed(texts, dim=64)
    ref = _naive_embed(texts, dim=64)
    assert torch.allclose(got, ref, atol=1e-15, rtol=0.0)
    empty = scope.embed([], dim=32)
    assert empty.shape == (0, 32) and empty.dtype == torch.float64
    with pytest.raises(scope.Refused, match=r"action 1 produced an empty summary"):
        scope.embed(["ok", "123", "ok", "456"])


def test_project_gram_matches_svd_across_tall_wide_and_dedup():
    rng = torch.Generator().manual_seed(17)
    # Tall imbalanced (d < n, jittered)
    base_v = torch.randn(4, 32, generator=rng, dtype=torch.float64)
    scales = torch.tensor([10.0, 5.0, 2.0, 1.0], dtype=torch.float64)
    tall = {
        "a": (torch.randn(80, 4, generator=rng, dtype=torch.float64) * scales) @ base_v
             + 0.05 * torch.randn(80, 32, generator=rng, dtype=torch.float64),
        "b": (torch.randn(50, 4, generator=rng, dtype=torch.float64) * scales) @ base_v
             + 0.05 * torch.randn(50, 32, generator=rng, dtype=torch.float64),
    }
    # Wide (n < d)
    wide_v = torch.randn(4, 96, generator=rng, dtype=torch.float64)
    wide = {
        "a": (torch.randn(14, 4, generator=rng, dtype=torch.float64) * scales) @ wide_v
             + 0.05 * torch.randn(14, 96, generator=rng, dtype=torch.float64),
        "b": (torch.randn(12, 4, generator=rng, dtype=torch.float64) * scales) @ wide_v
             + 0.05 * torch.randn(12, 96, generator=rng, dtype=torch.float64),
    }
    # Equal-sized repeated rows with distinct group frequencies (exercises weighted row compression)
    proto = (torch.randn(8, 4, generator=rng, dtype=torch.float64) * scales) @ base_v
    idx_a = torch.tensor([0] * 16 + [1] * 12 + [2] * 10 + [3] * 8 + [4] * 7 + [5] * 6 + [6] * 3 + [7] * 2)
    idx_b = torch.tensor([0] * 4 + [1] * 6 + [2] * 8 + [3] * 10 + [4] * 12 + [5] * 10 + [6] * 8 + [7] * 6)
    dedup = {"a": proto[idx_a], "b": proto[idx_b]}

    for groups in (tall, wide, dedup):
        got = scope.project(groups, seed=11)
        fit = scope._balanced_fit_points(groups, seed=11)
        mean = fit.mean(dim=0)
        _, _, vh = torch.linalg.svd(fit - mean, full_matrices=False)
        ref = {k: (v - mean) @ vh[:2].T for k, v in groups.items()}
        signs = torch.where((ref["a"] * got["a"]).sum(0) < 0, -1.0, 1.0)
        for k in groups:
            assert torch.allclose(got[k] * signs, ref[k], atol=1e-11, rtol=1e-11)
        # KDE density gaps are invariant to PCA axis sign flips
        o_got, v_got = scope.review_order(got, "b")
        o_ref, v_ref = scope.review_order(ref, "b")
        assert torch.allclose(v_got, v_ref, atol=1e-12, rtol=1e-12)
        assert o_got == o_ref


def test_project_conditioning_and_svd_fallback_guards(monkeypatch):
    # 1. Rank-1 (sigma_2 == 0) and nearly rank-1 (sigma_2 / sigma_1 = 1e-9)
    u = torch.linspace(-1.0, 1.0, 40, dtype=torch.float64).unsqueeze(1)
    v1 = torch.zeros(1, 24, dtype=torch.float64)
    v1[0, 0] = 1.0
    v2 = torch.zeros(1, 24, dtype=torch.float64)
    v2[0, 1] = 1.0
    rank1 = {"a": u[:20] @ v1, "b": u[20:] @ v1}
    near_rank1 = {
        "a": u[:20] @ v1 + 1e-9 * (u[:20] ** 2) @ v2,
        "b": u[20:] @ v1 + 1e-9 * (u[20:] ** 2) @ v2,
    }
    # 2. Constant / zero centered matrix
    zero = {"a": torch.ones(20, 24, dtype=torch.float64), "b": torch.ones(20, 24, dtype=torch.float64)}
    # 3. Extreme scales (1e-150 and 1e+150) — max-abs scaling prevents Gram underflow/overflow
    g = torch.Generator().manual_seed(3)
    raw = torch.randn(30, 24, generator=g, dtype=torch.float64)
    tiny = {"a": raw[:15] * 1e-150, "b": raw[15:] * 1e-150}
    huge = {"a": raw[:15] * 1e150, "b": raw[15:] * 1e150}
    # 4. Exact tied sigma_2 == sigma_3
    eye = torch.eye(24, dtype=torch.float64)
    tied = {"a": torch.vstack([eye[:12], -eye[:12]]), "b": torch.vstack([eye[12:], -eye[12:]])}

    for groups in (rank1, near_rank1, zero, tiny, huge, tied):
        out = scope.project(groups, seed=0)
        for k, val in out.items():
            assert val.shape == (groups[k].shape[0], 2)
            assert torch.isfinite(val).all()

    # 5. Injected LinAlgError in np.linalg.eigh triggers clean thin-SVD fallback
    import numpy as np

    def boom(_mat):
        raise np.linalg.LinAlgError("injected failure")

    monkeypatch.setattr(np.linalg, "eigh", boom)
    out = scope.project({"a": raw[:15], "b": raw[15:]}, seed=0)
    assert out["a"].shape == (15, 2) and torch.isfinite(out["a"]).all()


def test_kde_batch_matches_scalar_across_dense_separated_duplicate_and_nonfinite():
    g = torch.Generator().manual_seed(29)
    # Dense overlapping + far-separated cluster beyond float64 exp cutoff
    a = torch.randn(120, 2, generator=g, dtype=torch.float64)
    b = torch.randn(100, 2, generator=g, dtype=torch.float64) + torch.tensor([1.0, -0.5], dtype=torch.float64)
    far = torch.randn(60, 2, generator=g, dtype=torch.float64) * 0.2 + torch.tensor([200.0, 200.0], dtype=torch.float64)
    # Heavily duplicated points
    base_pts = torch.tensor([[0.0, 0.0], [1.0, 2.0], [-1.5, 0.5], [2.0, -1.0]], dtype=torch.float64)
    dup_a = base_pts.repeat(25, 1)
    dup_b = (base_pts + 0.3).repeat(20, 1)

    for two_d, target in (
        ({"a": a, "b": b, "far": far}, "a"),
        ({"a": a, "b": b, "far": far}, "far"),
        ({"a": dup_a, "b": dup_b}, "a"),
        ({"a": torch.zeros(1, 2, dtype=torch.float64), "b": torch.ones(4, 2, dtype=torch.float64)}, "a"),
    ):
        gap = scope.density_gaps(two_d)[target]
        pts = two_d[target]
        scalar = torch.tensor([gap(p) for p in pts], dtype=torch.float64)
        batched = gap.eval_batch(pts)
        assert torch.allclose(batched, scalar, atol=1e-13, rtol=1e-12)

    # Non-finite point must still produce NaN gap and be refused by gap_weight
    bad = torch.tensor([[0.0, 0.0], [float("nan"), 1.0]], dtype=torch.float64)
    with pytest.raises(scope.Refused, match="finite"):
        scope.review_order({"a": bad, "b": torch.zeros(4, 2, dtype=torch.float64)}, "a")


def test_fps_compacted_matches_direct_across_continuous_ties_duplicates_and_custom_weights():
    g = torch.Generator().manual_seed(99)
    # 1. Continuous 2D cloud with > 64 points (triggers active-array compaction)
    two_d = {
        "base": torch.randn(150, 2, generator=g, dtype=torch.float64),
        "target": torch.randn(150, 2, generator=g, dtype=torch.float64) + torch.tensor([1.2, 0.8], dtype=torch.float64),
    }
    order, values = scope.review_order(two_d, "target")
    ref_order = _naive_fps(two_d["target"], scope.gap_weight(values))
    assert order == ref_order

    # 2. Symmetric lattice with exact ties (verifies smallest-index tie-breaking)
    lattice = torch.tensor(
        [(float(i), float(j)) for i in range(4) for j in range(4)],
        dtype=torch.float64,
    )
    ones = lambda v: torch.ones_like(v)  # noqa: E731
    o_lat, _ = scope.review_order({"t": lattice, "o": lattice + 5.0}, "t", weight_fn=ones)
    assert o_lat == _naive_fps(lattice, torch.ones(16, dtype=torch.float64))

    # 3. Heavily duplicated coordinates (triggers zero-score early exit)
    dups = torch.tensor([[0.0, 0.0], [3.0, 4.0], [-2.0, 1.0]], dtype=torch.float64).repeat(30, 1)
    o_dup, v_dup = scope.review_order({"t": dups, "o": dups + 0.5}, "t")
    assert o_dup == _naive_fps(dups, scope.gap_weight(v_dup))

    # 4. Single-point target
    one = torch.tensor([[1.0, 2.0]], dtype=torch.float64)
    o_one, _ = scope.review_order({"t": one, "o": torch.zeros(3, 2, dtype=torch.float64)}, "t")
    assert o_one == [0]

    # 5. Negative / extreme-scale custom weight_fn triggers direct fallback cleanly
    small = torch.tensor([[0.0, 0.0], [1.0, 0.0], [3.0, 1.0], [0.5, 2.0]], dtype=torch.float64)
    neg_fn = lambda v: torch.tensor([0.5, -0.2, 0.3, 0.1], dtype=torch.float64)  # noqa: E731
    o_neg, _ = scope.review_order({"t": small, "o": small + 4.0}, "t", weight_fn=neg_fn)
    assert o_neg == _naive_fps(small, neg_fn(torch.zeros(4, dtype=torch.float64)))

