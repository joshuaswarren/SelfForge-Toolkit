"""Tests for scripts/artrl_rewriter.py (ArtRL + RSI-Audit) and its
delight.group_advantages / speedup_coverage_reward integration.

Run: python3 -m pytest tests/test_artrl_rewriter.py   (numpy + torch)
"""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import artrl_rewriter as tr
from delight import DelightConfig, dg_weights, group_advantages
from speedup_coverage_reward import Grade, UnfairTask, finish


def ok(speedup, src):
    return tr.Rollout(src, finish(True, [speedup]))


def bad(reason, src):
    return tr.Rollout(src, Grade(False, reason))


def verifier(rollouts, extra=()):
    graded = {r.source: r.grade for r in rollouts}
    graded.update({r.source: r.grade for r in extra})
    return tr.RecordedVerifier(graded)


ALL_PASS = [ok(2.0, "a"), ok(3.0, "b"), ok(4.0, "c"), ok(8.0, "d")]


class TestSignal:
    def test_group_signal(self):
        assert tr.group_signal(ALL_PASS, 1.5) == "all_pass"
        assert tr.group_signal(ALL_PASS, 9.0) == "all_fail"
        assert tr.group_signal(ALL_PASS, 3.5) == "mixed"

    def test_mixed_group_is_left_alone(self):
        task = tr.OptTask("opt-1", "gemv", 3.5)
        new, rev, _ = tr.rewrite(task, ALL_PASS, tr.TaskMemory(),
                                 verifier(ALL_PASS))
        assert new is task and rev is None


class TestHarder:
    def test_raise_target_toward_best_trace(self):
        task = tr.OptTask("opt-1", "gemv", 1.5)
        mem = tr.TaskMemory()
        new, rev, verdict = tr.rewrite(task, ALL_PASS, mem, verifier(ALL_PASS))
        assert verdict.ok, verdict.problems
        assert rev.op == "raise_target" and rev.reference == "d"
        # geometric midpoint of the group's own spread (2x .. 8x)
        assert new.target == pytest.approx(4.0)
        assert new.version == 1
        assert tr.group_signal(ALL_PASS, new.target) == "mixed"
        assert mem.lineage["opt-1"][0]["target_after"] == new.target

    def test_saturated_task_is_not_rewritten(self):
        flat = [ok(1.52, "a"), ok(1.55, "b")]
        assert tr.propose(tr.OptTask("t", "f", 1.5), flat,
                          tr.TaskMemory()) is None

    def test_support_is_withdrawn_before_the_bar_moves(self):
        task = tr.OptTask("opt-1", "gemv", 1.5, support=["hint 1", "hint 2"])
        rev = tr.propose(task, ALL_PASS, tr.TaskMemory())
        assert rev.op == "withdraw_support"
        assert rev.task.support == ["hint 1"] and rev.task.target == 1.5

    def test_overshoot_halves_the_next_step(self):
        mem = tr.TaskMemory()
        task = tr.OptTask("opt-1", "gemv", 1.5)
        task2, _, _ = tr.rewrite(task, ALL_PASS, mem, verifier(ALL_PASS))
        # policy then fails everything at the new bar: overshoot
        mem.observe(task2, [ok(2.0, "a"), ok(2.5, "e")])
        assert mem.lineage["opt-1"][-1]["outcome"] == "all_fail"
        assert mem.step("opt-1") == pytest.approx(0.25)


class TestEasier:
    def test_lower_target_to_best_correct_trace(self):
        group = [ok(1.2, "s1"), ok(1.1, "s2"),
                 bad("uniform: output mismatch", "w1")]
        task = tr.OptTask("opt-2", "softmax", 1.5)
        new, rev, verdict = tr.rewrite(task, group, tr.TaskMemory(),
                                       verifier(group))
        assert verdict.ok, verdict.problems
        assert rev.op == "lower_target" and new.target == pytest.approx(1.2)
        assert tr.group_signal(group, new.target) == "mixed"

    def test_support_from_dominant_failure(self):
        group = [bad("banned call: torch.einsum", "x"),
                 bad("banned call: torch.einsum", "y"),
                 bad("RuntimeError: size mismatch", "z")]
        mem = tr.TaskMemory()
        earlier = [ok(2.0, "good")]        # an earlier generation solved it
        mem.observe(tr.OptTask("opt-3", "causal_attn", 1.5), earlier)
        task = tr.OptTask("opt-3", "causal_attn", 1.5)
        new, rev, verdict = tr.rewrite(task, group, mem,
                                       verifier(group, earlier))
        assert verdict.ok, verdict.problems
        assert rev.op == "add_support:banned"
        assert "torch.einsum" in new.support[0]
        assert "def " not in new.support[0]        # guidance, not code
        assert rev.reference == "good"

    def test_no_known_solution_no_rewrite(self):
        group = [bad("banned call: torch.einsum", "x")]
        assert tr.propose(tr.OptTask("t", "f", 1.5), group,
                          tr.TaskMemory()) is None


class TestAuditAndIsolation:
    def test_unfair_verifier_rejects_the_revision(self):
        """RSI-Audit: a verifier that fails a different valid solution."""
        task = tr.OptTask("opt-1", "gemv", 1.5)
        mem = tr.TaskMemory()
        honest = verifier(ALL_PASS)

        def strict(view, src):
            return Grade(False, "too strict") if src == "c" \
                else honest(view, src)
        group = [ok(2.0, "a"), ok(3.0, "b"), ok(4.0, "c"), ok(8.0, "d")]
        new, _rev, verdict = tr.rewrite(task, group, mem, strict)
        assert not verdict.ok and new is task
        assert any("unfair test" in p for p in verdict.problems)
        assert "opt-1" not in mem.lineage          # not recorded as an edit

    def test_unfair_task_exception_fails_audit_cleanly(self):
        task = tr.OptTask("opt-1", "gemv", 1.5)

        def flaky_ref(view, src):
            raise UnfairTask("reference nondeterministic")

        new, _rev, verdict = tr.rewrite(task, ALL_PASS, tr.TaskMemory(),
                                        flaky_ref)
        assert not verdict.ok and new is task
        assert any("unfair task" in p for p in verdict.problems)

    def test_support_code_leak_rejected_by_audit(self):
        rev = tr.Revision(
            tr.OptTask("opt-1", "gemv", 1.5,
                       support=["Try `def forward(x): return x * 2`"]),
            "easier", "add_support:crash", "d",
        )
        verdict = tr.audit(rev, verifier(ALL_PASS), [], [])
        assert not verdict.ok
        assert any("leaks code" in p for p in verdict.problems)

    def test_vacuous_verifier_is_caught(self):
        task = tr.OptTask("opt-1", "gemv", 1.5)
        new, _, verdict = tr.rewrite(task, ALL_PASS, tr.TaskMemory(),
                                     lambda view, src: finish(True, [99.0]))
        assert not verdict.ok and new is task
        assert any("empty solution" in p for p in verdict.problems)

    def test_known_incorrect_must_stay_incorrect(self):
        group = [ok(1.2, "s1"), bad("uniform: output mismatch", "w1")]
        rev = tr.propose(tr.OptTask("t", "f", 1.5), group, tr.TaskMemory())
        lax = {"s1": finish(True, [1.2]), "w1": finish(True, [1.3])}
        v = tr.audit(rev, lambda view, src: lax.get(src, Grade(False, "")),
                     [], ["w1"])
        assert not v.ok and "known-incorrect" in v.problems[0]

    def test_verifier_is_blind(self):
        seen = []
        honest = verifier(ALL_PASS)

        def spy(view, src):
            seen.append(view)
            return honest(view, src)
        tr.rewrite(tr.OptTask("opt-1", "gemv", 1.5), ALL_PASS,
                   tr.TaskMemory(), spy)
        assert seen and all(set(v) == {"task_id", "family", "target",
                                       "support"} for v in seen)

    def test_held_out_slice_never_mutated(self):
        task = tr.OptTask("opt-heldout", "gemv", 1.5)
        mem = tr.TaskMemory()
        new, rev, verdict = tr.rewrite(
            task, ALL_PASS, mem, verifier(ALL_PASS),
            held_out_ids={"opt-heldout"},
        )
        assert new is task and rev is None and verdict is None
        assert "opt-heldout" not in mem.lineage


class TestMemoryAndRecorded:
    def test_memory_roundtrip(self, tmp_path):
        p = tmp_path / "mem.json"
        mem = tr.TaskMemory(p)
        tr.rewrite(tr.OptTask("opt-1", "gemv", 1.5), ALL_PASS, mem,
                   verifier(ALL_PASS))
        mem.save()
        again = tr.TaskMemory(p)
        assert again.lineage == mem.lineage and again.peers == mem.peers

    def test_regraded_source_gets_one_median_grade_isolated_per_task(self):
        rows = [{"task_id": "a", "source": "k", "outcome": "win",
                 "speedup": s} for s in (2.0, 3.0, 7.0)]
        rows.append({"task_id": "b", "source": "k2", "outcome": "win",
                     "speedup": 2.0})
        rows.append({"task_id": "b", "source": "k2", "outcome": "fail",
                     "reason": "extremes: output mismatch"})
        # Same generic source on a different task must NOT bleed across tasks
        rows.append({"task_id": "c", "source": "k", "outcome": "fail",
                     "reason": "speedup 0.900x < required 1.5x"})
        g = tr.recorded_groups(rows)
        assert {r.grade.speedup for r in g["a"]} == {3.0}
        assert not any(r.grade.correct for r in g["b"])   # wrong once = wrong
        assert g["c"][0].grade.speedup == pytest.approx(0.9)

    def test_floor4_never_exceeds_float_speedup(self):
        # 10 ** log10(1.243) == 1.2429999999999999 in IEEE-754 float64
        g = finish(True, [1.243])
        assert tr.floor4(g.speedup) <= g.speedup
        assert g.passes(tr.floor4(g.speedup))

    def test_recorded_groups_and_share(self):
        rows = [
            {"task_id": "a", "source": "s1", "outcome": "win", "speedup": 2.0},
            {"task_id": "a", "source": "s2", "outcome": "win", "speedup": 3.0},
            {"task_id": "b", "source": "s3", "outcome": "fail",
             "reason": "uniform: output mismatch"},
            {"task_id": "c", "source": "s4", "outcome": "win", "speedup": 2.0},
            {"task_id": "c", "source": "s5", "outcome": "fail",
             "reason": "speedup 1.100x < required 1.5x"},
            {"task_id": "c", "outcome": "no_forward"},
        ]
        groups = tr.recorded_groups(rows)
        assert {k: len(v) for k, v in groups.items()} == {"a": 2, "b": 1,
                                                          "c": 2}
        share = tr.signal_share(groups, lambda _t: 1.5)
        assert share == pytest.approx({"all_pass": 1 / 3, "all_fail": 1 / 3,
                                       "mixed": 1 / 3, "zero_variance": 2 / 3})


class TestDelightHook:
    def test_group_advantages_masks_zero_variance_1d_and_2d(self):
        adv, flat = group_advantages([[0.0, 0.0, 0.0], [0.1, 0.5, 0.9]])
        assert flat.tolist() == [True, False]
        assert torch.all(adv[0] == 0)
        assert adv[1].mean().item() == pytest.approx(0.0, abs=1e-6)
        assert adv[1, 2] > 0 > adv[1, 0]

        adv1d, flat1d = group_advantages([0.4, 0.4, 0.4])
        assert bool(flat1d.item()) is True
        assert torch.all(adv1d == 0)

    def test_speedup_rewards_feed_the_gate(self):
        """Rewards from speedup scorer -> GRPO advantages -> DG gate:
        a rare fast kernel keeps its gradient, a rare crash loses it."""
        rewards = [[g.reward for g in (finish(True, [8.0]), finish(True, [1.6]),
                                       finish(True, [1.6]), Grade(False, "x"))]]
        adv, flat = group_advantages(rewards)
        assert not flat.any()
        logp = torch.tensor([-9.0, -0.3, -0.3, -9.0])   # rare, common, ..., rare
        w, _ = dg_weights(logp, adv[0], DelightConfig(eta=1.0))
        assert w[0] > 0.99          # rare breakthrough
        assert w[3] < 0.01          # rare blunder

    def test_route_zero_variance_groups_bridges_delight_and_artrl(self):
        t_flat = tr.OptTask("opt-flat", "gemv", 1.5)
        t_mixed = tr.OptTask("opt-mixed", "softmax", 1.5)
        rs_flat = [ok(2.0, "f1"), ok(8.0, "f2")]
        rs_mixed = [ok(4.0, "m1"), bad("crash", "m2")]
        # Binary-threshold rewards for t_flat are zero-variance [1, 1]
        rewards = [[1.0, 1.0], [0.7, 0.0]]
        mem = tr.TaskMemory()
        v = verifier(rs_flat + rs_mixed)
        adv, flat, outcomes = tr.route_zero_variance_groups(
            [t_flat, t_mixed],
            {"opt-flat": rs_flat, "opt-mixed": rs_mixed},
            rewards, mem, v,
        )
        assert flat.tolist() == [True, False]
        assert torch.all(adv[0] == 0)
        new_flat, rev_flat, ver_flat = outcomes[0]
        new_mixed, rev_mixed, _ = outcomes[1]
        assert rev_flat is not None and ver_flat.ok
        assert new_flat.target > t_flat.target
        assert new_mixed is t_mixed and rev_mixed is None


class TestCorruptSpeedups:
    """A measured speedup is positive and finite; anything else is corrupt
    data and must never split a group, enter peer memory, or anchor a
    revision. finish() refuses bad ratios, but Grade is a plain dataclass
    and TaskMemory peers load from JSON unchecked."""

    def raw(self, speedup, src):
        return tr.Rollout(src, Grade(True, "hand-built",
                                     [1.0], speedup, 0.0, 0.0))

    def test_an_infinite_speedup_in_an_all_pass_group_is_not_the_best(self):
        # inf passes any target and would anchor the "harder" split:
        # inf/worst -> inf -> floor4 OverflowError on the old code.
        task = tr.OptTask("t", "f", 1.5)
        rev = tr.propose(task, [ok(2.0, "a"), ok(8.0, "b"),
                                self.raw(float("inf"), "corrupt")],
                         tr.TaskMemory())
        assert rev is not None and rev.op == "raise_target"
        assert rev.task.target == pytest.approx(4.0)   # real 2x..8x spread

    def test_a_non_finite_best_speedup_cannot_lower_the_bar(self):
        # easier direction: inf/nan/1e305 as the best correct trace hit
        # floor4 -> OverflowError (or NaN -> ValueError) on the old code.
        task = tr.OptTask("t", "f", 1.5)
        for sp in (float("inf"), float("nan"), 1e305):
            assert tr.propose(task, [bad("banned call: z", "x"),
                                     self.raw(sp, "s")],
                              tr.TaskMemory()) is None, sp

    def test_observe_never_records_a_corrupt_speedup(self):
        mem = tr.TaskMemory()
        task = tr.OptTask("t", "f", 1.5)
        mem.observe(task, [self.raw(float("inf"), "i"),
                           self.raw(float("nan"), "n"),
                           self.raw(0.0, "z"), self.raw(-3.0, "neg"),
                           self.raw(True, "b"), ok(2.0, "good")])
        assert mem.alternatives("t") == [{"source": "good", "speedup": 2.0}]

    def test_loaded_peer_memory_cannot_anchor_on_a_corrupt_entry(self):
        # TaskMemory loads peers straight from JSON: an inf speedup was a
        # forever-passing "verified solution", and a missing key or a
        # non-numeric entry crashed the sort itself.
        mem = tr.TaskMemory()
        mem.peers["t"] = [{"speedup": float("inf"), "source": "inf"},
                          {"speedup": float("nan"), "source": "nan"},
                          {"speedup": "5x", "source": "str"}, "junk",
                          {"source": "nokey"}, {"speedup": True},
                          {"speedup": 3.0, "source": "real"}]
        group = [bad("banned call: torch.einsum", "x"),
                 bad("banned call: torch.einsum", "y")]
        rev = tr.propose(tr.OptTask("t", "f", 1.5), group, mem)
        assert rev is not None and rev.reference == "real"

    def test_floor4_refuses_a_target_it_cannot_represent(self):
        for x in (float("nan"), float("inf"), -float("inf"), 1e305):
            with pytest.raises(ValueError, match="floor4"):
                tr.floor4(x)
        assert tr.floor4(1.234567) == 1.2345


if __name__ == "__main__":
    import pytest as _pytest
    raise SystemExit(_pytest.main([__file__, "-x"]))
