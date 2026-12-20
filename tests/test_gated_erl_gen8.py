"""Gen-8 gated ERL additions (workbook #211, arXiv:2612.26329 STIR).

Covers the 8-field AgentState packet, the <=768-token [repair_hint] cap, the
context-preserving masked GRPO layout/loss, sparse STIRs slot replacement and
the matched-control paired-bootstrap gate (accepted G vs rejected E).
"""
import dataclasses
import json
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import gated_erl as erl  # noqa: E402  # pyright: ignore[reportMissingImports]


def _state(**overrides):
    kwargs = dict(
        intent="fix the failing parser test",
        control={"exit_code": 1, "command": "pytest -q tests/test_parser.py"},
        evidence=[
            "E   AssertionError: expected 3 got 4",
            "tests/test_parser.py:12: AssertionError",
        ],
        decisions=["inspect parse() line 12", "add the missing +1"],
        artifacts=["src/parser.py"],
        side_effects=["wrote src/parser.py"],
        lineage={"parent_attempt": "a1", "repair_of": "y1"},
        provenance={"model": "teacher", "sandbox": "py312"},
    )
    kwargs.update(overrides)
    return erl.build_agent_state(**kwargs)


def _slot(response, reward, state=None):
    return erl.GroupSlot(response=response, reward=reward, prompt="fix it", state=state)


# --------------------------------------------------------------------- AgentState


def test_agent_state_has_exactly_eight_named_fields():
    assert erl.AGENT_STATE_FIELDS == (
        "Intent",
        "Control",
        "Evidence",
        "Decisions",
        "Artifacts",
        "SideEffects",
        "Lineage",
        "Provenance",
    )
    state = _state()
    packet = erl.agent_state_packet(state)
    assert set(packet) - {"schema"} == set(erl.AGENT_STATE_FIELDS)
    assert packet["schema"] == erl.AGENT_STATE_SCHEMA
    assert packet["Intent"] == "fix the failing parser test"
    assert packet["Control"]["exit_code"] == 1
    assert packet["Evidence"][0].startswith("E   AssertionError")
    assert packet["Decisions"] == ["inspect parse() line 12", "add the missing +1"]
    assert packet["Artifacts"] == ["src/parser.py"]
    assert packet["SideEffects"] == ["wrote src/parser.py"]
    assert packet["Lineage"]["repair_of"] == "y1"
    assert packet["Provenance"]["sandbox"] == "py312"
    assert json.loads(json.dumps(packet)) == packet


def test_agent_state_packet_round_trips_through_parse():
    state = _state()
    assert erl.parse_agent_state(erl.agent_state_packet(state)) == state


def test_parse_agent_state_refuses_missing_field():
    packet = erl.agent_state_packet(_state())
    del packet["Provenance"]
    with pytest.raises(erl.GatedErlError, match="Provenance"):
        erl.parse_agent_state(packet)


def test_parse_agent_state_refuses_unknown_field():
    packet = erl.agent_state_packet(_state())
    packet["Stderr"] = "raw stderr dump"
    with pytest.raises(erl.GatedErlError, match="unknown"):
        erl.parse_agent_state(packet)


def test_parse_agent_state_refuses_wrong_schema():
    packet = erl.agent_state_packet(_state())
    packet["schema"] = "agent-state/0"
    with pytest.raises(erl.GatedErlError, match="schema"):
        erl.parse_agent_state(packet)


def test_build_agent_state_refuses_blank_intent_and_wrong_types():
    with pytest.raises(erl.GatedErlError):
        erl.build_agent_state(intent="   ")
    with pytest.raises(erl.GatedErlError):
        erl.build_agent_state(intent="x", evidence="raw stderr string")
    with pytest.raises(erl.GatedErlError):
        erl.build_agent_state(intent="x", control=[("a", 1)])
    with pytest.raises(erl.GatedErlError):
        erl.build_agent_state(intent="x", evidence=[1])
    with pytest.raises(erl.GatedErlError):
        erl.build_agent_state(intent="x", lineage="a1")


def test_agent_state_is_frozen():
    state = _state()
    with pytest.raises(dataclasses.FrozenInstanceError):
        state.intent = "something else"  # type: ignore[misc]


def test_agent_state_from_stderr_keeps_tail_as_evidence():
    stderr = "\n".join(f"line {i}" for i in range(60))
    state = erl.agent_state_from_stderr(
        stderr,
        intent="fix the build",
        command="make",
        exit_code=2,
        max_evidence_lines=5,
        provenance={"repo": "selfforge"},
    )
    assert state.intent == "fix the build"
    assert state.evidence == tuple(f"line {i}" for i in range(55, 60))
    assert state.control == {"command": "make", "exit_code": 2}
    assert state.provenance == {"repo": "selfforge"}
    assert "line 0" not in erl.render_agent_state(state)


def test_render_agent_state_lists_all_fields_and_public_omits_lineage():
    state = _state()
    full = erl.render_agent_state(state)
    for name in erl.AGENT_STATE_FIELDS:
        assert name in full
    public = erl.render_agent_state(state, public_only=True)
    for name in erl.REPAIR_HINT_FIELDS:
        assert name in public
    assert "Lineage" not in public
    assert "Provenance" not in public
    assert "teacher" not in public
    assert "repair_of" not in public


def test_run_gated_experience_state_hands_the_packet_to_reflect():
    seen = {}

    def reflect(x, y1, state):
        seen["state"] = state
        return ("re-run the failing test after the +1", "fixed")

    state = _state()
    exp, meta = erl.run_gated_experience_state(
        "task", "bad", 0.0,
        state=state,
        reward_y2=lambda y2: 1.0 if y2 == "fixed" else 0.0,
        reflect=reflect,
    )
    assert meta["reflection_triggered"] and meta["r2"] == 1.0
    assert seen["state"] is state
    assert exp is not None and exp.state is state
    assert exp.stderr == "\n".join(state.evidence)
    packet = exp.to_dict()["state"]
    assert packet["Intent"] == state.intent
    assert packet["Evidence"] == list(state.evidence)


def test_run_gated_experience_state_passing_first_attempt_never_reflects():
    calls = []

    def reflect(x, y1, state):
        calls.append(state)
        return ("delta", "y2")

    exp, meta = erl.run_gated_experience_state(
        "task", "good", 1.0,
        state=_state(),
        reward_y2=lambda _: 1.0,
        reflect=reflect,
    )
    assert exp is None and calls == []
    assert meta["gated"] == "passing_first_attempt"


def test_run_gated_experience_state_requires_an_agent_state():
    with pytest.raises(erl.GatedErlError):
        erl.run_gated_experience_state(
            "task", "bad", 0.0, state="raw stderr",  # type: ignore[arg-type]
            reward_y2=lambda _: 1.0, reflect=lambda *_: ("d", "y2"),
        )


def test_legacy_experience_record_keeps_its_shape_and_jsonl_carries_state():
    exp, _ = erl.run_gated_experience(
        "x", "y1", 0.0, stderr="raw", reward_y2=lambda _: 1.0,
        reflect=lambda *_: ("d", "y2"),
    )
    assert exp is not None
    assert "state" not in exp.to_dict()

    state = _state()
    exp2, _ = erl.run_gated_experience_state(
        "x", "y1", 0.0, state=state, reward_y2=lambda _: 1.0,
        reflect=lambda *_: ("d", "y2"),
    )
    row = json.loads(erl.experience_jsonl_line(exp2))
    assert row["state"]["schema"] == erl.AGENT_STATE_SCHEMA
    assert row["state"]["Intent"] == state.intent


# ------------------------------------------------------------------ [repair_hint]


def test_render_repair_hint_wraps_only_public_evidence():
    text = erl.render_repair_hint(_state())
    assert text.startswith("[repair_hint]\n")
    assert text.endswith("\n[/repair_hint]")
    assert "Evidence" in text
    assert "Lineage" not in text
    assert "Provenance" not in text


def test_repair_hint_strict_cap_at_768_tokens():
    chars = lambda s: list(s)  # noqa: E731 - one character per token
    base = erl.build_agent_state(intent="i", evidence=["a"])
    base_len = len(erl.render_repair_hint(base, tokenize=chars))
    pad = 768 - base_len
    assert pad > 0
    at_cap = erl.build_agent_state(intent="i", evidence=["a" + "b" * pad])
    assert len(erl.render_repair_hint(at_cap, tokenize=chars)) == 768
    over_cap = erl.build_agent_state(intent="i", evidence=["a" + "b" * (pad + 1)])
    with pytest.raises(erl.RepairHintTooLong) as exc:
        erl.render_repair_hint(over_cap, tokenize=chars)
    assert exc.value.tokens == 769
    assert exc.value.max_tokens == 768


def test_repair_hint_default_word_counter_cap():
    text = erl.render_repair_hint(_state())
    count = erl.count_tokens(text)
    assert count > 1
    assert erl.render_repair_hint(_state(), max_tokens=count) == text
    with pytest.raises(erl.RepairHintTooLong):
        erl.render_repair_hint(_state(), max_tokens=count - 1)


def test_repair_hint_ids_enforces_cap():
    words = lambda s: s.split()  # noqa: E731
    assert erl.repair_hint_ids("a b c", words, max_tokens=3) == ["a", "b", "c"]
    with pytest.raises(erl.RepairHintTooLong):
        erl.repair_hint_ids("a b c d", words, max_tokens=3)


def test_repair_hint_rejects_nonpositive_cap():
    with pytest.raises(erl.GatedErlError):
        erl.render_repair_hint(_state(), max_tokens=0)
    with pytest.raises(erl.GatedErlError):
        erl.repair_hint_ids("a b", lambda s: s.split(), max_tokens=0)


# ------------------------------------------------------ context-preserving GRPO


def test_validate_loss_mask_normalizes_the_reference_pattern():
    assert erl.validate_loss_mask((0, 0, 1, 0, 1)) == (0, 0, 1, 0, 1)
    assert erl.validate_loss_mask([False, True, 1, 0]) == (0, 1, 1, 0)
    assert erl.MASKED_GRPO_EXAMPLE_LOSS_MASK == (0, 0, 1, 0, 1)
    with pytest.raises(erl.GatedErlError):
        erl.validate_loss_mask((0, 2))
    with pytest.raises(erl.GatedErlError):
        erl.validate_loss_mask(())
    with pytest.raises(erl.GatedErlError):
        erl.validate_loss_mask("0101")


def test_build_loss_mask_places_ones_in_spans():
    assert erl.build_loss_mask([(2, 3), (4, 5)], 5) == (0, 0, 1, 0, 1)
    assert erl.build_loss_mask([(0, 2)], 3) == (1, 1, 0)
    assert erl.build_loss_mask([], 3) == (0, 0, 0)
    with pytest.raises(erl.GatedErlError):
        erl.build_loss_mask([(2, 6)], 5)
    with pytest.raises(erl.GatedErlError):
        erl.build_loss_mask([(3, 2)], 5)
    with pytest.raises(erl.GatedErlError):
        erl.build_loss_mask([], 0)


def test_masked_grpo_example_keeps_hint_in_context_and_masks_only_response():
    example = erl.build_masked_grpo_example([10, 11], [20, 21, 22], [30, 31])
    assert example.input_ids == (10, 11, 20, 21, 22, 30, 31)
    assert example.prompt_tokens == 2
    assert example.hint_tokens == 3
    assert example.response_tokens == 2
    assert example.loss_mask == (0, 0, 0, 0, 1, 1, 0)
    assert example.labels == (-100, -100, -100, -100, 30, 31, -100)
    assert sum(example.loss_mask) == example.response_tokens


def test_masked_grpo_example_hint_cap_is_strict_768():
    example = erl.build_masked_grpo_example([9], [1] * 768, [2])
    assert example.hint_tokens == 768
    with pytest.raises(erl.RepairHintTooLong) as exc:
        erl.build_masked_grpo_example([9], [1] * 769, [2])
    assert exc.value.tokens == 769
    payload = json.loads(json.dumps(example.to_dict()))
    assert payload["input_ids"] == list(example.input_ids)
    assert payload["loss_mask"] == list(example.loss_mask)
    assert payload["hint_tokens"] == 768


def test_masked_grpo_example_refuses_empty_parts():
    with pytest.raises(erl.GatedErlError):
        erl.build_masked_grpo_example([1], [2], [])
    with pytest.raises(erl.GatedErlError):
        erl.build_masked_grpo_example([], [], [3])


def test_masked_grpo_example_without_a_hint_works():
    example = erl.build_masked_grpo_example([1, 2], [], [3, 4])
    assert example.loss_mask == (0, 1, 1, 0)
    assert example.labels == (-100, 3, 4, -100)
    assert example.hint_tokens == 0


def test_masked_grpo_loss_matches_manual_cross_entropy_over_active_tokens():
    torch.manual_seed(0)
    example = erl.build_masked_grpo_example([0, 1], [2, 3, 4], [1, 0])
    logits = torch.randn(len(example.input_ids), 5)
    loss = erl.masked_grpo_loss(logits, example.labels, example.loss_mask)
    active = [i for i, m in enumerate(example.loss_mask) if m == 1]
    manual = torch.nn.functional.cross_entropy(
        logits[active], torch.tensor([example.labels[i] for i in active])
    )
    assert torch.allclose(loss, manual)


def test_masked_grpo_loss_ignores_masked_context_positions():
    torch.manual_seed(1)
    example = erl.build_masked_grpo_example([0, 1], [2, 3, 4], [1, 0])
    logits = torch.randn(len(example.input_ids), 5)
    changed = logits.clone()
    changed[:4] += 100.0  # positions 0..3 are all masked context
    base = erl.masked_grpo_loss(logits, example.labels, example.loss_mask)
    pert = erl.masked_grpo_loss(unchanged := changed, example.labels, example.loss_mask)
    assert torch.allclose(base, pert)
    assert unchanged is changed


def test_masked_grpo_loss_backprop_touches_only_active_positions():
    torch.manual_seed(2)
    example = erl.build_masked_grpo_example([0, 1], [2, 3, 4], [1, 0])
    logits = torch.randn(len(example.input_ids), 5, requires_grad=True)
    loss = erl.masked_grpo_loss(logits, torch.tensor(example.labels), example.loss_mask)
    loss.backward()
    assert logits.grad is not None
    assert float(logits.grad[:4].abs().sum()) == 0.0
    assert float(logits.grad[4:].abs().sum()) > 0.0


def test_masked_grpo_loss_all_zero_mask_is_zero():
    torch.manual_seed(3)
    logits = torch.randn(4, 3, requires_grad=True)
    labels = torch.tensor([0, 1, 2, 0])
    loss = erl.masked_grpo_loss(logits, labels, (0, 0, 0, 0))
    assert loss.detach().item() == 0.0
    assert loss.requires_grad


def test_masked_grpo_loss_advantage_scalar_and_per_sequence():
    torch.manual_seed(4)
    logits = torch.randn(2, 4, 3)
    labels = torch.tensor([[1, 2, 0, -100], [2, 1, 0, -100]])
    mask = torch.tensor([[0, 1, 1, 0], [0, 1, 1, 0]])
    base = erl.masked_grpo_loss(logits, labels, mask)
    doubled = erl.masked_grpo_loss(logits, labels, mask, advantages=2.0)
    assert torch.allclose(doubled, base * 2.0)

    adv = torch.tensor([3.0, 0.0])
    weighted = erl.masked_grpo_loss(logits, labels, mask, advantages=adv)
    nll = torch.nn.functional.cross_entropy(
        logits.reshape(-1, 3), labels.reshape(-1), ignore_index=-100, reduction="none"
    ).reshape(2, 4)
    per_token = torch.where(mask == 1, nll, torch.zeros_like(nll))
    manual = (per_token * adv.unsqueeze(1)).sum() / (mask == 1).sum()
    assert torch.allclose(weighted, manual)


def test_masked_grpo_loss_validates_inputs():
    logits = torch.randn(4, 3)
    labels = torch.tensor([0, 1, 2, -100])
    with pytest.raises(erl.GatedErlError):
        erl.masked_grpo_loss(logits, labels, (0, 2, 1, 1))
    with pytest.raises(erl.GatedErlError):
        erl.masked_grpo_loss(logits, labels[:3], (0, 1, 1, 0))
    with pytest.raises(erl.GatedErlError):
        erl.masked_grpo_loss(logits, labels, (1, 1, 1, 0), advantages=torch.tensor([1.0, 2.0]))
    with pytest.raises(erl.GatedErlError):
        erl.masked_grpo_loss(torch.randn(2, 2, 4, 3), labels, (0, 1, 1, 0))


def test_group_relative_advantages_zero_sum_and_constant_group():
    adv = erl.group_relative_advantages([1.0, 0.0, 0.0, 0.0])
    assert sum(adv) == pytest.approx(0.0, abs=1e-6)
    assert adv[0] > 0.0 > adv[1]
    assert all(value == 0.0 for value in erl.group_relative_advantages([1.0, 1.0]))
    with pytest.raises(erl.GatedErlError):
        erl.group_relative_advantages([])


# -------------------------------------------------------------------- sparse STIRs


def test_classify_group():
    assert erl.classify_group([1.0, 0.0, 0.0]) == "sparse_success"
    assert erl.classify_group([0.0, 0.0]) == "all_fail"
    assert erl.classify_group([1.0, 1.0]) == "all_pass"
    assert erl.classify_group([0.9, 0.2], pass_threshold=0.5) == "sparse_success"
    with pytest.raises(erl.GatedErlError):
        erl.classify_group([])


def test_sparse_stirs_replaces_failed_slots_with_verified_repairs():
    slots = [
        _slot("ok", 1.0),
        _slot("bad1", 0.0),
        _slot("bad2", 0.0),
        _slot("bad3", 0.0),
    ]
    seen = []

    def repair(index, slot):
        seen.append((index, slot.response))
        return f"repair-{index}"

    def verify(index, slot, candidate):
        assert candidate == f"repair-{index}"
        return True

    result = erl.sparse_stirs_replace(slots, repair=repair, verify=verify)
    assert result.kind == "sparse_success"
    assert result.applied
    assert result.replaced == (1, 2, 3)
    assert result.rejected == ()
    assert seen == [(1, "bad1"), (2, "bad2"), (3, "bad3")]
    assert [s.response for s in result.slots] == ["ok", "repair-1", "repair-2", "repair-3"]
    assert result.rewards == (1.0, 1.0, 1.0, 1.0)
    assert slots[1].response == "bad1"  # the input group is untouched


def test_sparse_stirs_rejects_unverified_and_missing_repairs():
    slots = [
        _slot("ok", 1.0),
        _slot("b1", 0.0),
        _slot("b2", 0.0),
        _slot("b3", 0.0),
    ]

    def repair(index, slot):
        if index == 1:
            return "unverified"
        if index == 2:
            return None
        return "verified"

    def verify(index, slot, candidate):
        return candidate == "verified"

    result = erl.sparse_stirs_replace(slots, repair=repair, verify=verify)
    assert result.replaced == (3,)
    assert result.rejected == (1, 2)
    assert result.slots[1].response == "b1" and result.slots[1].reward == 0.0
    assert result.slots[2].response == "b2" and result.slots[2].reward == 0.0
    assert result.slots[3].response == "verified" and result.slots[3].reward == 1.0


def test_sparse_stirs_skips_all_fail_and_all_pass_groups():
    def repair(index, slot):
        raise AssertionError("repair must not be called outside sparse-success groups")

    def verify(index, slot, candidate):
        raise AssertionError("verify must not be called outside sparse-success groups")

    failed = erl.sparse_stirs_replace(
        [_slot("a", 0.0), _slot("b", 0.0)], repair=repair, verify=verify,
    )
    assert failed.kind == "all_fail" and not failed.applied
    assert failed.replaced == () and failed.rejected == ()
    assert failed.rewards == (0.0, 0.0)

    passed = erl.sparse_stirs_replace(
        [_slot("a", 1.0), _slot("b", 1.0)], repair=repair, verify=verify,
    )
    assert passed.kind == "all_pass" and not passed.applied
    assert passed.rewards == (1.0, 1.0)


def test_sparse_stirs_honours_max_replacements():
    slots = [_slot("ok", 1.0)] + [_slot(f"b{i}", 0.0) for i in range(3)]
    result = erl.sparse_stirs_replace(
        slots,
        repair=lambda index, slot: f"r{index}",
        verify=lambda index, slot, candidate: True,
        max_replacements=1,
    )
    assert result.replaced == (1,)
    assert result.rejected == ()
    assert result.slots[2].response == "b1"


def test_sparse_stirs_uses_the_pass_threshold():
    slots = [_slot("pass", 0.9), _slot("fail", 0.2)]
    result = erl.sparse_stirs_replace(
        slots,
        repair=lambda index, slot: "fixed",
        verify=lambda index, slot, candidate: True,
        pass_threshold=0.5,
    )
    assert result.kind == "sparse_success"
    assert result.replaced == (1,)
    assert result.rewards == (0.9, 0.5)


def test_sparse_stirs_refuses_empty_group_and_negative_cap():
    with pytest.raises(erl.GatedErlError):
        erl.sparse_stirs_replace([], repair=lambda i, s: None, verify=lambda i, s, c: True)
    with pytest.raises(erl.GatedErlError):
        erl.sparse_stirs_replace(
            [_slot("ok", 1.0), _slot("bad", 0.0)],
            repair=lambda i, s: None,
            verify=lambda i, s, c: True,
            max_replacements=-1,
        )


def test_sparse_stirs_result_serializes_json_with_agent_state():
    state = _state()
    result = erl.sparse_stirs_replace(
        [_slot("ok", 1.0, state), _slot("bad", 0.0)],
        repair=lambda index, slot: "fixed",
        verify=lambda index, slot, candidate: True,
    )
    payload = result.to_dict()
    assert json.loads(json.dumps(payload)) == payload
    assert payload["schema"] == erl.SPARSE_STIRS_SCHEMA
    assert payload["slots"][0]["state"]["Intent"] == state.intent
    assert payload["slots"][1]["state"] is None
    assert payload["replaced"] == [1]


# ---------------------------------------------- matched-control paired bootstrap


def test_paired_bootstrap_gate_passes_when_accepted_beats_rejected():
    accepted = {f"item-{i}": 1.0 for i in range(12)}
    rejected = {f"item-{i}": 0.0 for i in range(12)}
    result = erl.paired_bootstrap_gate(accepted, rejected, n_boot=2000)
    assert result.n == 12 and result.n_dropped == 0
    assert result.diff == pytest.approx(1.0)
    assert result.lo == pytest.approx(1.0)
    assert result.hi == pytest.approx(1.0)
    assert result.passed and not result.worse


def test_paired_bootstrap_gate_fails_when_arms_tie():
    arms = {f"i{i}": 0.5 for i in range(10)}
    result = erl.paired_bootstrap_gate(arms, dict(arms), n_boot=500)
    assert result.diff == 0.0
    assert result.lo == 0.0 and result.hi == 0.0
    assert not result.passed and not result.worse


def test_paired_bootstrap_gate_flags_a_worse_accepted_arm():
    accepted = {f"i{i}": 0.0 for i in range(10)}
    rejected = {f"i{i}": 1.0 for i in range(10)}
    result = erl.paired_bootstrap_gate(accepted, rejected, n_boot=500)
    assert result.diff == pytest.approx(-1.0)
    assert result.worse
    assert not result.passed


def test_paired_bootstrap_gate_is_seeded_and_bounded_by_item_diffs():
    accepted = {f"i{i}": float(i % 2) for i in range(20)}
    rejected = {f"i{i}": float((i + 1) % 2) for i in range(20)}
    first = erl.paired_bootstrap_gate(accepted, rejected, n_boot=1000, seed=7)
    second = erl.paired_bootstrap_gate(accepted, rejected, n_boot=1000, seed=7)
    assert first == second
    assert first.to_dict() == second.to_dict()
    diffs = [accepted[key] - rejected[key] for key in accepted]
    assert min(diffs) - 1e-12 <= first.lo <= first.hi <= max(diffs) + 1e-12
    assert first.diff == pytest.approx(0.0)
    assert first.lo < 0.0 < first.hi
    assert not first.passed


def test_paired_bootstrap_gate_drops_unmatched_items():
    accepted = {"a": 1.0, "b": 1.0, "c": 1.0}
    rejected = {"a": 0.0, "b": 0.0, "d": 0.0}
    result = erl.paired_bootstrap_gate(accepted, rejected, n_boot=200)
    assert result.n == 2
    assert result.n_dropped == 2
    assert result.diff == pytest.approx(1.0)
    assert result.passed


def test_paired_bootstrap_gate_enforces_min_items_and_advantage_floor():
    accepted = {f"i{i}": 1.0 for i in range(5)}
    rejected = {f"i{i}": 0.0 for i in range(5)}
    too_small = erl.paired_bootstrap_gate(accepted, rejected, n_boot=200, min_items=8)
    assert too_small.n == 5 and not too_small.passed
    at_floor = erl.paired_bootstrap_gate(
        accepted, rejected, n_boot=200, min_items=5, advantage_floor=1.0,
    )
    assert not at_floor.passed  # lo == 1.0 is not > floor
    above_floor = erl.paired_bootstrap_gate(
        accepted, rejected, n_boot=200, min_items=5, advantage_floor=0.9,
    )
    assert above_floor.passed


def test_paired_bootstrap_gate_accepts_sequences_and_refuses_unequal_arms():
    result = erl.paired_bootstrap_gate([1.0, 1.0, 1.0], [0.0, 0.0, 0.0], n_boot=100)
    assert result.n == 3 and result.passed
    with pytest.raises(erl.GatedErlError):
        erl.paired_bootstrap_gate([1.0], [0.0, 1.0])


def test_paired_bootstrap_gate_validates_arguments():
    with pytest.raises(erl.GatedErlError):
        erl.paired_bootstrap_gate({}, {})
    with pytest.raises(erl.GatedErlError):
        erl.paired_bootstrap_gate({"a": 1.0}, {"b": 1.0})
    with pytest.raises(erl.GatedErlError):
        erl.paired_bootstrap_gate([1.0], [0.0], n_boot=0)
    with pytest.raises(erl.GatedErlError):
        erl.paired_bootstrap_gate([1.0], [0.0], alpha=0.0)
    with pytest.raises(erl.GatedErlError):
        erl.paired_bootstrap_gate([1.0], [0.0], min_items=0)
    with pytest.raises(erl.GatedErlError):
        erl.paired_bootstrap_gate({"a": 1.0}, [0.0])
