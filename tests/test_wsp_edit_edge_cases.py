"""Edge cases of the Closed 5k+ slice and its stratified gate in scripts/wsp_edit.py (WB #326):
the ends of the range a contract may sit in, context lengths that do not divide evenly, strata
of unequal size, a patch with half a LoRA pair, and two config keys that change what PEFT runs."""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import lt2
import wsp_edit as wsp

MARKER = wsp.CLOSED_SLICE_MARKER


def task_at(position: int, ctx_len: int = 512, answer: int = 250) -> dict:
    """One hand-made task: the contract at ``position``, the question at the end."""
    tokens = [3] * ctx_len
    tokens[position], tokens[position + 1], tokens[-1] = MARKER, answer, MARKER
    return {"task_id": f"at-{position}", "tokens": tokens, "answer": answer}


def solver(tasks, solved):
    """A policy that answers the tasks whose index is in ``solved``, and no other."""
    known = {tuple(task["tokens"]): task["answer"] for i, task in enumerate(tasks) if i in solved}
    return lambda tokens: known.get(tuple(tokens), -1)


def tiny_lt2() -> lt2.LoopedTransformerHybrid:
    torch.manual_seed(0)
    return lt2.LoopedTransformerHybrid(vocab_size=320, d_model=16, n_heads=2, n_loops=3, max_len=640)


# ---------------------------------------------------------------------------
# strata


def test_the_range_of_a_contract_and_its_four_quarters_at_512_tokens():
    lo, span = 512 // 64, 512 // 8 - 512 // 64
    assert (lo, span) == (8, 56)
    firsts = [lo + k * span // wsp.CLOSED_SLICE_STRATA for k in range(wsp.CLOSED_SLICE_STRATA)]
    assert firsts == [8, 22, 36, 50]
    for stratum, first in enumerate(firsts):  # the first place of a quarter, and the last of the one before
        assert wsp.contract_stratum(task_at(first)) == stratum
        if stratum:
            assert wsp.contract_stratum(task_at(first - 1)) == stratum - 1
    assert wsp.contract_stratum(task_at(lo + span - 1)) == 3
    for outside in (lo - 1, lo + span, 0, 300):
        with pytest.raises(wsp.Refused, match="first eighth"):
            wsp.contract_stratum(task_at(outside))


@pytest.mark.parametrize("ctx_len", [512, 513, 519, 575, 577, 1000, 4999, 5000, 5119, 5120, 5121])
def test_a_built_task_sits_in_the_stratum_of_its_label_at_any_length(ctx_len):
    """The builder and the scorer cut the range into quarters on their own; a
    length that 64 or 4 does not divide must not move a task across a cut."""
    tasks = wsp.build_closed_slice(4 * wsp.CLOSED_SLICE_STRATA, min_context=ctx_len, seed=ctx_len)
    assert [wsp.contract_stratum(task) for task in tasks] == [task["stratum"] for task in tasks]
    assert all(len(task["tokens"]) == ctx_len
               and ctx_len // 64 <= task["contract_position"] < ctx_len // 8 for task in tasks)
    score = wsp.score_closed_slice(solver(tasks, range(len(tasks))), tasks)
    assert score["strata"] == [{"n": 4, "solved": 4}] * wsp.CLOSED_SLICE_STRATA


def test_strata_of_unequal_size_are_each_rated_on_their_own_count():
    tasks = wsp.build_closed_slice(6, min_context=512, seed=3)  # strata 0 and 1 get two tasks each
    assert [task["stratum"] for task in tasks] == [0, 1, 2, 3, 0, 1]

    def score(solved):
        return wsp.score_closed_slice(solver(tasks, solved), tasks)

    gain = wsp.closed_slice_gate(score({0, 1, 2, 3}), score({0, 1, 2, 3, 4, 5}))
    assert gain["strata"] == [{"n": 2, "base": 0.5, "edit": 1.0}, {"n": 2, "base": 0.5, "edit": 1.0},
                              {"n": 1, "base": 1.0, "edit": 1.0}, {"n": 1, "base": 1.0, "edit": 1.0}]
    assert gain["pass"] is True and not gain["regressed_strata"] and not gain["lost_tasks"]

    # four of six on both sides: the two large strata gained what the two small ones lost
    trade = wsp.closed_slice_gate(score({0, 1, 2, 3}), score({0, 1, 4, 5}))
    assert trade["base"] == trade["edit"] == pytest.approx(4 / 6)
    assert trade["regressed_strata"] == [2, 3] and trade["lost_tasks"] == [2, 3]
    assert trade["unmeasured_strata"] == [] and trade["pass"] is False

    loss = wsp.closed_slice_gate(score({0, 1, 2, 3, 4, 5}), score({0, 1, 2, 3}))
    assert loss["regressed_strata"] == [0, 1] and loss["lost_tasks"] == [4, 5] and loss["pass"] is False


def test_a_score_does_not_depend_on_the_labels_of_its_tasks():
    tasks = wsp.build_closed_slice(8, min_context=512, seed=9)
    relabelled = [{"tokens": task["tokens"], "answer": task["answer"], "stratum": 0} for task in tasks]
    plain, bare = (wsp.score_closed_slice(solver(tasks, {0, 5}), given) for given in (tasks, relabelled))
    assert plain == bare
    assert wsp.closed_slice_gate(plain, bare)["pass"] is True


# ---------------------------------------------------------------------------
# a damaged patch, and a config that is not the patch


@pytest.mark.parametrize("side", ["A", "B"])
def test_run_gates_refuses_a_patch_with_half_a_lora_pair(side):
    """Without ``lora_B`` the battery used to stop on a KeyError, which a caller
    that handles refusals does not catch."""
    model = tiny_lt2()
    directions = wsp.extract_loop_directions(model, [torch.randint(3, 60, (2, 8))])
    patch = wsp.build_lora_patch(model, directions)
    del patch["tensors"][f"base_model.model.looped.block.mlp.0.lora_{side}.weight"]
    before = wsp.model_digest(model)

    if side == "B":
        with pytest.raises(wsp.Refused, match="both LoRA factors"):
            wsp.delta_norms(patch)
    with pytest.raises(wsp.Refused, match="both LoRA factors"):
        wsp.run_gates(model, directions=directions, patch=patch, niah_ctx=512,
                      slice_tasks=wsp.build_closed_slice(4, min_context=512, seed=11))
    assert wsp.model_digest(model) == before


@pytest.mark.parametrize("change", [
    {"exclude_modules": ["looped.block.mlp.0"]},
    {"exclude_modules": r".*mlp\.0"},
    {"alora_invocation_tokens": [5]},
], ids=lambda change: f"{next(iter(change))}={next(iter(change.values()))!r}")
def test_load_refuses_a_config_under_which_peft_runs_less_than_the_patch(tmp_path: Path, change):
    """``exclude_modules`` drops a target the tensors still carry, and with
    ``alora_invocation_tokens`` the adapter does nothing until a token shows up. The
    gates scored the whole patch either way."""
    peft = pytest.importorskip("peft")
    model = tiny_lt2().eval()
    directions = wsp.extract_loop_directions(model, [torch.randint(3, 60, (2, 8))])
    patch = wsp.build_lora_patch(model, directions, scale=5.0)
    adapter = wsp.save_lora_patch(patch, tmp_path / "adapter")
    ids = torch.randint(3, 60, (1, 8))
    gated = copy.deepcopy(model)
    wsp.apply_lora_patch(gated, patch)

    def shipped() -> torch.Tensor:
        with torch.no_grad():
            wrapped = peft.PeftModel.from_pretrained(copy.deepcopy(model), str(adapter)).eval()
            return wrapped.base_model.model.forward_hidden(ids)

    with torch.no_grad():
        want = gated.forward_hidden(ids)
    assert torch.allclose(shipped(), want, atol=1e-5)  # as written, PEFT runs what the gates score

    config = json.loads((adapter / "adapter_config.json").read_text())
    (adapter / "adapter_config.json").write_text(json.dumps({**config, **change}))
    assert float((shipped() - want).abs().max()) > 0.1  # and with the change it does not
    with pytest.raises(wsp.Refused, match=rf"adapter_config.json.*{next(iter(change))}"):
        wsp.load_lora_patch(adapter)
